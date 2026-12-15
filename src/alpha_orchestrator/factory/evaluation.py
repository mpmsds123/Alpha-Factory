"""Offline evaluation of the LLM decision points.

A fixed sample of past LLM decisions is replayed, unchanged, on each candidate model:
same prompt version, same input, same retrieved memory ids. Only the model differs. Every
score is computed by the program, never by an LLM judge:

  * valid_first   the first answer already matched the step's schema
  * valid         a schema-valid answer within the production retry (2 tries)
  * cited         the answer cited at least one retrieved record or prior
  * expr_pass     expression step only: share of returned expressions that pass the
                  local checks that depend on the request alone (see `static_issues`)
  * usd           cost at the provider's peak list price (fixed, so the hour of the
                  replay does not change the comparison)
  * seconds       wall time of the call, retries included

Nothing is scored for whether a diagnosis or a decision was *right*: there is no ground
truth for it, so a score would be invented.

The run database is opened read-only. Replays go through the production LLM client, so
validation and retry are the production ones; their decision rows are written to a
separate evaluation database, never to the run database.
"""

import csv
import json
import math
import random
import statistics
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from alpha_orchestrator.factory import prompts, tree
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.ledger import Ledger
from alpha_orchestrator.factory.llm import (
    TOKENS_PER_PRICE_UNIT,
    Cited,
    CostCapReached,
    LLMClient,
    LLMInvalid,
    LLMUnavailable,
    Prompt,
)
from alpha_orchestrator.factory.models import DecisionORM
from alpha_orchestrator.factory.validate import check, signature
from alpha_orchestrator.factory.vocab import Vocabulary

STEPS: dict[str, tuple[Prompt, type[Cited]]] = {
    "hypothesis": (prompts.HYPOTHESIS, prompts.HypothesisOut),
    "expression": (prompts.EXPRESSION, prompts.ExpressionOut),
    "diagnosis": (prompts.DIAGNOSIS, prompts.DiagnosisOut),
    "decision": (prompts.DECISION, prompts.DecisionOut),
}
LOGGED = "logged"  # the original answers, scored without any call
START = "<!-- eval:start -->"
END = "<!-- eval:end -->"
ANCHOR = "## 4. Issues found"  # the section goes in front of this heading the first time
Z95 = 1.96


@dataclass(frozen=True)
class EvalPlan:
    # 200 per step: the 95% interval of a share is at most +/- 7 points (1.96 x 0.035),
    # narrow enough to see a 10-point gap between models at about 1,600 calls in all.
    per_step: int = 200
    seed: int = 0  # the same seed and cutoff give the same sample every time
    # only decisions made before this instant are sampled, so the set does not grow
    cutoff: str = "2026-12-14 00:00:00"
    models: tuple[str, ...] = ("deepseek-v4-pro", "deepseek-flash")
    usd_cap: float = 10.0  # the whole replay stops here


@dataclass
class Outcome:
    decision_id: int
    step: str
    model: str
    valid_first: bool
    valid: bool
    cited: bool
    expressions: int = 0
    expressions_passing: int = 0
    usd: float = 0.0
    seconds: float = 0.0
    issues: list[str] = field(default_factory=list)


class ReadOnlyDB:
    """The run database, opened by SQLite in read-only mode: no table creation, no
    journal change, and any write fails."""

    def __init__(self, path: Path) -> None:
        path = path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        self.engine = create_engine(f"sqlite:///file:{path}?mode=ro&uri=true", future=True)
        self._sessions = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self._sessions()
        try:
            yield s
        finally:
            s.rollback()
            s.close()


# ---------- sample ----------
def sample(db: "ReadOnlyDB | Ledger", step: str, plan: EvalPlan) -> list[int]:
    """Ids of `plan.per_step` past decisions of `step`: made by the LLM, answered validly,
    with the prompt version the code has now (an older prompt cannot be replayed as it
    was), before the cutoff. Sorted, so the order never depends on the query."""
    version = STEPS[step][0].version
    with db.session() as s:
        ids = sorted(
            s.scalars(
                select(DecisionORM.id).where(
                    DecisionORM.step == step,
                    DecisionORM.actor == "llm",
                    DecisionORM.ok.is_(True),
                    DecisionORM.prompt_version == version,
                    DecisionORM.created_at < plan.cutoff,
                )
            )
        )
    if len(ids) <= plan.per_step:
        return ids
    return sorted(random.Random(f"{plan.seed}:{step}").sample(ids, plan.per_step))


# ---------- the local expression checks ----------
def static_issues(
    payload: dict[str, Any], expression: str, vocab: Vocabulary, pool: tuple[int, int]
) -> list[str]:
    """The production checks that depend only on the request: parse, operators and their
    inputs, allowed fields, vector reducers, windows, operator and field limits, the pool
    route, use of the hypothesis field and its direction. Left out because they depend on
    the factory's state on the day (so a replay could not be judged fairly): crowded
    fields, originality against the scanner and submitted alphas, repeats within the
    hypothesis, the second-dataset rule."""
    limits = payload.get("limits") or {}
    definitions: dict[str, str] = payload.get("operators") or {}
    signatures = {name: sig for name, d in definitions.items() if (sig := signature(d))}
    fields = {str(f["id"]): str(f["type"]) for f in payload.get("fields") or []}
    v = check(
        expression,
        operators=set(definitions),
        signatures=signatures,
        fields=fields,
        vocab=vocab,
        windows=tuple(limits.get("windows") or ()),
        max_operators=int(limits.get("max_operators") or pool[0]),
        max_fields=int(limits.get("max_fields") or pool[1]),
        outside_pool=pool if "must_exceed" in limits else None,
    )
    issues = list(v.issues)
    if v.node is None:
        return issues
    h = payload.get("hypothesis") or {}
    field_id = str(h.get("field") or "")
    if field_id not in v.fields_used:
        issues.append("does not use the hypothesis field")
    direction = -1 if "short" in str(h.get("direction") or "") else 1
    fid = field_id if field_id in v.fields_used else next(iter(v.fields_used), "")
    if fid and tree.alignment(v.node, vocab, fid, direction) == "opposite":
        issues.append("enters the field against the hypothesis direction")
    return issues


# ---------- scoring ----------
def list_price(config: FactoryConfig, model: str, prompt_tokens: int, completion: int) -> float:
    price = config.llm.prices_usd_peak.get(model) or [0.0, 0.0]
    return (prompt_tokens * price[0] + completion * price[1]) / TOKENS_PER_PRICE_UNIT


def _score(
    out: Outcome,
    answer: dict[str, Any],
    payload: dict[str, Any],
    vocab: Vocabulary,
    pool: tuple[int, int],
) -> Outcome:
    out.cited = bool(answer.get("cites"))
    if out.step == "expression":
        for item in answer.get("expressions") or []:
            issues = static_issues(payload, str(item.get("expression") or ""), vocab, pool)
            out.expressions += 1
            out.expressions_passing += not issues
            out.issues.extend(issues)
    return out


def score_logged(
    row: DecisionORM, config: FactoryConfig, vocab: Vocabulary, pool: tuple[int, int]
) -> Outcome:
    """The original answer, scored like a replay. No call, no cost of its own: `usd` is
    what the original call would cost at the list price, `seconds` is unknown (0)."""
    out = Outcome(
        decision_id=row.id,
        step=row.step,
        model=f"{LOGGED} ({row.model})",
        valid_first=row.attempts == 1,
        valid=True,
        cited=False,
        usd=list_price(config, row.model, row.prompt_tokens, row.completion_tokens),
    )
    return _score(out, row.output, row.inputs, vocab, pool)


def replay(
    row: DecisionORM,
    model: str,
    client: LLMClient,
    vocab: Vocabulary,
    pool: tuple[int, int],
    clock: Callable[[], float] = time.perf_counter,
) -> Outcome:
    """Ask the same question again on `model`, through the production client."""
    prompt, schema = STEPS[row.step]
    client.config.llm.models[row.step] = model
    out = Outcome(
        decision_id=row.id, step=row.step, model=model, valid_first=False, valid=False, cited=False
    )
    started = clock()
    try:
        answer, did = client.ask(
            prompt, schema, row.inputs, hypothesis_id=None, retrieved=row.retrieved
        )
    except LLMInvalid as exc:
        did, answer = exc.decision_id, None
    out.seconds = clock() - started
    with client.ledger.session() as s:
        rec = s.get(DecisionORM, did)
        assert rec is not None
        out.usd = list_price(client.config, model, rec.prompt_tokens, rec.completion_tokens)
        out.valid = rec.ok
        out.valid_first = rec.ok and rec.attempts == 1
    if answer is None:
        return out
    return _score(out, _dump(answer), row.inputs, vocab, pool)


def _dump(answer: BaseModel) -> dict[str, Any]:
    return answer.model_dump()


# ---------- the run ----------
def run(
    db: "ReadOnlyDB | Ledger",
    scratch: Ledger,
    config: FactoryConfig,
    vocab: Vocabulary,
    plan: EvalPlan,
    steps: Iterable[str] = tuple(STEPS),
    complete: Any = None,
    progress: Callable[[str], None] = lambda _: None,
) -> list[Outcome]:
    """Score the logged answers, then replay each sampled decision on every model. Stops
    early (keeping what it has) when the dollar cap, or the provider, stops it."""
    llm = replace(config.llm, models=dict(config.llm.models))
    cost = replace(config.cost, daily_usd_cap=plan.usd_cap)
    cfg = replace(config, llm=llm, cost=cost)
    client = LLMClient(cfg, scratch, complete)
    pool = (config.search.max_operators, config.search.max_fields)
    outcomes: list[Outcome] = []
    for step in steps:
        ids = sample(db, step, plan)
        with db.session() as s:
            rows = [r for r in (s.get(DecisionORM, i) for i in ids) if r is not None]
            for r in rows:
                s.expunge(r)
        outcomes += [score_logged(r, config, vocab, pool) for r in rows]
        for model in plan.models:
            for n, r in enumerate(rows, 1):
                try:
                    outcomes.append(replay(r, model, client, vocab, pool))
                except (CostCapReached, LLMUnavailable) as exc:
                    progress(f"stopped: {exc}")
                    return outcomes
                if n % 25 == 0:
                    progress(f"{step} / {model}: {n} of {len(rows)}")
    return outcomes


# ---------- the table ----------
def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson interval of a share k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + Z95**2 / n
    mid = (p + Z95**2 / (2 * n)) / d
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n)) / d
    return (mid - half, mid + half)


def _share(k: int, n: int) -> str:
    if n == 0:
        return "–"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% ({100 * lo:.0f}–{100 * hi:.0f})"


def summary(outcomes: list[Outcome]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[Outcome]] = {}
    for o in outcomes:
        groups.setdefault((o.step, o.model), []).append(o)
    rows = []
    for (step, model), group in groups.items():
        n = len(group)
        exprs = sum(o.expressions for o in group)
        timed = [o.seconds for o in group if o.seconds > 0]
        rows.append(
            {
                "step": step,
                "model": model,
                "n": n,
                "valid_first": _share(sum(o.valid_first for o in group), n),
                "valid": _share(sum(o.valid for o in group), n),
                "cited": _share(sum(o.cited for o in group), n),
                "expr_pass": (
                    _share(sum(o.expressions_passing for o in group), exprs)
                    if step == "expression"
                    else "–"
                ),
                "usd_per_100": f"{100 * sum(o.usd for o in group) / n:.2f}",
                "median_s": f"{statistics.median(timed):.1f}" if timed else "–",
            }
        )
    order = list(STEPS)
    return sorted(
        rows, key=lambda r: (order.index(r["step"]), not r["model"].startswith(LOGGED), r["model"])
    )


def table(rows: list[dict[str, Any]], plan: EvalPlan) -> str:
    head = (
        "| Step | Model | n | Valid first try | Valid (2 tries) | Cites memory "
        "| Expressions passing local checks | USD per 100 calls | Median seconds |\n"
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [
        f"| {r['step']} | {r['model']} | {r['n']} | {r['valid_first']} | {r['valid']} "
        f"| {r['cited']} | {r['expr_pass']} | {r['usd_per_100']} | {r['median_s']} |"
        for r in rows
    ]
    note = (
        f"{plan.per_step} decisions per step, drawn once (seed {plan.seed}) from those made "
        f"before {plan.cutoff[:10]}, replayed unchanged on each model. Brackets: 95% interval. "
        "Logged rows are the original answers; their *valid* is 100% by construction "
        "(only valid answers are sampled). USD at the provider's peak list price."
    )
    return "\n".join([head, *lines, "", note])


def write_csv(path: Path, outcomes: list[Outcome]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "decision_id",
                "step",
                "model",
                "valid_first",
                "valid",
                "cited",
                "expressions",
                "expressions_passing",
                "usd",
                "seconds",
                "issues",
            ]
        )
        for o in outcomes:
            w.writerow(
                [
                    o.decision_id,
                    o.step,
                    o.model,
                    int(o.valid_first),
                    int(o.valid),
                    int(o.cited),
                    o.expressions,
                    o.expressions_passing,
                    f"{o.usd:.6f}",
                    f"{o.seconds:.2f}",
                    json.dumps(o.issues, ensure_ascii=False),
                ]
            )


def put_section(readme: str, body: str) -> str:
    """Replace the evaluation block, or add it with its heading before ANCHOR."""
    block = f"{START}\n{body}\n{END}"
    if START in readme and END in readme:
        head, rest = readme.split(START, 1)
        return head + block + rest.split(END, 1)[1]
    section = f"## LLM evaluation\n\n{block}\n\n"
    if ANCHOR in readme:
        return readme.replace(ANCHOR, section + ANCHOR, 1)
    return readme.rstrip("\n") + "\n\n" + section
