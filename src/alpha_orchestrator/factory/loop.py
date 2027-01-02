"""The research loop: one hypothesis at a time, searched by LLM-guided mutation.

    pick field (program) -> (a) hypothesis -> (b) 1-3 expressions -> simulate
      -> (c) judge the idea (program): it holds, it is reversed, or it is dropped
      -> stopping rule (program) -> (d) one change from the fix table -> ...

An expression that already clears the pool route goes to the gates while its idea is still
being improved toward the regular line. "Success" is decided later, by the held-out years.
The program owns every budget and stop; the LLM proposes inside them. A child must differ
from its parent by exactly the change it declares. A hypothesis closes with a verdict that
Memory B keeps and that updates the priors it cited.
"""

import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_orchestrator.brain.api import BrainAPI
from alpha_orchestrator.factory import (
    catalog,
    fixes,
    gates,
    guards,
    harness,
    memory,
    notes,
    prompts,
    reopen,
    sampler,
    slots,
    tree,
)
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.ledger import Ledger, fingerprint, ledger_locked
from alpha_orchestrator.factory.llm import (
    CostCapReached,
    LLMClient,
    LLMInvalid,
    LLMUnavailable,
    record_program_decision,
)
from alpha_orchestrator.factory.models import (
    CatalogORM,
    DecisionORM,
    ExpressionORM,
    HStatus,
    HypothesisORM,
    Review,
    SimStatus,
    SimulationORM,
    Verdict,
)
from alpha_orchestrator.factory.scheduler import OUTAGE, Simulator, never_measured
from alpha_orchestrator.factory.semantic import Matcher
from alpha_orchestrator.factory.util import utc_now
from alpha_orchestrator.factory.validate import check, signature
from alpha_orchestrator.factory.vocab import Vocabulary

TRUNCATION = 0.08  # accepted by the platform on 1,000+ of this account's simulations
MAX_DECAY = 512  # the platform's largest decay
FIELD_DRAWS = 20  # datasets tried per new hypothesis before giving up for now
DESCRIPTION_CHARS = 500
OUTAGE_PAUSE_S = 1800.0  # between two test simulations while the platform fails every batch
CALL = re.compile(r"\b([a-z][a-z0-9_]*)\s*\(")
SCANNER_FILE = "alpha总表.csv"  # the template scanner's master table
SCANNER_COLUMNS = ("地区", "数据集", "公式")  # region, dataset, formula


@dataclass
class Meta:
    """Account facts read once per run from the platform."""

    operators: set[str] = field(default_factory=set)
    definitions: dict[str, str] = field(default_factory=dict)
    signatures: dict[str, tuple[int, int]] = field(default_factory=dict)
    options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fetch(cls, api: BrainAPI) -> "Meta":
        ops = [o for o in api.operators() if "REGULAR" in (o.get("scope") or ["REGULAR"])]
        return cls(
            operators={str(o["name"]).lower() for o in ops},
            definitions={
                str(o["name"]).lower(): str(o.get("definition") or o["name"])[:160] for o in ops
            },
            signatures={
                str(o["name"]).lower(): sig
                for o in ops
                if (
                    sig := signature(
                        str(o.get("definition") or ""), str(o.get("description") or "")
                    )
                )
            },
            options=api.simulation_options(),
        )

    def neutralizations(self, region: str) -> list[str]:
        return list(self.options.get(region, {}).get("neutralizations", []))


def scanner_shapes(folder: str, region: str, dataset: str, vocab: Vocabulary) -> set[str]:
    """Shapes of every formula the template scanner already ran on this dataset."""
    import csv

    path = Path(folder).expanduser() / SCANNER_FILE
    if not folder or not path.is_file():
        return set()
    col_region, col_dataset, col_formula = SCANNER_COLUMNS
    out = set()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            if (r.get(col_region), r.get(col_dataset)) != (region, dataset):
                continue
            try:
                out.add(tree.shape(tree.parse(r.get(col_formula) or ""), vocab))
            except ValueError:
                continue
    return out


def is_lost(sim: SimulationORM) -> bool:
    """Failed without a result, for a reason that has nothing to do with the expression."""
    return sim.status == SimStatus.FAILED and never_measured(sim.error)


def has_window(expression: str, vocab: Vocabulary) -> bool:
    try:
        return bool(tree.windows(tree.parse(expression), vocab))
    except ValueError:
        return False


class Factory:
    def __init__(
        self,
        api: BrainAPI,
        ledger: Ledger,
        config: FactoryConfig,
        llm: LLMClient,
        vocab: Vocabulary,
        meta: Meta,
        rng: random.Random | None = None,
        may_open: Callable[[], str] = lambda: "",
    ) -> None:
        self.api, self.ledger, self.config, self.llm = api, ledger, config, llm
        self.vocab, self.meta = vocab, meta
        self.rng = rng or random.Random()
        self.may_open = may_open
        self._scanner: dict[tuple[str, str], set[str]] = {}
        self.matcher = Matcher(config.memory.embedding_model, config.memory.embedding_cache)
        chars = config.llm.notes_chars
        text = vocab.language_notes[:chars] if chars else vocab.language_notes
        self._language = {"language_notes": text, "operators": meta.definitions}
        gone = sorted(set(CALL.findall(text.lower())) - meta.operators) if meta.operators else []
        if gone:
            self._language["not_available"] = {
                "rule": "the notes mention these, but they are not operators here: never use them",
                "names": gone,
            }
        self.crowded: set[str] = set()
        self.rules = ""
        self.lessons: list[str] = []
        self.refresh_notes()

    def refresh_notes(self) -> None:
        """Re-read the crowded list, the rules and the latest lessons."""
        self.crowded = guards.load_crowded(self.config)
        self.rules = notes.rules(self.config.memory_dir)
        self.lessons = notes.recent_lessons(self.config.memory_dir)

    def _notes_view(self) -> dict[str, Any]:
        return {"rules": self.rules, "lessons": self.lessons}

    # ======================= driving =======================
    def advance(self) -> dict[str, int]:
        """Step every open hypothesis whose simulations are back; open new ones while
        there is room in the queue and the cost guard allows."""
        moved = {"stepped": 0, "opened": 0}
        with self.ledger.session() as s:
            open_ids = list(
                s.scalars(select(HypothesisORM.id).where(HypothesisORM.status == HStatus.OPEN))
            )
        for hid in open_ids:
            if self._pending(hid) == 0:
                self.step(hid)
                moved["stepped"] += 1
        retried = self.retry_platform_failures()
        if retried:
            moved["retried"] = retried
        b = self.config.budget
        if self.config.harness.enabled and self.config.harness.replaces_loop:
            return moved  # the harness opens the new work; open hypotheses still finish
        while self._open_count() < b.active_hypotheses:
            with self.ledger.session() as s:
                if self.ledger.pending(s) >= b.queue_cap:
                    break
            reason = self.may_open()
            if reason:
                moved["guard"] = 1
                self.ledger.log("open_blocked", reason=reason)
                break
            if self._reopen_next():
                moved["reopened"] = moved.get("reopened", 0) + 1
                continue
            if self.open_new() is None:
                break
            moved["opened"] += 1
        return moved

    def _reopen_next(self) -> bool:
        """Take up one idea that `memory reopen` marked: its simulations run again, with no
        LLM call. They come before new ideas, and only while there is room."""
        with self.ledger.session() as s:
            hid = reopen.next_marked(s)
            if hid is None or slots.next_slot(s, self.config) is None:
                return False
            reopen.reopen(s, hid)
        self.ledger.log("hypothesis_reopened", hypothesis=hid)
        self.step(hid)
        return True

    def _open_count(self) -> int:
        with self.ledger.session() as s:
            return len(
                list(
                    s.scalars(select(HypothesisORM.id).where(HypothesisORM.status == HStatus.OPEN))
                )
            )

    def _pending(self, hid: int) -> int:
        with self.ledger.session() as s:
            return len(
                list(
                    s.scalars(
                        select(SimulationORM.id).where(
                            SimulationORM.hypothesis_id == hid,
                            SimulationORM.status.in_([SimStatus.QUEUED, SimStatus.RUNNING]),
                        )
                    )
                )
            )

    # ======================= (a) hypothesis =======================
    def open_new(self) -> int | None:
        """Pick a slot and a field, ask for a hypothesis, then for its first expressions."""
        skip: set[str] = set()
        while True:
            with self.ledger.session() as s:
                slot = slots.next_slot(s, self.config, skip=frozenset(skip))
            if slot is None:
                if not skip:
                    self.ledger.log("open_blocked", reason="every daily slot is filled")
                return None
            regions: set[str] = set()
            if not slot.outside_pool:  # the pool route needs a current theme of the region
                with self.ledger.session() as s:
                    regions = sampler.current_theme_regions(s)
            pick = self._pick(regions) if regions else None
            if pick is None and regions:
                # Outside a current theme a pool-slot alpha fails the pool route (2026-12-12:
                # 17 such failures); the slot waits instead of opening another region.
                self.ledger.log("theme_regions_empty", regions=sorted(regions))
                skip.add(slot.name)
                continue
            if pick is None:
                pick = self._pick()
            if pick is None:
                return None
            partner: list[Any] = []
            if slot.datasets > 1:
                partner = self._partner(pick.dataset)
                if not partner:
                    self.ledger.log("slot_skipped", slot=slot.name, reason="no second dataset")
                    skip.add(slot.name)
                    continue
            break
        with self.ledger.session() as s:
            h = HypothesisORM(
                region=pick.dataset.region,
                delay=pick.dataset.delay,
                universe=pick.dataset.universe,
                dataset_id=pick.dataset.dataset_id,
                dataset_name=pick.dataset.dataset_name,
                category=pick.dataset.category,
                field_id=pick.field.field_id,
                field_type=pick.field.field_type,
                field_description=pick.field.description,
                sims_budget=self.config.search.hypothesis_budget,
                state={
                    "slot": slot.name,
                    "family": [f.field_id for f in pick.family],
                    "helpers": {f.field_id: f.field_type for f in pick.helpers + partner},
                    "family_types": {f.field_id: f.field_type for f in pick.family},
                    "second_dataset": {f.field_id: f.dataset_id for f in partner},
                },
            )
            s.add(h)
            s.flush()
            hid = h.id
            tags = memory.tags_of(h)
            records = memory.retrieve_records(s, tags, self.config.memory, exclude={hid})
            priors = memory.retrieve_priors(
                s, memory.field_text(h), self.config.memory, self.matcher
            )
            payload = {
                "field": sampler.field_view(pick.field),
                "dataset": {
                    "name": pick.dataset.dataset_name,
                    "category": pick.dataset.category,
                    "description": pick.dataset.description[:DESCRIPTION_CHARS],
                },
                "region": pick.dataset.region,
                "helper_candidates": [sampler.field_view(f) for f in pick.helpers],
                "slot": self._slot_view(slot),
                "records": [memory.record_view(r) for r in records],
                "priors": [memory.prior_view(p) for p in priors],
                **self._notes_view(),
            }
            if partner:
                payload["second_dataset_candidates"] = [sampler.field_view(f) for f in partner]
            retrieved = {
                "records": [f"H{r.id}" for r in records],
                "priors": [f"P{p.id}" for p in priors],
            }
        self.ledger.log("hypothesis_opened", hypothesis=hid, field=pick.field.field_id)
        try:
            out, _ = self.llm.ask(
                prompts.HYPOTHESIS,
                prompts.HypothesisOut,
                payload,
                hypothesis_id=hid,
                retrieved=retrieved,
            )
        except LLMInvalid as exc:
            self._close(hid, Verdict.INVALID, str(exc))
            return hid
        with self.ledger.session() as s:
            found = s.get(HypothesisORM, hid)
            assert found is not None
            h = found
            helpers = dict(h.state.get("helpers") or {})
            h.claim = out.claim
            h.direction = 1 if out.direction == "higher_value_higher_return" else -1
            h.hypothesis_type = out.hypothesis_type
            h.holding_days = out.holding_days
            h.turnover_band = out.turnover_band
            h.falsifier = out.falsifier
            h.helper_fields = [f for f in out.helper_fields if f in helpers][:2]
            second = h.state.get("second_dataset") or {}
            if second and not set(h.helper_fields) & set(second):
                # the slot needs a second dataset: the program adds its least-used field
                h.helper_fields = [*h.helper_fields[:1], next(iter(second))]
            h.tags = memory.tags_of(h)
        self.expressions(hid, self.config.search.first_round)
        return hid

    def _pick(self, regions: set[str] | None = None) -> sampler.Pick | None:
        skip: set[tuple[str, str]] = set()
        for _ in range(FIELD_DRAWS):
            with self.ledger.session() as s:
                d = sampler.choose_dataset(s, self.config, self.rng, skip, regions)
                if d is None:
                    return None
                has_fields = catalog.fields_fresh(s, d)
                key = (d.region, d.dataset_id)
            if not has_fields:
                catalog.load_fields(self.api, self.ledger, d)
            with self.ledger.session() as s:
                d2 = s.get(CatalogORM, d.id)
                assert d2 is not None
                pick = sampler.choose_field(s, d2, self.config, self.rng, self.crowded)
                if pick is not None:
                    s.expunge_all()
                    return pick
            skip.add(key)
        return None

    def _partner(self, d: CatalogORM) -> list[CatalogORM]:
        """Fields of a second dataset for a multi-dataset hypothesis."""
        with self.ledger.session() as s:
            others = sampler.partner_datasets(s, d, self.rng)
            s.expunge_all()
        for other in others[:FIELD_DRAWS]:
            with self.ledger.session() as s:
                has_fields = bool(sampler.dataset_fields(s, other))
            if not has_fields:
                catalog.load_fields(self.api, self.ledger, other)
            with self.ledger.session() as s:
                found = sampler.partner_fields(s, other, self.config, self.crowded)
                s.expunge_all()
            if found:
                return found
        return []

    def _slot_view(self, slot: Any) -> dict[str, Any]:
        max_ops, max_fields = slots.limits(slot, self.config)
        view: dict[str, Any] = {
            "name": slot.name,
            "max_operators": max_ops,
            "max_fields": max_fields,
        }
        if slot.datasets > 1:
            view["second_dataset"] = (
                "the claim must use at least one field from 'second_dataset_candidates'"
            )
        return view

    # ======================= (b) expressions =======================
    def _allowed_fields(self, h: HypothesisORM, with_family: bool) -> dict[str, str]:
        allowed = {h.field_id: h.field_type}
        helpers = h.state.get("helpers") or {}
        allowed.update({f: helpers[f] for f in h.helper_fields if f in helpers})
        if with_family:
            allowed.update(h.state.get("family_types") or {})
        return allowed

    def _settings(
        self, h: HypothesisORM, decay: int = 0, neutralization: str = ""
    ) -> dict[str, Any]:
        options = self.meta.neutralizations(h.region)
        default = self.vocab.default_neutralization.get(h.region) or (options[0] if options else "")
        out: dict[str, Any] = {
            "region": h.region,
            "universe": h.universe,
            "delay": h.delay,
            "decay": decay,
            "truncation": TRUNCATION,
            "testPeriod": self.config.search.test_period,
            "maxTrade": "ON" if h.region in self.vocab.max_trade_on else "OFF",
        }
        if neutralization or default:
            out["neutralization"] = neutralization or default
        if self.vocab.expression_language:
            out["language"] = self.vocab.expression_language
        return out

    def _hypothesis_view(self, h: HypothesisORM) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": f"H{h.id}",
            "field": h.field_id,
            "field_description": h.field_description[:300],
            "claim": h.claim,
            "direction": "higher value -> long" if h.direction > 0 else "higher value -> short",
            "hypothesis_type": h.hypothesis_type,
            "holding_days": h.holding_days,
            "turnover_band": h.turnover_band,
            "falsifier": h.falsifier,
            "dataset_category": h.category,
            "region": h.region,
        }
        if (h.state or {}).get("flipped") == "unexplained":
            out["note"] = (
                "the results were stable in the direction opposite to the claim, so the program "
                "reversed the signal: follow 'direction', not the direction in the claim"
            )
        return out

    def _limits(self, h: HypothesisORM, count: int) -> dict[str, Any]:
        sc = self.config.search
        direction = h.direction
        slot = self.config.slots.get(slots.slot_of(h))
        max_ops, max_fields = slots.limits(slot, self.config)
        out: dict[str, Any] = {
            "count": count,
            "windows": list(sc.windows),
            "max_operators": max_ops,
            "max_fields": max_fields,
        }
        second = h.state.get("second_dataset") or {}
        if second:
            out["second_dataset"] = (
                f"use at least one of {sorted(set(second) & set(h.helper_fields))}"
            )
        if self.crowded:
            out["crowded_fields"] = "never use a field from the crowded list"
        if direction < 0:
            # 2026-11-13 run: 44% of short hypotheses closed with no valid expression
            # because the field was entered unnegated; the check was right, the rule unstated.
            out["direction"] = (
                "this hypothesis is 'higher value -> short': negate the whole expression, "
                f"written as {self.vocab.negate_template.format(x='<expression>')}, so that a "
                "higher value of the hypothesis field gives a lower alpha value"
            )
        if self.vocab.vector_reducer_prefix:
            out["vector_fields"] = (
                "a field of type VECTOR must first be reduced by an operator whose name "
                f"starts with '{self.vocab.vector_reducer_prefix}'"
            )
        return out

    def _context(self, s: Session, h: HypothesisORM) -> tuple[dict[str, Any], dict[str, list[str]]]:
        tags = memory.tags_of(h)
        records = memory.retrieve_records(s, tags, self.config.memory, exclude={h.id})
        priors = memory.retrieve_priors(s, memory.field_text(h), self.config.memory, self.matcher)
        return (
            {
                "records": [memory.record_view(r) for r in records],
                "priors": [memory.prior_view(p) for p in priors],
                **self._notes_view(),
            },
            {"records": [f"H{r.id}" for r in records], "priors": [f"P{p.id}" for p in priors]},
        )

    def _known_shapes(self, s: Session, h: HypothesisORM) -> set[str]:
        key = (h.region, h.dataset_id)
        if key not in self._scanner:
            self._scanner[key] = scanner_shapes(
                self.config.scanner_runs, h.region, h.dataset_id, self.vocab
            )
        mine = {
            e.shape
            for e, sim in s.execute(
                select(ExpressionORM, SimulationORM)
                .join(SimulationORM, SimulationORM.expression_id == ExpressionORM.id)
                .where(SimulationORM.review.in_([Review.PENDING, Review.SUBMITTED]))
            )
        }
        return self._scanner[key] | mine

    def _vet(
        self, s: Session, h: HypothesisORM, expression: str, with_family: bool
    ) -> tuple[Any, list[str]]:
        """Local checks + direction + originality + no repeat within the hypothesis."""
        sc = self.config.search
        slot = self.config.slots.get(slots.slot_of(h))
        max_ops, max_fields = slots.limits(slot, self.config)
        v = check(
            expression,
            operators=self.meta.operators,
            signatures=self.meta.signatures,
            fields=self._allowed_fields(h, with_family),
            vocab=self.vocab,
            windows=sc.windows,
            max_operators=max_ops,
            max_fields=max_fields,
        )
        issues = list(v.issues)
        if v.node is not None:
            crowded = sorted((set(v.fields_used) & self.crowded) - {h.field_id})
            if crowded:
                issues.append(f"uses crowded field(s) {crowded}")
            second = set(h.state.get("second_dataset") or {})
            if second and not set(v.fields_used) & second:
                issues.append("this slot needs a field from the second dataset")
            if h.field_id not in v.fields_used and not (
                with_family and set(v.fields_used) & set(h.state.get("family") or [])
            ):
                issues.append("does not use the hypothesis field")
            fid = h.field_id if h.field_id in v.fields_used else next(iter(v.fields_used), "")
            if fid and tree.alignment(v.node, self.vocab, fid, h.direction) == "opposite":
                issues.append("enters the field against the hypothesis direction")
            if v.shape in self._known_shapes(s, h):
                issues.append("same structure as a formula already run by the scanner or submitted")
            seen = {
                e.canonical
                for e in s.scalars(
                    select(ExpressionORM).where(
                        ExpressionORM.hypothesis_id == h.id, ExpressionORM.valid.is_(True)
                    )
                )
            }
            if v.canonical in seen:
                issues.append("already tried in this hypothesis")
        return v, issues

    def _mend(self, h: HypothesisORM, expression: str, with_family: bool) -> str:
        """Two slips the program repairs itself instead of rejecting the expression: a bare
        VECTOR field gets the averaging reducer, and a sign against the hypothesis is turned."""
        fields = self._allowed_fields(h, with_family)
        prefix = self.vocab.vector_reducer_prefix
        try:
            if prefix:
                offered = sorted(o for o in self.meta.operators if o.startswith(prefix))
                reducer = f"{prefix}avg" if f"{prefix}avg" in offered else next(iter(offered), "")
                vectors = {f for f, t in fields.items() if t == "VECTOR"}
                if reducer and vectors:
                    expression = tree.reduce_vectors(expression, vectors, prefix, reducer)
            node = tree.parse(expression)
            used = tree.names(node) & set(fields)
            fid = h.field_id if h.field_id in used else next(iter(sorted(used)), "")
            if fid and tree.alignment(node, self.vocab, fid, h.direction) == "opposite":
                expression = tree.negate(expression, self.vocab)
        except ValueError:
            pass  # does not parse: _vet says so
        return expression

    def expressions(self, hid: int, count: int) -> int:
        """(b): ask for `count` expressions (one more ask with the errors when some are
        invalid); queue the valid ones as round `h.round + 1`."""
        queued = 0
        rejected: list[str] = []
        for _ in range(2):
            with self.ledger.session() as s:
                h = s.get(HypothesisORM, hid)
                assert h is not None
                ctx, retrieved = self._context(s, h)
                fields = [
                    {
                        "id": f,
                        "type": t,
                        "role": "hypothesis field" if f == h.field_id else "helper",
                    }
                    for f, t in self._allowed_fields(h, False).items()
                ]
                payload = {
                    "hypothesis": self._hypothesis_view(h),
                    "fields": fields,
                    "grouping_identifiers": sorted(self.vocab.grouping_fields),
                    **self._language,
                    "limits": self._limits(h, count - queued),
                    "rejected_before": rejected,
                    **ctx,
                }
                retry = h.state.get("retry_of")
                if retry:
                    payload["required_fix"] = {
                        "failure": retry["failure"],
                        "instruction": retry["instruction"],
                        "failed_expression": retry["expression"],
                    }
            try:
                out, did = self.llm.ask(
                    prompts.EXPRESSION,
                    prompts.ExpressionOut,
                    payload,
                    hypothesis_id=hid,
                    retrieved=retrieved,
                )
            except LLMInvalid:
                break
            with self.ledger.session() as s:
                h = s.get(HypothesisORM, hid)
                assert h is not None
                round_no = h.round + 1
                for item in out.expressions[: count - queued]:
                    expression = self._mend(h, item.expression, with_family=False)
                    v, issues = self._vet(s, h, expression, with_family=False)
                    e = self._store_expression(
                        s,
                        h,
                        expression,
                        v,
                        issues,
                        round_no,
                        "initial",
                        "",
                        item.rationale,
                        did,
                    )
                    if issues:
                        rejected.append(f"{item.expression}: {'; '.join(issues)}")
                        continue
                    if self._queue(s, h, e, self._settings(h)):
                        queued += 1
                if queued:
                    h.round = round_no
            if queued >= count or (queued and not rejected):
                break
        if not queued:
            self._close(hid, Verdict.INVALID, "no valid expression after 2 tries")
        return queued

    def _store_expression(
        self,
        s: Session,
        h: HypothesisORM,
        expression: str,
        v: Any,
        issues: list[str],
        round_no: int,
        origin: str,
        mutation: str,
        reason: str,
        decision_id: int | None,
        parent_id: int | None = None,
    ) -> ExpressionORM:
        e = ExpressionORM(
            hypothesis_id=h.id,
            parent_id=parent_id,
            round=round_no,
            origin=origin,
            mutation=mutation,
            reason=reason,
            expression=expression,
            canonical=v.canonical,
            shape=v.shape,
            fields=v.fields_used,
            operators=v.operators,
            nodes=v.nodes,
            valid=not issues,
            rejection="; ".join(issues)[:1000],
            decision_id=decision_id,
        )
        s.add(e)
        s.flush()
        return e

    def _queue(
        self, s: Session, h: HypothesisORM, e: ExpressionORM, settings: dict[str, Any]
    ) -> bool:
        if h.sims_used >= h.sims_budget:
            e.valid, e.rejection = False, "hypothesis budget spent"
            return False
        fp = fingerprint(e.expression, settings)
        same = s.scalar(select(SimulationORM).where(SimulationORM.fingerprint == fp))
        if same is not None and is_lost(same):
            same.fingerprint = f"lost-{same.id}-{fp}"[:64]  # never measured: test it again
            s.flush()
        elif same is not None:
            e.valid, e.rejection = False, "identical simulation exists"
            return False
        s.add(
            SimulationORM(
                expression_id=e.id,
                hypothesis_id=h.id,
                region=h.region,
                delay=h.delay,
                expression=e.expression,
                settings=settings,
                fingerprint=fp,
                priority=float(e.round),  # later rounds are closer to a result
            )
        )
        h.sims_used += 1
        return True

    # ======================= (c) + (d) =======================
    def _rows(self, s: Session, hid: int) -> list[tuple[ExpressionORM, SimulationORM]]:
        stmt = (
            select(ExpressionORM, SimulationORM)
            .join(SimulationORM, SimulationORM.expression_id == ExpressionORM.id)
            .where(ExpressionORM.hypothesis_id == hid)
            .order_by(SimulationORM.id)
        )
        # the larger-company runs of 2026-12-14 to 12-30 were not part of the search
        return [(e, x) for e, x in s.execute(stmt) if not gates.is_robust_run(x)]

    @staticmethod
    def _result_view(e: ExpressionORM, sim: SimulationORM) -> dict[str, Any]:
        """Train-period numbers only."""
        return {
            "expression_id": e.id,
            "expression": e.expression,
            "parent": e.parent_id,
            "change": e.mutation or e.origin,
            "settings": {k: sim.settings.get(k) for k in ("decay", "neutralization")},
            "train_sharpe": sim.train_sharpe,
            "train_fitness": sim.train_fitness,
            "train_turnover": sim.train_turnover,
            "train_returns": sim.train_returns,
            "train_margin": sim.train_margin,
            "error": sim.error,
        }

    def step(self, hid: int) -> None:
        """All simulations of the current round are back: the program judges the idea from
        the training numbers, applies the stopping rule, then asks for one change."""
        sc = self.config.search
        if self._rerun_lost(hid):
            return
        gates.mark_train(self.api, self.ledger, self.config)
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            if h.status != HStatus.OPEN:
                return
            rows = self._rows(s, hid)
            resume = not rows and h.round == 0 and bool(h.claim)
            if not rows and not resume:
                self._close(hid, Verdict.INVALID, "nothing was simulated", s=s)
                return
        if resume:  # the LLM stopped between the hypothesis and its expressions
            self.expressions(hid, sc.first_round)
            return
        done = [(e, x) for e, x in rows if x.status == SimStatus.DONE]
        if not done:
            self._close(hid, Verdict.IMPLEMENTATION_FAILED, "every simulation failed")
            return
        right, turned = self._judge(done)
        best = max((x.train_sharpe or 0.0 for _, x in done), default=0.0)
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            gain = best - h.best_train_sharpe
            h.best_train_sharpe = best
            h.dry_rounds = 0 if (h.round == 1 or gain >= sc.min_gain) else h.dry_rounds + 1
            flipped = bool((h.state or {}).get("flipped"))
            budget_left = h.sims_budget - h.sims_used
            band = prompts.TURNOVER_BANDS.get(h.turnover_band, (0.0, 1.0))
            finished = any(
                x.train_pass and gates.train_pass(x, h.region, self.config.gates) for _, x in right
            )
            others = [
                f
                for f, t in (h.state.get("family_types") or {}).items()
                if f != h.field_id and t == h.field_type and f not in self.crowded
            ]
        if not right:
            if turned and not flipped and budget_left > 0:
                if not self._flip(hid, turned[0][0].id):
                    self._close(hid, Verdict.IDEA_FAILED, "reversed, but already simulated")
                return
            why = (
                f"best train Sharpe {best:.2f}, line {sc.first_gate}"
                if best < sc.first_gate
                else f"train Sharpe {best:.2f}, but fewer than {sc.years_min} positive years"
            )
            self._drop(hid, Verdict.IDEA_FAILED, why)
            return
        if finished:
            self._close(hid, Verdict.SUPPORTED, "an expression passed the regular train line")
            return
        # ---- the idea holds, the expression is not there yet: stopping rules ----
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            stop = ""
            if budget_left <= 0:
                stop = "simulation budget spent"
            elif h.round > sc.max_rounds:
                stop = f"{sc.max_rounds} improvement rounds done"
            elif h.dry_rounds >= sc.dry_rounds and best < sc.near_miss:
                stop = f"{h.dry_rounds} rounds without a gain of {sc.min_gain}"
        if stop:
            self._drop(hid, Verdict.SUPPORTED, stop)
            return
        children = min(sc.children, budget_left)
        parents = right[:3]
        top_e, top = parents[0]
        fix = fixes.for_train(
            top,
            top.region,
            self.config.gates,
            {e.mutation for e, _ in rows if e.mutation},
            band,
            has_window(top_e.expression, self.vocab),
            bool(others),
        )
        if fix is not None and fix.decay is not None:
            # a setting fix needs no LLM: the program makes the child itself
            if self._program_child(hid, top_e.id, fix):
                return
            fix = None
        if fix is None:
            self._drop(hid, Verdict.SUPPORTED, "every change in the fix table was tried")
            return
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            ctx, retrieved = self._context(s, h)
            years = h.state.get("years") or {}
            payload = {
                "hypothesis": self._hypothesis_view(h),
                "idea": {
                    "verdict": "the idea holds; the expression is not good enough yet",
                    "positive_train_years": {
                        str(e.id): years.get(str(x.id), [0])[0] for e, x in parents
                    },
                },
                "allowed_actions": ["mutate", "drop"],
                "parents": [self._result_view(e, x) for e, x in parents],
                "history": [self._result_view(e, x) for e, x in rows][-12:],
                "fields": [
                    {
                        "id": f,
                        "type": t,
                        "same_family_as_hypothesis_field": f in (h.state.get("family") or []),
                    }
                    for f, t in self._allowed_fields(h, True).items()
                ],
                "grouping_identifiers": sorted(self.vocab.grouping_fields),
                **self._language,
                "setting_options": {
                    "decay": [0, 2, 5, 10, 21],
                    "neutralization": self.meta.neutralizations(h.region),
                },
                "limits": self._limits(h, children),
                "budget_left": budget_left,
                "required_fix": {
                    "failure": fix.failure,
                    "change": fix.change,
                    "instruction": fix.instruction,
                    "rule": "every child must make exactly this kind of change",
                },
                **ctx,
            }
        try:
            dec, did = self.llm.ask(
                prompts.DECISION,
                prompts.DecisionOut,
                payload,
                hypothesis_id=hid,
                retrieved=retrieved,
            )
        except LLMInvalid as exc:
            self._close(hid, Verdict.SUPPORTED, f"no valid decision: {exc}"[:500])
            return
        if dec.action == "drop":
            self._close(hid, Verdict.SUPPORTED, dec.reason, lesson=dec.lesson)
        elif self._mutate(hid, dec, did, {e.id for e, _ in parents}, children, fix) == 0:
            self._close(hid, Verdict.SUPPORTED, "no valid child", lesson=dec.lesson)

    def _judge(
        self, done: list[tuple[ExpressionORM, SimulationORM]]
    ) -> tuple[
        list[tuple[ExpressionORM, SimulationORM]], list[tuple[ExpressionORM, SimulationORM]]
    ]:
        """(expressions that show the idea holds, expressions that show it is reversed),
        strongest first: the total train Sharpe past the line AND enough training years of
        that sign. One strong year is not enough."""
        sc = self.config.search
        right, turned = [], []
        for e, x in done:
            sharpe = x.train_sharpe or 0.0
            if abs(sharpe) < sc.first_gate:
                continue
            up, down = gates.train_years(self.api, self.ledger, x.id)
            if sharpe > 0 and up >= sc.years_min:
                right.append((e, x))
            elif sharpe < 0 and down >= sc.years_min:
                turned.append((e, x))
        right.sort(key=lambda r: -(r[1].train_sharpe or 0.0))
        turned.sort(key=lambda r: r[1].train_sharpe or 0.0)
        return right, turned

    def _drop(self, hid: int, verdict: str, why: str) -> None:
        record_program_decision(
            self.ledger, hid, "decision", {"action": "drop", "reason": why}, {"verdict": verdict}
        )
        self._close(hid, verdict, why)

    def _rerun_lost(self, hid: int) -> int:
        """Queue once more the simulations whose result the platform lost."""
        n = 0
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            again = list(h.state.get("rerun") or [])
            for x in s.scalars(select(SimulationORM).where(SimulationORM.hypothesis_id == hid)):
                if is_lost(x) and x.id not in again and not gates.is_robust_run(x):
                    x.status, x.error, x.batch_id = SimStatus.QUEUED, None, None
                    x.completed_at = None
                    again.append(x.id)
                    n += 1
            if n:
                h.state = {**h.state, "rerun": again}
        if n:
            self.ledger.log("lost_simulations_rerun", hypothesis=hid, count=n)
        return n

    def _flip(self, hid: int, parent_id: int) -> bool:
        """A stable relation in the opposite direction: the program reverses the strongest
        expression. The held-out years judge it; its reason is written after that."""
        did = record_program_decision(
            self.ledger,
            hid,
            "decision",
            {"action": "flip", "reason": "stable in the opposite direction"},
            {"expression": parent_id},
        )
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            parent = s.get(ExpressionORM, parent_id)
            psim = s.scalar(select(SimulationORM).where(SimulationORM.expression_id == parent_id))
            assert h is not None and parent is not None and psim is not None
            expression = tree.negate(parent.expression, self.vocab)
            h.direction = -h.direction
            h.state = {**h.state, "flipped": "unexplained"}
            v, _ = self._vet(s, h, expression, with_family=True)
            e = self._store_expression(
                s,
                h,
                expression,
                v,
                [],
                h.round + 1,
                "mutation",
                "flip",
                "the program reversed a stable signal of the opposite sign",
                did,
                parent.id,
            )
            if not self._queue(s, h, e, dict(psim.settings)):
                return False
            h.round += 1
        self.ledger.log("hypothesis_reversed", hypothesis=hid, expression=parent_id)
        return True

    def explain(self, hid: int) -> bool:
        """Ask for the reason of a reversed idea that cleared the held-out years. The model
        is told the direction, never a held-out number. False when it could not be asked."""
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            if h.state.get("flipped") != "unexplained":
                return True
            ctx, retrieved = self._context(s, h)
            view = self._hypothesis_view(h)
            view["first_claim"] = view.pop("claim")
            payload = {"hypothesis": view, "direction": view["direction"], **ctx}
        try:
            out, _ = self.llm.ask(
                prompts.REASON,
                prompts.ReasonOut,
                payload,
                hypothesis_id=hid,
                retrieved=retrieved,
            )
        except (LLMInvalid, LLMUnavailable, CostCapReached) as exc:
            self.ledger.log("reason_not_written", hypothesis=hid, error=str(exc)[:200])
            return False
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            h.state = {**h.state, "flipped": "explained", "first_claim": h.claim}
            h.claim, h.falsifier = out.claim, out.falsifier
        return True

    def _program_child(self, hid: int, parent_id: int, fix: fixes.Fix) -> bool:
        """Apply a setting fix from the table: same expression, new decay."""
        did = record_program_decision(
            self.ledger,
            hid,
            "decision",
            {"action": "mutate", "change": "setting", "decay": fix.decay, "reason": fix.failure},
            {"fix": fix.instruction},
        )
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            parent = s.get(ExpressionORM, parent_id)
            psim = s.scalar(select(SimulationORM).where(SimulationORM.expression_id == parent_id))
            assert h is not None and parent is not None and psim is not None
            assert fix.decay is not None
            decay = fix.decay
            settings = {**psim.settings, "decay": decay}
            while s.scalar(  # an earlier round already tried this one: go one step further
                select(SimulationORM.id).where(
                    SimulationORM.fingerprint == fingerprint(parent.expression, settings)
                )
            ):
                further = fixes.next_decay(decay)
                if further is None:
                    return False
                decay = further
                settings = {**psim.settings, "decay": decay}
            v, _ = self._vet(s, h, parent.expression, with_family=True)
            e = self._store_expression(
                s,
                h,
                parent.expression,
                v,
                [],
                h.round + 1,
                "mutation",
                "setting",
                f"fix table: {fix.failure} -> {fix.instruction}",
                did,
                parent.id,
            )
            if not self._queue(s, h, e, settings):
                return False
            h.round += 1
        return True

    def _mutate(
        self,
        hid: int,
        dec: prompts.DecisionOut,
        did: int,
        parent_ids: set[int],
        children: int,
        fix: fixes.Fix | None = None,
    ) -> int:
        queued = 0
        with self.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            family = set(h.state.get("family") or []) | {h.field_id}
            round_no = h.round + 1
            for m in dec.mutations[:children]:
                parent = s.get(ExpressionORM, m.parent)
                psim = s.scalar(
                    select(SimulationORM).where(SimulationORM.expression_id == m.parent)
                )
                if parent is None or m.parent not in parent_ids or psim is None:
                    v, _ = self._vet(s, h, m.expression, with_family=True)
                    self._store_expression(
                        s,
                        h,
                        m.expression,
                        v,
                        ["parent is not one of the offered parents"],
                        round_no,
                        "mutation",
                        m.change,
                        m.reason,
                        did,
                        m.parent if parent else None,
                    )
                    continue
                settings = dict(psim.settings)
                expression = self._mend(h, m.expression, with_family=True)
                issues: list[str] = []
                if fix is not None and m.change != fix.change:
                    issues.append(
                        f"the fix table asks for a {fix.change} change ({fix.failure}), "
                        f"not {m.change}"
                    )
                if m.change == "setting":
                    expression = parent.expression
                    if m.decay is not None:
                        if not 0 <= m.decay <= MAX_DECAY:
                            issues.append(f"decay {m.decay} outside 0-{MAX_DECAY}")
                        settings["decay"] = m.decay
                    if m.neutralization:
                        if m.neutralization not in self.meta.neutralizations(h.region):
                            issues.append(f"neutralization {m.neutralization} not offered")
                        settings["neutralization"] = m.neutralization
                    if settings == psim.settings:
                        issues.append("setting change changes nothing")
                    v, _ = self._vet(s, h, expression, with_family=True)
                else:
                    v, vet_issues = self._vet(s, h, expression, with_family=True)
                    issues += vet_issues
                    if v.node is not None:
                        groups = self.vocab.grouping_fields | {
                            f for f, t in self._allowed_fields(h, True).items() if t == "GROUP"
                        }
                        actual = tree.change_type(
                            tree.parse(parent.expression), v.node, family, groups
                        )
                        declared = m.change
                        if actual == "same":
                            issues.append("identical to its parent")
                        elif declared != "rewrite" and actual != declared:
                            issues.append(
                                f"declared a {declared} change but made a {actual} change"
                            )
                origin = "rewrite" if m.change == "rewrite" else "mutation"
                e = self._store_expression(
                    s,
                    h,
                    expression,
                    v,
                    issues,
                    round_no,
                    origin,
                    m.change,
                    m.reason,
                    did,
                    parent.id,
                )
                if not issues and self._queue(s, h, e, settings):
                    queued += 1
            if queued:
                h.round = round_no
        return queued

    # ======================= platform retry =======================
    def retry_platform_failures(self) -> int:
        """An alpha that passed the train and test gates but failed a platform check is
        not abandoned: its hypothesis is reopened once as a child that keeps the claim and
        gets the failure, the failed expression and the table's fix (AlphaForge: send the
        failure back to the same researcher instead of starting over)."""
        with self.ledger.session() as s:
            todo = [
                h.id
                for h in s.scalars(
                    select(HypothesisORM).where(HypothesisORM.status == HStatus.CLOSED)
                )
                if (h.state or {}).get("platform_failure")
                and not h.state.get("retried")
                and not h.state.get("retry_of")
                and not self._in_review(s, h.id)
            ]
        with self.ledger.session() as s:
            themes = sampler.current_theme_regions(s)
        n = 0
        for hid in todo:
            if self._open_count() >= self.config.budget.active_hypotheses:
                break
            with self.ledger.session() as s:
                old = s.get(HypothesisORM, hid)
                assert old is not None
                if (
                    themes
                    and not self.config.slots.get(slots.slot_of(old)).outside_pool
                    and old.region not in themes
                ):  # a pool-slot retry outside the current themes would fail the theme test
                    old.state = {**old.state, "retried": "skipped: region off the pool theme"}
                    self.ledger.log("platform_retry_skipped", hypothesis=hid, region=old.region)
                    continue
                failure = old.state["platform_failure"]
                fix = fixes.for_platform(list(failure.get("checks") or []))
                new = HypothesisORM(
                    parent_id=old.id,
                    **{
                        k: getattr(old, k)
                        for k in (
                            "region",
                            "delay",
                            "universe",
                            "dataset_id",
                            "dataset_name",
                            "category",
                            "field_id",
                            "field_type",
                            "field_description",
                            "claim",
                            "direction",
                            "hypothesis_type",
                            "holding_days",
                            "turnover_band",
                            "falsifier",
                        )
                    },
                    helper_fields=list(old.helper_fields),
                    sims_budget=self.config.search.revision_budget,
                    state={
                        **{
                            k: old.state.get(k)
                            for k in (
                                "slot",
                                "family",
                                "helpers",
                                "family_types",
                                "second_dataset",
                                "flipped",
                            )
                        },
                        "retry_of": {
                            "hypothesis": old.id,
                            "failure": fix.failure,
                            "instruction": fix.instruction,
                            "expression": str(failure.get("expression") or ""),
                        },
                    },
                )
                s.add(new)
                s.flush()
                new.tags = memory.tags_of(new)
                old.state = {**old.state, "retried": new.id}
                new_id = new.id
            self.ledger.log("platform_retry", old=hid, new=new_id, failure=fix.failure)
            self.expressions(new_id, self.config.search.first_round)
            n += 1
        return n

    @staticmethod
    def _in_review(s: Session, hid: int) -> bool:
        """Did another expression of this hypothesis already get through?"""
        return (
            s.scalar(
                select(SimulationORM.id).where(
                    SimulationORM.hypothesis_id == hid, SimulationORM.review != Review.NONE
                )
            )
            is not None
        )

    # ======================= closing =======================
    def _close(
        self, hid: int, verdict: str, reason: str, lesson: str = "", s: Session | None = None
    ) -> None:
        if s is None:
            with self.ledger.session() as s2:
                self._close(hid, verdict, reason, lesson, s2)
            return
        h = s.get(HypothesisORM, hid)
        assert h is not None
        if h.status == HStatus.CLOSED:
            return
        h.status, h.verdict, h.reason = HStatus.CLOSED, verdict, reason[:1000]
        h.lesson = (lesson or reason)[:500]
        h.closed_at = utc_now()
        for sim in s.scalars(
            select(SimulationORM).where(
                SimulationORM.hypothesis_id == hid, SimulationORM.status == SimStatus.QUEUED
            )
        ):
            s.delete(sim)  # never simulated: nothing spent, nothing to keep
            h.sims_used -= 1
        if verdict == Verdict.SUPPORTED:
            h.state = {**(h.state or {}), "settle": True}
            self._settle(s, h)
        else:
            memory.update_priors(s, h)
        self.ledger.log("hypothesis_closed", hypothesis=hid, verdict=h.verdict)

    @staticmethod
    def _settle(s: Session, h: HypothesisORM) -> bool:
        """The final verdict of a promising idea, from the held-out years: passed when one
        expression held up there, failed when every one sent there did not. An idea whose
        expressions never got that far stays promising. False while one is still waiting."""
        sent = list(
            s.scalars(
                select(SimulationORM).where(
                    SimulationORM.hypothesis_id == h.id, SimulationORM.train_pass.is_(True)
                )
            )
        )
        if any(x.oos_pass for x in sent):
            h.verdict = Verdict.PASSED
        elif any(x.oos_pass is None for x in sent):
            return False
        elif sent:
            h.verdict = Verdict.IDEA_FAILED
            h.lesson = "promising on the training years but it did not hold up afterwards"
        h.state = {**(h.state or {}), "settle": False}
        memory.update_priors(s, h)
        return True

    def settle(self) -> int:
        """Give every closed, promising idea its final verdict once the gate has judged it."""
        n = 0
        with self.ledger.session() as s:
            for h in s.scalars(
                select(HypothesisORM).where(
                    HypothesisORM.status == HStatus.CLOSED,
                    HypothesisORM.verdict == Verdict.SUPPORTED,
                )
            ):
                if (h.state or {}).get("settle"):
                    n += int(self._settle(s, h))
        return n


# ======================= one run =======================
@dataclass
class RunReport:
    simulations: int = 0
    failed: int = 0
    stored: list[str] = field(default_factory=list)
    submitted: list[str] = field(default_factory=list)
    opened: int = 0
    stopped_because: str = ""


@ledger_locked
def run(
    config: FactoryConfig,
    api: BrainAPI,
    ledger: Ledger,
    llm: LLMClient,
    vocab: Vocabulary,
    *,
    minutes: float = 720.0,
    rng: random.Random | None = None,
    meta: Meta | None = None,
    sleep: Callable[[float], None] = time.sleep,
    may_open: Callable[[], str] = lambda: "",
    on_progress: Callable[[str], None] | None = None,
) -> RunReport:
    """Run the factory until the daily budget, the deadline or nothing left to do."""
    report = RunReport()
    started = utc_now()
    deadline = time.monotonic() + minutes * 60
    simulator = Simulator(api, ledger, config, sleep=sleep)
    simulator.assert_recoverable()
    recovered = simulator.run(0, deadline=deadline)  # drain batches left in flight
    report.simulations += recovered.completed
    report.failed += recovered.failed
    if catalog.is_stale(ledger):
        catalog.refresh(api, ledger, config, vocab)
    factory = Factory(api, ledger, config, llm, vocab, meta or Meta.fetch(api), rng, may_open)
    selfcorr = guards.SelfCorrelation(api, config) if hasattr(api, "daily_pnl") else None
    hz = harness.Harness(factory) if config.harness.enabled else None
    harness_opened = 0
    idle = 0
    llm_stopped = ""
    outage = False
    while time.monotonic() < deadline:
        if simulator.remaining_daily() <= 0:
            report.stopped_because = "daily simulation budget spent"
            break
        moved: dict[str, int] = {}
        if hz is not None and not llm_stopped:
            try:
                screened = hz.advance(api) if hasattr(api, "daily_pnl") else {}
                moved["harness"] = screened.get("expanded", 0) + screened.get("screened", 0)
                if (
                    harness_opened < config.harness.batches_per_run
                    and hz.open_count() == 0
                    and hz.open_batch() is not None
                ):
                    harness_opened += 1
                    moved["harness"] = moved.get("harness", 0) + 1
            except CostCapReached as exc:
                llm_stopped = str(exc)
            except LLMUnavailable as exc:
                llm_stopped = f"LLM unavailable: {exc}"[:300]
        if not llm_stopped:
            try:
                moved.update(factory.advance())
            except CostCapReached as exc:
                llm_stopped = str(exc)  # queued work still runs; open work resumes later
            except LLMUnavailable as exc:
                llm_stopped = f"LLM unavailable: {exc}"[:300]
        report.opened += moved.get("opened", 0)
        stats = simulator.run(config.budget.chunk, deadline=deadline)
        report.simulations += stats.completed
        report.failed += stats.failed
        report.stored += gates.evaluate(
            api, ledger, config, selfcorr, explain=None if llm_stopped else factory.explain
        )
        report.submitted += gates.auto_submit(api, ledger, config)
        factory.settle()
        factory.refresh_notes()
        if on_progress is not None:
            on_progress("running")
        outage = stats.stopped_because == OUTAGE
        if outage:
            if on_progress is not None:
                on_progress(f"{OUTAGE}; next try in {OUTAGE_PAUSE_S / 60:.0f} minutes")
            sleep(max(0.0, min(OUTAGE_PAUSE_S, deadline - time.monotonic())))
            continue
        if stats.stopped_because in ("quota", "deadline", "platform kept refusing batches"):
            report.stopped_because = stats.stopped_because
            break
        if stats.batches == 0 and not any(moved.values()):
            idle += 1
            if idle >= 3:
                report.stopped_because = llm_stopped or "nothing left to do"
                break
        else:
            idle = 0
    else:
        report.stopped_because = OUTAGE if outage else "deadline"
    try:
        lessons_after_run(ledger, config, report, started)
        write_status(ledger, config, report)
    except Exception as exc:  # the memory files must never fail a run
        ledger.log("notes_not_written", error=str(exc)[:200])
    ledger.log(
        "run_done",
        simulations=report.simulations,
        failed=report.failed,
        stored=report.stored,
        reason=report.stopped_because,
        at=datetime.now(UTC).isoformat(),
    )
    return report


def _round1_rate(
    s: Session, config: FactoryConfig, since: datetime, until: datetime
) -> tuple[float, int]:
    rows = list(
        s.scalars(
            select(HypothesisORM).where(
                HypothesisORM.status == HStatus.CLOSED,
                HypothesisORM.closed_at >= since,
                HypothesisORM.closed_at < until,
            )
        )
    )
    if not rows:
        return 0.0, 0
    hit = sum(1 for h in rows if h.best_train_sharpe >= config.search.first_gate)
    return hit / len(rows), len(rows)


def lessons_after_run(
    ledger: Ledger, config: FactoryConfig, report: RunReport, started: datetime
) -> None:
    """Append lessons for the triggers a run can fire (see notes.py)."""
    from datetime import timedelta

    from alpha_orchestrator.factory.models import BatchORM

    day = config.budget.window_start().date().isoformat()
    md = config.memory_dir
    if report.stopped_because in ("quota", "platform kept refusing batches"):
        notes.add_lesson(
            md,
            "quota",
            day,
            f"Run stopped on '{report.stopped_because}' after {report.simulations} simulations.",
        )
    with ledger.session() as s:
        wasted: list[str] = []
        for b in s.scalars(select(BatchORM).where(BatchORM.created_at >= started)):
            sims = list(s.scalars(select(SimulationORM).where(SimulationORM.batch_id == b.id)))
            if sims and all(x.status == SimStatus.FAILED for x in sims):
                wasted.append(str(sims[0].error or "no error text")[:120])
        if len(wasted) >= 2:
            notes.add_lesson(
                md,
                "wasted",
                day,
                f"{len(wasted)} batches came back with every simulation failed; first "
                f"errors: {wasted[:2]}",
            )
        start = config.budget.window_start()
        today, n_today = _round1_rate(s, config, start, utc_now())
        past, n_past = _round1_rate(s, config, start - timedelta(days=7), start)
        if n_today >= 10 and n_past >= 10 and notes.rate_jumped(today, past):
            notes.add_lesson(
                md,
                "rate_jump",
                day,
                f"Round-1 pass rate {today:.0%} today ({n_today} hypotheses) against "
                f"{past:.0%} over the past 7 days ({n_past}). Look at what changed.",
            )


def write_status(ledger: Ledger, config: FactoryConfig, report: RunReport) -> None:
    """Rewrite STATUS.md: today's slots and the run's counts."""
    with ledger.session() as s:
        stored = slots.stored_today(s, config)
        busy = slots.open_by_slot(s)
        waiting = len(
            list(s.scalars(select(SimulationORM.id).where(SimulationORM.review == Review.PENDING)))
        )
    lines = [
        f"slot {r.name}: {stored.get(r.name, 0)} stored today, {busy.get(r.name, 0)} open"
        for r in config.slots.rules
    ]
    lines += [
        f"daily target {config.slots.per_day}; stored today {sum(stored.values())}; "
        f"waiting for review {waiting}; submit mode {gates.submit_mode(config)}",
        f"last run: {report.simulations} simulations ({report.failed} failed), "
        f"{report.opened} hypotheses opened, {len(report.stored)} stored, "
        f"{len(report.submitted)} submitted; stopped: {report.stopped_because}",
        f"crowded fields: {len(guards.load_crowded(config))}",
    ]
    notes.write_status(config.memory_dir, lines)


def decisions_of(s: Session, hid: int) -> list[DecisionORM]:
    """Every decision made for a hypothesis, in order."""
    return list(
        s.scalars(
            select(DecisionORM).where(DecisionORM.hypothesis_id == hid).order_by(DecisionORM.id)
        )
    )
