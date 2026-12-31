"""Seed-and-screen pipeline, after a three-time GrandMaster's published workflow
("Harness engineering"): the LLM writes simple seeds, code does everything after.

    seeds    the LLM gets only field names, types and descriptions and writes
             `harness.seeds` bare signals, one sentence of meaning each
    clean    the parser and the live operator list reject what cannot run; a bare
             VECTOR field gets each reducer in turn (up to `max_reducers`)
    run      every surviving expression is simulated with the region's default settings
    screen   train-period Sharpe and Fitness above the starting thresholds
    dead     PnL flat over the last days: dropped (it would distort the correlations)
    prune    multi-channel correlation pruning: by Sharpe, by Fitness, by margin, each
             channel admits a candidate only below a correlation that tightens as the
             channel fills (`corr_steps`); the channels' union survives
    expand   survivors go through the private templates of the next order (1, 2, 3),
             and the new batch is screened and pruned the same way

Every batch is a closed hypothesis row (source "harness"), so the open-hypothesis loop
never touches it; its simulations go through the same gates as every other alpha
(train numbers, robustness run, test period, platform checks, review). Correlations use
PnL before the last two years only: the test period stays out of selection.
"""

import random
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING, Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_orchestrator.factory import catalog, prompts, sampler
from alpha_orchestrator.factory.guards import correlation
from alpha_orchestrator.factory.llm import LLMInvalid
from alpha_orchestrator.factory.models import (
    CatalogORM,
    HStatus,
    HypothesisORM,
    SimStatus,
    SimulationORM,
)
from alpha_orchestrator.factory.validate import check

if TYPE_CHECKING:
    from alpha_orchestrator.factory.loop import Factory

SOURCE = "harness"
TEST_YEARS = 2  # the held-out test period; its PnL never enters a harness decision
DATASET_DRAWS = 20  # datasets tried per batch before giving up for this run


class PnL(Protocol):
    def daily_pnl(self, alpha_id: str) -> dict[str, float]: ...


@dataclass
class Candidate:
    sim_id: int
    expression: str
    sharpe: float
    fitness: float
    margin: float
    pnl: dict[str, float]
    expression_id: int = 0


# ---------- helpers ----------
def is_harness(h: HypothesisORM) -> bool:
    return h.source == SOURCE


def train_part(pnl: dict[str, float]) -> dict[str, float]:
    """The PnL before the held-out test period."""
    if not pnl:
        return {}
    cut = (date.fromisoformat(max(pnl)[:10]) - timedelta(days=365 * TEST_YEARS)).isoformat()
    return {d: v for d, v in pnl.items() if d < cut}


def dead(pnl: dict[str, float], days: int) -> bool:
    """No PnL at all, or flat (every value zero) over the last `days` days."""
    if not pnl:
        return True
    tail = [pnl[d] for d in sorted(pnl)[-days:]]
    return all(v == 0 for v in tail)


def _limit(steps: tuple[tuple[int, float], ...], admitted: int) -> float:
    for upto, limit in steps:
        if admitted < upto:
            return limit
    return steps[-1][1]


def prune(cands: list[Candidate], steps: tuple[tuple[int, float], ...]) -> list[Candidate]:
    """Multi-channel correlation pruning. Each channel ranks the candidates by its own
    metric; the first enters, each next one only when its largest correlation with the
    channel's pool is below the step's limit. The union of the channels is kept, so no
    single metric decides alone."""
    kept: dict[int, Candidate] = {}
    for key in ("sharpe", "fitness", "margin"):
        pool: list[Candidate] = []
        for c in sorted(cands, key=lambda c: getattr(c, key), reverse=True):
            limit = _limit(steps, len(pool))
            worst = max(
                (abs(r) for p in pool if (r := correlation(c.pnl, p.pnl)) is not None),
                default=0.0,
            )
            if worst < limit:
                pool.append(c)
        kept.update({c.sim_id: c for c in pool})
    return sorted(kept.values(), key=lambda c: c.sharpe, reverse=True)


def _wrap(text: str, field_id: str, reducer: str, reducers: list[str]) -> str | None:
    """Every bare occurrence of `field_id` wrapped in `reducer`; None when none is bare."""
    pattern = re.compile(rf"(?<![\w.]){re.escape(field_id)}(?!\w)")
    parts: list[str] = []
    last, changed = 0, False
    for m in pattern.finditer(text):
        if _inside_reducer(text, m.start(), reducers):
            continue
        parts += [text[last : m.start()], f"{reducer}({m.group(0)})"]
        last, changed = m.end(), True
    if not changed:
        return None
    return "".join(parts) + text[last:]


def reducer_variants(expression: str, vector_fields: set[str], reducers: list[str]) -> list[str]:
    """For each bare VECTOR field (not already inside a reducer call), one variant per
    reducer wrapping every bare occurrence of it."""
    out = [expression]
    for field_id in sorted(vector_fields):
        nxt: list[str] = []
        for e in out:
            wrapped = [w for r in reducers if (w := _wrap(e, field_id, r, reducers)) is not None]
            nxt += wrapped or [e]
        out = nxt
    return list(dict.fromkeys(out))


def _inside_reducer(text: str, pos: int, reducers: list[str]) -> bool:
    before = text[:pos].rstrip()
    return any(before.endswith(f"{r}(") for r in reducers)


def expand(
    expression: str,
    templates: tuple[str, ...],
    windows: tuple[int, ...],
    groups: list[str],
    rng: random.Random,
    limit: int,
) -> list[str]:
    """Children of one survivor: every template with {x} the survivor, {w} each window,
    {g} each grouping field; at most `limit`, drawn without replacement."""
    out: list[str] = []
    for t in templates:
        ws: list[int | None] = list(windows) if "{w}" in t else [None]
        gs: list[str | None] = list(groups) if "{g}" in t else [None]
        for w in ws:
            for g in gs:
                out.append(
                    t.replace("{x}", expression).replace("{w}", str(w)).replace("{g}", str(g))
                )
    out = list(dict.fromkeys(out))
    if len(out) > limit:
        out = rng.sample(out, limit)
    return out


# ---------- the pipeline ----------
class Harness:
    def __init__(self, factory: "Factory") -> None:
        self.f = factory
        self.cfg = factory.config.harness

    # ----- seeds -----
    def _fields(self, s: Session, d: CatalogORM) -> list[CatalogORM]:
        """Least-used fields first (the article: newer, less-mined fields), coverage floor,
        no crowded field."""
        rows = [
            x
            for x in sampler.dataset_fields(s, d)
            if sampler.eligible(x, self.f.config) and x.field_id not in self.f.crowded
        ]
        rows.sort(key=lambda x: (x.alpha_count, x.field_id))
        return rows[: self.cfg.fields]

    def _pick(self) -> int | None:
        """A dataset with usable fields (fields are loaded on first use), as in the loop."""
        f = self.f
        with f.ledger.session() as s:  # one batch per dataset, or the same one is drawn forever
            skip = {
                (h.region, h.dataset_id)
                for h in s.scalars(select(HypothesisORM).where(HypothesisORM.source == SOURCE))
            }
        for _ in range(DATASET_DRAWS):
            with f.ledger.session() as s:
                d = sampler.choose_dataset(s, f.config, f.rng, skip)
                if d is None:
                    return None
                key, did, empty = (d.region, d.dataset_id), d.id, not sampler.dataset_fields(s, d)
            if empty:
                with f.ledger.session() as s:
                    found = s.get(CatalogORM, did)
                    assert found is not None
                    s.expunge(found)
                catalog.load_fields(f.api, f.ledger, found)
            with f.ledger.session() as s:
                d2 = s.get(CatalogORM, did)
                assert d2 is not None
                if self._fields(s, d2):
                    return did
            skip.add(key)
        return None

    def _operators(self) -> set[str]:
        live = set(self.f.meta.operators)
        chosen = set(self.f.vocab.harness_ops) & live
        return chosen or live

    def _reducers(self) -> list[str]:
        prefix = self.f.vocab.vector_reducer_prefix
        if not prefix:
            return []
        names = sorted(o for o in self.f.meta.operators if o.startswith(prefix))
        return names[: self.cfg.max_reducers]

    def open_batch(self) -> int | None:
        """Pick a dataset, ask for seeds, store and queue the ones that can run."""
        f = self.f
        picked = self._pick()
        if picked is None:
            return None
        with f.ledger.session() as s:
            d = s.get(CatalogORM, picked)
            assert d is not None
            fields = self._fields(s, d)
            h = HypothesisORM(
                source=SOURCE,
                region=d.region,
                delay=d.delay,
                universe=d.universe,
                dataset_id=d.dataset_id,
                dataset_name=d.dataset_name,
                category=d.category,
                field_id="*",
                claim="harness seed batch",
                status=HStatus.CLOSED,  # never stepped by the open-hypothesis loop
                sims_budget=10**6,
                state={
                    "harness": True,
                    "order": 0,
                    "retried": True,  # not reopened by the platform-failure retry
                    "fields": {x.field_id: x.field_type for x in fields},
                },
            )
            s.add(h)
            s.flush()
            hid = h.id
            payload = {
                "count": self.cfg.seeds,
                "fields": [
                    {"id": x.field_id, "type": x.field_type, "description": x.description[:300]}
                    for x in fields
                ],
                "operators": {o: f.meta.definitions.get(o, o) for o in sorted(self._operators())},
                "windows": list(f.config.search.windows),
            }
        f.ledger.log("harness_opened", hypothesis=hid, dataset=d.dataset_id, region=d.region)
        try:
            out, did = f.llm.ask(
                prompts.SEEDS,
                prompts.SeedsOut,
                payload,
                hypothesis_id=hid,
                retrieved={"records": [], "priors": []},
            )
        except LLMInvalid as exc:
            self._finish(hid, f"no valid seeds: {exc}"[:300])
            return hid
        queued = self._queue_all(hid, [x.expression for x in out.seeds], order=0, decision_id=did)
        f.ledger.log("harness_seeded", hypothesis=hid, seeds=len(out.seeds), queued=queued)
        if not queued:
            self._finish(hid, "no seed could run")
        return hid

    def _queue_all(
        self,
        hid: int,
        expressions: list[str],
        order: int,
        decision_id: int | None = None,
        parent_of: dict[str, int] | None = None,
    ) -> int:
        f = self.f
        reducers = self._reducers()
        ops = self._operators() | set(reducers) if order == 0 else set(f.meta.operators)
        n = 0
        with f.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            allowed: dict[str, str] = dict(h.state.get("fields") or {})
            allowed.update({g: "GROUP" for g in f.vocab.grouping_fields})
            if order > 0:  # templates may condition on price and volume fields
                allowed.update({c: "MATRIX" for c in f.vocab.common_fields if c not in allowed})
            vectors = {k for k, t in allowed.items() if t == "VECTOR"}
            settings = f._settings(h)
            for raw in expressions:
                for expr in reducer_variants(raw, vectors, reducers):
                    v = check(
                        expr,
                        operators=ops,
                        signatures=f.meta.signatures,
                        fields=allowed,
                        vocab=f.vocab,
                        windows=f.config.search.windows,
                        max_operators=f.config.checks.hard_max_operators,
                        max_fields=10**6,
                    )
                    issues = list(v.issues)
                    e = f._store_expression(
                        s,
                        h,
                        expr,
                        v,
                        issues,
                        round_no=order + 1,
                        origin="harness",
                        mutation=f"order{order}",
                        reason="",
                        decision_id=decision_id,
                        parent_id=(parent_of or {}).get(raw),
                    )
                    if not issues and f._queue(s, h, e, settings):
                        n += 1
        return n

    # ----- screening -----
    def _pending(self, s: Session, hid: int) -> int:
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

    def _candidates(self, s: Session, hid: int, pnl: PnL) -> list[Candidate]:
        out: list[Candidate] = []
        for sim in s.scalars(
            select(SimulationORM).where(
                SimulationORM.hypothesis_id == hid, SimulationORM.status == SimStatus.DONE
            )
        ):
            sharpe, fitness = sim.train_sharpe or 0.0, sim.train_fitness or 0.0
            if sharpe <= self.cfg.min_sharpe or fitness <= self.cfg.min_fitness:
                continue
            if not sim.alpha_id:
                continue
            series = train_part(pnl.daily_pnl(sim.alpha_id))
            if dead(series, self.cfg.dead_tail_days):
                continue
            out.append(
                Candidate(
                    sim.id,
                    sim.expression,
                    sharpe,
                    fitness,
                    sim.train_margin or 0.0,
                    series,
                    sim.expression_id,
                )
            )
        return out

    def advance(self, pnl: PnL) -> dict[str, int]:
        """Screen every harness batch whose simulations are back; expand the survivors
        into the next order while templates exist."""
        f = self.f
        moved = {"screened": 0, "survivors": 0, "expanded": 0}
        with f.ledger.session() as s:
            todo = [
                h.id
                for h in s.scalars(select(HypothesisORM).where(HypothesisORM.source == SOURCE))
                if not (h.state or {}).get("done") and self._pending(s, h.id) == 0
            ]
        for hid in todo:
            with f.ledger.session() as s:
                h = s.get(HypothesisORM, hid)
                assert h is not None
                order = int(h.state.get("order", 0))
                cands = self._candidates(s, hid, pnl)
                kept = prune(cands, self.cfg.corr_steps)
            moved["screened"] += 1
            moved["survivors"] += len(kept)
            templates = f.vocab.harness_orders.get(order + 1, ())
            note = f"order {order}: {len(cands)} passed the screen, {len(kept)} after pruning"
            if kept and templates and order < self.cfg.max_order:
                child = self._child_batch(hid, order + 1)
                exprs: list[str] = []
                parent_of: dict[str, int] = {}
                for c in kept:
                    kids = expand(
                        c.expression,
                        templates,
                        f.config.search.windows,
                        sorted(f.vocab.grouping_fields),
                        f.rng,
                        self.cfg.children_per_survivor,
                    )
                    exprs += kids
                    parent_of.update({k: c.expression_id for k in kids})
                queued = self._queue_all(child, exprs, order + 1, parent_of=parent_of)
                moved["expanded"] += queued
                if not queued:
                    self._finish(child, "no child could run")
                note += f"; {queued} children queued in batch H{child}"
            self._finish(hid, note, survivors=[c.sim_id for c in kept])
            f.ledger.log("harness_screened", hypothesis=hid, note=note)
        return moved

    def _child_batch(self, parent: int, order: int) -> int:
        with self.f.ledger.session() as s:
            p = s.get(HypothesisORM, parent)
            assert p is not None
            h = HypothesisORM(
                parent_id=parent,
                source=SOURCE,
                region=p.region,
                delay=p.delay,
                universe=p.universe,
                dataset_id=p.dataset_id,
                dataset_name=p.dataset_name,
                category=p.category,
                field_id="*",
                claim=f"harness order {order}",
                status=HStatus.CLOSED,
                sims_budget=10**6,
                state={**p.state, "order": order, "done": False},
            )
            s.add(h)
            s.flush()
            return h.id

    def _finish(self, hid: int, note: str, survivors: list[int] | None = None) -> None:
        with self.f.ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            h.state = {**h.state, "done": True, "survivors": survivors or []}
            h.reason = note

    def open_count(self) -> int:
        """Harness batches still waiting for simulations or screening."""
        with self.f.ledger.session() as s:
            return sum(
                1
                for h in s.scalars(select(HypothesisORM).where(HypothesisORM.source == SOURCE))
                if not (h.state or {}).get("done")
            )


def summary(s: Session) -> dict[str, Any]:
    """Batches and survivors so far, for the status line."""
    rows = list(s.scalars(select(HypothesisORM).where(HypothesisORM.source == SOURCE)))
    return {
        "batches": len(rows),
        "open": sum(1 for h in rows if not (h.state or {}).get("done")),
        "survivors": sum(len((h.state or {}).get("survivors") or []) for h in rows),
    }
