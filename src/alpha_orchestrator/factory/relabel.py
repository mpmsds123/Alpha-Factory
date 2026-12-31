"""Give past ideas the verdict the current rules would give them, and rebuild the priors.

Until 2026-12-30 an idea was recorded as "supported" (a success for the priors) when the
diagnosis said so, which meant little more than a train Sharpe of 1.0. Now success means an
expression held up in the held-out years. The yearly results of old simulations were never
stored, so this uses the totals only. Run once, by hand: `alpha-factory memory relabel`.
"""

from collections import Counter

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_orchestrator.factory import gates, memory
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.models import (
    HStatus,
    HypothesisORM,
    PriorORM,
    SimStatus,
    SimulationORM,
    Verdict,
)

JUDGED = {
    Verdict.PASSED,
    Verdict.SUPPORTED,
    Verdict.IDEA_FAILED,
    Verdict.IMPLEMENTATION_FAILED,
}


def verdict_of(s: Session, config: FactoryConfig, h: HypothesisORM) -> str:
    """The verdict of one closed idea under the current rules."""
    best, sent = 0.0, False
    for x in s.scalars(
        select(SimulationORM).where(
            SimulationORM.hypothesis_id == h.id, SimulationORM.status == SimStatus.DONE
        )
    ):
        if gates.is_robust_run(x):
            continue
        small = gates.is_small(s, config, x)
        if gates.lane(x, config, small):
            return Verdict.PASSED
        sent = sent or bool(gates.routes(x, x.region, config, small))
        best = max(best, x.train_sharpe or 0.0)
    if h.verdict == Verdict.IMPLEMENTATION_FAILED:
        return h.verdict
    if sent or best < config.search.first_gate:
        return Verdict.IDEA_FAILED
    return Verdict.SUPPORTED


def relabel(s: Session, config: FactoryConfig) -> Counter[str]:
    """Apply it to every judged idea of the loop, then replay all verdicts on the priors.
    Returns how many went from which verdict to which."""
    moved: Counter[str] = Counter()
    rows = list(
        s.scalars(
            select(HypothesisORM)
            .where(HypothesisORM.status == HStatus.CLOSED, HypothesisORM.source == "factory")
            .order_by(HypothesisORM.id)
        )
    )
    for h in rows:
        if h.verdict not in JUDGED or (h.state or {}).get("settle") is not None:
            continue  # untested, or already judged by the current rules
        new = verdict_of(s, config, h)
        if new != h.verdict:
            moved[f"{h.verdict} -> {new}"] += 1
            h.verdict = new
    for p in s.scalars(select(PriorORM)):
        p.a, p.b = config.memory.prior_seed.get(p.source_type, [1.0, 1.0])
        p.history = []
    s.flush()
    for h in rows:
        memory.update_priors(s, h)
    return moved
