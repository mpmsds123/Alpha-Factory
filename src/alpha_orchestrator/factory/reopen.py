"""Reopen past ideas that were closed without one measured result.

On 2026-12-31 the platform failed every simulation for 44 minutes, and the ideas in line
were closed as "every simulation failed". `alpha-factory memory reopen` counts such ideas;
with --apply it copies the database and marks them. The daily run then takes the marked
ideas up a few at a time, before it opens new ones: each of their simulations runs once
more, and from there the idea is judged like any other. A closed idea of this kind never
moved a prior, so nothing else has to be undone.
"""

import sqlite3
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_orchestrator.factory.models import (
    HStatus,
    HypothesisORM,
    SimStatus,
    SimulationORM,
    Verdict,
)
from alpha_orchestrator.factory.scheduler import never_measured

MARK = "reopen"  # key in the idea's state while it waits for its turn


def candidates(s: Session, since: datetime) -> list[HypothesisORM]:
    """Ideas closed from `since` on whose every simulation failed for the platform's
    reasons and was not run a second time yet."""
    out = []
    for h in s.scalars(
        select(HypothesisORM)
        .where(
            HypothesisORM.status == HStatus.CLOSED,
            HypothesisORM.verdict == Verdict.IMPLEMENTATION_FAILED,
            HypothesisORM.source == "factory",
            HypothesisORM.closed_at >= since,
        )
        .order_by(HypothesisORM.id)
    ):
        state = h.state or {}
        sims = list(s.scalars(select(SimulationORM).where(SimulationORM.hypothesis_id == h.id)))
        if (
            sims
            and not state.get(MARK)
            and not state.get("rerun")
            and all(x.status == SimStatus.FAILED and never_measured(x.error) for x in sims)
        ):
            out.append(h)
    return out


def mark(s: Session, since: datetime) -> int:
    """Put every candidate in line for the daily run."""
    found = candidates(s, since)
    for h in found:
        h.state = {**(h.state or {}), MARK: True}
    return len(found)


def next_marked(s: Session) -> int | None:
    """The oldest idea in line."""
    return s.scalar(
        select(HypothesisORM.id)
        .where(
            HypothesisORM.status == HStatus.CLOSED,
            HypothesisORM.state[MARK].as_boolean().is_(True),
        )
        .order_by(HypothesisORM.id)
        .limit(1)
    )


def reopen(s: Session, hid: int) -> None:
    """Back to the state before it was closed."""
    h = s.get(HypothesisORM, hid)
    assert h is not None
    h.state = {**{k: v for k, v in h.state.items() if k != MARK}, "reopened_from": h.reason}
    h.status, h.verdict, h.reason, h.lesson, h.closed_at = HStatus.OPEN, "", "", "", None


def backup(database: Path) -> Path:
    """A checked copy of the database in the `backups` folder next to it."""
    folder = database.parent / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = folder / f"{database.stem}.before-reopen-{stamp}.db"
    source, copy = sqlite3.connect(database), sqlite3.connect(target)
    try:
        source.backup(copy)
        answer = copy.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        source.close()
        copy.close()
    if answer != "ok":
        raise RuntimeError(f"The copy {target} is damaged: {answer}")
    return target
