"""The program's gates, in order: train -> out-of-sample -> platform checks -> review.

train      official submission numbers, applied to the training period only; then, where
           the region has a robust universe, the same expression is run once more on it
           (test period still held out) and its train Sharpe must keep `robust_ratio` of
           the original. The platform's own robustness checks cannot be used here: they
           are computed on the whole IS, test period included.
oos        the 2-year test period, which nothing upstream has seen
platform   the platform's own checks on the whole IS (ladder, sub-universe, weight,
           correlation); empty, pending or failing evidence never passes. An alpha of
           the pool slot may instead pass by the pool route (pool.py).
review     stored for you; `review approve` submits it, or `auto_submit` when the
           owner has set submit_mode to "auto"

Before the platform's checks: the local self-correlation check (guards.py). A platform or
local correlation failure is written on the hypothesis so the loop can retry it once with
the fix table's instruction, and a production-correlation failure puts the expression's
fields on the crowded list (regular route only: the pool route ignores that test).

When the platform has not finished a check (or its check quota is spent), the alpha waits:
it is asked again after 10 minutes, then after half its waiting time so far (at most 4
hours); after 3 days it is asked once a day, and after 30 days it is dropped. The wait is
kept in gate_note. Alphas the old rule dropped after 3 days ("platform never finished")
are asked once more (2026-12-12).
"""

import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_orchestrator.brain.api import BrainAPI
from alpha_orchestrator.factory import guards, notes, pool, slots
from alpha_orchestrator.factory.config import FactoryConfig, Gates, Search
from alpha_orchestrator.factory.ledger import Ledger, fingerprint
from alpha_orchestrator.factory.models import (
    ExpressionORM,
    HypothesisORM,
    Review,
    SimStatus,
    SimulationORM,
)

CORRELATION_CHECKS = ("SELF_CORRELATION", "PROD_CORRELATION")
RECHECK_MIN = timedelta(minutes=10)
RECHECK_MAX = timedelta(hours=4)
SLOW_AFTER = timedelta(days=3)  # from then on, once a day
RECHECK_SLOW = timedelta(days=1)
GIVE_UP = timedelta(days=30)
OLD_DROP = "platform never finished: "  # the 3-day drop before 2026-12-12
_WAIT = re.compile(r"^waiting since (\S+), next (\S+): ")
# The robustness run and its original point at each other through gate_note.
ROBUST_PENDING = "robustness pending #"  # on the original, while its robustness run is out
ROBUST_RUN = "robustness run of #"  # on the robustness run itself: never a candidate
ROBUST_FAILED = "robustness: "  # on an original whose robustness run fell short


def waiting(note: str) -> tuple[datetime, datetime] | None:
    """(waiting since, next check) from a gate_note written by wait_note."""
    m = _WAIT.match(note or "")
    if m is None:
        return None
    return datetime.fromisoformat(m.group(1)), datetime.fromisoformat(m.group(2))


def wait_note(since: datetime, now: datetime, reason: str) -> str:
    """The gate_note of an alpha whose checks are not done: when to ask again."""
    if now - since >= SLOW_AFTER:
        step = RECHECK_SLOW
    else:
        step = min(RECHECK_MAX, max(RECHECK_MIN, (now - since) / 2))
    return f"waiting since {since.isoformat()}, next {(now + step).isoformat()}: {reason}"


def reopen_dropped(ledger: Ledger) -> int:
    """Put the alphas the old 3-day rule dropped back in line for one more platform check.
    Most fail a test that decides the pool route at once (pool.verdict); the rest wait
    under the current rule. Return how many were reopened."""
    n = 0
    with ledger.session() as s:
        for sim in s.scalars(
            select(SimulationORM).where(
                SimulationORM.checks_pass.is_(False),
                SimulationORM.review == Review.NONE,
                SimulationORM.gate_note.startswith(OLD_DROP),
            )
        ):
            sim.checks_pass = None
            sim.gate_note = ""
            n += 1
    if n:
        ledger.log("platform_check_reopened", count=n)
    return n


def suspicious(sim: SimulationORM, search: Search) -> bool:
    """Too good or too fast to trust: checked, never mined further."""
    return (
        abs(sim.train_sharpe or 0.0) > search.suspicious_sharpe
        or (sim.train_turnover or 0.0) > search.suspicious_turnover
    )


def train_pass(sim: SimulationORM, region: str, gates: Gates) -> bool:
    """The official submission numbers on the training period."""
    sharpe, fitness, turnover = sim.train_sharpe, sim.train_fitness, sim.train_turnover
    if sharpe is None or fitness is None or turnover is None:
        return False
    ok = (
        sharpe >= gates.sharpe_line(region)
        and fitness >= gates.fitness_min
        and gates.turnover_min <= turnover <= gates.turnover_max
    )
    if region == "CHN":
        ok = ok and (sim.train_returns or 0.0) >= gates.returns_min_chn
    return ok


def oos_pass(sim: SimulationORM, search: Search) -> bool:
    """The test period must keep the train sign and at least the OOS line."""
    if sim.test_sharpe is None or not math.isfinite(sim.test_sharpe):
        return False
    sign = 1.0 if (sim.train_sharpe or 0.0) >= 0 else -1.0
    return sign * sim.test_sharpe >= search.oos_min_sharpe


def _value(checks: list[dict[str, Any]], name: str) -> float | None:
    for c in checks:
        if c.get("name") == name and isinstance(c.get("value"), (int, float)):
            return float(c["value"])
    return None


def platform_pass(checks: list[dict[str, Any]], corr_max: float) -> bool:
    """The regular route: no check FAIL or PENDING, and both correlations known and under
    the line. A WARNING (e.g. a competition or theme match) does not block a submission."""
    if not checks or any(c.get("result") in ("FAIL", "PENDING") for c in checks):
        return False
    for name in CORRELATION_CHECKS:
        v = _value(checks, name)
        if v is None or not math.isfinite(v) or v > corr_max:
            return False
    return True


def quota_only(checks: list[dict[str, Any]]) -> bool:
    """The only failure is the exhausted daily submission allowance: try again later."""
    failed = [c for c in checks if c.get("result") == "FAIL"]
    return len(failed) == 1 and failed[0].get("name") == "REGULAR_SUBMISSION"


def is_robust_run(sim: SimulationORM) -> bool:
    """A program-made robustness run: not part of the hypothesis's search or budget."""
    return sim.gate_note.startswith(ROBUST_RUN)


def robust_failed(sim: SimulationORM) -> bool:
    return sim.gate_note.startswith(ROBUST_FAILED)


def _robust_settings(sim: SimulationORM, universe: str) -> dict[str, Any] | None:
    settings = dict(sim.settings or {})
    if not universe or settings.get("universe") == universe:
        return None
    settings["universe"] = universe
    return settings


def _queue_robust(s: Session, sim: SimulationORM, settings: dict[str, Any]) -> bool:
    fp = fingerprint(sim.expression, settings)
    if s.scalar(select(SimulationORM.id).where(SimulationORM.fingerprint == fp)):
        return False  # the same run exists already (another hypothesis); judge without it
    run = SimulationORM(
        expression_id=sim.expression_id,
        hypothesis_id=sim.hypothesis_id,
        region=sim.region,
        delay=sim.delay,
        expression=sim.expression,
        settings=settings,
        fingerprint=fp,
        priority=sim.priority + 1,  # its hypothesis is waiting on it
        gate_note=f"{ROBUST_RUN}{sim.id}",
    )
    s.add(run)
    s.flush()
    sim.gate_note = f"{ROBUST_PENDING}{run.id}"
    return True


def _judge_robust(s: Session, sim: SimulationORM, gates: Gates) -> bool:
    """Settle an original whose robustness run is back. True when it passed."""
    run = s.get(SimulationORM, int(sim.gate_note[len(ROBUST_PENDING) :]))
    if run is None or run.status not in (SimStatus.DONE, SimStatus.FAILED):
        return False
    own = sim.train_sharpe or 0.0
    got = run.train_sharpe
    if run.status == SimStatus.FAILED or got is None:
        # no evidence either way: the original goes on as before the check existed
        sim.gate_note, sim.train_pass = "robustness run failed; not judged", True
        return True
    line = gates.robust_ratio * own
    if got >= line:
        sim.gate_note, sim.train_pass = f"robustness passed: {got:.2f} >= {line:.2f}", True
        return True
    sim.gate_note = (
        f"{ROBUST_FAILED}Sharpe {got:.2f} on {run.settings.get('universe')} "
        f"< {gates.robust_ratio:g} x {own:.2f}"
    )
    return False


def mark_train(ledger: Ledger, config: FactoryConfig, robust: dict[str, str] | None = None) -> int:
    """Set train_pass on finished simulations; return how many newly passed. A
    simulation that clears the numbers is first run once more on its region's robust
    universe (`robust`, from the private vocabulary) and passes only when that run keeps
    `robust_ratio` of its train Sharpe."""
    if robust is None:
        from alpha_orchestrator.factory.vocab import Vocabulary

        robust = Vocabulary.load(config.private_dir).robust_universe
    n = 0
    with ledger.session() as s:
        rows = s.scalars(
            select(SimulationORM).where(
                SimulationORM.status == SimStatus.DONE,
                SimulationORM.oos_pass.is_(None),
                SimulationORM.train_pass.is_(False),
                SimulationORM.gate_note == "",
            )
        )
        for sim in list(rows):
            if suspicious(sim, config.search):
                sim.gate_note = "suspicious"
            elif not train_pass(sim, sim.region, config.gates):
                sim.gate_note = "train"
            else:
                settings = _robust_settings(sim, robust.get(sim.region, ""))
                if settings is None or not _queue_robust(s, sim, settings):
                    sim.train_pass = True
                    n += 1
        waiting_on = s.scalars(
            select(SimulationORM).where(SimulationORM.gate_note.startswith(ROBUST_PENDING))
        )
        for sim in list(waiting_on):
            n += _judge_robust(s, sim, config.gates)
    return n


def robust_pending(s: Session, hypothesis_id: int) -> bool:
    """Is a simulation of this hypothesis waiting on its robustness run?"""
    return (
        s.scalar(
            select(SimulationORM.id).where(
                SimulationORM.hypothesis_id == hypothesis_id,
                SimulationORM.gate_note.startswith(ROBUST_PENDING),
            )
        )
        is not None
    )


def _failed_names(checks: list[dict[str, Any]], corr_max: float) -> list[str]:
    out = [str(c.get("name")) for c in checks if c.get("result") == "FAIL"]
    for name in CORRELATION_CHECKS:
        v = _value(checks, name)
        if v is not None and v > corr_max and name not in out:
            out.append(name)
    return out


def _record_failure(
    s: Session,
    config: FactoryConfig,
    ledger: Ledger,
    sim: SimulationORM,
    failed: list[str],
    detail: str,
    crowd: bool = True,
) -> None:
    """Write the failure on the hypothesis (for the loop's one retry); crowd the fields of
    an expression that failed the production correlation (when `crowd`)."""
    h = s.get(HypothesisORM, sim.hypothesis_id)
    if h is None:
        return
    if not (h.state or {}).get("platform_failure"):
        h.state = {
            **(h.state or {}),
            "platform_failure": {
                "simulation": sim.id,
                "expression": sim.expression,
                "checks": failed,
                "detail": detail[:300],
            },
        }
    if crowd and any("PROD_CORRELATION" in n for n in failed):
        e = s.get(ExpressionORM, sim.expression_id)
        fields = list(e.fields) if e is not None else []
        new = guards.add_crowded(config, fields, f"production correlation, alpha {sim.alpha_id}")
        if new:
            ledger.log("crowded_added", fields=new, alpha=sim.alpha_id)
            notes.add_lesson(
                config.memory_dir,
                "crowded",
                ",".join(sorted(new)),
                f"Fields {sorted(new)} failed the production correlation ({detail}); they "
                "are on the crowded list and are not drawn or offered again.",
            )


def is_pool(s: Session, config: FactoryConfig, sim: SimulationORM) -> HypothesisORM | None:
    """The hypothesis when the simulation was made for a slot inside the pool limits."""
    h = s.get(HypothesisORM, sim.hypothesis_id)
    if h is None or config.slots.get(slots.slot_of(h)).outside_pool:
        return None
    return h


def accepts(
    checks: list[dict[str, Any]], config: FactoryConfig, pool_slot: bool
) -> tuple[bool | None, str]:
    """(True, route) / (False, why) / (None, still computing): the regular route, then the
    pool route for alphas of the pool slot."""
    if platform_pass(checks, config.gates.corr_max):
        return True, "regular"
    if pool_slot:
        return pool.verdict(checks)
    if any(c.get("result") == "PENDING" for c in checks) and not any(
        c.get("result") == "FAIL" for c in checks
    ):
        return None, "pending"
    return False, ",".join(_failed_names(checks, config.gates.corr_max))


def describe(api: BrainAPI, alpha_id: str, h: HypothesisORM) -> None:
    """Give the alpha the Idea / Rationale description the pool tests need, unless it has one."""
    current = ((api.alpha(alpha_id) or {}).get("regular") or {}).get("description") or ""
    if len(current) >= pool.MIN_DESCRIPTION:
        return
    text = pool.description(h.claim, h.field_description, h.falsifier, h.holding_days or 5)
    api.set_properties(alpha_id, description=text, tags=["alpha-factory"])


def _first_pass_lesson(s: Session, config: FactoryConfig, sim: SimulationORM) -> None:
    h = s.get(HypothesisORM, sim.hypothesis_id)
    if h is None:
        return
    slot = str((h.state or {}).get("slot") or "pool")
    notes.add_lesson(
        config.memory_dir,
        "first_pass",
        f"{slot}/{h.region}",
        f"First alpha stored for slot {slot} in region {h.region}: hypothesis H{h.id} "
        f"({h.hypothesis_type}, {h.category}), train Sharpe {sim.train_sharpe}.",
    )


def evaluate(
    api: BrainAPI,
    ledger: Ledger,
    config: FactoryConfig,
    selfcorr: guards.SelfCorrelation | None = None,
    now: datetime | None = None,
) -> list[str]:
    """Run every train-passing simulation through the OOS, local and platform gates;
    store the survivors for review. Return the alpha ids stored this time. An alpha still
    waiting on the platform is skipped until its next check time."""
    now = now or datetime.now(UTC)
    mark_train(ledger, config)
    reopen_dropped(ledger)
    with ledger.session() as s:
        todo = []
        for row in s.scalars(
            select(SimulationORM).where(
                SimulationORM.train_pass.is_(True),
                SimulationORM.review == Review.NONE,
                SimulationORM.checks_pass.is_(None),
            )
        ):
            wait = waiting(row.gate_note)
            if row.alpha_id and (wait is None or wait[1] <= now):
                todo.append((row.id, row.alpha_id))
    stored: list[str] = []
    for sid, alpha_id in todo:
        with ledger.session() as s:
            sim = s.get(SimulationORM, sid)
            assert sim is not None
            if sim.oos_pass is None:
                sim.oos_pass = oos_pass(sim, config.search)
            if not sim.oos_pass:
                sim.gate_note = "oos"
                sim.checks_pass = False
                continue
        if selfcorr is not None:
            try:
                value, other = selfcorr.max_with_submitted(alpha_id)
            except Exception as exc:  # the platform's own check still runs
                ledger.log("local_self_corr_skipped", alpha=alpha_id, error=str(exc)[:200])
                value, other = None, ""
            if value is not None and value > config.checks.local_self_corr_max:
                with ledger.session() as s:
                    sim = s.get(SimulationORM, sid)
                    assert sim is not None
                    sim.checks_pass = False
                    sim.gate_note = f"local self-correlation {value:.2f} with {other}"
                    _record_failure(s, config, ledger, sim, ["SELF_CORRELATION"], sim.gate_note)
                continue
        with ledger.session() as s:
            sim = s.get(SimulationORM, sid)
            assert sim is not None
            h = is_pool(s, config, sim)
            pool_slot = h is not None
            if h is not None:
                try:
                    describe(api, alpha_id, h)
                except Exception as exc:  # the check still runs; the pool tests may wait
                    ledger.log("description_skipped", alpha=alpha_id, error=str(exc)[:200])
        checks = api.check(alpha_id)
        with ledger.session() as s:
            sim = s.get(SimulationORM, sid)
            assert sim is not None
            sim.submission_check = checks
            wait = waiting(sim.gate_note)
            since = wait[0] if wait else now
            if quota_only(checks):
                sim.gate_note = wait_note(since, now, "check quota")
                ledger.log("platform_check_deferred", alpha=alpha_id, reason="quota")
                continue
            ok, route = accepts(checks, config, pool_slot)
            if ok is None:
                if now - since >= GIVE_UP:
                    sim.checks_pass = False
                    sim.gate_note = f"platform unfinished after {GIVE_UP.days} days: {route}"
                    ledger.log("platform_check_dropped", alpha=alpha_id, reason=route)
                    continue
                sim.gate_note = wait_note(since, now, route)
                ledger.log("platform_check_deferred", alpha=alpha_id, reason=route)
                continue
            sim.checks_pass = ok
            if not ok:
                failed = _failed_names(checks, config.gates.corr_max)
                if pool_slot:
                    failed = [*failed, f"pool: {route}"]
                sim.gate_note = "platform: " + ",".join(failed)
                values = {n: _value(checks, n) for n in CORRELATION_CHECKS}
                _record_failure(
                    s, config, ledger, sim, failed, f"{failed} {values}", crowd=not pool_slot
                )
                continue
            sim.review = Review.PENDING
            sim.gate_note = "stored" if route == "regular" else f"stored: {route}"
            _first_pass_lesson(s, config, sim)
        ledger.log("stored_for_review", alpha=alpha_id, simulation=sid)
        stored.append(alpha_id)
    return stored


def approve(api: BrainAPI, ledger: Ledger, sim_id: int, config: FactoryConfig) -> bool:
    """The only code path that submits: `alpha-factory review approve`, or auto_submit."""
    with ledger.session() as s:
        sim = s.get(SimulationORM, sim_id)
        if sim is None or sim.review != Review.PENDING or not sim.alpha_id:
            return False
        alpha_id = sim.alpha_id
        h = s.get(HypothesisORM, sim.hypothesis_id)
        pool_slot = is_pool(s, config, sim) is not None
        description = (
            pool.description(h.claim, h.field_description, h.falsifier, h.holding_days or 5)
            if h
            else ""
        )
    checks = api.check(alpha_id)
    ok, _route = accepts(checks, config, pool_slot)
    if not ok:
        ledger.log("submission_blocked", alpha=alpha_id, checks=checks)
        return False
    if description:
        api.set_properties(alpha_id, description=description[:2000], tags=["alpha-factory"])
    ok = api.submit(alpha_id)
    with ledger.session() as s:
        sim = s.get(SimulationORM, sim_id)
        assert sim is not None
        sim.review = Review.SUBMITTED if ok else Review.FAILED
    ledger.log("submitted" if ok else "submit_failed", alpha=alpha_id)
    return ok


PAUSE_FILE = "PAUSE_SUBMIT"


def submit_mode(config: FactoryConfig) -> str:
    """'auto' only when configured and not paused by the PAUSE_SUBMIT file."""
    if config.policy.submit_mode != "auto":
        return "approve"
    if (Path(config.memory_dir).expanduser() / PAUSE_FILE).exists():
        return "approve"
    return "auto"


def submitted_today(ledger: Ledger, config: FactoryConfig, now: datetime | None = None) -> int:
    start = config.budget.window_start(now)
    return sum(
        1 for e in ledger.events("submitted") if datetime.fromisoformat(str(e["at"])) >= start
    )


def auto_submit(api: BrainAPI, ledger: Ledger, config: FactoryConfig) -> list[str]:
    """In auto mode, submit stored alphas, oldest first, up to the daily allowance."""
    if submit_mode(config) != "auto":
        return []
    room = config.policy.max_submissions_per_day - submitted_today(ledger, config)
    if room <= 0:
        return []
    with ledger.session() as s:
        pending = [
            (x.id, x.alpha_id)
            for x in s.scalars(
                select(SimulationORM)
                .where(SimulationORM.review == Review.PENDING)
                .order_by(SimulationORM.id)
            )
        ]
    blocked = {e.get("alpha") for e in ledger.events("submission_blocked")}
    pending = [(sid, a) for sid, a in pending if a not in blocked]
    done: list[str] = []
    for sid, alpha_id in pending[:room]:
        if approve(api, ledger, sid, config):
            done.append(str(alpha_id))
    return done


def reject(ledger: Ledger, sim_id: int, note: str = "") -> bool:
    """Mark a pending alpha as rejected by you."""
    with ledger.session() as s:
        sim = s.get(SimulationORM, sim_id)
        if sim is None or sim.review != Review.PENDING:
            return False
        sim.review, sim.review_note = Review.REJECTED, note
        return True
