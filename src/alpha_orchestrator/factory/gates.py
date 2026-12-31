"""The program's gates, in order: train -> out-of-sample -> platform checks -> review.

train      two lines on the training period: the official submission numbers (regular
           route), or Sharpe 1.0 for an expression inside the pool limits (pool route).
           Either way at least `years_min` training years must be positive.
oos        the 2-year test period, which nothing upstream has seen: 1.0 for the regular
           route, 0.5 for the pool route
platform   the platform's own checks on the whole IS (ladder, sub-universe, robust
           universe, weight, correlation); pending or failing evidence never passes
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
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_orchestrator.brain.api import BrainAPI
from alpha_orchestrator.factory import guards, notes, pool
from alpha_orchestrator.factory.config import FactoryConfig, Gates, Search
from alpha_orchestrator.factory.ledger import Ledger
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
# From 2026-12-14 to 12-30 the factory ran its own larger-company test. Its rows stay in the
# database; these notes tell them apart. The platform's robust-universe check replaced it.
ROBUST_PENDING = "robustness pending #"  # an original whose extra run was never judged
ROBUST_RUN = "robustness run of #"  # the extra run itself: never a candidate
VERY_HIGH = "very high Sharpe"  # shown to the owner with the stored alpha
REVERSED = "direction reversed after the results"
OFF_THEME_WAIT = timedelta(days=7)  # a pool alpha waits for a theme of its region


def waiting(note: str) -> tuple[datetime, datetime] | None:
    """(waiting since, next check) from a gate_note written by wait_note."""
    m = _WAIT.match(note or "")
    if m is None:
        return None
    return datetime.fromisoformat(m.group(1)), datetime.fromisoformat(m.group(2))


def wait_note(since: datetime, now: datetime, reason: str, step: timedelta | None = None) -> str:
    """The gate_note of an alpha whose checks are not done: when to ask again."""
    if step is not None:
        pass
    elif now - since >= SLOW_AFTER:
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


def very_high(sim: SimulationORM, search: Search) -> bool:
    """So good that the owner should look twice before approving."""
    return (sim.train_sharpe or 0.0) > search.very_high_sharpe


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


def routes(sim: SimulationORM, region: str, config: FactoryConfig, small: bool) -> tuple[str, ...]:
    """The routes the training numbers open: "regular", "pool", both or none."""
    g = config.gates
    out = []
    if train_pass(sim, region, g):
        out.append("regular")
    if (
        small
        and (sim.train_sharpe or 0.0) >= g.pool_sharpe_min
        and g.turnover_min <= (sim.train_turnover or 0.0) <= g.turnover_max
    ):
        out.append("pool")
    return tuple(out)


def lane(sim: SimulationORM, config: FactoryConfig, small: bool) -> str:
    """The best route whose held-out line the alpha also clears; '' when none."""
    test = sim.test_sharpe
    if test is None or not math.isfinite(test):
        return ""
    opened = routes(sim, sim.region, config, small)
    for name, line in (
        ("regular", config.search.oos_min_sharpe),
        ("pool", config.search.oos_min_sharpe_pool),
    ):
        if name in opened and test >= line:
            return name
    return ""


def is_small(s: Session, config: FactoryConfig, sim: SimulationORM) -> bool:
    """Is the expression itself inside the pool limits (whatever slot it was made for)?"""
    e = s.get(ExpressionORM, sim.expression_id)
    sc = config.search
    return (
        e is not None and e.operators <= sc.max_operators and len(e.fields or []) <= sc.max_fields
    )


def train_years(api: BrainAPI, ledger: Ledger, sim_id: int) -> tuple[int, int]:
    """(positive, negative) training years of a simulation, read once from the platform (no
    simulation is spent) and kept on its hypothesis. Held-out years are never counted."""
    with ledger.session() as s:
        sim = s.get(SimulationORM, sim_id)
        assert sim is not None
        h = s.get(HypothesisORM, sim.hypothesis_id)
        assert h is not None
        known = (h.state or {}).get("years") or {}
        if str(sim_id) in known:
            up, down = known[str(sim_id)]
            return int(up), int(down)
        alpha_id, hid = sim.alpha_id, h.id
    values = [
        float(r["sharpe"])
        for r in (api.yearly_stats(alpha_id) if alpha_id else [])
        if str(r.get("stage")).upper() == "TRAIN" and isinstance(r.get("sharpe"), (int, float))
    ]
    got = sum(v > 0 for v in values), sum(v < 0 for v in values)
    if not values:
        ledger.log("no_yearly_results", simulation=sim_id, alpha=alpha_id)
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None
        years = {**((h.state or {}).get("years") or {}), str(sim_id): list(got)}
        h.state = {**(h.state or {}), "years": years}
    return got


def _value(checks: list[dict[str, Any]], name: str) -> float | None:
    for c in checks:
        if c.get("name") == name and isinstance(c.get("value"), (int, float)):
            return float(c["value"])
    return None


def platform_pass(checks: list[dict[str, Any]], corr_max: float) -> bool:
    """The regular route: no check FAIL or PENDING, and both correlations passed or under
    the line. The platform's own PASS counts even without a value (no alpha to compare with)
    or above the line (its 10%-higher-Sharpe exception). A WARNING does not block."""
    if not checks or any(c.get("result") in ("FAIL", "PENDING") for c in checks):
        return False
    for name in CORRELATION_CHECKS:
        if _result(checks, name) == "PASS":
            continue
        v = _value(checks, name)
        if v is None or not math.isfinite(v) or v > corr_max:
            return False
    return True


def _result(checks: list[dict[str, Any]], name: str) -> str:
    return next((str(c.get("result")) for c in checks if c.get("name") == name), "")


def quota_only(checks: list[dict[str, Any]]) -> bool:
    """The only failure is the exhausted daily submission allowance: try again later."""
    failed = [c for c in checks if c.get("result") == "FAIL"]
    return len(failed) == 1 and failed[0].get("name") == "REGULAR_SUBMISSION"


def is_robust_run(sim: SimulationORM) -> bool:
    """A program-made robustness run: not part of the hypothesis's search or budget."""
    return sim.gate_note.startswith(ROBUST_RUN)


def mark_train(api: BrainAPI, ledger: Ledger, config: FactoryConfig) -> int:
    """Set train_pass on finished simulations that open a route and whose training years
    are mostly positive; return how many newly passed."""
    with ledger.session() as s:
        for sim in s.scalars(
            select(SimulationORM).where(SimulationORM.gate_note.startswith(ROBUST_PENDING))
        ):
            sim.gate_note = ""  # judged by the platform's own check from now on
        s.flush()
        todo = []
        for sim in s.scalars(
            select(SimulationORM).where(
                SimulationORM.status == SimStatus.DONE,
                SimulationORM.oos_pass.is_(None),
                SimulationORM.train_pass.is_(False),
                SimulationORM.gate_note == "",
            )
        ):
            if routes(sim, sim.region, config, is_small(s, config, sim)):
                todo.append(sim.id)
            else:
                sim.gate_note = "train"
    n = 0
    for sid in todo:
        up, _ = train_years(api, ledger, sid)
        with ledger.session() as s:
            found = s.get(SimulationORM, sid)
            assert found is not None
            if up >= config.search.years_min:
                found.train_pass = True
                n += 1
            else:
                found.gate_note = f"years: only {up} training years positive"
    return n


def _failed_names(checks: list[dict[str, Any]], corr_max: float) -> list[str]:
    out = [str(c.get("name")) for c in checks if c.get("result") == "FAIL"]
    for name in CORRELATION_CHECKS:
        v = _value(checks, name)
        if _result(checks, name) != "PASS" and v is not None and v > corr_max and name not in out:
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


def accepts(
    checks: list[dict[str, Any]], config: FactoryConfig, route: str, small: bool
) -> tuple[bool | None, str]:
    """(True, route) / (False, why) / (None, still computing). An alpha that cleared only
    the pool lines is judged by the pool route alone; a regular one tries both."""
    if route == "regular" and platform_pass(checks, config.gates.corr_max):
        return True, "regular"
    if small:
        return pool.verdict(checks)
    if any(c.get("result") == "PENDING" for c in checks) and not any(
        c.get("result") == "FAIL" for c in checks
    ):
        return None, "pending"
    return False, ",".join(_failed_names(checks, config.gates.corr_max))


def describe(api: BrainAPI, alpha_id: str, h: HypothesisORM, expression: str) -> None:
    """Give the alpha the Idea / Rationale description the pool tests need, unless it has one."""
    current = ((api.alpha(alpha_id) or {}).get("regular") or {}).get("description") or ""
    if len(current) >= pool.MIN_DESCRIPTION:
        return
    text = pool.description(
        h.claim, h.field_description, h.falsifier, h.holding_days or 5, expression
    )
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
    explain: Callable[[int], bool] | None = None,
) -> list[str]:
    """Run every train-passing simulation through the OOS, local and platform gates;
    store the survivors for review. Return the alpha ids stored this time. An alpha still
    waiting on the platform is skipped until its next check time. `explain(hypothesis id)`
    writes the reason of a reversed idea once it has cleared the held-out years; until it
    has one, the alpha waits (its description needs the reason)."""
    now = now or datetime.now(UTC)
    mark_train(api, ledger, config)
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
            small = is_small(s, config, sim)
            route = lane(sim, config, small)
            sim.oos_pass = bool(route)
            if not route:
                sim.gate_note = "oos"
                sim.checks_pass = False
                continue
            is_sharpe = sim.is_sharpe
        if selfcorr is not None:
            try:
                value, other = selfcorr.max_with_submitted(alpha_id, is_sharpe)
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
            h = s.get(HypothesisORM, sim.hypothesis_id)
            assert h is not None
            hid, expression = h.id, sim.expression
            unexplained = (h.state or {}).get("flipped") == "unexplained"
        if unexplained and not (explain is not None and explain(hid)):
            continue
        with ledger.session() as s:
            h = s.get(HypothesisORM, hid)
            assert h is not None
            reversed_idea = bool((h.state or {}).get("flipped"))
            if small:
                try:
                    describe(api, alpha_id, h, expression)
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
            ok, why = accepts(checks, config, route, small)
            # only the month's pool theme is missing: nothing to repair, wait for a new one
            off_theme = ok is False and route == "pool" and why in pool.THEME_ONLY
            if ok is None or off_theme:
                if now - since >= GIVE_UP:
                    sim.checks_pass = False
                    sim.gate_note = f"platform unfinished after {GIVE_UP.days} days: {why}"
                    ledger.log("platform_check_dropped", alpha=alpha_id, reason=why)
                    continue
                sim.gate_note = wait_note(since, now, why, OFF_THEME_WAIT if off_theme else None)
                ledger.log("platform_check_deferred", alpha=alpha_id, reason=why)
                continue
            sim.checks_pass = ok
            if not ok:
                # a pool-only alpha is not blamed for tests its route ignores
                failed = _failed_names(checks, config.gates.corr_max) if route == "regular" else []
                if small:
                    failed = [*failed, f"pool: {why}"]
                sim.gate_note = "platform: " + ",".join(failed)
                values = {n: _value(checks, n) for n in CORRELATION_CHECKS}
                _record_failure(
                    s, config, ledger, sim, failed, f"{failed} {values}", crowd=not small
                )
                continue
            sim.review = Review.PENDING
            flags = [why] if why != "regular" else []
            flags += [VERY_HIGH] if very_high(sim, config.search) else []
            flags += [REVERSED] if reversed_idea else []
            sim.gate_note = "stored: " + "; ".join(flags) if flags else "stored"
            _first_pass_lesson(s, config, sim)
        ledger.log("stored_for_review", alpha=alpha_id, simulation=sid)
        stored.append(alpha_id)
    return stored


def already_submitted(api: BrainAPI, alpha_id: str) -> bool:
    """Does the platform show this alpha as submitted?"""
    record = api.alpha(alpha_id)
    return bool(record.get("dateSubmitted")) or record.get("stage") == "OS"


def approve(api: BrainAPI, ledger: Ledger, sim_id: int, config: FactoryConfig) -> bool:
    """The only code path that submits: `alpha-factory review approve`, or auto_submit. An
    alpha the platform already has as submitted is recorded as such and not sent again."""
    with ledger.session() as s:
        sim = s.get(SimulationORM, sim_id)
        if sim is None or sim.review != Review.PENDING or not sim.alpha_id:
            return False
        alpha_id = sim.alpha_id
        h = s.get(HypothesisORM, sim.hypothesis_id)
        small = is_small(s, config, sim)
        route = lane(sim, config, small)
        description = (
            pool.description(
                h.claim, h.field_description, h.falsifier, h.holding_days or 5, sim.expression
            )
            if h
            else ""
        )
    if already_submitted(api, alpha_id):
        with ledger.session() as s:
            sim = s.get(SimulationORM, sim_id)
            assert sim is not None
            sim.review = Review.SUBMITTED
        ledger.log("already_submitted", alpha=alpha_id)
        return True
    checks = api.check(alpha_id)
    ok, _why = accepts(checks, config, route, small)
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
