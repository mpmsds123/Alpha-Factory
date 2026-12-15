from datetime import UTC, datetime, timedelta
from typing import Any

from alpha_orchestrator.factory import gates
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.ledger import Ledger
from alpha_orchestrator.factory.models import (
    ExpressionORM,
    HypothesisORM,
    Review,
    SimStatus,
    SimulationORM,
)
from tests.factory.platform import FakeAPI

CFG = FactoryConfig()
GOOD = {"train_sharpe": 1.8, "train_fitness": 1.2, "train_turnover": 0.2, "test_sharpe": 0.9}


def _add(ledger: Ledger, n: int = 0, region: str = "R1", **kw: Any) -> int:
    with ledger.session() as s:
        h = HypothesisORM(region=region, dataset_id="d", claim="a claim")
        s.add(h)
        s.flush()
        e = ExpressionORM(hypothesis_id=h.id, expression="x")
        s.add(e)
        s.flush()
        sim = SimulationORM(
            expression_id=e.id,
            hypothesis_id=h.id,
            region=region,
            delay=1,
            settings={},
            fingerprint=f"fp{n}",
            status=SimStatus.DONE,
            alpha_id=f"A{n}",
            **{**GOOD, **kw},
        )
        s.add(sim)
        s.flush()
        return sim.id


def _get(ledger: Ledger, sid: int) -> SimulationORM:
    with ledger.session() as s:
        row = s.get(SimulationORM, sid)
        assert row is not None
        return row


def test_train_gate_uses_official_numbers() -> None:
    sim = SimulationORM(**GOOD)
    assert gates.train_pass(sim, "R1", CFG.gates)
    assert not gates.train_pass(SimulationORM(**{**GOOD, "train_sharpe": 1.5}), "R1", CFG.gates)
    assert not gates.train_pass(sim, "CHN", CFG.gates)  # 2.08 line
    chn = SimulationORM(**{**GOOD, "train_sharpe": 2.2, "train_returns": 0.05})
    assert not gates.train_pass(chn, "CHN", CFG.gates)  # returns below 8%
    assert not gates.train_pass(SimulationORM(**{**GOOD, "train_turnover": 0.005}), "R", CFG.gates)
    assert not gates.train_pass(SimulationORM(), "R1", CFG.gates)


def test_oos_and_suspicious() -> None:
    assert gates.oos_pass(SimulationORM(**GOOD), CFG.search)
    assert not gates.oos_pass(SimulationORM(**{**GOOD, "test_sharpe": 0.3}), CFG.search)
    assert not gates.oos_pass(SimulationORM(**{**GOOD, "test_sharpe": None}), CFG.search)
    neg = SimulationORM(train_sharpe=-1.8, test_sharpe=-0.9)
    assert gates.oos_pass(neg, CFG.search)
    assert gates.suspicious(SimulationORM(train_sharpe=3.5), CFG.search)
    assert gates.suspicious(SimulationORM(train_turnover=0.9), CFG.search)


def test_evaluate_runs_the_gate_sequence() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    good = _add(ledger, 0)
    weak = _add(ledger, 1, train_sharpe=1.0)
    overfit = _add(ledger, 2, test_sharpe=0.1)
    crazy = _add(ledger, 3, train_sharpe=4.0)
    corr = _add(ledger, 4)
    api.checks["A4"] = [{"name": "SELF_CORRELATION", "result": "FAIL", "value": 0.9}]
    pending = _add(ledger, 5)
    api.checks["A5"] = [{"name": "PROD_CORRELATION", "result": "PENDING"}]
    quota = _add(ledger, 6)
    api.checks["A6"] = [{"name": "REGULAR_SUBMISSION", "result": "FAIL"}]
    assert gates.evaluate(api, ledger, CFG) == ["A0"]  # type: ignore[arg-type]
    notes = {sid: _get(ledger, sid).gate_note for sid in (good, weak, overfit, crazy, corr)}
    assert notes == {
        good: "stored",
        weak: "train",
        overfit: "oos",
        crazy: "suspicious",
        corr: "platform: SELF_CORRELATION,pool: no pool test",
    }
    assert _get(ledger, good).review == Review.PENDING
    assert _get(ledger, pending).checks_pass is None  # retried next time
    assert _get(ledger, quota).checks_pass is None
    api.checks["A5"] = api.check("A0")
    assert gates.evaluate(api, ledger, CFG) == []  # type: ignore[arg-type]  # waits 10 min
    later = datetime.now(UTC) + timedelta(minutes=11)
    assert gates.evaluate(api, ledger, CFG, now=later) == ["A5"]  # type: ignore[arg-type]


def test_unfinished_checks_back_off_then_give_up() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    sid = _add(ledger, 0)
    api.checks["A0"] = [{"name": "POWER_POOL_CORRELATION", "result": "PENDING"}]
    asked: list[str] = []
    real = api.check
    api.check = lambda a: asked.append(a) or real(a)  # type: ignore[method-assign]
    t0 = datetime(2026, 12, 1, tzinfo=UTC)
    for minutes in range(0, 60, 2):  # the old loop asked every chunk, ~every 2 seconds
        gates.evaluate(api, ledger, CFG, now=t0 + timedelta(minutes=minutes))  # type: ignore[arg-type]
    assert len(asked) == 5  # at 0, 10, 20, 30 and 46 minutes, not 30 times
    since, nxt = gates.waiting(_get(ledger, sid).gate_note) or (None, None)
    assert since == t0 and nxt == t0 + timedelta(minutes=69)  # 46 + 46 / 2
    day3 = t0 + timedelta(days=3, minutes=1)
    gates.evaluate(api, ledger, CFG, now=day3)  # type: ignore[arg-type]
    sim = _get(ledger, sid)
    assert sim.checks_pass is None  # no longer dropped after 3 days: asked once a day
    assert gates.waiting(sim.gate_note) == (t0, day3 + timedelta(days=1))
    gates.evaluate(api, ledger, CFG, now=t0 + timedelta(days=30, minutes=2))  # type: ignore[arg-type]
    sim = _get(ledger, sid)
    assert sim.checks_pass is False and sim.gate_note.startswith("platform unfinished after 30")
    gates.evaluate(api, ledger, CFG, now=t0 + timedelta(days=40))  # type: ignore[arg-type]
    assert _get(ledger, sid).checks_pass is False  # not reopened again
    assert gates.wait_note(t0, t0 + timedelta(days=2), "x").endswith(": x")
    assert gates.waiting("stored") is None


HARD_FAIL_WAITING = [
    {"name": "LOW_SHARPE", "result": "PASS"},
    {"name": "LOW_ROBUST_UNIVERSE_RETURNS", "result": "FAIL"},
    {"name": "SELF_CORRELATION", "result": "PENDING"},
    {"name": "POWER_POOL_CORRELATION", "result": "PENDING"},
]


def test_a_failed_pool_test_decides_without_waiting_for_the_pool_correlation() -> None:
    from alpha_orchestrator.factory import pool

    assert pool.verdict(HARD_FAIL_WAITING) == (False, "LOW_ROBUST_UNIVERSE_RETURNS")
    no_pool_test = [c for c in HARD_FAIL_WAITING if c["name"] != "POWER_POOL_CORRELATION"]
    assert pool.verdict(no_pool_test) == (False, "LOW_ROBUST_UNIVERSE_RETURNS")


def test_alphas_dropped_by_the_old_rule_are_checked_again() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    sid = _add(ledger, 0, oos_pass=True, train_pass=True)
    with ledger.session() as s:
        sim = s.get(SimulationORM, sid)
        assert sim is not None
        sim.checks_pass = False
        sim.gate_note = "platform never finished: pool correlation not computed yet"
    api.checks["A0"] = HARD_FAIL_WAITING
    assert gates.evaluate(api, ledger, CFG) == []  # type: ignore[arg-type]
    sim = _get(ledger, sid)
    assert sim.checks_pass is False and "LOW_ROBUST_UNIVERSE_RETURNS" in sim.gate_note
    with ledger.session() as s:
        h = s.get(HypothesisORM, sim.hypothesis_id)
        assert h is not None and h.state["platform_failure"]["checks"]  # fed to the retry


def test_approve_is_the_only_submit_path() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    sid = _add(ledger, 0)
    assert not gates.approve(api, ledger, sid, CFG)  # type: ignore[arg-type]  # not pending yet
    gates.evaluate(api, ledger, CFG)  # type: ignore[arg-type]
    api.checks["A0"] = [{"name": "X", "result": "FAIL"}]
    assert not gates.approve(api, ledger, sid, CFG)  # type: ignore[arg-type]
    del api.checks["A0"]
    assert gates.approve(api, ledger, sid, CFG)  # type: ignore[arg-type]
    assert api.submitted == ["A0"] and _get(ledger, sid).review == Review.SUBMITTED
    other = _add(ledger, 1)
    gates.evaluate(api, ledger, CFG)  # type: ignore[arg-type]
    assert gates.reject(ledger, other, "no") and not gates.reject(ledger, other)
    assert gates.platform_pass([], 0.7) is False


POOL_OK = [
    {"name": "LOW_SHARPE", "result": "PASS"},
    {"name": "PROD_CORRELATION", "result": "FAIL", "value": 0.95},
    {"name": "POWER_POOL_CORRELATION", "result": "PASS"},
    {"name": "MATCHES_THEMES", "result": "PASS", "themes": [{"name": "R1/D1 Power Pool"}]},
    {"name": "MATCHES_COMPETITION", "result": "WARNING"},
]


def test_pool_route_verdicts() -> None:
    from alpha_orchestrator.factory import pool

    assert pool.verdict(POOL_OK) == (True, "pure pool (daily pool quota)")
    off = [*POOL_OK[:3], {**POOL_OK[3], "result": "WARNING"}]
    assert pool.verdict(off) == (False, "off theme")
    waiting = [*POOL_OK[:2], {"name": "POWER_POOL_CORRELATION", "result": "PENDING"}]
    assert pool.verdict(waiting)[0] is None
    both = [{"name": "LOW_SHARPE", "result": "PASS"}, POOL_OK[2]]
    assert pool.verdict(both) == (True, "pool and regular")
    broken = [*POOL_OK, {"name": "CONCENTRATED_WEIGHT", "result": "FAIL"}]
    assert pool.verdict(broken) == (False, "CONCENTRATED_WEIGHT")
    assert pool.verdict([]) == (False, "no pool test")
    text = pool.description("Late filers drift down.", "Filing delay in days.", "", 5)
    assert text.startswith("Idea: Late filers") and len(text) >= pool.MIN_DESCRIPTION
    assert "Rationale for data used:" in text and "Rationale for operators used:" in text


def test_pool_slot_alpha_is_stored_by_the_pool_route_and_described() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    sid = _add(ledger, 0)
    api.checks["A0"] = POOL_OK
    assert gates.evaluate(api, ledger, CFG) == ["A0"]  # type: ignore[arg-type]
    assert _get(ledger, sid).gate_note == "stored: pure pool (daily pool quota)"
    assert any("Idea:" in str(p.get("description")) for p in api.properties.values())
    assert gates.approve(api, ledger, sid, CFG)  # type: ignore[arg-type]


def test_warning_does_not_block_the_regular_route() -> None:
    ok = [{"name": "LOW_SHARPE", "result": "PASS"}, {"name": "MATCHES_THEMES", "result": "WARNING"}]
    ok += [
        {"name": "SELF_CORRELATION", "result": "PASS", "value": 0.2},
        {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.3},
    ]
    assert gates.platform_pass(ok, 0.7)
    assert not gates.platform_pass([*ok, {"name": "X", "result": "PENDING"}], 0.7)


# ---------- robustness run (train gate, second half) ----------
ROBUST = {"R1": "BIG"}


def _robust_sim(ledger: Ledger, **kw: Any) -> int:
    sid = _add(ledger, 90, **kw)
    with ledger.session() as s:
        sim = s.get(SimulationORM, sid)
        assert sim is not None
        sim.settings = {"region": "R1", "universe": "ALLCAPS", "decay": 0}
        sim.expression = "x"
    return sid


def _finish_run(ledger: Ledger, original: int, status: str, sharpe: float | None) -> int:
    with ledger.session() as s:
        sim = s.get(SimulationORM, original)
        assert sim is not None
        run_id = int(sim.gate_note.removeprefix(gates.ROBUST_PENDING))
        run = s.get(SimulationORM, run_id)
        assert run is not None
        run.status, run.train_sharpe = status, sharpe
        return run_id


def test_numbers_passing_queue_one_robustness_run() -> None:
    ledger = Ledger("sqlite://")
    sid = _robust_sim(ledger)
    assert gates.mark_train(ledger, CFG, ROBUST) == 0
    sim = _get(ledger, sid)
    assert not sim.train_pass and sim.gate_note.startswith(gates.ROBUST_PENDING)
    with ledger.session() as s:
        assert gates.robust_pending(s, sim.hypothesis_id)
    run = _get(ledger, int(sim.gate_note.removeprefix(gates.ROBUST_PENDING)))
    assert run.status == SimStatus.QUEUED and gates.is_robust_run(run)
    assert run.settings == {"region": "R1", "universe": "BIG", "decay": 0}
    assert run.expression_id == sim.expression_id and run.fingerprint != sim.fingerprint
    # nothing changes while the run is out, and the run itself is never a candidate
    assert gates.mark_train(ledger, CFG, ROBUST) == 0
    assert not _get(ledger, run.id).train_pass


def test_robustness_run_keeping_the_ratio_passes() -> None:
    ledger = Ledger("sqlite://")
    sid = _robust_sim(ledger)
    gates.mark_train(ledger, CFG, ROBUST)
    _finish_run(ledger, sid, SimStatus.DONE, 1.65)  # 1.65 >= 0.9 x 1.8 = 1.62
    assert gates.mark_train(ledger, CFG, ROBUST) == 1
    sim = _get(ledger, sid)
    assert sim.train_pass and sim.gate_note == "robustness passed: 1.65 >= 1.62"


def test_robustness_run_falling_short_fails_and_asks_for_the_robust_fix() -> None:
    ledger = Ledger("sqlite://")
    sid = _robust_sim(ledger)
    gates.mark_train(ledger, CFG, ROBUST)
    _finish_run(ledger, sid, SimStatus.DONE, 1.2)
    assert gates.mark_train(ledger, CFG, ROBUST) == 0
    sim = _get(ledger, sid)
    assert not sim.train_pass and gates.robust_failed(sim)
    assert sim.gate_note == "robustness: Sharpe 1.20 on BIG < 0.9 x 1.80"
    with ledger.session() as s:
        assert not gates.robust_pending(s, sim.hypothesis_id)


def test_failed_robustness_run_or_no_robust_universe_keeps_the_old_gate() -> None:
    ledger = Ledger("sqlite://")
    sid = _robust_sim(ledger)
    gates.mark_train(ledger, CFG, ROBUST)
    _finish_run(ledger, sid, SimStatus.FAILED, None)
    assert gates.mark_train(ledger, CFG, ROBUST) == 1
    assert _get(ledger, sid).gate_note == "robustness run failed; not judged"
    other = Ledger("sqlite://")
    plain = _robust_sim(other)
    assert gates.mark_train(other, CFG, {"R9": "BIG"}) == 1  # region without one
    assert _get(other, plain).train_pass
    same = Ledger("sqlite://")
    sid2 = _robust_sim(same)
    assert gates.mark_train(same, CFG, {"R1": "ALLCAPS"}) == 1  # already that universe
    assert _get(same, sid2).train_pass
