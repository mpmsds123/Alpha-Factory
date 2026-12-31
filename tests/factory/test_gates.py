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
GOOD = {"train_sharpe": 1.8, "train_fitness": 1.2, "train_turnover": 0.2, "test_sharpe": 1.1}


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


def _sim(**kw: Any) -> SimulationORM:
    return SimulationORM(region="R1", **{**GOOD, **kw})


def test_two_lines_on_the_training_years() -> None:
    assert gates.routes(_sim(), "R1", CFG, small=True) == ("regular", "pool")
    assert gates.routes(_sim(), "R1", CFG, small=False) == ("regular",)
    # the pool route needs Sharpe 1.0 and says nothing about fitness
    middle = _sim(train_sharpe=1.2, train_fitness=0.4)
    assert gates.routes(middle, "R1", CFG, small=True) == ("pool",)
    assert gates.routes(middle, "R1", CFG, small=False) == ()
    assert gates.routes(_sim(train_sharpe=0.99), "R1", CFG, small=True) == ()
    assert gates.routes(_sim(train_turnover=0.8), "R1", CFG, small=True) == ()


def test_two_lines_on_the_held_out_years() -> None:
    assert gates.lane(_sim(), CFG, small=True) == "regular"
    assert gates.lane(_sim(test_sharpe=0.7), CFG, small=True) == "pool"
    assert gates.lane(_sim(test_sharpe=0.7), CFG, small=False) == ""
    assert gates.lane(_sim(test_sharpe=0.4), CFG, small=True) == ""
    assert gates.lane(_sim(test_sharpe=None), CFG, small=True) == ""
    assert gates.very_high(_sim(train_sharpe=3.5), CFG.search)
    assert not gates.very_high(_sim(), CFG.search)


def test_most_training_years_must_be_positive() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    lucky, steady = _add(ledger, 0), _add(ledger, 1)
    api.years["A0"] = [9.0, 8.0, 7.0, 6.0, 5.0, -0.1, -0.1, -0.1]
    api.years["A1"] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -0.1, -0.1]
    assert gates.mark_train(api, ledger, CFG) == 1  # type: ignore[arg-type]
    assert _get(ledger, lucky).gate_note == "years: only 5 training years positive"
    assert not _get(ledger, lucky).train_pass and _get(ledger, steady).train_pass
    assert gates.train_years(api, ledger, steady) == (6, 2)  # type: ignore[arg-type]
    api.years["A1"] = []
    assert gates.train_years(api, ledger, steady) == (6, 2)  # type: ignore[arg-type]  # kept


def test_evaluate_runs_the_gate_sequence() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    good = _add(ledger, 0)
    weak = _add(ledger, 1, train_sharpe=0.9)
    overfit = _add(ledger, 2, test_sharpe=0.1)
    crazy = _add(ledger, 3, train_sharpe=4.0)
    corr = _add(ledger, 4)
    api.checks["A4"] = [{"name": "SELF_CORRELATION", "result": "FAIL", "value": 0.9}]
    pending = _add(ledger, 5)
    api.checks["A5"] = [{"name": "PROD_CORRELATION", "result": "PENDING"}]
    quota = _add(ledger, 6)
    api.checks["A6"] = [{"name": "REGULAR_SUBMISSION", "result": "FAIL"}]
    assert gates.evaluate(api, ledger, CFG) == ["A0", "A3"]  # type: ignore[arg-type]
    notes = {sid: _get(ledger, sid).gate_note for sid in (good, weak, overfit, crazy, corr)}
    assert notes == {
        good: "stored",
        weak: "train",
        overfit: "oos",
        crazy: "stored: very high Sharpe",  # kept, and the owner is told to look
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
    description = str(api.properties["A0"]["description"])
    assert "the signal is" in description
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
    text = pool.description("Late filers drift down.", "Filing delay in days.", "", 5, "order(x)")
    assert "order(x)" in text and "applies order" in text  # the real expression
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


def test_a_platform_pass_counts_without_a_correlation_value() -> None:
    """No submitted alpha to compare with: the platform answers PASS and no number."""
    checks: list[dict[str, Any]] = [
        {"name": "SELF_CORRELATION", "result": "PASS"},
        {"name": "PROD_CORRELATION", "result": "PASS", "value": 0.75},  # its 10% exception
    ]
    assert gates.platform_pass(checks, 0.7)
    checks[1]["result"] = "WARNING"
    assert not gates.platform_pass(checks, 0.7)


def test_pool_only_alpha_waits_for_a_theme_and_is_not_blamed() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    sid = _add(ledger, 0, train_sharpe=1.2, train_fitness=0.5)
    api.checks["A0"] = [
        {"name": "LOW_SHARPE", "result": "FAIL"},
        *POOL_OK[1:3],
        {**POOL_OK[3], "result": "WARNING"},
    ]
    now = datetime(2026, 12, 30, tzinfo=UTC)
    assert gates.evaluate(api, ledger, CFG, now=now) == []  # type: ignore[arg-type]
    sim = _get(ledger, sid)
    assert sim.checks_pass is None
    assert gates.waiting(sim.gate_note) == (now, now + timedelta(days=7))
    with ledger.session() as s:
        h = s.get(HypothesisORM, sim.hypothesis_id)
        assert h is not None and "platform_failure" not in h.state
    api.checks["A0"] = [{"name": "LOW_SHARPE", "result": "FAIL"}, *POOL_OK[1:]]
    later = now + timedelta(days=7)
    assert gates.evaluate(api, ledger, CFG, now=later) == ["A0"]  # type: ignore[arg-type]


def test_an_already_submitted_alpha_is_recorded_not_sent_again() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    sid = _add(ledger, 0)
    gates.evaluate(api, ledger, CFG)  # type: ignore[arg-type]
    api.alphas["A0"] = {"stage": "OS", "dateSubmitted": "2026-12-06T00:02:27-05:00"}
    assert gates.approve(api, ledger, sid, CFG)  # type: ignore[arg-type]
    assert api.submitted == [] and _get(ledger, sid).review == Review.SUBMITTED
    assert ledger.events("already_submitted")


def test_the_old_larger_company_run_no_longer_holds_an_alpha() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    sid = _add(ledger, 0, gate_note=gates.ROBUST_PENDING + "7")
    assert gates.mark_train(api, ledger, CFG) == 1  # type: ignore[arg-type]
    assert _get(ledger, sid).train_pass
    with ledger.session() as s:
        assert len(list(s.query(SimulationORM))) == 1  # no extra simulation is queued


def test_reversed_idea_needs_its_reason_before_the_platform_check() -> None:
    ledger = Ledger("sqlite://")
    api = FakeAPI()
    sid = _add(ledger, 0)
    with ledger.session() as s:
        h = s.get(HypothesisORM, _get(ledger, sid).hypothesis_id)
        assert h is not None
        h.state = {"flipped": "unexplained"}
    assert gates.evaluate(api, ledger, CFG) == []  # type: ignore[arg-type]
    assert _get(ledger, sid).oos_pass and _get(ledger, sid).checks_pass is None
    asked: list[int] = []
    explain = lambda hid: not asked.append(hid)  # noqa: E731
    assert gates.evaluate(api, ledger, CFG, explain=explain) == ["A0"]  # type: ignore[arg-type]
    assert len(asked) == 1 and gates.REVERSED in _get(ledger, sid).gate_note
