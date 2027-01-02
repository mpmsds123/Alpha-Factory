import json
import random
from collections.abc import Callable
from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import select

from alpha_orchestrator.factory import loop, reopen
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.ledger import Ledger
from alpha_orchestrator.factory.llm import LLMClient
from alpha_orchestrator.factory.models import (
    DecisionORM,
    ExpressionORM,
    HStatus,
    HypothesisORM,
    PriorORM,
    Review,
    SimulationORM,
    Verdict,
)
from alpha_orchestrator.factory.util import utc_now
from alpha_orchestrator.factory.validate import signature
from tests.factory.fakes import OPERATORS, VOCAB
from tests.factory.platform import FakeAPI

HYP = {
    "claim": "Stocks with a high value of this quantity are underpriced because investors "
    "ignore it, and the effect lasts about a month.",
    "direction": "higher_value_higher_return",
    "hypothesis_type": "level",
    "holding_days": 21,
    "turnover_band": "mid",
    "falsifier": "no positive train Sharpe at all",
    "cites": [],
    "no_relevant_record": True,
}
GOOD = {"sharpe": 1.8, "fitness": 1.2, "turnover": 0.2, "returns": 0.1, "test_sharpe": 1.1}
MID = {"sharpe": 1.2, "fitness": 0.7, "turnover": 0.2, "test_sharpe": 0.3}
LOW = {"sharpe": 0.3, "fitness": 0.1, "turnover": 0.2, "test_sharpe": 0.1}
NEG = {"sharpe": -1.4, "fitness": -0.5, "turnover": 0.2, "test_sharpe": -0.4}


def scripted(answers: dict[str, list[Any]]) -> tuple[Callable[..., Any], list[dict[str, Any]]]:
    """An LLM whose answer depends on the step; each answer may be a function of the
    request."""
    seen: list[dict[str, Any]] = []

    def complete(model: str, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        request = json.loads(user.split("\n\nYour previous answer")[0])
        task = request["task"]
        step = next(k for k in answers if k in task)
        seen.append({"step": step, **request})
        queue = answers[step]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if callable(answer):
            answer = answer(request)
        return json.dumps(answer), 500, 100

    return complete, seen


STEP = {
    "hypothesis": "testable economic hypothesis",
    "expression": "Write 1 to 3 expressions",
    "diagnosis": "Compare the round",
    "decision": "Choose the next step",
    "reason": "State the economic mechanism",
}


def _factory(
    answers: dict[str, list[Any]],
    score: Callable[[str, dict[str, Any]], dict[str, Any]],
    cfg: FactoryConfig | None = None,
    api_cls: type[FakeAPI] = FakeAPI,
) -> tuple[loop.Factory, Ledger, FakeAPI, list[dict[str, Any]]]:
    cfg = cfg or FactoryConfig()
    cfg.budget.min_batch_interval_s = 0
    ledger = Ledger("sqlite://")
    api = api_cls(score, OPERATORS)
    complete, seen = scripted({STEP[k]: v for k, v in answers.items()})
    llm = LLMClient(cfg, ledger, complete)
    meta = loop.Meta(
        operators=set(OPERATORS),
        definitions=dict(OPERATORS),
        signatures={k: s for k, d in OPERATORS.items() if (s := signature(d))},
        options=api.simulation_options(),
    )
    from alpha_orchestrator.factory import catalog

    catalog.refresh(api, ledger, cfg, VOCAB)  # type: ignore[arg-type]
    factory = loop.Factory(api, ledger, cfg, llm, VOCAB, meta, random.Random(1))  # type: ignore[arg-type]
    return factory, ledger, api, seen


def _expr(*items: str) -> dict[str, Any]:
    return {
        "expressions": [{"expression": x, "rationale": "tests the claim directly"} for x in items],
        "cites": [],
    }


def _field(req: dict[str, Any]) -> str:
    return str(req["input"]["hypothesis"]["field"])


def _fits_slot(req: dict[str, Any]) -> dict[str, Any]:
    return _expr(f"order({_field(req)})")


def _drain(factory: loop.Factory, ledger: Ledger, api: FakeAPI, rounds: int = 6) -> None:
    from alpha_orchestrator.factory import gates
    from alpha_orchestrator.factory.scheduler import Simulator

    sim = Simulator(api, ledger, factory.config, sleep=lambda _: None)  # type: ignore[arg-type]
    for _ in range(rounds):
        sim.run(100)
        gates.evaluate(api, ledger, factory.config, explain=factory.explain)  # type: ignore[arg-type]
        factory.settle()
        with ledger.session() as s:
            open_ids = list(
                s.scalars(select(HypothesisORM.id).where(HypothesisORM.status == HStatus.OPEN))
            )
        for hid in open_ids:
            if factory._pending(hid) == 0:
                factory.step(hid)


def test_hypothesis_to_review_with_lineage_and_logged_retrieval() -> None:
    def score(e: str, st: dict[str, Any]) -> dict[str, Any]:
        if "w_avg" in e and ", 21)" in e:
            return GOOD
        return MID if "w_avg" in e else LOW

    answers = {
        "hypothesis": [HYP],
        "expression": [lambda r: _expr(f"w_avg({_field(r)}, 5)", f"order({_field(r)})")],
        "diagnosis": [{"label": "idea_supported", "reason": "the predicted sign shows up clearly"}],
        "decision": [
            lambda r: {
                "action": "mutate",
                "reason": "a monthly window fits the holding period",
                "lesson": "monthly windows fit monthly claims",
                "mutations": [
                    {
                        "parent": r["input"]["parents"][0]["expression_id"],
                        "change": "window",
                        "expression": r["input"]["parents"][0]["expression"].replace("5)", "21)"),
                        "reason": "match the 21-day holding period",
                    }
                ],
            }
        ],
    }
    factory, ledger, api, seen = _factory(answers, score)
    with ledger.session() as s:
        s.add(
            HypothesisORM(
                region="R1",
                dataset_id="other",
                category="cat",
                field_type="MATRIX",
                hypothesis_type="level",
                status=HStatus.CLOSED,
                verdict=Verdict.IDEA_FAILED,
                source="v7",
            )
        )
    hid = factory.open_new()
    assert hid is not None
    _drain(factory, ledger, api)
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None
        assert (h.status, h.verdict, h.sims_used, h.round) == (HStatus.CLOSED, Verdict.PASSED, 3, 2)
        assert h.tags["hypothesis_type"] == "level" and h.direction == 1
        child = s.scalar(select(ExpressionORM).where(ExpressionORM.parent_id.is_not(None)))
        assert child is not None and child.mutation == "window" and child.round == 2
        stored = s.scalar(select(SimulationORM).where(SimulationORM.review == Review.PENDING))
        assert stored is not None and stored.expression_id == child.id
        steps = [d.step for d in loop.decisions_of(s, hid)]
        assert steps == ["hypothesis", "expression", "decision"]  # no diagnosis call
        first = loop.decisions_of(s, hid)[0]
        assert first.retrieved["records"] == ["H1"] and first.flags == ["uncited"]
    assert all("test_sharpe" not in json.dumps(r) for r in seen)
    assert seen[0]["input"]["field"]["id"] in ("sig_a", "sig_b")
    assert "red_" in seen[1]["input"]["limits"]["vector_fields"]


def test_round_one_below_gate_is_closed_by_the_program() -> None:
    answers = {
        "hypothesis": [HYP],
        "expression": [lambda r: _expr(f"order({_field(r)})")],
        "diagnosis": [{"label": "idea_failed", "reason": "no signal in either direction at all"}],
        "decision": [{"action": "drop", "reason": "x" * 10, "lesson": "y" * 10}],
    }
    factory, ledger, api, seen = _factory(answers, lambda e, st: LOW)
    with ledger.session() as s:
        p = PriorORM(claim="c", source_type="official", a=3.0, b=2.0)
        s.add(p)
    hid = factory.open_new()
    assert hid is not None
    with ledger.session() as s:  # the idea cited the prior: it loses confidence on failure
        loop.decisions_of(s, hid)[0].cited = ["P1"]
    _drain(factory, ledger, api)
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and (h.verdict, h.sims_used) == (Verdict.IDEA_FAILED, 1)
        last = loop.decisions_of(s, hid)[-1]
        assert (last.actor, last.output["action"]) == ("program", "drop")
        prior = s.get(PriorORM, 1)
        assert prior is not None and prior.b == 3.0
    assert not any(r["step"] == STEP["decision"] for r in seen)


def test_child_must_make_the_change_it_declares() -> None:
    answers = {
        "hypothesis": [HYP],
        "expression": [lambda r: _expr(f"w_avg({_field(r)}, 5)")],
        "diagnosis": [{"label": "idea_supported", "reason": "the predicted sign shows up"}],
        "decision": [
            lambda r: {
                "action": "mutate",
                "reason": "try a different window",
                "lesson": "declared changes are checked",
                "mutations": [
                    {
                        "parent": r["input"]["parents"][0]["expression_id"],
                        "change": "window",
                        "expression": r["input"]["parents"][0]["expression"].replace(
                            "w_avg", "w_chg"
                        ),
                        "reason": "says window, changes operator",
                    }
                ],
            }
        ],
    }
    factory, ledger, api, _ = _factory(answers, lambda e, st: MID)
    hid = factory.open_new()
    _drain(factory, ledger, api)
    with ledger.session() as s:
        bad = s.scalar(select(ExpressionORM).where(ExpressionORM.parent_id.is_not(None)))
        assert bad is not None and not bad.valid
        assert "declared a window change but made a operator change" in bad.rejection
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.status == HStatus.CLOSED and h.reason == "no valid child"


REASON = {
    "claim": "Heavy use of this quantity marks crowded stocks, which later fall back in price.",
    "falsifier": "no relation in later years",
    "cites": [],
}


def _mirror(e: str, st: dict[str, Any]) -> dict[str, Any]:
    """A relation that is stable in the direction opposite to the claim."""
    return GOOD if "times(-1" in e else {**GOOD, "sharpe": -1.8, "test_sharpe": -1.1}


def _simple(**more: Any) -> dict[str, list[Any]]:
    return {
        "hypothesis": [HYP],
        "expression": [lambda r: _expr(f"order({_field(r)})")],
        **more,
    }


def test_stable_reversed_idea_is_flipped_then_explained() -> None:
    factory, ledger, api, seen = _factory(_simple(reason=[REASON]), _mirror)
    hid = factory.open_new()
    _drain(factory, ledger, api)
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and (h.verdict, h.direction, h.sims_used) == (Verdict.PASSED, -1, 2)
        assert h.claim == REASON["claim"] and h.state["first_claim"] == HYP["claim"]
        child = s.scalar(select(ExpressionORM).where(ExpressionORM.mutation == "flip"))
        assert child is not None and child.expression.startswith("times(-1")
        stored = s.scalar(select(SimulationORM).where(SimulationORM.review == Review.PENDING))
        assert stored is not None and "reversed" in stored.gate_note
    assert [r["step"] for r in seen].count(STEP["reason"]) == 1
    assert "test_sharpe" not in json.dumps(seen[-1]["input"])


def test_a_reversed_idea_that_fails_later_years_gets_no_reason() -> None:
    factory, ledger, api, seen = _factory(
        _simple(reason=[REASON]), lambda e, st: {**_mirror(e, st), "test_sharpe": 0.1}
    )
    hid = factory.open_new()
    _drain(factory, ledger, api)
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.verdict == Verdict.IDEA_FAILED
    assert STEP["reason"] not in [r["step"] for r in seen]


@pytest.mark.parametrize(
    ("test_sharpe", "verdict", "a", "b"),
    [(1.1, Verdict.PASSED, 4.0, 2.0), (0.1, Verdict.IDEA_FAILED, 3.0, 3.0)],
)
def test_success_is_decided_by_the_held_out_years(
    test_sharpe: float, verdict: str, a: float, b: float
) -> None:
    factory, ledger, api, _ = _factory(
        _simple(), lambda e, st: {**GOOD, "test_sharpe": test_sharpe}
    )
    with ledger.session() as s:
        s.add(PriorORM(claim="c", source_type="official", a=3.0, b=2.0))
    hid = factory.open_new()
    assert hid is not None
    with ledger.session() as s:
        loop.decisions_of(s, hid)[0].cited = ["P1"]
    _drain(factory, ledger, api)
    with ledger.session() as s:
        h, p = s.get(HypothesisORM, hid), s.get(PriorORM, 1)
        assert h is not None and p is not None
        assert (h.verdict, p.a, p.b) == (verdict, a, b)


def test_pool_alpha_goes_on_while_its_idea_is_still_improved() -> None:
    wrap = lambda r: {  # noqa: E731
        "action": "mutate",
        "reason": "compare within the zone",
        "lesson": "peers matter for this field",
        "mutations": [
            {
                "parent": r["input"]["parents"][0]["expression_id"],
                "change": "operator",
                "expression": f"gnorm({r['input']['parents'][0]['expression']}, zone)",
                "reason": "one more layer around the same signal",
            }
        ],
    }
    middle = {**MID, "test_sharpe": 0.7}
    factory, ledger, api, seen = _factory(
        _simple(decision=[wrap]), lambda e, st: GOOD if "gnorm" in e else middle
    )
    hid = factory.open_new()
    _drain(factory, ledger, api, rounds=1)
    with ledger.session() as s:
        first = s.scalar(select(SimulationORM).where(SimulationORM.train_sharpe == 1.2))
        assert first is not None and first.oos_pass  # already sent on by the pool route
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.status == HStatus.OPEN and h.sims_used == 2
    _drain(factory, ledger, api)
    with ledger.session() as s:
        best = s.scalar(select(SimulationORM).where(SimulationORM.train_sharpe == 1.8))
        assert best is not None and best.review == Review.PENDING
    request = next(r for r in seen if r["step"] == STEP["decision"])["input"]
    assert request["required_fix"]["change"] == "operator"  # no window here: that item is skipped
    assert request["language_notes"] and request["operators"]


def test_a_strong_total_from_a_few_years_is_dropped() -> None:
    factory, ledger, api, seen = _factory(_simple(), lambda e, st: MID)
    api.years["A0"] = [9.0, 8.0, 7.0, 0.0, -0.1, -0.1, -0.1, -0.1]
    hid = factory.open_new()
    _drain(factory, ledger, api)
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.verdict == Verdict.IDEA_FAILED
        assert "positive years" in h.reason and h.sims_used == 1
    assert [r["step"] for r in seen] == [STEP["hypothesis"], STEP["expression"]]


@pytest.mark.parametrize(("sharpe", "tests"), [(2.9, 2), (0.9, 1)])
def test_fast_expression_is_smoothed_only_from_sharpe_one(sharpe: float, tests: int) -> None:
    def score(e: str, st: dict[str, Any]) -> dict[str, Any]:
        return GOOD if st["decay"] else {**GOOD, "sharpe": sharpe, "turnover": 1.7}

    factory, ledger, api, _ = _factory(_simple(), score)
    hid = factory.open_new()
    _drain(factory, ledger, api)
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.sims_used == tests


def test_a_lost_result_is_tested_once_more() -> None:
    from alpha_orchestrator.factory.models import SimStatus

    factory, ledger, _, _ = _factory(_simple(), lambda e, st: LOW)
    hid = factory.open_new()
    assert hid is not None
    for expected in (1, 0):  # the second loss ends it
        with ledger.session() as s:
            sim = s.scalar(select(SimulationORM))
            assert sim is not None
            sim.status, sim.error = SimStatus.FAILED, "result lost: progress URL expired (404)"
        factory.step(hid)
        assert factory._pending(hid) == expected
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.verdict == Verdict.IMPLEMENTATION_FAILED


def test_invalid_expressions_are_rejected_and_a_wrong_sign_is_turned() -> None:
    answers = {
        "hypothesis": [HYP],
        "expression": [lambda r: _expr(f"flipit({_field(r)})", "nosuch(sig_a)", "order(zz)")],
    }
    factory, ledger, _, seen = _factory(answers, lambda e, st: MID)
    factory.open_new()
    with ledger.session() as s:
        rows = list(s.scalars(select(ExpressionORM)))
        turned = [e.expression for e in rows if e.valid]
        reasons = [e.rejection for e in rows]
    assert len(turned) == 1 and turned[0].startswith("times(-1, flipit(")
    assert any("unknown operator" in r for r in reasons)
    assert any("not allowed" in r for r in reasons)
    second = [r for r in seen if r["step"] == STEP["expression"]][1]
    assert second["input"]["rejected_before"]
    assert "direction" not in second["input"]["limits"]  # long hypothesis: no rule


def test_operator_notes_arrive_whole_with_the_missing_ones_named() -> None:
    import dataclasses

    vocab = dataclasses.replace(VOCAB, language_notes="order(x) ranks. " * 1000 + "gone_op(x) end")
    factory, _, _, _ = _factory(_simple(), lambda e, st: LOW)
    whole = loop.Factory(
        factory.api, factory.ledger, factory.config, factory.llm, vocab, factory.meta
    )
    assert whole._language["language_notes"].endswith("gone_op(x) end")
    assert whole._language["not_available"]["names"] == ["gone_op"]


def test_short_hypothesis_is_told_how_to_negate() -> None:
    answers = {
        "hypothesis": [{**HYP, "direction": "higher_value_lower_return"}],
        "expression": [lambda r: _expr(f"times(-1, order({_field(r)}))")],
    }
    factory, _, _, seen = _factory(answers, lambda e, st: MID)
    factory.open_new()
    limits = next(r for r in seen if r["step"] == STEP["expression"])["input"]["limits"]
    assert "times(-1, <expression>)" in limits["direction"]


def test_run_end_to_end_stops_when_nothing_is_left() -> None:
    answers = {
        "hypothesis": [HYP],
        "expression": [_fits_slot],
        "diagnosis": [{"label": "idea_failed", "reason": "no signal in either direction at all"}],
        "decision": [{"action": "drop", "reason": "x" * 10, "lesson": "y" * 10}],
    }
    factory, ledger, api, _ = _factory(answers, lambda e, st: LOW)
    progress: list[str] = []
    report = loop.run(
        factory.config,
        api,
        ledger,
        factory.llm,
        VOCAB,
        minutes=1,  # type: ignore[arg-type]
        rng=random.Random(0),
        meta=factory.meta,
        sleep=lambda _: None,
        on_progress=progress.append,
    )
    # the slots take turns
    assert report.opened == 2 and report.stopped_because == "nothing left to do"
    assert progress and report.simulations == 2
    with ledger.session() as s:
        assert sorted(h.state["slot"] for h in s.scalars(select(HypothesisORM))) == [
            "pool",
            "single_dataset",
        ]
    with ledger.session() as s:
        assert len(list(s.scalars(select(DecisionORM)))) >= 6


def test_cost_guard_blocks_new_hypotheses() -> None:
    factory, ledger, _, _ = _factory({"hypothesis": [HYP]}, lambda e, st: LOW)
    factory.may_open = lambda: "too expensive"
    assert factory.advance() == {"stepped": 0, "opened": 0, "guard": 1}
    assert ledger.events("open_blocked")[0]["reason"] == "too expensive"


def test_cancelled_simulations_are_run_once_more_then_closed() -> None:
    factory, ledger, _, _ = _factory(_simple(), lambda e, st: LOW)
    hid = factory.open_new()
    assert hid is not None
    for expected in (1, 0):
        with ledger.session() as s:
            sim = s.scalar(select(SimulationORM))
            assert sim is not None
            sim.status, sim.error = "FAILED", "CANCELLED"
        factory.step(hid)
        assert factory._pending(hid) == expected


def test_run_waits_out_an_outage_and_closes_no_idea_unmeasured() -> None:
    factory, ledger, api, _ = _factory(_simple(), lambda e, st: LOW)
    api.down_for = 6
    pauses: list[float] = []
    report = loop.run(
        factory.config,
        api,
        ledger,
        factory.llm,
        VOCAB,
        minutes=600,
        rng=random.Random(0),
        meta=factory.meta,
        sleep=pauses.append,
    )
    assert pauses.count(loop.OUTAGE_PAUSE_S) >= 1
    assert report.stopped_because == "nothing left to do"
    with ledger.session() as s:
        ideas = list(s.scalars(select(HypothesisORM)))
        assert ideas and all(h.verdict == Verdict.IDEA_FAILED for h in ideas)
        assert all(x.status == "DONE" for x in s.scalars(select(SimulationORM)))


def test_marked_ideas_are_reopened_before_new_ones_without_the_llm() -> None:
    factory, ledger, _, seen = _factory(_simple(), lambda e, st: LOW)
    hid = factory.open_new()
    assert hid is not None
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        sim = s.scalar(select(SimulationORM))
        assert h is not None and sim is not None
        h.status, h.verdict = HStatus.CLOSED, Verdict.IMPLEMENTATION_FAILED
        h.reason = "every simulation failed"
        sim.status, sim.error = "FAILED", "CANCELLED | FAIL"
        h.closed_at = utc_now()
        s.flush()
        assert reopen.mark(s, utc_now() - timedelta(days=1)) == 1
        assert reopen.mark(s, utc_now() - timedelta(days=1)) == 0  # in line already
    asked = len(seen)
    assert factory._reopen_next() and not factory._reopen_next()
    assert len(seen) == asked and factory._pending(hid) == 1
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.status == HStatus.OPEN and h.verdict == "" and not h.closed_at
