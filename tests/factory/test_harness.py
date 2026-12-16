import random
from dataclasses import replace
from datetime import date, timedelta
from typing import Any

from sqlalchemy import select

from alpha_orchestrator.factory import harness
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.models import ExpressionORM, HStatus, HypothesisORM, SimulationORM
from alpha_orchestrator.factory.scheduler import Simulator
from tests.factory.fakes import VOCAB
from tests.factory.platform import FakeAPI
from tests.factory.test_loop import STEP, _factory

START = date(2014, 1, 1)


def _series(seed: int, days: int = 3000, flat_tail: int = 0) -> dict[str, float]:
    rng = random.Random(seed)
    out = {
        (START + timedelta(days=i)).isoformat(): rng.gauss(0, 1) for i in range(days - flat_tail)
    }
    out.update(
        {(START + timedelta(days=i)).isoformat(): 0.0 for i in range(days - flat_tail, days)}
    )
    return out


# ---------- pieces ----------
def test_train_part_drops_the_test_years() -> None:
    pnl = _series(1)
    part = harness.train_part(pnl)
    assert max(part) < (date.fromisoformat(max(pnl)) - timedelta(days=700)).isoformat()
    assert len(part) > 2000
    assert harness.train_part({}) == {}


def test_dead_factor() -> None:
    assert harness.dead({}, 20)
    assert harness.dead(_series(1, flat_tail=30), 20)
    assert not harness.dead(_series(1), 20)


def test_reducer_variants_wrap_only_bare_vector_fields() -> None:
    out = harness.reducer_variants("minus(vf, red_avg(vf))", {"vf"}, ["red_avg", "red_max"])
    assert out == ["minus(red_avg(vf), red_avg(vf))", "minus(red_max(vf), red_avg(vf))"]
    assert harness.reducer_variants("order(px)", {"vf"}, ["red_avg"]) == ["order(px)"]
    assert harness.reducer_variants("order(vf)", {"vf"}, []) == ["order(vf)"]
    two = harness.reducer_variants("plus(vf, wf)", {"vf", "wf"}, ["red_avg", "red_max"])
    assert len(two) == 4 and "plus(red_max(vf), red_avg(wf))" in two


def test_expand_fills_templates_and_caps() -> None:
    kids = harness.expand(
        "order(a)", ("w_avg({x}, {w})", "gnorm({x}, {g})"), (5, 21), ["zone"], random.Random(0), 9
    )
    assert set(kids) == {"w_avg(order(a), 5)", "w_avg(order(a), 21)", "gnorm(order(a), zone)"}
    few = harness.expand("x", ("w_avg({x}, {w})",), (5, 21, 63), [], random.Random(0), 2)
    assert len(few) == 2


def test_prune_keeps_diverse_candidates_across_channels() -> None:
    base = _series(1)
    twin = {d: v * 1.01 for d, v in base.items()}  # correlation 1 with base
    other = _series(2)
    c = [
        harness.Candidate(1, "a", sharpe=2.0, fitness=1.0, margin=1.0, pnl=base),
        harness.Candidate(2, "b", sharpe=1.9, fitness=0.9, margin=0.9, pnl=twin),
        harness.Candidate(3, "c", sharpe=1.0, fitness=0.8, margin=2.0, pnl=other),
    ]
    kept = harness.prune(c, ((5, 0.85), (10, 0.80), (10**9, 0.75)))
    assert [k.sim_id for k in kept] == [1, 3]


def test_prune_limit_tightens_as_the_pool_fills() -> None:
    steps = ((1, 0.99), (10**9, 0.10))
    assert harness._limit(steps, 0) == 0.99
    assert harness._limit(steps, 5) == 0.10


# ---------- end to end ----------
class PnLAPI(FakeAPI):
    def daily_pnl(self, alpha_id: str) -> dict[str, float]:
        code = self.alphas[alpha_id]["regular"]["code"]
        return _series(sum(map(ord, code)))


def _run_sims(factory: Any, ledger: Any, api: Any) -> None:
    Simulator(api, ledger, factory.config, sleep=lambda _: None).run(500)


SEEDS = {
    "seeds": [
        {"expression": "order(sig_a)", "meaning": "a higher quantity predicts higher returns"},
        {"expression": "w_avg(sig_b, 21)", "meaning": "a smoothed second quantity predicts"},
        {"expression": "nosuch(sig_a)", "meaning": "uses an operator that does not exist"},
        {"expression": "w_chg(sig_a, 5)", "meaning": "a recent change in the quantity"},
    ],
    "cites": [],
    "no_relevant_record": True,
}


def test_seed_batch_screen_prune_and_expand() -> None:
    def score(e: str, st: dict[str, Any]) -> dict[str, Any]:
        if e.startswith("w_chg"):
            return {"sharpe": 0.3, "fitness": 0.2, "turnover": 0.3}  # fails the screen
        return {"sharpe": 1.5, "fitness": 1.0, "turnover": 0.2, "test_sharpe": 0.8}

    cfg = FactoryConfig()
    cfg.harness.enabled = True
    cfg.harness.children_per_survivor = 3
    STEP["seeds"] = "Write 'count' bare signals"
    try:
        factory, ledger, _, seen = _factory({"seeds": [SEEDS]}, score, cfg, api_cls=PnLAPI)
    finally:
        STEP.pop("seeds")
    factory.vocab = replace(VOCAB, harness_orders={1: ("w_avg({x}, {w})",)})
    api = factory.api
    hz = harness.Harness(factory)
    hid = hz.open_batch()
    assert hid is not None
    req = next(r for r in seen if "bare signals" in r["task"])
    assert set(req["input"]) == {"count", "fields", "operators", "windows"}
    assert set(req["input"]["fields"][0]) == {"id", "type", "description"}
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.status == HStatus.CLOSED and harness.is_harness(h)
        exprs = list(s.scalars(select(ExpressionORM).where(ExpressionORM.hypothesis_id == hid)))
        assert {e.expression for e in exprs if e.valid} == {
            "order(sig_a)",
            "w_avg(sig_b, 21)",
            "w_chg(sig_a, 5)",
        }
        assert any("unknown operator" in e.rejection for e in exprs if not e.valid)
    assert hz.open_count() == 1
    assert hz.advance(api) == {"screened": 0, "survivors": 0, "expanded": 0}  # still running
    _run_sims(factory, ledger, api)
    moved = hz.advance(api)
    assert moved["screened"] == 1 and moved["survivors"] == 2 and moved["expanded"] > 0
    with ledger.session() as s:
        h = s.get(HypothesisORM, hid)
        assert h is not None and h.state["done"] and len(h.state["survivors"]) == 2
        child = s.scalars(select(HypothesisORM).where(HypothesisORM.parent_id == hid)).one()
        assert child.state["order"] == 1 and not child.state["done"]
        kids = list(s.scalars(select(ExpressionORM).where(ExpressionORM.hypothesis_id == child.id)))
        assert all(k.expression.startswith("w_avg(") and k.parent_id for k in kids)
        queued = list(
            s.scalars(select(SimulationORM).where(SimulationORM.hypothesis_id == child.id))
        )
        assert len(queued) == len(kids) <= 6
    _run_sims(factory, ledger, api)
    hz.advance(api)
    assert hz.open_count() == 0  # order 2 has no template: the pipeline stops there


def test_loop_opens_nothing_new_while_the_harness_runs() -> None:
    cfg = FactoryConfig()
    cfg.harness.enabled = True
    factory, *_ = _factory({"hypothesis": [{}]}, lambda e, s: {}, cfg)
    assert factory.advance() == {"stepped": 0, "opened": 0}


def test_run_drives_the_harness_end_to_end() -> None:
    from alpha_orchestrator.factory import loop

    cfg = FactoryConfig()
    cfg.harness.enabled = True
    STEP["seeds"] = "Write 'count' bare signals"
    try:
        factory, ledger, api, _ = _factory(
            {"seeds": [SEEDS]},
            lambda e, st: {"sharpe": 1.5, "fitness": 1.0, "turnover": 0.2, "test_sharpe": 0.8},
            cfg,
            api_cls=PnLAPI,
        )
    finally:
        STEP.pop("seeds")
    report = loop.run(
        cfg,
        api,
        ledger,
        factory.llm,
        VOCAB,
        minutes=1,  # type: ignore[arg-type]
        rng=random.Random(0),
        meta=factory.meta,
        sleep=lambda _: None,
    )
    assert report.opened == 0 and report.simulations == 3  # 3 runnable seeds, no old loop
    with ledger.session() as s:
        batches = list(s.scalars(select(HypothesisORM).where(HypothesisORM.source == "harness")))
        assert len(batches) == 1 and batches[0].state["done"]
        assert len(batches[0].state["survivors"]) >= 1


def test_private_vocabulary_carries_the_harness_settings(tmp_path: Any) -> None:
    from alpha_orchestrator.factory.vocab import Vocabulary

    (tmp_path / "platform.yaml").write_text(
        "harness_ops: [Rank, ts_mean]\n"
        "harness_orders:\n  1: ['w_avg({x}, {w})']\n  2: ['gnorm({x}, zone)', 'order({x})']\n"
    )
    v = Vocabulary.load(tmp_path)
    assert v.harness_ops == {"rank", "ts_mean"}
    assert v.harness_orders == {1: ("w_avg({x}, {w})",), 2: ("gnorm({x}, zone)", "order({x})")}
