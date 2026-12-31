from typing import Any

from alpha_orchestrator.factory import relabel
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.ledger import Ledger
from alpha_orchestrator.factory.models import (
    DecisionORM,
    ExpressionORM,
    HypothesisORM,
    PriorORM,
    SimulationORM,
)


def test_past_ideas_get_the_verdict_of_the_current_rules() -> None:
    ledger = Ledger("sqlite://")
    cases: list[tuple[str, dict[str, Any], str]] = [
        ("supported", {"train_sharpe": 1.3, "test_sharpe": 0.1}, "idea_failed"),
        ("supported", {"train_sharpe": 1.3, "test_sharpe": 0.8}, "passed"),
        ("supported", {"train_sharpe": 1.3, "train_turnover": 1.5}, "supported"),
        ("supported", {"train_sharpe": 0.6, "test_sharpe": 2.0}, "idea_failed"),
        ("idea_failed", {"train_sharpe": 3.5, "test_sharpe": 1.4}, "passed"),
        ("invalid", {"train_sharpe": 1.3, "test_sharpe": 0.8}, "invalid"),
    ]
    with ledger.session() as s:
        s.add(PriorORM(claim="c", source_type="official", a=9.0, b=2.0))
        for n, (old, numbers, _) in enumerate(cases):
            h = HypothesisORM(region="R1", dataset_id="d", status="CLOSED", verdict=old)
            s.add(h)
            s.flush()
            e = ExpressionORM(hypothesis_id=h.id, expression="x")
            s.add(e)
            s.add(DecisionORM(hypothesis_id=h.id, step="hypothesis", cited=["P1"]))
            s.flush()
            values = {"train_fitness": 0.5, "train_turnover": 0.2, **numbers}
            s.add(
                SimulationORM(
                    expression_id=e.id,
                    hypothesis_id=h.id,
                    region="R1",
                    delay=1,
                    settings={},
                    fingerprint=str(n),
                    status="DONE",
                    **values,
                )
            )
    with ledger.session() as s:
        moved = relabel.relabel(s, FactoryConfig())
        assert sum(moved.values()) == 4
    with ledger.session() as s:
        got = [h.verdict for h in s.query(HypothesisORM).order_by(HypothesisORM.id)]
        assert got == [new for _, _, new in cases]
        p = s.get(PriorORM, 1)
        assert p is not None and (p.a, p.b) == (5.0, 4.0)  # seed 3, 2; two passed, two failed
