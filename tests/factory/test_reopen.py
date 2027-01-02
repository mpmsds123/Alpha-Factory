import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from alpha_orchestrator.factory import reopen
from alpha_orchestrator.factory.ledger import Ledger
from alpha_orchestrator.factory.models import ExpressionORM, HypothesisORM, SimulationORM


def test_only_ideas_without_any_measured_or_real_failure_are_chosen(tmp_path: Path) -> None:
    path = tmp_path / "runs.db"
    ledger = Ledger.at(path)
    failed = "implementation_failed"
    cases: list[tuple[str, dict[str, object], list[tuple[str, str | None]], bool]] = [
        (failed, {}, [("FAILED", "CANCELLED | FAIL"), ("FAILED", "FAIL")], True),
        (failed, {}, [("FAILED", "CANCELLED | FAIL"), ("FAILED", "invalid input")], False),
        (failed, {}, [("FAILED", "FAIL"), ("DONE", None)], False),
        (failed, {"rerun": [1]}, [("FAILED", "FAIL")], False),  # had its second chance
        (failed, {}, [], False),
        ("idea_failed", {}, [("FAILED", "FAIL")], False),
    ]
    with ledger.session() as s:
        for n, (verdict, state, sims, _) in enumerate(cases):
            h = HypothesisORM(
                region="R1",
                dataset_id="d",
                status="CLOSED",
                verdict=verdict,
                state=state,
                closed_at=datetime(2027, 1, 2, tzinfo=UTC),
            )
            s.add(h)
            s.flush()
            for i, (status, error) in enumerate(sims):
                e = ExpressionORM(hypothesis_id=h.id, expression="x")
                s.add(e)
                s.flush()
                s.add(
                    SimulationORM(
                        expression_id=e.id,
                        hypothesis_id=h.id,
                        region="R1",
                        delay=1,
                        expression="x",
                        settings={},
                        fingerprint=f"{n}-{i}",
                        status=status,
                        error=error,
                    )
                )
    expected = [n + 1 for n, case in enumerate(cases) if case[3]]
    with ledger.session() as s:
        assert [h.id for h in reopen.candidates(s, datetime(2027, 1, 1, tzinfo=UTC))] == expected
        assert reopen.candidates(s, datetime(2027, 1, 3, tzinfo=UTC)) == []
        assert reopen.next_marked(s) is None
    copy = reopen.backup(path)
    with ledger.session() as s:
        assert (
            reopen.mark(s, datetime(2027, 1, 1, tzinfo=UTC)) == 1
            and reopen.next_marked(s) == expected[0]
        )
    con = sqlite3.connect(copy)  # the copy is from before the change, and complete
    assert con.execute("select count(*) from hypotheses").fetchone()[0] == len(cases)
    assert "reopen" not in con.execute("select state from hypotheses where id = 1").fetchone()[0]
    con.close()
