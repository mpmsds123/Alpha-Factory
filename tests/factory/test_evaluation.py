import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from typer.testing import CliRunner

from alpha_orchestrator.factory import cli
from alpha_orchestrator.factory import evaluation as ev
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.ledger import Ledger
from alpha_orchestrator.factory.models import DecisionORM
from tests.factory.fakes import OPERATORS, VOCAB

POOL = (8, 3)
BEFORE = datetime(2026, 12, 1, tzinfo=UTC)
AFTER = datetime(2026, 12, 20, tzinfo=UTC)


def _payload(direction: str = "higher value -> long", **limits: Any) -> dict[str, Any]:
    return {
        "hypothesis": {"field": "fa", "direction": direction},
        "fields": [{"id": "fa", "type": "MATRIX"}, {"id": "fb", "type": "MATRIX"}],
        "operators": OPERATORS,
        "limits": {"windows": [5, 21], "max_operators": 8, "max_fields": 3, **limits},
    }


# ---------- local checks ----------
@pytest.mark.parametrize(
    ("expression", "payload", "issue"),
    [
        ("order(w_avg(fa, 21))", _payload(), None),
        ("times(-1, order(fa))", _payload("higher value -> short"), None),
        ("order(fa)", _payload("higher value -> short"), "against the hypothesis direction"),
        ("order(fb)", _payload(), "does not use the hypothesis field"),
        ("w_avg(fa, 7)", _payload(), "window(s) [7]"),
        ("nosuch(fa)", _payload(), "unknown operator nosuch"),
        ("order(fz)", _payload(), "field fz is not allowed"),
        ("order(fa", _payload(), "does not parse"),
        ("order(fa)", _payload(must_exceed="more"), None),  # an old request: rule dropped
    ],
)
def test_static_issues(expression: str, payload: dict[str, Any], issue: str | None) -> None:
    issues = ev.static_issues(payload, expression, VOCAB, POOL)
    if issue is None:
        assert issues == []
    else:
        assert any(issue in i for i in issues), issues


# ---------- sample ----------
def _db(tmp_path: Path, rows: list[dict[str, Any]]) -> Path:
    path = tmp_path / "run.db"
    ledger = Ledger.at(path)
    with ledger.session() as s:
        for r in rows:
            s.add(DecisionORM(**r))
    ledger.engine.dispose()
    return path


def _row(step: str = "expression", **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "step": step,
        "prompt_version": ev.STEPS[step][0].version,
        "model": "deepseek-v4-pro",
        "created_at": BEFORE,
        "inputs": _payload(),
        "retrieved": {"records": ["H1"], "priors": []},
        "output": {
            "cites": ["H1"],
            "expressions": [{"expression": "order(fa)", "rationale": "x" * 10}],
        },
        "prompt_tokens": 1000,
        "completion_tokens": 100,
    }
    return base | kw


def test_sample_keeps_only_replayable_decisions_and_is_fixed(tmp_path: Path) -> None:
    rows = [_row() for _ in range(5)] + [
        _row(actor="program"),
        _row(ok=False),
        _row(prompt_version="expression.v0-old"),
        _row(created_at=AFTER),
        _row("diagnosis"),
    ]
    db = ev.ReadOnlyDB(_db(tmp_path, rows))
    assert ev.sample(db, "expression", ev.EvalPlan(per_step=10)) == [1, 2, 3, 4, 5]
    three = ev.sample(db, "expression", ev.EvalPlan(per_step=3))
    assert len(three) == 3 and three == ev.sample(db, "expression", ev.EvalPlan(per_step=3))
    assert three == sorted(three)
    assert ev.sample(db, "diagnosis", ev.EvalPlan()) == [10]


def test_run_database_is_read_only(tmp_path: Path) -> None:
    path = _db(tmp_path, [_row()])
    before = path.read_bytes()
    db = ev.ReadOnlyDB(path)
    with pytest.raises(OperationalError), db.session() as s:
        s.execute(text("DELETE FROM decisions"))
        s.commit()
    assert path.read_bytes() == before
    with pytest.raises(FileNotFoundError):
        ev.ReadOnlyDB(tmp_path / "missing.db")


# ---------- replay ----------
def _fake(replies: dict[str, list[str]]) -> Any:
    def complete(model: str, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        return replies[model].pop(0), 2000, 300

    return complete


GOOD = json.dumps(
    {
        "cites": ["H1"],
        "expressions": [
            {"expression": "order(fa)", "rationale": "ranks the field"},
            {"expression": "order(fb)", "rationale": "wrong field here"},
        ],
    }
)


def test_run_scores_logged_and_replayed_answers(tmp_path: Path) -> None:
    db = ev.ReadOnlyDB(_db(tmp_path, [_row(), _row(attempts=2)]))
    replies = {
        "deepseek-v4-pro": [GOOD, "not json", GOOD],  # 2nd decision: valid on the retry
        "deepseek-flash": ["{}", "{}", json.dumps({"cites": [], "expressions": []}), "x"],
    }
    outs = ev.run(
        db,
        Ledger("sqlite://"),
        FactoryConfig(),
        VOCAB,
        ev.EvalPlan(per_step=2),
        ["expression"],
        complete=_fake(replies),
    )
    by = {(o.model, o.decision_id): o for o in outs}
    logged = by[("logged (deepseek-v4-pro)", 1)]
    assert (logged.valid_first, logged.expressions_passing, logged.seconds) == (True, 1, 0.0)
    assert not by[("logged (deepseek-v4-pro)", 2)].valid_first
    pro1, pro2 = by[("deepseek-v4-pro", 1)], by[("deepseek-v4-pro", 2)]
    assert (pro1.valid_first, pro1.cited, pro1.expressions, pro1.expressions_passing) == (
        True,
        True,
        2,
        1,
    )
    assert (pro2.valid_first, pro2.valid) == (False, True)
    assert pro2.usd == pytest.approx(2 * (2000 * 1.32 + 300 * 3.96) / 1e6)
    flash = [o for o in outs if o.model == "deepseek-flash"]
    assert [o.valid for o in flash] == [False, False] and all(not o.cited for o in flash)
    rows = {r["model"]: r for r in ev.summary(outs)}
    assert rows["deepseek-v4-pro"]["expr_pass"].startswith("50%")
    assert rows["deepseek-flash"]["valid"].startswith("0%")


def test_run_stops_at_the_dollar_cap(tmp_path: Path) -> None:
    db = ev.ReadOnlyDB(_db(tmp_path, [_row() for _ in range(3)]))
    said: list[str] = []
    outs = ev.run(
        db,
        Ledger("sqlite://"),
        FactoryConfig(),
        VOCAB,
        ev.EvalPlan(per_step=3, usd_cap=0.003),  # below 2 calls at peak and off-peak prices
        ["expression"],
        complete=_fake({"deepseek-v4-pro": [GOOD] * 3}),
        progress=said.append,
    )
    assert len([o for o in outs if o.model == "deepseek-v4-pro"]) < 3
    assert said and said[-1].startswith("stopped")


# ---------- table ----------
def test_wilson_interval() -> None:
    lo, hi = ev.wilson(100, 200)
    assert (round(lo, 3), round(hi, 3)) == (0.431, 0.569)
    assert ev.wilson(0, 0) == (0.0, 0.0)
    assert ev.wilson(200, 200)[1] == pytest.approx(1.0)


def test_readme_section_is_added_then_replaced() -> None:
    readme = "# T\n\n## 4. Issues found\n\nx\n"
    once = ev.put_section(readme, "table 1")
    assert once.index("## LLM evaluation") < once.index("## 4. Issues found")
    twice = ev.put_section(once, "table 2")
    assert "table 2" in twice and "table 1" not in twice
    assert twice.count("## LLM evaluation") == 1
    assert "## LLM evaluation" in ev.put_section("# no anchor\n", "t")


# ---------- command ----------
def test_eval_command_logged_only(tmp_path: Path) -> None:
    db = _db(tmp_path, [_row(), _row("diagnosis", output={"cites": ["H1"], "label": "x"})])
    cfg = tmp_path / "factory.yaml"
    cfg.write_text(
        f"db_path: {db}\nreports_dir: {tmp_path / 'out'}\nprivate_dir: {tmp_path / 'p'}\n"
        f"llm: {{key_file: {tmp_path / 'nokey.json'}}}\n"
    )
    (tmp_path / "README.md").write_text("# R\n\n## 4. Issues found\n")
    runner = CliRunner()
    result = runner.invoke(cli.app, ["eval", "--logged-only", "--write", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "| expression | logged (deepseek-v4-pro) | 1 |" in result.output
    assert "## LLM evaluation" in (tmp_path / "README.md").read_text()
    assert list((tmp_path / "out").glob("eval-*.csv"))
    bad = runner.invoke(cli.app, ["eval", "--steps", "nope", "--config", str(cfg)])
    assert bad.exit_code == 2
    nokey = runner.invoke(cli.app, ["eval", "--config", str(cfg)])
    assert nokey.exit_code == 1 and "No LLM key" in nokey.output


def test_eval_command_keeps_readme_when_the_replay_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = _db(tmp_path, [_row()])
    cfg = tmp_path / "factory.yaml"
    key = tmp_path / "key.json"
    key.write_text('{"api_key": "k"}')
    cfg.write_text(
        f"db_path: {db}\nreports_dir: {tmp_path / 'out'}\nprivate_dir: {tmp_path / 'p'}\n"
        f"llm: {{key_file: {key}}}\n"
    )
    (tmp_path / "README.md").write_text("# R\n")

    def broke(self: Any, *args: Any) -> tuple[str, int, int]:
        raise RuntimeError("Insufficient Balance")

    monkeypatch.setattr(ev.LLMClient, "_provider", broke)
    result = CliRunner().invoke(cli.app, ["eval", "--write", "--config", str(cfg)])
    assert result.exit_code == 0, result.output
    assert "stopped" in result.output and "README not changed" in result.output
    assert (tmp_path / "README.md").read_text() == "# R\n"
