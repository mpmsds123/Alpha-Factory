import json
import sqlite3
from collections import Counter
from datetime import date
from pathlib import Path

import pytest

from alpha_orchestrator.factory import weekly
from alpha_orchestrator.factory import weekly_sections as ws
from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.ledger import Ledger


def _pnl(values: list[float]) -> dict[str, float]:
    return {f"2020-{1 + i // 28:02d}-{1 + i % 28:02d}": v for i, v in enumerate(values)}


def test_weeks_run_monday_to_sunday_and_the_last_may_be_partial() -> None:
    assert ws.weeks(date(2026, 11, 18), date(2026, 11, 25)) == [
        (date(2026, 11, 16), date(2026, 11, 22)),
        (date(2026, 11, 23), date(2026, 11, 25)),
    ]


def test_put_block_replaces_only_an_existing_block() -> None:
    text = "a\n<!-- x:start -->\nold\n<!-- x:end -->\nb\n"
    assert ws.put_block(text, "x", "new") == "a\n<!-- x:start -->\nnew\n<!-- x:end -->\nb\n"
    assert ws.put_block(text, "y", "new") == text


def test_portfolio_sharpe_sums_daily_values() -> None:
    up = _pnl([1.0, 3.0] * 50)
    assert ws.portfolio_sharpe([up]) == pytest.approx(ws.portfolio_sharpe([up, up]))
    assert ws.portfolio_sharpe([up, _pnl([-1.0, -3.0] * 50)]) is None  # no variance
    assert ws.portfolio_sharpe([]) is None
    assert ws.portfolio_sharpe([_pnl([1.0, 2.0])]) is None  # too short


def test_submissions_come_from_the_store_and_the_automatic_record(tmp_path: Path) -> None:
    db = tmp_path / ws.STORE_NAME
    assert ws.submissions(db) == {}
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE platform_alphas (id TEXT, submitted TEXT)")
    con.execute("CREATE TABLE kv (key TEXT, value TEXT)")
    con.execute("INSERT INTO platform_alphas VALUES ('a', '2026-11-02T10:00:00-05:00'), ('b', '')")
    auto = [
        {"t": "2026-11-27 11:00:00", "alpha_id": "c", "ok": True},
        {"t": "2026-11-27 12:00:00", "alpha_id": "d", "ok": False},
    ]
    con.execute("INSERT INTO kv VALUES ('auto_submits', ?)", (json.dumps(auto),))
    con.commit()
    con.close()
    assert ws.submissions(db) == {"a": "2026-11-02", "c": "2026-11-27"}


def test_status_needs_a_recorded_fix_and_a_quiet_log() -> None:
    fixed = ws.Issue(title="t", found="2026-11-20", kind="k", fixed="2026-11-21", fix="#1")
    assert ws.status(fixed, Counter({"2026-11-20": 3}), {}) == (False, "fixed 2026-11-21 (#1)")
    is_open, text = ws.status(fixed, Counter({"2026-11-22": 2}), {})
    assert is_open and "back after" in text and "2 events" in text
    assert ws.status(ws.Issue(title="t", found="2026-11-20"), Counter(), {}) == (True, "open")
    until = ws.Issue(title="t", found="2026-11-20", until_stage="platform_pass")
    assert ws.status(until, Counter(), {"platform_pass": 0})[0]
    assert ws.status(until, Counter(), {"platform_pass": 1}) == (False, "fixed")


def test_direction_lists_open_issues_first_then_standing() -> None:
    issues = [
        ws.Issue(title="one", found="2026-11-01", next="do one"),
        ws.Issue(title="two", found="2026-11-01", fixed="2026-11-02", next="do two"),
    ]
    table, direction = ws.issues_and_direction(
        issues, ["later", "x", "y"], [Counter(), Counter()], {}, date(2026, 11, 29)
    )
    assert "| one |" in table and "two" not in table  # fixed long ago
    assert direction == "1. do one\n2. later\n3. x"
    assert ws.issues_and_direction([], [], [], {}, date(2026, 11, 29)) == ("No open issues.", "")


def test_report_writes_every_block(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text('version = "1.2"\n')
    (tmp_path / ws.ISSUES_FILE).write_text(
        "issues:\n  - {title: blocked, found: 2026-11-28, kind: open_blocked, next: unblock}\n"
        "standing: [tidy]\n"
    )
    readme = tmp_path / "README.md"
    readme.write_text(
        "".join(
            f"<!-- {n}:start -->\n<!-- {n}:end -->\n"
            for n in ("version", "performance", "issues", "direction")
        )
    )
    ledger = Ledger.at(tmp_path / "f.db")
    ledger.log("open_blocked", reason="above")
    config = FactoryConfig()
    config.scanner_runs = ""
    blocks, _ = weekly.report(ledger, config, tmp_path)
    assert weekly.write_readme(readme, blocks)
    assert not weekly.write_readme(readme, blocks)
    text = readme.read_text()
    assert "Version 1.2" in text and "1 events" in text
    assert "1. unblock" in text and "Portfolio Sharpe" in text
    assert weekly.report(ledger, config, tmp_path, date(2026, 11, 29))[1].startswith("- Ran.")
