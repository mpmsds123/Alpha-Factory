"""The weekly README blocks besides the stage table: version, week-by-week results, issues
and direction. Everything is recomputed from the database, the event log, the scanner's
store (submission dates) and `weekly_issues.yaml`; nothing is remembered between runs.

An issue's status is decided by evidence: it is "fixed" only when the file records a fix and
the event log shows no occurrence after it. Counts and rates only, safe for the public README.
"""

import json
import math
import re
import sqlite3
import statistics
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy import select

from alpha_orchestrator.factory.config import FactoryConfig
from alpha_orchestrator.factory.ledger import Ledger
from alpha_orchestrator.factory.models import Review, SimulationORM
from alpha_orchestrator.factory.report import _day

ISSUES_FILE = "weekly_issues.yaml"
STORE_NAME = "扫描器.sqlite"
SHARPE_YEARS = 4
DIRECTION_MAX = 3


# ---------- README blocks ----------
def put_block(readme: str, name: str, body: str) -> str:
    """Replace the text between the markers of `name`; a README without them is unchanged."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    if start not in readme or end not in readme:
        return readme
    head, rest = readme.split(start, 1)
    return f"{head}{start}\n{body}\n{end}{rest.split(end, 1)[1]}"


# ---------- weeks ----------
def week_end(day: date) -> date:
    """The Sunday that ends this day's Monday-to-Sunday week."""
    return day + timedelta(days=6 - day.weekday())


def weeks(first: date, today: date) -> list[tuple[date, date]]:
    """(Monday, last day) of every week from the one holding `first`; the last may be partial."""
    out = []
    end = week_end(first)
    while end - timedelta(days=6) <= today:
        out.append((end - timedelta(days=6), min(end, today)))
        end += timedelta(days=7)
    return out


# ---------- submissions and the portfolio ----------
def submissions(store: Path) -> dict[str, str]:
    """{alpha id: submission day} for the whole account, from the scanner's store."""
    if not store.is_file():
        return {}
    out: dict[str, str] = {}
    with closing(sqlite3.connect(f"file:{store}?mode=ro", uri=True)) as con:
        for alpha, when in con.execute(
            "SELECT id, submitted FROM platform_alphas WHERE submitted IS NOT NULL"
        ):
            if when:
                out[str(alpha)] = str(when)[:10]
        row = con.execute("SELECT value FROM kv WHERE key = 'auto_submits'").fetchone()
        for r in json.loads(row[0]) if row else []:
            if r.get("ok"):
                out[str(r["alpha_id"])] = str(r["t"])[:10]
    return out


def portfolio_sharpe(daily: Iterable[dict[str, float]]) -> float | None:
    """Annualized Sharpe of the equal-weight sum of daily PnL over the last SHARPE_YEARS."""
    series = [s for s in daily if s]
    if not series:
        return None
    last = date.fromisoformat(max(max(s) for s in series)[:10])
    start = (last - timedelta(days=365 * SHARPE_YEARS)).isoformat()
    total: dict[str, float] = defaultdict(float)
    for s in series:
        for day, value in s.items():
            if day[:10] >= start:
                total[day[:10]] += value
    values = list(total.values())
    if len(values) < 60:
        return None
    sd = statistics.stdev(values)
    return statistics.mean(values) / sd * math.sqrt(252) if sd > 0 else None


def load_pnl(cache: Path, alphas: Iterable[str]) -> dict[str, dict[str, float]]:
    """Daily PnL of the alphas that are in the local cache (the cache holds daily values)."""
    out = {}
    for a in alphas:
        path = cache / f"{a}.json"
        if path.is_file():
            out[a] = json.loads(path.read_text(encoding="utf-8"))
    return out


def factory_submissions(ledger: Ledger, config: FactoryConfig) -> Counter[str]:
    """Factory alphas submitted, per quota day of their simulation."""
    with ledger.session() as s:
        rows = s.scalars(
            select(SimulationORM.created_at).where(SimulationORM.review == Review.SUBMITTED)
        ).all()
    return Counter(_day(t, config) for t in rows)


def _sum(rows: list[dict[str, Any]], key: str, first: date, last: date) -> int:
    lo, hi = first.isoformat(), last.isoformat()
    return int(sum(r[key] for r in rows if lo <= r["day"] <= hi))


def performance(
    ledger: Ledger, config: FactoryConfig, rows: list[dict[str, Any]], today: date
) -> str:
    """The week-by-week table, newest week first."""
    own = factory_submissions(ledger, config)
    store = Path(config.scanner_runs).expanduser() / STORE_NAME if config.scanner_runs else None
    account = submissions(store) if store else {}
    pnl = load_pnl(Path(config.checks.pnl_cache).expanduser(), account)
    missing = len(account) - len(pnl)
    first = date.fromisoformat(rows[0]["day"]) if rows else today
    lines = [
        "| Week (Mon–Sun) | Backtests | Held-out passes | Passing alphas | Factory submissions "
        "| Account submissions | Portfolio Sharpe |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lo, hi in reversed(weeks(first, today)):
        a, b = lo.isoformat(), hi.isoformat()
        sharpe = portfolio_sharpe(pnl[i] for i, d in account.items() if d <= b and i in pnl)
        partial = "" if hi == week_end(hi) else " (so far)"
        in_week = sum(1 for d in account.values() if a <= d <= b)
        cells = [
            f"{a} to {b}{partial}",
            f"{_sum(rows, 'simulations_done', lo, hi):,}",
            f"{_sum(rows, 'oos_pass', lo, hi):,}",
            f"{_sum(rows, 'platform_pass', lo, hi):,}",
            f"{sum(n for d, n in own.items() if a <= d <= b):,}",
            f"{in_week:,}" if account else "–",
            "–" if sharpe is None else f"{sharpe:.2f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    note = (
        f"Portfolio Sharpe: equal-weight sum of the daily PnL of every alpha the account had "
        f"submitted by the end of that week ({len(account)} now), last {SHARPE_YEARS} simulated "
        "years. It is in-sample, and includes alphas from the sibling scanner."
    )
    if missing:
        note += f" {missing} submitted alphas have no local PnL and are left out."
    return "\n".join([*lines, "", note])


# ---------- issues and direction ----------
@dataclass(frozen=True)
class Issue:
    title: str
    found: str
    kind: str = ""  # event kind to count; empty = not visible in the event log
    match: str = ""  # regex the event line must also contain
    unit: str = "events"
    until_stage: str = ""  # open until this stage count is above zero
    fixed: str = ""
    fix: str = ""
    next: str = ""  # the improvement listed under Direction while the issue is open


def load_issues(path: Path) -> tuple[list[Issue], list[str]]:
    """(issues, standing improvements) from the tracked file; empty when it is missing."""
    if not path.is_file():
        return [], []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    issues = [Issue(**{k: str(v) for k, v in i.items()}) for i in raw.get("issues") or []]
    return issues, [str(x) for x in raw.get("standing") or []]


def count_events(ledger: Ledger, issues: list[Issue], config: FactoryConfig) -> list[Counter[str]]:
    """For each issue, its occurrences in the event log per quota day."""
    counts: list[Counter[str]] = [Counter() for _ in issues]
    patterns = [re.compile(i.match) for i in issues]
    for event in ledger.events():
        line = json.dumps(event, ensure_ascii=False)
        for n, issue in enumerate(issues):
            if issue.kind and event.get("kind") == issue.kind and patterns[n].search(line):
                counts[n][_day(datetime.fromisoformat(event["at"]), config)] += 1
    return counts


def status(issue: Issue, seen: Counter[str], stages: dict[str, float]) -> tuple[bool, str]:
    """(still open, status text)."""
    if issue.until_stage:
        if stages.get(issue.until_stage, 0):
            return False, "fixed"
    elif issue.fixed:
        after = sum(n for d, n in seen.items() if d > issue.fixed)
        if not after:
            return False, f"fixed {issue.fixed}" + (f" ({issue.fix})" if issue.fix else "")
        return True, f"back after the {issue.fixed} fix: {after:,} {issue.unit} since"
    return True, "open"


def issues_and_direction(
    issues: list[Issue],
    standing: list[str],
    seen: list[Counter[str]],
    stages: dict[str, float],
    today: date,
) -> tuple[str, str]:
    """The issues table (still open, found or fixed this week, or seen this week) and the list
    of next improvements: those of the open issues first, then the standing ones."""
    first, last = (today - timedelta(days=6)).isoformat(), today.isoformat()
    lines = ["| Issue | Found | Seen this week | Status |", "|---|---|---:|---|"]
    direction: list[str] = []
    for issue, days in zip(issues, seen, strict=True):
        is_open, text = status(issue, days, stages)
        n = sum(v for d, v in days.items() if first <= d <= last)
        if is_open and issue.next:
            direction.append(issue.next)
        if is_open or n or first <= issue.found <= last or first <= issue.fixed <= last:
            shown = f"{n:,} {issue.unit}" if issue.kind else "–"
            lines.append(f"| {issue.title} | {issue.found} | {shown} | {text} |")
    if len(lines) == 2:
        lines = ["No open issues."]
    chosen = list(dict.fromkeys([*direction, *standing]))[:DIRECTION_MAX]
    return "\n".join(lines), "\n".join(f"{n}. {t}" for n, t in enumerate(chosen, 1))


# ---------- version ----------
def version(repo: Path, today: date) -> str:
    """Package version and the commit this README describes."""
    commit = ""
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "log", "-1", "--format=%h (%cs)", "--", "src", "factory.yaml"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = ""
    m = re.search(r'^version = "(.+)"', _read(repo / "pyproject.toml"), re.M)
    return (
        f"Version {m.group(1) if m else '?'}, last code change {commit or 'unknown'}. "
        f"Updated {today.isoformat()}."
    )


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.is_file() else ""
