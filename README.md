# Alpha Factory

A research factory for daily cross-sectional equity signals on a simulation platform. An
LLM proposes economic hypotheses and the expressions that test them; the program owns
every budget, gate and stop. It runs every night on a schedule and aims for four alphas a
day, one per daily slot. By default each alpha waits for your approval; a switch makes
submission automatic.

## 1. Version and run logic

<!-- version:start -->
Version 0.5.0, last code change c377141 (2026-11-29). Updated 2026-11-29.
<!-- version:end -->

One run, from start to finish:

1. A scheduled job starts `alpha-factory daily` at 15:00 Pacific. It reuses the scanner's
   login if that is still valid; otherwise it opens the face check and waits for it.
2. The program picks the emptiest daily slot, a dataset and a field. The LLM writes a
   hypothesis and 1-3 expressions, which are checked locally before any simulation.
3. Expressions that pass are simulated with the last 2 years held out. The LLM diagnoses
   the result and either changes one thing, revises the idea or drops it, within a fixed budget.
4. A result goes through the train gate, then the held-out gate, then the platform's checks.
   One that clears all three is stored for review; nothing is submitted without approval.
5. The run stops when the 4 slots are filled, the budget or the cost guard says so, or at
   20:45, before the quota day resets. Progress tables and the memory files are rewritten.

## 2. Design

Stable: it changes only when the design really changes, and each change is listed with its
reason at the end of this section.

### The problem

Fixed-template scanners cover what their templates can express and nothing else. Free
LLM generation covers more, but it overfits: thousands of loosely motivated variants,
selected on in-sample results, look good and then fail out of sample. This factory tests
**hypotheses**, not field × template combinations, and searches each one with a small,
fixed budget, a stopping rule and a held-out period.

### How it works

```
program: pick a dataset and a field        (Thompson draw; coverage, family, usage rules)
LLM (a): hypothesis                         mechanism, direction, type, holding period,
                                            expected turnover, falsifier
LLM (b): 1-3 expressions                    checked locally: operators, arity, fields,
                                            windows, direction, originality, repeats
program: simulate                           with the last 2 years held out as a test period
LLM (c): diagnosis                          idea supported / idea failed / implementation failed
program: stopping rule                      round-1 gate, rounds, dry rounds, budget
LLM (d): decision                           mutate (one declared change per child), revise, drop
program: gates                              train numbers -> test period -> platform checks
you:     review approve                     the only path that submits
```

* **Program layer** (never touched by the LLM): submission gates copied from the official
  documentation, simulation budget per hypothesis (12; 6 for a revision), the stopping
  rule, the out-of-sample gate, a daily LLM dollar cap and a dollars-per-passing-alpha
  guard. Every number and its source is in `src/alpha_orchestrator/factory/config.py`.
* **LLM layer**: four decision points, strict JSON validated against a schema. Each answer
  must cite the memory records and priors it used; citing an id that was not retrieved
  is an error, citing nothing is flagged. The LLM only ever sees training-period numbers.
* **Memory A (priors)**: claims from documents, each with its source, a verbatim quote
  and a Beta(a, b) confidence that the factory's own results update.
* **Memory B (experience)**: one record per hypothesis. Records are retrieved by
  program-defined tags (dataset category, region, field type, hypothesis type), never by
  embeddings, and every decision logs which ids it was shown.
* **Expressions are trees**: canonical text, structure shape, operator and node counts,
  and the exact change between a child and its parent.

### Daily operation (borrowed from a working public pipeline)

* **Daily slots.** Each day has 4 places: a *pool* alpha (few operators, few fields), a
  *single-dataset* alpha that must exceed the pool limits (or the platform routes it to
  the pool), and spare places for either kind. Every alpha uses one dataset: mixing
  datasets gives up the single-dataset route and is paid at the lowest multiplier of the
  datasets mixed, so the multi-dataset slot was removed in `factory.yaml` (2026-11-27).
  The pool slot is filled first each day. A pool alpha is judged by the pool's own tests
  (pool correlation, a current pool theme, a written Idea / Rationale description), not
  by the regular production correlation, which it is allowed to fail. Its dataset comes
  from a region with a current pool theme, read from the newest platform check.
  After that, each new hypothesis works for the emptiest slot; the slot sets its expression limits.
  When the day's 4 are stored, nothing new opens.
* **Fix table.** A failing round is not diagnosed freely: its numbers map to one fix
  (turnover above the claim's band → raise decay, applied by the program with no LLM
  call; turnover too low → shorter windows; Sharpe below the line → windows, then
  operator form, then another field). The LLM must make exactly that change.
* **Local checks before the platform's.** Daily-PnL self-correlation against every
  submitted alpha (line 0.60, under the platform's 0.7), a crowded-field list that new
  hypotheses never draw from, and the platform's 64-operator cap per expression.
* **Retry after a platform failure.** An alpha that passes the train and test gates but
  fails a platform check (correlation, weight concentration, sub-universe, ladder) is not
  dropped: its hypothesis reopens once, keeps the claim, and gets the failure and the
  table's fix. A production-correlation failure puts its fields on the crowded list.
* **Three memory files** (private folder): `RULES.md` (short, shown to every LLM call),
  `STATUS.md` (rewritten after every run), `LESSONS.md` (numbered, appended only when a
  trigger fires: a jump in the round-1 pass rate, wasted batches, a first pass for a slot
  or region, a quota stop, a new crowded field). The hypothesis records stay in the
  database.
* **Submit switch.** `policy.submit_mode: approve` (default) or `auto` (up to 4 a day). A
  file named `PAUSE_SUBMIT` in the memory folder turns auto off without an edit.
* **Schedule.** `alpha-factory daily` runs until the slots are filled, restarts after a
  pause (5 minutes, at most 12 runs), and stops with a desktop notification when the
  platform asks for a face check, the one step left to a human.

Prior art this borrows from: R&D-Agent(Q) (hypothesis → experiment → feedback that
separates the idea from its implementation), AlphaAgent (originality against existing
formulas, hypothesis-expression alignment, complexity limits), FunSearch/AlphaEvolve
(a deterministic evaluator outside the LLM, best-so-far shown in the mutation prompt,
each hypothesis its own island).

### Design changes

| Date | Change | Reason |
|---|---|---|
| 2026-12-03 | Local self-correlation line back to 0.60; pool-slot datasets from the current pool-theme regions | 5 alphas that cleared every performance test were dropped at 0.40; every pool-route alpha failed for its region |
| 2026-11-27 | Single-dataset slots only; local self-correlation line 0.40 (#8) | Mixing datasets loses the single-dataset route and is paid at the lowest multiplier; new alphas must add to the submitted ones |
| 2026-11-26 | Pool-slot alphas judged by the pool route; warnings no longer block (#7) | All of the first alphas through the held-out gate were rejected on the regular route's correlation test, and every warning was counted as a failure |
| 2026-11-26 | Pool slot filled first each day (#5) | 240 of the 249 expressions written for the other slots were rejected, leaving 9 simulations |
| 2026-11-26 | One login shared with the scanner (#4) | Each program asked for its own face check |
| 2026-11-25 | Daily slots, fix table, local checks, platform retry, memory files, schedule (#2) | Move from hand-started runs to a scheduled daily run with a fixed output target |

## 3. Performance

Refreshed every Sunday evening by the weekly job, from the run database.
Gates in order: round 1 (train Sharpe), train, the held-out test period, then the
platform's own checks; an alpha that clears all of them is stored for review.

<!-- performance:start -->
| Week (Mon–Sun) | Backtests | Held-out passes | Passing alphas | Factory submissions | Account submissions | Portfolio Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| 2026-11-23 to 2026-11-29 | 912 | 43 | 0 | 0 | 3 | 7.15 |
| 2026-11-16 to 2026-11-22 | 571 | 0 | 0 | 0 | 0 | 6.86 |
| 2026-11-09 to 2026-11-15 | 681 | 0 | 0 | 0 | 3 | 6.86 |

Portfolio Sharpe: equal-weight sum of the daily PnL of every alpha the account had submitted by the end of that week (77 now), last 4 simulated years. It is in-sample, and includes alphas from the sibling scanner.

Updated 2026-11-29 from the run database. This week: 2026-11-23 to 2026-11-29 (quota days, Pacific). All time: since 2026-11-13.

| Stage | This week | Prior week | All time |
|---|---:|---:|---:|
| Hypotheses opened | 355 | 190 | 875 |
| Expressions proposed | 1,675 | 832 | 4,182 |
| Expressions passing local checks | 931 | 579 | 2,227 |
| Simulations completed | 912 | 571 | 2,164 |
| Round-1 gate cleared (hypotheses) | 74 | 2 | 79 |
| Train gate passed | 63 | 0 | 63 |
| Test-period gate passed | 43 | 0 | 43 |
| Platform checks passed | 0 | 0 | 0 |
| Stored for review | 0 | 0 | 0 |
| Share of expressions passing local checks | 55.6% | 69.6% | 53.3% |
| LLM cost (USD) | 5.01 | 2.01 | 10.89 |
| LLM cost per simulation (USD) | 0.005 | 0.004 | 0.005 |
<!-- performance:end -->

## 4. Issues found

Still open, or found, fixed or seen this week. An issue counts as fixed only when the event
log shows no occurrence after the fix. The list is `weekly_issues.yaml`.

<!-- issues:start -->
| Issue | Found | Seen this week | Status |
|---|---|---:|---|
| No alpha has cleared the platform's own checks yet | 2026-11-13 | – | open |
| The dollars-per-passing-alpha guard stops all new hypotheses (nothing stored yet, so it stays shut until the spend leaves the 7-day window) | 2026-11-28 | 1,179 blocked attempts | open |
| Deferred platform checks are re-sent about every 2 seconds, which uses most of the account's hourly request allowance | 2026-11-28 | 23,905 deferred checks | open |
| Local self-correlation differences PnL that is already daily, so the 0.40 line is measured on the wrong series | 2026-11-29 | – | open |
| Runs that ended without a single simulation | 2026-11-27 | 2 runs | open |
| LLM provider refused or returned an empty answer | 2026-11-21 | 2 runs stopped | fixed 2026-11-27 (calls succeed since; empty replies are retried) |
| Platform warnings were counted as failures on the regular route | 2026-11-26 | – | fixed 2026-11-27 (#7) |
| Alphas mixing datasets lost the single-dataset route | 2026-11-27 | – | fixed 2026-11-27 (#8) |
| The pool slot was not filled first | 2026-11-26 | – | fixed 2026-11-26 (#5) |
| Two face-check pages opened for one login | 2026-11-26 | – | fixed 2026-11-27 (#4, and the scanner now waits for the factory's login) |
<!-- issues:end -->

## 5. Direction

The next improvements, taken from the open issues:

<!-- direction:start -->
1. Get a first passing alpha, by steering new hypotheses away from what is already submitted and toward the current pool theme.
2. Give the cost guard a way to recover (for example a small daily allowance while nothing has passed yet).
3. Re-check a deferred alpha a few times an hour instead of every 2 seconds.
<!-- direction:end -->

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
make install
```

### Private folder

Platform vocabulary never enters the repository. It lives in `~/.alpha_factory/private/`:

* `platform.yaml`: the API address, the expression-language name, grouping identifiers,
  operator sign rules, preferred universes, default neutralizations, document sources
  that count as official, and the names of the language-notes files shown to the LLM
* `factory.local.yaml`: machine-specific overrides of `factory.yaml` (paths, regions)

### Secrets

* LLM key: `ALPHA_FACTORY_LLM_API_KEY`, or `{"api_key": "..."}` in the `llm.key_file`
* Platform login: `ALPHA_LAB_BRAIN_USERNAME` / `ALPHA_LAB_BRAIN_PASSWORD`, or the
  credentials file named by `BRAIN_CREDENTIALS_FILE`

### Run

```bash
alpha-factory memory import-v7        # once: earlier results become experience records
alpha-factory priors seed             # once: claims from official documents (capped cost)
alpha-factory login --then-run        # face check if asked, then a run of up to 12 hours
alpha-factory daily                   # what the schedule runs (slots, restarts, alerts)
alpha-factory schedule --hour 1 --write   # write the macOS launchd job for `daily`
alpha-factory review list             # alphas that passed every gate
alpha-factory review approve <id>     # submit one (cannot be undone)
alpha-factory weekly --write          # refresh sections 1, 3, 4 and 5 of this README
```

`alpha-factory run`, `status`, `stats`, `priors add`, `review reject` and `recover-batch`
are also available; each has `--help`. In VS Code, run
`python -m alpha_orchestrator.factory.cli run` from the integrated terminal. The daily
run is started by a launchd job (`schedule`); load it with `launchctl load`.

## Configuration

`factory.yaml` overrides the defaults in `config.py` (budgets, cost caps, models per
step, memory weights); the submission gates are not overridable. Progress is written
during a run to `reports/` (git-ignored, it contains real expressions):

| File | What |
|---|---|
| `stages.csv` | per quota day: counts entering and surviving each stage, LLM dollars |
| `rejections.csv` | why expressions were rejected before simulation |
| `by_prompt_model.csv` | calls, dollars and passing alphas per dollar by step, prompt version and model |
| `hypotheses.csv` | Memory B, one row per hypothesis |
| `priors.csv` | Memory A with current confidence |
| `review_queue.csv` | alphas stored for review |

The database (`~/.alpha_factory/factory_v8.db`) holds the tables `hypotheses`,
`expressions` (with `parent_id` lineage), `simulations` (train, test and whole-period
metrics apart), `decisions` (step, inputs, retrieved ids, output, citations, flags,
prompt version, model, cost), `priors`, plus a catalog cache and in-flight batches.

## Safety boundaries and known limits

* Only `review approve` submits, or the daily run when `submit_mode` is `auto`; both
  re-run the platform checks first.
* One writer per database (OS file lock); interrupted batches are re-polled, never resent.
* The out-of-sample gate is only as honest as its isolation: no prompt may contain a
  test-period value (enforced in the LLM client), and nothing selects on it before the gate.
* Thresholds marked "ledger" in `config.py` were measured on earlier runs and should be
  re-measured once this design has its own data.

## Development

```bash
make check   # black, ruff, mypy, pytest (coverage >= 85%)
```

The same code runs in a container; CI builds the image and runs the tests inside it on every push.

```bash
docker build -t alpha-factory .
docker run --rm --env-file .env -v ~/.alpha_factory:/root/.alpha_factory alpha-factory alpha-factory --help
```

Tests use a made-up expression language and an in-memory platform; a guard test scans
every tracked file for platform vocabulary.

## License

MIT
