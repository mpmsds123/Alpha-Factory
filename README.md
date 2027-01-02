# Alpha Factory

A research factory for daily cross-sectional equity signals on a simulation platform. An
LLM proposes economic hypotheses and the expressions that test them; the program owns
every budget, gate and stop. It runs every night on a schedule and aims for four alphas a
day, one per daily slot. By default each alpha waits for your approval; a switch makes
submission automatic.

## 1. Version and run logic

<!-- version:start -->
Version 0.5.0, last code change 4e7a591 (2026-12-30). Updated 2027-01-01.
<!-- version:end -->

One run, from start to finish:

1. A scheduled job starts `alpha-factory daily` at 15:00 Pacific. It reuses the scanner's
   login if that is still valid; otherwise it opens the face check and waits for it.
2. The program picks the emptiest daily slot, a dataset and a field. The LLM writes a
   hypothesis and 1-3 expressions, which are checked locally before any simulation.
3. Expressions that pass are simulated with the last 2 years held out. The program judges the
   idea from the 8 training years (it holds, it is reversed, or it is dropped); while it holds,
   the LLM changes one thing at a time, within a fixed budget.
4. A result goes through the train gate, then the held-out gate, then the platform's checks,
   by the regular or the pool route.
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
program: judge the idea                     holds: train Sharpe >= 1.0, 6 of 8 years positive
                                            reversed: <= -1.0, 6 of 8 negative -> flip the sign
                                            otherwise: drop
program: stopping rule                      rounds, dry rounds, budget
LLM (c): decision                           one change, the one the fix table names, or drop
program: gates                              train numbers -> test period -> platform checks
LLM (d): reason                             only for a reversed idea that held up afterwards
you:     review approve                     the only path that submits
```

* **Program layer** (never touched by the LLM): submission gates copied from the official
  documentation, simulation budget per hypothesis (12; 6 for the one retry), the stopping
  rule, the out-of-sample gate, a daily LLM dollar cap and a dollars-per-passing-alpha
  guard. Every number and its source is in `src/alpha_orchestrator/factory/config.py`.
* **LLM layer**: four decision points, strict JSON validated against a schema. Each answer
  must cite the memory records and priors it used; citing an id that was not retrieved
  is an error, citing nothing is flagged. The LLM only ever sees training-period numbers.
* **Memory A (priors)**: claims from documents, each with its source, a verbatim quote
  and a Beta(a, b) confidence that the factory's own results update.
  The 5 claims closest in content to the field's description are shown: compared by a small
  embedding model on this computer (`pip install -e '.[meaning]'`, never downloaded by the
  program), or by shared words while that is not installed.
* **Memory B (experience)**: one record per hypothesis. Records are retrieved by
  program-defined tags (dataset category, region, field type, hypothesis type), and every
  decision logs which ids it was shown.
* **What counts as success**: an expression held up in the held-out years. An idea that only
  did well in training is "promising" and moves no confidence; it becomes a failure when
  everything sent to the held-out years fell short there.
* **Expressions are trees**: canonical text, structure shape, operator and node counts,
  and the exact change between a child and its parent.

### Daily operation (borrowed from a working public pipeline)

* **Daily slots.** Each day has 4 places: a *pool* alpha (few operators, few fields), a
  *single-dataset* alpha, which may be larger, and spare places for either kind. Every alpha
  uses one dataset: mixing datasets gives up the single-dataset route and is paid at the
  lowest multiplier of the datasets mixed. Each new hypothesis works for the emptiest slot.
  When the day's 4 are stored, nothing new opens.
* **Two routes.** What an expression is judged by depends on its numbers and size, not on its
  slot. Regular: the official submission numbers, and Sharpe 1.0 in the held-out years. Pool:
  Sharpe 1.0 in training for an expression inside the pool limits, 0.5 in the held-out years,
  then the pool's own tests (pool correlation, a current theme, a written description). An
  expression that clears only the pool line goes on while its idea is still being improved
  toward the regular line. If only the theme is missing, it is asked again weekly.
  Unfinished checks are asked again, daily after 3 days, for up to 30 days.
* **Unusual results are kept.** A train Sharpe above 3 is judged by the held-out years like
  any other and marked "very high Sharpe" for the owner; a reversed idea is marked as well.
* **Fix table.** While an idea holds, its numbers map to one fix (turnover above the claim's
  band → raise decay, applied by the program with no LLM call; turnover too low → shorter
  windows; Sharpe below the line → windows, then operator form, then another field of the
  family). A fix the expression cannot take is skipped. The LLM must make exactly that
  change; one more layer around the whole expression counts as one operator change.
* **Local checks before the platform's.** Daily-PnL self-correlation against every
  submitted alpha (line 0.60, under the platform's 0.7; an alpha with 10% more Sharpe than
  the one it resembles may go on, as in the official rule), a crowded-field list that new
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
  platform asks for a face check, the one step left to a human. A batch more than 6 hours old
  whose progress still cannot be read is closed as lost instead of pausing the run.
* **Platform outages.** A simulation that failed without a stated reason, or was cancelled
  because another one of its batch failed, was never measured: it runs once more. After 3
  batches in a row like that, the run stops sending batches and tries one simulation every 30
  minutes until one comes back; from the second such batch on, simulations go back in line.

Prior art this borrows from: R&D-Agent(Q) (hypothesis → experiment → feedback that
separates the idea from its implementation), AlphaAgent (originality against existing
formulas, hypothesis-expression alignment, complexity limits), FunSearch/AlphaEvolve
(a deterministic evaluator outside the LLM, best-so-far shown in the mutation prompt,
each hypothesis its own island).

### Design changes

| Date | Change | Reason |
|---|---|---|
| 2027-01-01 | Simulations the platform cancelled or failed without a reason are run once more; 3 dead batches in a row pause the run, with one test simulation every 30 minutes; ideas closed unmeasured can be put back in line | On 2026-12-31 the platform failed 49 batches in a row in 44 minutes: 430 simulations of the daily cap were spent and 144 ideas closed without a result |
| 2026-12-30 | The program judges ideas from the training years; two routes; success is decided by the held-out years; stable reversed ideas are flipped; the extra larger-company run and the Sharpe-above-3 rejection are gone; literature by content; labels are never signals; submission is checked first | An audit of every step: the diagnosis call only repeated the 1.0 line it was given, "success" was recorded before the held-out years, the fix table asked for changes the validator refuses, and good alphas were dropped by rules the platform does not have |
| 2026-12-15 | Seed-and-screen pipeline (harness): the LLM writes simple seeds, code screens, prunes by correlation and expands through order-1/2/3 templates; the one-idea-at-a-time loop stops opening new work | The loop produced 1 submitted alpha in a month; quota-filling accounts keep the LLM out of the middle of the pipeline |
| 2026-12-14 | Train gate adds a robustness run: an expression that clears the train numbers is run once more on its region's larger-company universe (test period still held out) and must keep 90% of its train Sharpe; a shortfall sends the next round to the robustness fix | Of 98 alphas that passed the test-period gate, 96 failed the platform's robustness checks, which the factory never looked at before the end. Those checks are computed on the whole period, test years included, so they cannot gate selection without leaking the test period |
| 2026-12-12 | Pool alphas failing a pool-route test are rejected at once; unfinished checks re-asked daily up to 30 days; pool slot and its retries stay in the current pool-theme regions | 53 alphas were dropped after 3 days waiting for a pool correlation the platform never computes once another test fails; 17 pool alphas failed the theme test outside the theme region |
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
| 2026-12-28 to 2027-01-01 (so far) | 871 | 174 | 2 | 0 | 4 | 7.20 |
| 2026-12-21 to 2026-12-27 | 389 | 0 | 0 | 0 | 1 | 7.16 |
| 2026-12-14 to 2026-12-20 | 785 | 6 | 0 | 0 | 0 | 7.17 |
| 2026-12-07 to 2026-12-13 | 2,042 | 40 | 1 | 0 | 1 | 7.17 |
| 2026-11-30 to 2026-12-06 | 1,922 | 15 | 1 | 0 | 1 | 7.15 |
| 2026-11-23 to 2026-11-29 | 912 | 43 | 0 | 0 | 3 | 7.15 |
| 2026-11-16 to 2026-11-22 | 571 | 0 | 0 | 0 | 0 | 6.86 |
| 2026-11-09 to 2026-11-15 | 681 | 0 | 0 | 0 | 3 | 6.86 |

Portfolio Sharpe: equal-weight sum of the daily PnL of every alpha the account had submitted by the end of that week (84 now), last 4 simulated years. It is in-sample, and includes alphas from the sibling scanner.

Updated 2027-01-01 from the run database. This week: 2026-12-26 to 2027-01-01 (quota days, Pacific). All time: since 2026-11-13.

| Stage | This week | Prior week | All time |
|---|---:|---:|---:|
| Hypotheses opened | 350 | 0 | 2,856 |
| Expressions proposed | 1,489 | 671 | 15,006 |
| Expressions passing local checks | 1,294 | 399 | 8,866 |
| Simulations completed | 871 | 403 | 8,173 |
| Round-1 gate cleared (hypotheses) | 86 | 0 | 392 |
| Train gate passed | 230 | 0 | 364 |
| Test-period gate passed | 174 | 0 | 278 |
| Platform checks passed | 2 | 0 | 4 |
| Stored for review | 2 | 0 | 3 |
| Share of expressions passing local checks | 86.9% | 59.5% | 59.1% |
| LLM cost (USD) | 2.14 | 0.08 | 39.13 |
| LLM cost per simulation (USD) | 0.002 | 0.000 | 0.005 |
<!-- performance:end -->

## LLM evaluation

<!-- eval:start -->
| Step | Model | n | Valid first try | Valid (2 tries) | Cites memory | Expressions passing local checks | USD per 100 calls | Median seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| hypothesis | logged (deepseek-v4-pro) | 200 | 100% (97–100) | 100% (98–100) | 70% (64–76) | – | 0.62 | – |
| hypothesis | deepseek-flash | 200 | 100% (98–100) | 100% (98–100) | 98% (94–99) | – | 0.16 | 2.2 |
| hypothesis | deepseek-v4-pro | 200 | 99% (96–100) | 100% (98–100) | 70% (63–75) | – | 0.62 | 3.8 |
| expression | logged (deepseek-v4-pro) | 200 | 99% (96–100) | 100% (98–100) | 65% (58–71) | 58% (54–62) | 1.14 | – |
| expression | deepseek-flash | 200 | 100% (97–100) | 100% (98–100) | 95% (91–97) | 75% (71–78) | 0.27 | 2.4 |
| expression | deepseek-v4-pro | 200 | 98% (96–99) | 100% (97–100) | 65% (58–71) | 59% (55–63) | 1.15 | 5.0 |
| diagnosis | logged (deepseek-flash) | 200 | 100% (98–100) | 100% (98–100) | 98% (96–99) | – | 0.14 | – |
| diagnosis | deepseek-flash | 200 | 100% (98–100) | 100% (98–100) | 98% (95–99) | – | 0.14 | 1.7 |
| diagnosis | deepseek-v4-pro | 200 | 100% (98–100) | 100% (98–100) | 92% (88–95) | – | 0.55 | 2.7 |
| decision | logged (deepseek-flash) | 200 | 97% (94–99) | 100% (98–100) | 100% (98–100) | – | 0.24 | – |
| decision | deepseek-flash | 200 | 96% (93–98) | 100% (98–100) | 94% (90–97) | – | 0.24 | 2.3 |
| decision | deepseek-v4-pro | 200 | 96% (92–98) | 98% (95–99) | 92% (87–95) | – | 1.01 | 4.7 |

200 decisions per step, drawn once (seed 0) from those made before 2026-12-14, replayed unchanged on each model. Brackets: 95% interval. Logged rows are the original answers; their *valid* is 100% by construction (only valid answers are sampled). USD at the provider's peak list price.
<!-- eval:end -->

## 4. Issues found

Still open, or found, fixed or seen this week. An issue counts as fixed only when the event
log shows no occurrence after the fix. The list is `weekly_issues.yaml`.

<!-- issues:start -->
| Issue | Found | Seen this week | Status |
|---|---|---:|---|
| The dollars-per-passing-alpha guard stops all new hypotheses (nothing stored yet, so it stays shut until the spend leaves the 7-day window) | 2026-11-28 | 0 blocked attempts | back after the 2026-11-30 fix: 27,560 blocked attempts since |
| Deferred platform checks are re-sent about every 2 seconds, which uses most of the account's hourly request allowance | 2026-11-28 | 7 deferred checks | back after the 2026-11-30 fix: 425 deferred checks since |
| Runs that ended without a single simulation | 2026-11-27 | 0 runs | open |
| LLM provider refused or returned an empty answer | 2026-11-21 | 0 runs stopped | back after the 2026-11-27 fix: 1 runs stopped since |
<!-- issues:end -->

## 5. Direction

The next improvements, taken from the open issues:

<!-- direction:start -->
1. Re-measure the thresholds marked "ledger" in `config.py` on this design's own data.
2. Build the combined-alpha slot once single alphas pass.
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
alpha-factory review approve <id>     # submit one (cannot be undone; skipped if already submitted)
alpha-factory memory relabel          # re-judge past ideas by the current rules (--apply writes it)
alpha-factory memory reopen --since 2026-12-31   # ideas never measured (--apply backs up, marks)
alpha-factory weekly --write          # refresh sections 1, 3, 4 and 5 of this README
alpha-factory eval --write            # replay 200 past LLM decisions per step on each model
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
| `daily/<day>.txt` | a plain-text report of each quota day: simulations, passes at each gate, submissions, LLM cost, where the files are; `alpha-factory daily` writes it at the end of every run, also one that stops early |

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
