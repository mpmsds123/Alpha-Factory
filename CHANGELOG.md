# Changelog

Newest first. Every entry before 2026-10-31 is taken from the git history; the short hash
points to the commit. Real expressions and results are not published (see README).
Operational detail that used to live in `docs/` is summarized in the entries below.

Entry format for new days: **Ran** (what was run, in counts), **Found** (aggregate results
only), **Changed** (code or design), **Open** (unresolved).

## 2027-01-01 (platform outage)

- Found. The failures of 12-31 came from the platform, not from a bad expression. Until 18:51
  every batch succeeded; from 18:52 to 19:36 all 49 failed, in two regions, each within 45
  seconds instead of the usual 1 to 7 minutes. In each of the 47 batches with several simulations the
  first one failed without a message and the rest were cancelled; the 2 batches of a single
  simulation failed too. The next day batches succeeded again.
- Found. 144 of the 145 ideas closed as "every simulation failed" were closed by this outage.
  The last one failed on 01-01, in a batch where all 3 simulations failed without a message.
- Changed. A failure without a stated reason, and a simulation cancelled with its batch, count
  as never measured and run once more. In a batch stopped by one bad expression, only that
  expression keeps the error; before, all of them got it.
- Changed. 3 batches in a row without a result or a reason pause the run; one simulation, a
  different one each time, is tried every 30 minutes, and work resumes when one comes back.
  From the second such batch on, simulations go back in line and keep their re-run. A restarted
  run remembers the count. Simulations sent still count toward the daily cap.
- Changed. New command `memory reopen --since DAY`: counts the ideas closed without a measured
  result; with `--apply` it backs up the database and marks them, and the daily run takes them
  up before new ideas, a few at a time and without an LLM call to restart them.
- Ran. The database was backed up and the 145 ideas (432 simulations) were marked; the next
  daily run starts on them.
- Open. 61 older ideas (11-13 to 12-13) were never measured either; they are left alone.

## 2027-01-01 (weekly)

- Ran. 2026-12-26 to 2027-01-01: 350 hypotheses, 1,489 expressions proposed (1,294 passed local
  checks), 871 simulations, LLM cost $2.14.
- Found. Round-1 gate cleared by 86 hypotheses; train gate 230, test-period gate 174, platform
  checks 2; 2 stored for review. The gates changed on 12-30, so these counts do not compare
  directly with earlier weeks.
- Changed. Audit decisions applied: the program judges ideas, regular and pool routes, success
  from the held-out years (09a9f20); dataset status checked only when drawn (5770f2c);
  literature matched by meaning (4e7a591); a fresh face-check page per run (#26).
- Open. 12-31: from 18:52 every batch failed on the platform side, 430 simulations in all. They
  used up the daily cap, and 145 ideas were closed as failed without one measured result. These
  failures are not treated as lost results, so none was run again.
- Open. Face checks: 12-26, 12-27 and 12-29 waited for one until the day ended and simulated
  nothing. The issue table counts 0 such runs, because they never reached a run record.
- Open. 12-28, 12-30 and 01-01 ended with "nothing left to do" after 31, 139 and 131
  simulations, far below the 1,000 daily cap.
- Open. Most alphas that passed the test period failed the platform's smaller-universe check.

## 2026-12-30 (audit)

- Ran. An audit of the 10 steps and 5 gates against the code, the official rules and the run
  database. The rules below were chosen by the owner one by one.
- Found. 98% of the diagnoses equalled "train Sharpe reached 1.0". 306 ideas were recorded as
  supported, 219 of them without reaching the regular train line. The revision step asked for
  a better version of nothing 176 times. The retry after a platform failure passed 0 of 55.
- Changed, choosing: label fields (currency, group codes) are for grouping only; every untried
  family has the same chance; literature is matched by content; full operator notes, with the
  names that do not exist here listed.
- Changed, literature: the small on-device model is installed and kept in a permanent folder
  (its default is a temporary one). The search text now includes the dataset's name and
  category: on 10 data categories the share of on-topic claims in the top 5 (counted by
  keywords) went from 34% (words, field only) to 61%.
- Changed, judging: the program judges the idea (train Sharpe 1.0 and 6 of 8 years); a stable
  reversed idea is flipped once and gets its reason after the held-out years; no diagnosis
  call and no "revise"; a wrong sign or a bare vector field is repaired, not rejected; a lost
  simulation is run once more.
- Changed, gates: regular and pool route by numbers and size; held-out line 1.0 and 0.5; Sharpe
  above 3 is kept and marked; the factory's own larger-company run is removed; a submitted
  alpha beaten by 10% Sharpe does not block; a platform PASS without a value counts.
- Changed, records: success means the held-out years held up; `memory relabel` applies that to
  old ideas; an alpha already submitted is recorded, not sent again.
- Changed, speed: drawing a new dataset checks only the drawn ones (4 seconds per draw before).
- Ran. Live since the evening of 2026-12-30: the harness is off, 325 past ideas got a new verdict.
- Open. Confidence rebuilt from totals only, since old yearly results were not kept.

## 2026-12-25 (face check)

- Found. A face-check page left open by one run was shown again by the next: the 12-25 run
  opened the page of 12-24, which had expired, so the owner's check never counted.
- Changed. A daily run that has to wait for a face check first asks for a new page, at most
  one password login per 30 minutes. A dropped connection during the wait no longer ends it.

## 2026-12-25 (weekly)

- Ran. 2026-12-19 to 2026-12-25: 0 hypotheses, 547 expressions proposed (335 passed local
  checks), 322 simulations, LLM cost $0.06.
- Found. Round-1 gate cleared by 0 hypotheses; train gate 0, test-period gate 0, platform
  checks 0; 0 stored for review.
- Changed. Private operator names removed from three tracked files, and the Sunday README job
  no longer stays blocked after a failed week (#25; details in the next entry).
- Open. 12-20 to 12-23 each ended with "nothing left to do" after 14, 15, 204 and 51
  simulations, far below the 1,000 daily cap; no expression passed the train gate.
- Open. Face checks: 12-19 simulated nothing; 12-24 stopped after 38 simulations; the 12-25
  run was still waiting for one at report time.

## 2026-12-25 (public files)

- Found. The public-file check failed on the owner's machine: three tracked files (two of
  them tests) named platform operators, added 2026-12-11 to 2026-12-16. CI could not see it,
  because it has no private vocabulary to compare with. It also stopped the Sunday README
  update from 2026-12-13 on; the README left half-written then blocked the next one.
- Changed. Two repair instructions now describe the change in plain words, and the tests use
  made-up names. The Sunday job discards what a failed week left in its own clone.

## 2026-12-16 (daily report)

- Changed. `alpha-factory daily` writes `reports/daily/<day>.txt` when it ends, also after
  a face-check stop: simulations, passes at each gate, alphas stored and submitted, LLM
  cost and where each file is. The owner asked for a report written by the program itself
  instead of a scheduled assistant task.

## 2026-12-15 (harness)

- Found. Accounts that fill the daily quota (4 regular alphas a day) work the other way
  round from this factory. A three-time GrandMaster's published workflow keeps the LLM at
  the two ends only: it writes 50-100 simple seeds from field names and descriptions, and
  explains the survivors; screening, pruning and expansion are code. This factory had the
  LLM in the middle (diagnose, decide, mutate, up to 12 backtests per idea) and produced 1
  submitted alpha in a month.
- Changed. New `harness.py`, after that workflow: seeds (LLM, field name, type and
  description only) -> parse and operator checks, reducer added to bare vector fields ->
  backtest -> train-period screen (Sharpe > 0.6, Fitness > 0.4) -> dead factors dropped
  (flat PnL tail) -> multi-channel correlation pruning (Sharpe, Fitness, margin; 0.85 /
  0.80 / 0.75) -> survivors expanded through private order-1/2/3 templates and screened
  again. Correlations use PnL before the test period only. Every harness alpha goes
  through the existing gates (train, robustness run, test period, platform checks,
  review). Off by default; when on, the old loop opens no new hypotheses (open ones
  finish).
## 2026-12-15

- Changed. Hypothesis and expression steps move from deepseek-v4-pro to deepseek-flash, on
  the 2026-12-14 evaluation: flash's expressions passed the local checks 75% of the time
  against 59% (77% lower cost), and its hypotheses cited memory 98% against 70% (74% lower
  cost). Runs from 2026-12-16 use flash for all four LLM steps. The robustness run (train
  gate) went live 2026-12-14, so results from 2026-12-14 to 2026-12-15 have the new gate and
  the old models; compare by date.

## 2026-12-14 (robustness run)

- Found. Since 2026-11-13: 6,128 backtests, 128 passed the train gate, 98 the test-period
  gate, 2 the platform checks. Of the 96 lost there, the platform's robustness checks
  failed most: robust-universe returns 47, robust-universe Sharpe 45, Japan Sharpe 45,
  sub-universe Sharpe 27, concentrated weight 20 (an alpha can fail several). 48 of the 128
  train-gate passes had already failed a robust-universe check when their backtest came back.
- Found. Those checks come back with every backtest, but they are computed on the whole
  period: the Sharpe they report equals the whole-period Sharpe in all 5,973 backtests with
  both numbers, not the train Sharpe. Gating on them would let the test period into
  selection. The robust-universe check passes at 90% of the alpha's own Sharpe.
- Changed. Train gate, second half: an expression that clears the train numbers is run once
  more with the same settings on its region's larger-company universe (private
  vocabulary, `robust_universe`), test period still held out, and passes only when that
  run's train Sharpe is at least 90% of its own. Regions without one keep the old gate. The
  run is the program's, outside the hypothesis's budget; the hypothesis waits for it. A
  shortfall makes the next round's required fix the robust-universe fix, and the shortfall
  is shown to the decision step. One extra backtest per train-gate pass (128 in a month).
- Open. The larger-company universe approximates the platform's robust universe, whose
  definition is not published. Measure: test-period passes that also pass the platform
  checks (2 of 98 before this change).

## 2026-12-14

- Changed. New command `alpha-factory eval`: an offline evaluation of the four LLM decision
  points. 200 past decisions per step (fixed seed, made before 2026-12-14, current prompt
  version only) are replayed unchanged on each model and scored by the program alone: valid
  answer on the first try, valid within the production retry, memory cited, share of
  returned expressions passing the local checks, cost at list price, wall time. The run
  database is opened read-only; replay calls are logged to a separate database.
- Found. The evaluation's expression checker was compared with the production checks on all
  10,046 logged expressions: they agree on 9,963 (99.2%). All 83 differences are expressions
  production rejected as repeats (61 identical simulation, 22 already tried in the
  hypothesis), checks the evaluation leaves out on purpose because they depend on the
  factory's state on the day. The checker never passed an expression production rejected.
- Found. Logged answers in the sample, before any replay: expressions passing local checks
  58% (95% interval 54-62); memory cited in 70% of hypothesis and 65% of expression answers.
- Ran. `alpha-factory eval`: 1,600 replays (4 steps x 2 models x 200), $8.30 at peak list price.
- Found. Expression step: the smaller model's expressions pass the local checks 75% of the
  time (449 of 600; 95% interval 71-78) against 59% for the larger model (351 of 591;
  55-63), at 77% lower cost (0.27 vs 1.15 USD per 100 calls) and half the wall time. Paired
  on the same 200 decisions it scored higher on 34 and lower on 1 (sign test p < 1e-8). The
  larger model's extra failures: a list-valued field used without first reducing it to one
  number (109 vs 27), a field entered against the hypothesis direction (21 vs 0), an
  operator given the wrong number of inputs (10 vs 0). Both fail the pool-limit rule about
  equally (131 vs 123): a prompt problem, not a model one.
- Found. Hypothesis step: the smaller model cites memory in 98% of answers (70% for the
  larger) at 74% lower cost. Diagnosis and decision steps: the larger model is no better on
  any score and costs about 4 times as much.
- Open. These scores measure whether an answer is well-formed and usable, not whether its
  idea earns money. Before the models are switched, the smaller model runs the expression
  step and its round-1 gate pass rate is compared with the larger model's.

## 2026-12-12

- Found. 11-26 to 12-11: 88 test-period passes, 1 passed the platform checks. 53 were dropped
  after 3 days of "pool correlation not computed yet" and 16 were still waiting; all 69 already
  fail a test the pool route needs (robust universe 41, Japan Sharpe 44, sub-universe 23,
  concentrated weight 18), and the platform does not compute the pool correlation then.
  17 pool alphas failed the theme test: GLB, EUR, USA, DEU, while the only pool theme is ASI.
- Changed. A pool-route test failure decides the verdict at once. Unfinished checks are asked
  daily after 3 days and dropped after 30; the 53 old drops are checked once more, and their
  failures go to the one platform retry.
- Changed. Theme regions are read from every check of the last 7 days, not the newest 50
  (most list no theme, so the set was often empty and the pool slot opened every region).
  With no dataset left in a theme region the pool slot waits; pool retries outside the theme
  regions are skipped.
- Changed. Fix table: robust universe, Japan Sharpe and coverage failures.

## 2026-12-11 (weekly)

- Ran. 2026-12-05 to 2026-12-11: 788 hypotheses, 4,175 expressions proposed (1,763 passed local
  checks), 1,670 simulations, LLM cost $12.63.
- Found. Round-1 gate cleared by 112 hypotheses; train gate 32, test-period gate 32, platform
  checks 1; 0 stored for review.
- Changed. A batch more than 6 hours old that keeps failing is closed as lost and the run
  continues (#14); it closed one such batch at the start of the 12-11 run.
- Changed. A repeated alpha in one batch fails that request instead of stopping the run (#13).
- Changed. Weekly README refreshed 2026-12-06.
- Open. Scheduled runs: 2 of 7 days simulated nothing (12-08, 12-10: a stuck batch paused the
  run for 2 hours); 12-06 ran only 3 simulations. 12-05 stopped at the $5 daily LLM cap.
- Open. 12-11 safe stop at 16:43: a batch result did not match its request (identity mismatch),
  the second time in two weeks (12-04).
- Open. Cost guard: new hypotheses blocked since 12-09 ($15.01 spent for 0 stored alphas in
  7 days); about 23,300 blocked openings this week.
- Open. 1 alpha stored on 12-05; its submission failed the same evening. 0 stored at week end.

## 2026-12-10

- Found. The daily run ran 0 simulations: a batch started at 20:43 the night before kept
  failing to read, and the run paused and retried it every 5 minutes for 2 hours until it
  stopped. The same happened to a batch on 2026-12-08.
- Changed. A batch more than 6 hours old whose progress still fails after the client's
  retries is closed as lost (its simulations marked failed) and the run continues; a
  newer batch still pauses the run as before.

## 2026-12-04 (weekly)

- Ran. 2026-11-28 to 2026-12-04: 804 hypotheses, 3,637 expressions proposed (2,539 passed local
  checks), 2,351 simulations, LLM cost $12.80.
- Found. Round-1 gate cleared by 109 hypotheses; train gate 56, test-period gate 32, platform
  checks 0; 0 stored for review.
- Changed. Self-correlation line back to 0.60; pool-slot datasets from current pool-theme
  regions (#12).
- Changed. Cost guard search budget, back-off for unfinished checks, daily PnL as is (#11).
- Changed. Weekly README in five parts, refreshed every Sunday, run from its own clone (#9, #10).
- Changed. Docker image; CI builds it and runs the tests inside.
- Changed. The daily-run retry test pins the time left before the quota reset; it failed when
  run in the 20 minutes before 21:00 Pacific.
- Open. Scheduled runs: 3 of 7 days simulated nothing (11-28, 11-29 face check never done;
  12-01 two batches lost, 10 failed). 12-02 stopped at the $5 daily LLM cap.
- Open. 12-03 stopped at 18:26: LLM provider balance empty (402). Needs a top-up.
- Open. 12-04 safe stop at 15:18: a batch result did not match its request (identity mismatch).
- Open. Cost guard: about 5,400 new hypotheses blocked at $15 spent with 0 stored alphas.
- Open. 0 alphas reached the platform checks this week.

## 2026-12-03 (fixes)

- Found. Of 4,131 simulations, 15 cleared every performance test and none reached review: 8 were
  too close to production alphas and failed the pool route because no pool theme covered their
  region, 5 were dropped by the local self-correlation line (0.42-0.54 against 0.40), 1 fell
  short on fitness and 1 is waiting. DeepSeek spend $21.24 in all.
- Changed. Local self-correlation line back to 0.60 (the platform's own limit is 0.70). The 5
  alphas dropped at 0.40 are checked again.
- Changed. A pool-slot hypothesis draws its dataset from the regions of the current pool themes,
  read from the newest platform check of the last 7 days; any region when none is known or none
  of those regions has a usable dataset.

## 2026-11-30 (fixes)

- Changed. Cost guard: the 7-day window may spend $15 plus $1.60 per stored alpha. Before,
  the limit was $1.60 x 0 = $0 while nothing had passed, so it blocked every new hypothesis.
- Changed. An alpha whose platform checks are not finished is asked again after 10 minutes,
  then after half its waiting time (at most 4 hours), and dropped after 3 days. Before, it
  was re-asked every loop, about 1,800 times an hour.
- Changed. Local self-correlation uses the daily PnL as it is; it was differenced although
  the record set is already daily.
- Changed. The scheduled run's face-check notice only says the check is needed; the job
  opens the page and continues by itself.

## 2026-11-29 (weekly README)

- Changed. README in five parts: version and run logic, design, performance, issues, direction.
  `alpha-factory weekly --write` now rewrites parts 1, 3, 4 and 5 from the database, the event
  log, the scanner's store and `weekly_issues.yaml`; `--day` sets the last day of the week.
- Changed. Week-by-week table: backtests, held-out passes, passing alphas, submissions and
  the in-sample Sharpe of the equal-weight portfolio of submitted alphas.
- Changed. `scripts/weekly_readme.sh` does this every Sunday for this repository and the
  scanner's, in separate clones, and pushes only the README.
- Changed. The weekly job runs from its own clone: a launchd shell may not read the Desktop.
- Found. While writing it: the cost guard has blocked new hypotheses since 2026-11-28; deferred
  platform checks are re-sent about 1,800 times an hour; the local self-correlation differences
  PnL that is already daily. All three are listed as open; no logic changed here.

## 2026-11-27 (weekly)

- Ran. 2026-11-21 to 2026-11-27: 192 hypotheses, 916 expressions proposed (420 passed local checks), 442 simulations, LLM cost $3.09.
- Found. Round-1 gate cleared by 36 hypotheses; train gate 30, test-period gate 24, platform checks 0; 0 stored for review.
- Changed. Pool route for pool-slot alphas; platform warnings no longer block (#7).
- Changed. Single-dataset slots only; local self-correlation line 0.40 (#8).
- Changed. #2 to #6 are listed in the 2026-11-26 entry.
- Open. 24 test-period passes, none cleared the platform checks: 11 retries (6 self-correlation,
  4 production correlation, 1 concentrated weight); 16 checks deferred because the pool
  correlation was not computed yet.
- Open. Both scheduled runs this week (2026-11-26, 2026-11-27) stopped first at a face check.
- Open. 2026-11-26: LLM provider out of balance (402), then an empty reply after 3 simulations;
  the evening rerun did 150 simulations and stopped at the deadline. 2026-11-27: 108 simulations,
  stopped with nothing left to do.
- Open. Share of expressions passing local checks rose from 38.4% to 45.9%.

## 2026-11-26 (weekly)

- Ran. 2026-11-21 to 2026-11-27: 143 hypotheses, 683 expressions proposed (262 passed local checks), 264 simulations, LLM cost $2.57.
- Found. Round-1 gate cleared by 8 hypotheses; train gate 9, test-period gate 8, platform checks 0; 0 stored for review.
- Changed. Earlier GitHub history joined to the cleaned local version (a7a7c86).
- Changed. Daily slots, fix table, local checks, platform retry, memory files, submit switch, daily schedule (#2).
- Changed. Daily run stops 15 minutes before the quota day resets (#3).
- Changed. One login shared with the scanner; daily run waits for the face check (#4).
- Changed. Pool slot first until it has an alpha in the quota day (#5).
- Changed. Weekly performance table in the README (#6).
- Open. First train-gate and test-period passes this week (9 and 8), but none cleared the
  platform checks: 4 retries for production correlation, 1 for concentrated weight.
- Open. No daily run between 2026-11-21 and 2026-11-25 (the schedule started 2026-11-25).
  On 2026-11-26 the run stopped at a face check, then twice on the LLM provider (402
  insufficient balance, then an empty reply); the evening rerun did 150 simulations and
  stopped at the deadline.
- Open. Share of expressions passing local checks fell from 70.6% to 38.4%.

## 2026-11-27 (single dataset only, tighter self-correlation)

- Changed. `factory.yaml` drops the multi-dataset slot: an alpha that mixes datasets loses
  the single-dataset route and is paid at the lowest multiplier of the datasets it mixes.
  The code default keeps the slot; the configuration turns it off.
- Changed. The local self-correlation line before the platform check is 0.40 (was 0.60):
  the value factor ranks the combination of recent submissions, so new alphas must add
  something the submitted ones do not.
- Found. None of the 1,475 expressions that passed local checks used a price-volume field
  outside its own dataset; helper fields already come from the hypothesis's dataset.

## 2026-11-27 (pool route for pool-slot alphas)

- Found. After the pool-first fix the evening run produced the first v8 alphas through
  the train and test-period gates (9 in its first hour, train Sharpe up to 2.9, test
  Sharpe 2.4 to 2.9). All were rejected at the platform step, mainly on the regular
  production correlation (0.89 to 0.96), and every WARNING was counted as a failure.
- Changed. Alphas of the pool slot are judged by the pool route, ported from the
  template scanner: pool correlation PASS, nothing outside the regular-only tests fails,
  and a pure pool alpha must match a current pool theme. Before the check the factory
  writes the Idea / Rationale description the pool tests need, from the hypothesis.
- Changed. On the regular route a WARNING no longer blocks; FAIL and PENDING still do.
  A pool-route failure no longer puts the expression's fields on the crowded list.
- Changed. `review approve` uses the same routes and the same description.

## 2026-11-26 (one login with the scanner, face-check wait, empty-reply retry)

- Ran. The 15:00 daily run stopped at a face check before any simulation; after the
  login the LLM provider refused calls (account balance), then a 15-minute call came back
  with no answer and ended the run. 3 simulations in all.
- Changed. One platform login shared with the template scanner: a still-valid cookie from
  either program is used before a password login or a face-check stop, and every saved
  cookie is copied to the other's file, so one face check unlocks both.
- Changed. `daily` no longer ends the day at a face check: it opens the check page and
  resumes once the check is done (here or through the scanner's login), up to the day's
  deadline.
- Changed. `scanner_runs` is set, which turns on the originality check against the
  scanner's formulas.
- Changed. An LLM reply with no choices counts as a bad answer and is retried, instead of
  being treated as a provider outage that stops the run.
- Changed. The pool slot comes first until it has an alpha in the quota day. The
  evening run gave two of every three hypotheses to the slots that must exceed the pool
  limits; 240 of the 249 expressions written for them stayed inside those limits and were
  rejected, so the run spent its LLM budget on 9 simulations.
- Changed. `alpha-factory weekly` writes a Recent performance table (this week, prior
  week, all time; counts and rates only) into the README and prints the changelog lines.
- Open. No v8 hypothesis has passed the train gate yet (5 cleared round 1 in 1,261
  simulations); this is the main problem to work on.

## 2026-11-25 (daily slots, fix table, local checks, scheduled runs)

- Changed. Copied the working parts of a public pipeline that delivers 4 alphas a day
  into the existing program-driven loop (the loop itself is unchanged).
- Changed. Daily slots: pool, single dataset, multi dataset, plus a spare place; each
  hypothesis gets a slot that sets its operator and field limits; the slots outside the
  pool must exceed the pool limits; the multi-dataset slot adds fields of a second dataset.
  Nothing new opens once 4 alphas are stored in the quota day.
- Changed. Fix table: each failure maps to one change; decay fixes are applied by the
  program without an LLM call; LLM children that make another change are rejected.
- Changed. Local checks: daily-PnL self-correlation against submitted alphas (0.60), a
  crowded-field list, the 64-operator cap.
- Changed. A platform-check failure reopens the hypothesis once with the failure and its
  fix; a production-correlation failure crowds the expression's fields.
- Changed. Three memory files (rules, daily status, lessons with fixed triggers) next to
  the database records; rules and recent lessons go to every LLM call.
- Changed. Submit switch (approve by default, or auto up to 4 a day, with a pause file).
- Changed. `daily` command (restarts after pauses, stops on a face check) and a launchd
  job writer, replacing the "runs by hand only" rule.
- Open. The combined-alpha slot is not built; its place is the spare slot. The local
  self-correlation reads the account's submitted alphas from the API, not yet run live.

## 2026-11-12 (v8: hypothesis factory)

- Changed. Rebuilt around hypotheses instead of field x template. The program picks a
  dataset (any delay-1 dataset, by Thompson draw on past round-1 results) and a field; the
  LLM states a hypothesis and writes 1-3 expressions; after each round it diagnoses (idea
  vs implementation) and decides mutate / revise / drop inside program budgets (12
  simulations per hypothesis, 6 for one revision, round-1 gate 1.0, 3 improvement
  rounds, 2 dry rounds). Children must make exactly the change they declare.
- Changed. Every simulation holds out the last 2 years as a test period. The LLM sees
  training numbers only; winners must keep a test Sharpe of 0.5 and then pass every
  platform check. Submission gates are the official delay-1 numbers.
- Changed. One new database with hypotheses, expressions, simulations, decisions and
  priors. Every LLM answer is schema-checked, cites the retrieved records and priors it
  used (uncited answers flagged) and is logged with prompt version, model and cost.
  Priors carry a Beta confidence updated from the factory's own verdicts.
- Changed. Daily LLM dollar cap and a dollars-per-stored-alpha guard; per-stage CSVs
  written during runs.
- Changed. Removed the earlier orchestrator, the v7 engine, the launchd scheduler and the
  shell launcher. Platform vocabulary moved to a private folder; a test scans tracked
  files for it.
- Open. Not yet run against the platform. Thresholds measured on v7 (round-1 gate,
  minimum gain) need re-measuring on train-period numbers.

## 2026-11-12

- Found. Funnel of the v7 design (2026-11-03 to 11-11, about 2,930 simulations): 805 ideas,
  2,406 first formulas, 156 ideas past the first gate (19%), 13 formulas past the regular
  line and the robustness test, 0 past the platform's submission check. The first gate lost
  the most: 648 ideas, about two thirds of all simulations. None of the 805 ideas used a
  field the template scanner had found signal in: v7 skipped that filter, and the scanner's
  output had moved to a single master table the factory did not read. In the scanner's
  own results, 64% of simulations on fields with signal reach the first gate's Sharpe
  level, against 10% elsewhere.
- Changed. Per-stage funnel CSVs in the reports folder, refreshed during a run and by the
  read-only `alpha-factory funnel` command. The scanner's master table is read; v7 mines only
  datasets and fields with scanner signal; first formulas that repeat a scanner formula's
  structure are rejected (originality check after AlphaAgent). Thresholds are unchanged.
- Open. Whether the first-gate pass rate rises in a live run; signal fields are a limited
  supply (about one day of simulations) that grows as the scanner runs.

## 2026-11-11

- Changed: repository cleanup to professional standards, with no change in behaviour.
  Stale notes, specs and duplicate policy/prompt copies removed; `tools/` became `scripts/`;
  secrets can come from environment variables (`.env.example`); dependencies pinned in
  `requirements.txt`; black adopted as formatter; English comments, docstrings and named
  constants throughout the factory; tests for secret loading; one README replaces the
  `docs/` folder.

## 2026-11-10

- Changed. Documented the research and release contracts. Added a versioned paired
  refinement protocol with durable assignment, settlement and a fixed-rule comparison.
- Changed. Added `review recheck` for existing candidates and their deferred platform checks.
- Ran. Offline: 388 passed, 5 skipped, 87.16% branch coverage. A restart test interrupts
  polling after the fake platform accepts a batch and confirms zero additional creates.
- Ran. Live recovery with both daily caps at zero: an expired progress URL recorded its nine
  children as lost and created nothing new. Ten saved candidates were re-checked; none
  reached the review list.
- Ran. First live canary (10 children): the worker was stopped before its first poll; a new
  worker reconciled ten distinct results to the ten original candidates with no duplicates.
- Ran. Expanded canary (cumulative cap 100, paired refinement trial on): 40 distinct results
  matched 40 candidates across six batches; no duplicates or unresolved batches.
- Found. Three paired-refinement trials settled; the model and the fixed rule chose the same
  fix each time, so comparative benefit is still unmeasured. No new review candidates.
- Open. Full-volume and scheduled acceptance need observation across a real quota reset.

## 2026-10-31

- Changed: README now leads with `alpha-factory`; broken link to a removed file fixed; this
  changelog added.

## 2026-10-30

- Changed: explicitly authorized, expiring quarantine for an unresolved batch (`16823fe`).
- Changed: an authorized run continues through the current allocation instead of stopping at a
  fixed time (`c3af9ab`).

## 2026-10-27

- Changed: the factory owns its ledger before authentication; a competing startup is rejected
  (`081a2d4`).
- Changed: private session state is written atomically, so an interruption keeps the previous
  complete state (`75c2aef`).
- Changed: reconciliation evidence is stored before a result is quarantined (`8aa96ae`).

## 2026-10-26

- Changed: budgets, reconciliation, recovery and promotion gates hardened (`d9cc5ac`).
- Changed: dataset selection restored to the scanner's results after the three-dataset pilot
  (`5e7bd17`).
- Changed: finished simulations are drained before new LLM planning; duplicate refills stopped
  (`41d526c`).
- Changed: confirmed authentication and throttle refusals stay resumable without phantom
  requests (`658782c`); completion counts labelled per invocation (`59fd598`).
- Changed: allocation day aligned with the scanner's 21:00 Pacific window (`0fd7e84`).
- Changed: incomplete LLM output is rejected and research decisions are preserved (`2a6da2c`).
- Changed: a biometric-verification pause survives worker restarts (`6af1abb`).
- Changed: acceptance gates and margin evidence are passed to the diagnosis step (`6d1d547`).

## 2026-10-16

- Changed: enhancement stage. A formula with Sharpe >= 1.2 that missed the pass line is first
  compared under 10-bucket volume or market-cap grouping (4 tries), then the best one gets a
  conditional-trading wrapper (2 tries) (`0842777`).

## 2026-10-15

- Changed: second official run restricted to the 3 datasets that showed signal on 10/15; design
  version v5, counting restarted (`097d91f`).
- Changed: scout 8 field groups first; if none passes 0.8 the dataset is dropped, otherwise more
  groups are added until the dataset budget is used (`9294c79`).
- Changed: extra groups when budget remains (at most 2, de-duplicated); near-miss formulas keep
  improving up to 3 rounds; variants that only change a window or number are rejected
  (`d59fced`).
- Changed: first official run capped at 300 simulations; a cheaper model writes formulas
  (`06ad51f`).
- Fixed: an LLM outage stops the day without mislabelling datasets (`9717213`).

## 2026-10-14

- Changed: current design. The LLM reads all field descriptions and forms groups, writes formulas
  per group, then diagnoses the full history; operator argument counts are checked against the
  platform definition (`fcd42b3`).
- Changed: statistical redesign following ten written questions on noise, thresholds and budget
  (`a21f6ad`).

## 2026-10-09

- Changed: no control arm; datasets already judged by the template scanner go first so results
  compare like for like (`e4c2f5a`).

## 2026-10-06

- Changed: high turnover is a failing check to fix by raising decay; only |Sharpe| > 3 is treated
  as suspect (`4898d9d`).

## 2026-10-05

- Changed: design v1, steps 1 to 9: dataset choice by coverage (>= 60%), idea tables, first tests,
  improvement, luck and robustness checks, daily run (`bacec6e`, `f6d7fa3`, `460e106`).
- Changed: region evidence compares first formulas only, never improved ones (`817613c`).
- Changed: no carrying forward for news and price data (`6fa546c`).

## 2026-10-04

- Added: statistical pipeline: sample, test against noise, allocate by evidence (`3ef2d28`).
- Fixed: login cookie handling (`b172bdd`, `b71ab08`, `e1d0006`); invalid-settings rejections
  fail only that formula (`d25a238`).

## 2026-10-03

- Added: first build of the factory: ledger and cell planner, simulator with pacing and resume,
  expression generators with local pre-checks, idea library and LLM layer, research loop,
  selection, dashboard, `alpha-factory` CLI, config file and scheduled run.
- Added: mining without an LLM and recovery of strongly negative signals (`e1024e3`).

## 2026-09-09 to 2026-09-19

- Added: `alpha-lab` in six milestones: offline auditable engine, knowledge and LLM layer,
  authorized live adapter, MCP interface, portfolio documents, daily production workflow.
- Fixed: concurrency default and a group-classification false positive (`643be4c`); a crash when
  resuming a candidate left SIMULATING after an interrupted retry (`bb69fd4`).
