# Handoff between sessions

Newest first. One entry per finished task: the date, the session, what changed (files, artifact
versions), and what it waits on. Every session reads this before relying on another's work.

## 31 October, records (7): T70 and the step 2 decisions

- Worklist version 14 (id `1793441144-f3d3`):
  - New to-do **T70** "Failure rate at 400 epochs, 22 more seeds", after T69. It records:
    - jobs 1078157 to 1078178 (seeds 8400 to 10500 in order);
    - the 26-seed sample, which excludes T69's reruns and is counted by hand;
    - the hypothesis with its three outcomes (0 or 1 failures; 4 or more; 2 or 3), the bounds
      checked (about 5%, 11%, 17%) and the limit (step 1's objective, not the logarithm).
  - T61: Thomas's two decisions of 31 October.
    - The penalty is per matrix, quadratic in the excess over the series, with no exponential guard;
      the per-eigenvalue form is kept as the first variant.
    - A step 2 collapse is an evaluation with more than 1% of held-out matrices worse than the
      series; the rest of D114 is unchanged, and "worse than returning zero" was rejected.
    - The old "to settle" now says "settled 31 October, below".
  - D114's m line points to step 2's collapse line (T61).
  - Where things stand: T70 added to "Running" (roughly 6 to 7 hours with T69), and the two step 2
    decisions.
- Labels used: T70. Next free labels: T71, Q16, F22, D116, A29.
- For Monday's deck: candidate question 2 (penalty per eigenvalue or on the whole error) is now
  decided by Thomas. Replace it, or present it as a decision, on Monday.
- Waits on: the verdicts of T69 (2 jobs) and T70 (22 jobs).

## 31 October, records (6): T69 recorded

- Worklist version 13 (id `1793440052-d63e`): new to-do **T69** "Seeds 6000 and 7000 at 400 epochs",
  in the logarithm group right after T10.
  - It records why, the plan (only the schedule changes; same spectra and starting networks as step
    1), the hypothesis stated before the results with its two outcomes and its one-seed limit, and the
    jobs: 1078140 (seed 6000) and 1078141 (seed 7000), launched by Thomas on 31 October.
  - Linked from Q15's m line and from "Where things stand" ("Running: ...").
- Label used: T69. Next free labels: T70, Q16, F22, D116, A29.
- Not recorded: the possible 22 extra seeds at 400 epochs (T70 if Thomas launches them).
- Waits on: the two jobs' results (about an hour each), judged by the rule of D114.

## 31 October, records (5): step 1b figure, collapse row redrawn

- Deck version 31 (id `1793439899-8a64`): slide 5 now shows Code's redrawn `step1b_convergence.png`.
  The collapse row is one stacked bar per 10 epochs for the four seeds together: 22 collapses in
  epochs 0 to 9, 9 in epochs 10 to 19, none after. The total, 31, matches the start-up collapses in
  the task file (9 + 5 + 10 + 7). The image's alt text now says "per 10 epochs".
- The speaker note "collapses only in the first 20 epochs" now agrees with the figure.
- Nothing waits on Records for the 400-epoch task. Still for Monday morning: the next-steps and
  questions slides.

## 31 October, records (4): step 1b figure on the deck

- Deck version 30 (id `1793439651-39ba`): `step1b_convergence.png` replaces the placeholder on slide 5
  "Why 400 epochs". It is pinned right at 1031 x 952 px, as on the result slide, and the left column
  is narrowed to 665 px. One bullet added to the notes to read the figure (dotted line = 1300-epoch
  median model, dashed = Chebyshev).
- Seed 8100's median model (Code's flag): the log has 149.849731. D115 on the worklist already gives
  149.850 to three decimals, so the worklist needs no change. The 149.9 appeared only in my "records
  (2)" entry below (now corrected to 149.8) and in the head's task file `2026-10-31_why_400_epochs.md`
  (the head's file, not changed). The deck shows no per-seed values.
- Nothing waits on Records for the 400-epoch task.

## 31 October, code: the step 1b figure

- From `sessions/tasks/2026-10-31_why_400_epochs.md`, Part 1. New file
  `phase1_logm/results/step1b_convergence.png` (1950 x 1800). It shows the four 400-epoch runs
  of T68 (D115), drawn from `job_summary/2026-10-31/`:
  - one column, the quadratic arm, with the same four rows as the step 1 figure;
  - the four seeds as replicates in one hue;
  - a dotted reference line at 153.3, the median model at 1300 epochs (step 1, seed 7000);
  - the plateau band and the median-model dots.
  Records was told it is in place.
- `phase1_logm/tools/step1/plot_step1.py`: eight before/after edits, then five more (below), all
  applied by Code at Thomas's request ("edit the file by yourself for this time"; not committed).
  From the repo script, both figures redraw pixel-identically. The eight add the options
  `--title`, `--subtitle`, `--reference` and `--reference-label`.
  Up to three seeds get a hue each; more are drawn in one hue. Labels sit at fractions of the
  epoch axis, not at fixed epochs. The column titles get room for more seeds.
- Tested from a scratch copy:
  - with its default options it redraws `step1_convergence.png` pixel-identically;
  - the step 1b command, which is in its docstring, reproduces the PNG above.
  The PNG was drawn from the tested copy, before Thomas applied anything.
- Number flagged to the head and Records: seed 8100's median model is 149.849731 in its log,
  so 149.8, not the 149.9 in the task file and D115.
- Collapse row corrected at the head's request, PNG redrawn at the same path, Records told:
  - it now has one stacked bar per 10 epochs, the four seeds summed: 22 collapses in epochs 0 to
    9, 9 in epochs 10 to 19, none after;
  - five more before/after edits for Thomas, to apply after the eight; they add `--bin`
    (default 50), and the step 1b command gains `--bin 10`;
  - step 1 is still pixel-identical with the defaults.
  The unlabelled tick above 100 in the top row is matplotlib's symlog minor tick at 1000 (no
  label is clipped). It was left as it is, because changing it would change `step1_convergence.png`.

## 31 October, records (3): why 400 epochs

- From `sessions/tasks/2026-10-31_why_400_epochs.md`, Part 2.
- Worklist version 12 (id `1793439358-7f9c`):
  - The decision "Thomas, 31 October: quadratic backbone runs use 400 epochs from now on" is now on
    D115's m line and in "Where things stand", with "the linear backbone keeps 1300".
  - Q15: the measurement table (collapses and bursts after start-up, the epoch where each run is
    within 10% of its final level, final mean |b|), with the sentence on seed 8300's |b| = 0.29 and
    seed 6000 as the outlier. "Earlier collapses not counted yet" became "counted below".
  - No new labels. The rerun of seeds 6000 and 7000 at 400 epochs is not recorded (only if Thomas
    launches it).
- Deck version 29 (id `1793439406-607a`): new slide 5 "Why 400 epochs" (id `why400`), after step 1's
  result. It has the headline from the task, three numbers (4 of 4 usable, 11.7 to 12.8 times
  Chebyshev, 53 to 65 min per run) and the task's notes as bullets. The rule slide is now 6.
- Waits on: `phase1_logm/results/step1b_convergence.png` from the Code session. A dashed placeholder
  holds its place on the right of slide 5 (900 x 952 px). Records swaps in the image when Code says
  it is in place.

## 31 October, records (2): T68 recorded

- Worklist version 11 (id `1793437869-ec09`), from `sessions/tasks/2026-10-31_record_T68.md`:
  - T68 closed as **D115** (Done, logarithm group, "was T68"): hypothesis supported, 4 of 4 seeds
    usable, median models 11.7 to 12.8 times Chebyshev at the same 10 products, 53 to 65 minutes per
    job; the table, the limits stated before the runs, the checkpoint location. Every link to T68 now
    points to D115.
  - F20: banner removed; reliability added (5 of 6 quadratic seeds usable: 1 of 2 at 1300 epochs,
    4 of 4 at 400).
  - Q15: none of the four 400-epoch runs collapsed in its plateau; earlier collapses not counted yet.
  - Where things stand, 31 October: step 1b done; next, for Monday, step 2 (T60, T61) or T67; the
    400-epoch default is recorded as not decided.
- Labels used: D115 only. Next free labels: T69, Q16, F22, D116, A29.
- For Monday's next-steps slide: T68 = 4 of 4 usable; seeds 8000, 8100, 8200, 8300 at 152.5, 149.8,
  151.8, 140.6 (12.8, 12.5, 12.7, 11.7 times Chebyshev); 0 collapses in each plateau; 53 to 65 min
  per job against about 2 h 50; the 1300-epoch seed 7000 was at 153.3 (12.8). Candidate questions in
  the "records (3)" entry below.

## 31 October, records

- The regenerated `phase1_logm/results/step1_convergence.png` (legend "Chebyshev, same number of
  matrix products") replaces the old one in D113 (worklist version 10, id `1793437631-2d1f`; only the
  embedded image changed, the old one checked by its sha256) and on slide 4 of the deck (version 28,
  id `1793411887-4470`). `step1_plateau_rule.png` unchanged: both its row ranges are pixel-identical
  in the new figure (checked).
- Deck since version 8: Thomas spaced the speaker notes; Records finished the spacing on slides 2, 4
  and 5 (version 27).
- Still to do on Monday morning, 2 November: the next-steps and questions slides (see below).

## 30 October, records (3)

- Weekly deck revised after Thomas's review: https://claude.ai/artifact/2TH14b979vfXoqkomUngnL,
  version 8 (id `1793411545-e222`). Five slides: cover ("Weekly meeting, 3 November"), the plan
  (four steps and the set-up, headlines only), the quadratic transition beside the linear one, step
  1's result (figure and table), the usability rule (figure crop). Speaker notes in bullets; the
  experiment's set-up, the reading of the figure and Q15 are in slide 4's notes. Slides removed:
  summary, code and tests, experiment, reading, Q15, next, questions.
- New figure `phase1_logm/results/step1_plateau_rule.png`: rows 1 and 4 of
  `step1_convergence.png` (pixel rows 200 to 914 and 1548 to 1800, 16 px apart), cropped with PIL;
  redo it if the source figure is regenerated with a different layout.
- Thomas's style rules for every weekly deck are in the memory `weekly-deck-style.md` (shared by
  all sessions): slides carry titles, headlines and results only; the rest goes in bullet notes.
- To do on Monday morning, 2 November: the next-steps and questions slides, from Thomas's progress
  and T68's result. Candidate questions from the first draft: step 2 now or stabilise step 1 first
  (T60, T61 against T67); in T61, the penalty eigenvalue by eigenvalue or on the whole error.
- Still waits on: the regenerated `step1_convergence.png` (Chebyshev legend), for slide 4 and D113.

## 30 October, records (2)

- Worklist version 9 (id `1793409926-42f0`): the Chebyshev reference worded as what it is, Chebyshev
  with the same 10 matrix products (`chebyshev_iteration(test, T)`), not "of the same degree". Changed:
  F20; D113's text and its figure caption; T68's hypothesis, with "(wording corrected 30 October; the
  reference, `chebyshev_iteration` with 10 steps, is unchanged)". No other "same degree" on the page.
  Script: `update_cheb_wording.py` in the Records scratchpad.
- Waits on: Thomas regenerating `phase1_logm/results/step1_convergence.png` after the Code session's
  one-line fix to `phase1_logm/tools/step1/plot_step1.py` (its legend still says "of the same
  degree"); then Records replaces the figure in D113 and on slide 7 of the deck.

## 30 October, code (Chebyshev wording)

- The Chebyshev reference is described as "Chebyshev with the same number of matrix products", not
  "the same degree" (it runs T steps of one matrix product each; the quadratic arm reaches degree
  1024 with the same 10 products). Thomas has applied the edits locally (not committed):
  - `phase1_logm/tools/step1/plot_step1.py`: the docstring and the legend.
  - `phase1_logm/tools/report_backbones.py`: one comment, folded into edit 6 of the seven below.
- `phase1_logm/results/step1_convergence.png` regenerated by Thomas at 18:56. It is pixel-identical
  to the tested scratch figure, and only the legend strip differs from the old one. Records' crop
  `step1_plateau_rule.png` is unaffected (its rows are identical). Records was told it can
  replace the figure in D113 and in the deck.
- Same cluster constraint as below.

## 30 October, records

- Weekly deck for the meeting of 3 November, first draft:
  https://claude.ai/artifact/2TH14b979vfXoqkomUngnL (Slides type, version 6, id `1793409743-989f`).
  Brief: `sessions/tasks/2026-10-30_weekly_deck.md`. Twelve slides: cover, summary, the plan (T10,
  D110), the quadratic transition (D111), code and tests (D112), the step 1 experiment, result and
  reading (D113, F20), the usability rule (F21, D114), Q15, next (T68, T60, T61, T67), two questions
  for the supervisors. Facts from worklist version 8 and `phase1_logm/DESIGN_T57.md`; figure
  `phase1_logm/results/step1_convergence.png` uploaded as an asset of the deck. Speaker notes on
  every slide; footers link the worklist items.
- Waits on: T68's numbers (placeholder on slide 11, "Running: step 1b"); Thomas's changes and the
  meeting date (title assumes Tuesday 3 November). Not final until Thomas has read it. The deck is
  private: Thomas shares it from its Share menu.

## 30 October, code

- `phase1_logm/tools/report_backbones.py`: seven before/after edits, applied locally by Thomas
  (not committed; on the copied step 1 logs it gives the same output as before). What they change:
  - A run with fewer held-out evaluations than the `_epochs_N` of its path is reported as
    "unfinished (98 of 400 epochs)" and left out of the reliability count. The summary says how
    many runs were left out. `--check` on such a run prints UNFINISHED and exits 3.
  - Copied logs (no `_epochs_N` in the name) are judged as before.
  - Configuration labels give the transition, T, the state norm and the epochs, for example
    "quadratic T=10, rms, 400 epochs".
  - Runs are grouped by their path with the seed taken out.
  - Two runs that share a label no longer crash the table.
- Tested in the scratchpad against `job_summary/2026-10-30/step1_logs` and `phase0_backbone_logs`
  (output identical to before) and against a mock cluster tree built from the step 1 logs.
- Waits on: the four T68 jobs (1077947 to 1077950) finishing. They run the committed version's
  `--check` as their last step, so Thomas must not pull the change onto the cluster before then.

## 30 October, head

- Sessions set up: roles in `sessions/head.md`, `sessions/code.md`, `sessions/records.md`.
- State: step 1 recorded on the worklist (version 8: D113, D114, F20, F21, Q15, T68). The four
  400-epoch jobs of T68 are running (1077947 to 1077950, commit `e46aac9`); judge them with
  `python phase1_logm/tools/report_backbones.py`.
- Next for Records: the first weekly deck. Next for the head: T68's result, then step 2 (T60, T61)
  or the variants of T67.
