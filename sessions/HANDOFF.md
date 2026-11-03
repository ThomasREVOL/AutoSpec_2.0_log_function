# Handoff between sessions

Newest first. One entry per finished task: the date, the session, what changed (files, artifact
versions), and what it waits on. Every session reads this before relying on another's work.

## 2 November, records (8): slide 3's notes restructured

- Deck version 66 (id `1793664657-8739`), Thomas's request. Slide 3's notes only; the slide is
  unchanged.
  - New section REJECTED (DECIDED, NOT PENDING): no normalisation (decision 4, 27 October) and no
    exponential penalty (31 October), each with its reason. They used to read "Not chosen", which
    Thomas took for "not chosen yet".
  - WHAT IS OPEN is now "AVERAGE r OR log r?": what the choice is, then the log form as proposed
    for now (DESIGN_STEP2 §3, Thomas to confirm, with μ = 1) and three reasons, then the measurement
    that settles it. The "scale of r" wording is gone.
- No facts added beyond the design note, the brief and the earlier notes.

## 2 November, records (7): the Paterson-Stockmeyer note

- From `sessions/tasks/2026-11-02_paterson_stockmeyer_note.md`; numbers from
  `phase1_logm/results/step1_chebyshev_ps.md`. Written "Paterson-Stockmeyer" with a hyphen everywhere
  new (no long dashes).
- Worklist version 20 (id `1793658425-7259`):
  - New finding **F23** "Chebyshev with Paterson-Stockmeyer", placed after F20: the method, the table
    (degree 10 / 25 / 36: 12.0 / 64.7 / 127.1, residual 0.948 / 0.815 / 0.715), 1.18 times (1.11 to
    1.24) and 1.21 for seed 7000, the residual comparison, the eigenvalue-level limit, the step 2
    remark, Thomas's decision to keep the degree-10 reference, the sources.
  - T62: "about 2√m products for degree m" is now "degree s² for 2s − 2 matrix products, so degree 36
    for 10", linked to F23.
  - Not in the brief: F20 ends with one sentence pointing to F23.
- Deck version 64 (id `1793658565-d310`):
  - Slide 5: the visible line under the D114 line; F23 in the footer. Notes: THE CHEBYSHEV COMPARISON
    rewritten and PATERSON-STOCKMEYER added. This also corrects my wrong "about degree 25 with 10".
  - Slide 9: small print "(… 0.946; at degree 36 with Paterson-Stockmeyer, about 0.72, slide 5)";
    F23 in the footer; the notes bullet after the residual one.
  - Slides 7, 8 and 10: the pointer bullet, first under "If asked".
  - Notes limit (4000 characters): the brief's slide 5 notes came to about 4900. The new bullets are
    shortened (no fact dropped except that the "on one vector" point is said once, in THE CHEBYSHEV
    COMPARISON). Slide 5's OPEN (Q15) section moved unchanged to the end of slide 8's notes, after its
    Q15 limit bullet. Slide 9's caveat bullet now points to slide 5's notes for Newton-Schulz.
- Label used: F23. Next free: T72, Q16, F24, D119, A29 (CONTEXT.md still says F23).

## 2 November, records (6): the loss slide; deck notes reorganised

- Deck version 61 (id `1793656730-90eb`), eleven slides.
  - New slide 3, "The loss" (`loss`), from `sessions/tasks/2026-11-02_loss_forms_slide.md` with the
    head's update: a "Fixed" band (the series s, then r per matrix); three cards (log form, proposed;
    plain form; per eigenvalue, variant); "To choose: the spread of r, measured before the runs.
    μ = 1 to start."; footer T61, D110. Notes as in the brief, with the four points from slide 2's old
    notes under "If asked" of WHAT IS FIXED. One merge: "after scaling log λ runs from 0 to about
    −15" is said once (in "Expect"), and the "no normalisation" bullet no longer repeats it.
  - Slide 2: the series, r and loss lines removed ("Loss: Frobenius, relative to the truncated
    series" kept); its notes section LOSS AND ITS SERIES is now "LOSS: See next slide".
  - deck.json: `loss` after `plan`; s2 reads "The plan of 27 October, the loss and the quadratic
    transition". Page numbers 4 to 11 after it; the result slide's "(slides 6 and 7)" is now
    "(slides 7 and 8)".
  - Thomas's request: the result slide's notes have a new section, THE CHEBYSHEV COMPARISON: fair at
    equal matrix-matrix products for log(A) as a matrix; on one vector (f(A)b, CG) it flatters the
    quadratic arm (10 matrix-vector products against 10 matrix-matrix products); if asked,
    Paterson-Stockmeyer reaches about degree 25 with 10 matrix products (T62), and Newton-Schulz is
    the matrix-product method for a linear solve (question 4).
- Deck version 63 (id `1793658222-c853`), Thomas's request: slide 3's notes say why the penalty is
  per matrix. The reason is T61's (31 October): per eigenvalue would tie the recurrence to the series
  near λ = 1, where the series is nearly exact. Under "If asked", the series' error by eigenvalue,
  computed for the notes: about 1e-13 at λ = 0.9, 4e-5 at 0.5, 0.16 at 0.1, 12 at log λ = −15.
- Earlier the same day, at Thomas's request (no entry then): deck version 58 reorganised every
  slide's notes (the slide's points first, then "If asked:"); version 59 put the loss formula on
  slide 2, now moved to slide 3.
- Still open: slide 10 says "two seeds each" for step 2's runs, against DESIGN_STEP2 §8 (four
  quadratic seeds, two linear), to confirm by Thomas.
- No labels used.

## 2 November, records (5): Phase 0's rule on the 17 Phase 0 runs

- Asked by Thomas in a comment on slide 5 of the deck: how many Phase 0 runs are usable under the
  old rule. Answer: 9 of 17 under Phase 0's rule (F14), against 12 of 17 under D114.
- Method: the backbone rule of `tools/screen_models.py` (`parse_log`, `backbone_quality`: the median
  of the last 300 held-out evaluations within 0.5 of the best), applied to the 17 logs in
  `job_summary/2026-10-30/phase0_backbone_logs/`. Read-only; no code changed.
- Results: all nine also had their last best save after the first tenth of training. The 8 failures
  have gaps of 0.77 to 927, and seed 6100 also had its last best save at epoch 127. One run passes
  narrowly: spike 0.9, seed 9400, with a gap of 0.4997.
- Deck version 47 (id `1793648476-d0bd`): slide 5 shows "9 of 17 under Phase 0's rule" under
  "12 of 17"; the details are in the notes. The comment thread is replied to and resolved.
- Worklist version 19 (id `1793648524-b65a`): F21 now has the same comparison and its source.
- No labels used.

## 2 November, records (4): questions slide, step 2 decisions

- Deck version 38 (id `1793646440-9aca`), ten slides; the deck for 3 November is complete.
  - New slide 10, "Questions for you", dark, four cards, with short context on the slide and the
    head's full text in the notes:
    - Q1, decided unless you object: the per-matrix penalty;
    - Q2, decided unless you object: scaling with ε = 0.5, rescaling after every step but the last,
      step 1's spectra for now;
    - Q3, your view: training stability, the rule and the schedule (F22, D114, D115, D117);
    - Q4, your view: check step 1 against Newton-Schulz, or go straight to T62.
    - The notes also record that log(A)b was dropped.
  - Slide 8: the vector row is marked "(not our target)"; the matrix-vector shortcut is out of the
    headline; a note says the target is log(A) as a matrix (Thomas, reaffirmed 2 November).
  - No long dashes on any slide (checked).
- Worklist version 18 (id `1793646514-28dc`), Thomas's decisions of 2 November:
  - T60: ε = 0.5 with the simulated estimate, which puts A's largest eigenvalue between 1/3 and 1
    and replaces step 1's random factor; step 1's spectra kept, harder spectra later (T66). The old
    "to decide" is marked.
  - T61: the state is rescaled after every step except the last.
  - D118: the target is log(A) as a matrix, not log(A)b (reaffirmed).
  - Where things stand: the three decisions; DESIGN_STEP2.md being written by the head.
- No new labels. Next free labels: T72, Q16, F23, D119, A29. D118 was used for T71 (the head's
  message still listed D118 as free).

## 2 November, records (3): inference cost recorded

- Worklist version 17 (id `1793646284-50c6`): T71 closed as **D118**.
  - Time table (n = 1024 to 4096) and the ratios: quadratic over a minimal linear step 1.2 to 1.3
    at large n; linear on one vector 230 to 250 times faster at n = 4096.
  - Precision table: float64 about 1e-13 for both; float32 about one digit more lost by the
    quadratic arm.
  - Verdict: the hypothesis stated before measuring holds. Limits and sources included.
  - Every number was checked against `phase1_logm/results/inference_time.md` and
    `inference_precision.md`.
  - "Where things stand" now gives the result.
- Deck version 37 (id `1793646287-1ca6`), slide 8 "What the quadratic transition costs at inference":
  - New headline: "... for 1.2 times the time at large n; it gives up the matrix-vector shortcut and
    loses about one digit more in float32".
  - The time row gives n = 4096 values in float64 and float32; the precision row gives medians. The
    footer links D118.
  - The notes carry the TIME and PRECISION sections.
  - The residual row keeps the log values (0.759 against 0.944 and 0.952). Code's "0.75 against
    0.96" is the median over its 20 test matrices, and is in the notes.
- Labels used: D118. Next free labels: T72, Q16, F23, D119, A29.
- Waits on: the questions slide from the head.

## 2 November, code: inference cost of the quadratic transition (T71, Parts A and B)

- From `sessions/tasks/2026-11-02_inference_cost.md`. New files only, nothing for Thomas to apply.
- Part A, time: `phase1_logm/tools/inference/time_recurrence.py` wrote
  `phase1_logm/results/inference_time.md`. It times 10 steps on one CPU (i7-12700H, 14 threads,
  torch 2.5.0) with random coefficients, at n = 256 to 4096, float64 and float32.
  - At n = 2048 to 4096 the quadratic step takes 1.18 to 1.34 times a dedicated linear step's time,
    and both stay within 1.1 to 1.8 times 10 bare products. At n = 4096 in float64: 9.1 s, 7.7 s and
    6.8 s.
  - The linear arm applied to one vector is 230 to 254 times faster at n = 4096.
  - Below n of about 1000, the n-squared work and per-operation overheads dominate.
  - The first run was redone: its linear version did an extra product, and its methods were timed
    one after another, so heating penalised the later ones.
- Part B, precision: `phase1_logm/tools/inference/dense_precision.py` wrote
  `phase1_logm/results/inference_precision.md` (and `.csv`). Six models, copied by Thomas to
  `job_summary/2026-11-02/inference_ckpts/` (with `index.txt`, their cluster paths):
  - the 400-epoch quadratic seeds 8000, 8300 and 9900 (`plateau_model.pth`);
  - the 1300-epoch quadratic seed 7000 and linear seeds 6000 and 7000 (`final_model.pth`).
  Each ran on 20 dense matrices at the training sizes 100 to 2000, against the eigenvalue result in
  float64. Relative error, median:
  - float64: linear 6e-15 to 8e-15, quadratic 3e-14 to 5e-14;
  - float32: linear 1.5e-6 to 3e-6, quadratic 5.5e-6 to 1e-5 (worst 5e-5, at n = 2000).
  The hypothesis holds: float64 is exact; in float32 the quadratic arm loses about one digit more,
  and the residual is unchanged to 4 digits.
- Both parts went to the head and to Records. Records has filled slide 8 (deck version 36 for the
  precision row) and closes T71.

## 2 November, records (2): deck order

- Deck version 35 (id `1793645680-e833`). At Thomas's request the usability rule moved to slide 5,
  right after step 1's result, because the slides after it use "usable" and "plateau".
- New order: cover, plan, transition, result, rule (5), why 400 epochs (6), reliability (7),
  inference cost (8), next (9). Page numbers and slide 4's note updated to match.
- The questions slide, when the head sends it, goes after "Next" as slide 10.

## 2 November, records: reliability at 400 epochs, inference cost, next steps

- From `sessions/tasks/2026-11-02_reliability_400.md` (Parts 2 and 3) and
  `sessions/tasks/2026-11-02_inference_cost.md` (Part C).
- Worklist version 15 (id `1793644730-151d`):
  - T69 closed as **D116**: the four-run table, the reading ("both played a part"), the one-seed
    limit.
  - T70 closed as **D117**: 26 of 26 usable, below 10.9%, the 0.9%, quality 11.7 to 13.2 times
    Chebyshev, the limit.
  - New finding **F22** "Collapses at 400 epochs", placed after F20 (it qualifies F20's reliability):
    13 of 26 collapse after start-up, the latest at epoch 335, none in a plateau, with the per-seed
    counts.
  - F20's reliability line: 1 of 2 at 1300, 26 of 26 at 400 (28 of 28 with the reruns).
  - Q15: F22's numbers in a "2 November" paragraph. "The outlier" is kept but marked "corrected 2
    November, below": seed 6000 is the most collapse-prone of 28 runs, with four seeds close.
  - D115's m line: "reliability measured since: 26 of 26 (D117)".
  - Where things stand, 2 November: step 1 done; next, step 2 and its design note.
- Worklist version 16 (id `1793645218-e02f`): new to-do **T71** "Inference cost of the quadratic
  transition", after T10. It has the construction table, the residuals (0.759 against 0.944 and
  0.952, Chebyshev 0.946), and Part B's hypothesis stated before measuring. Linked from "Where things
  stand".
- Labels used: D116, D117, F22, T71. Next free labels: T72, Q16, F23, D118, A29.
- Deck version 34 (id `1793644929-f6cb`), nine slides:
  - Slide 5 "Why 400 epochs": notes corrected ("in T68's four seeds"; reliability points to the
    next slide).
  - Slide 6 "Reliability at 400 epochs": new, with Code's `step1_reliability_400.png` (1120 x 768,
    right) and three numbers (26 of 26, 13 of 26, 11.7 to 13.2).
  - Slide 7 "What the quadratic transition costs at inference": new; a table whose time and
    dense-precision rows say "not measured yet".
  - Slide 9 "Next: step 2": new.
  - Slide 4: headline now says "At 1300 epochs"; a SINCE note was added.
  - Cover notes: brought up to date.
  - No summary slide exists (Thomas removed it on 30 October), so nothing to update there.
  - The rule slide is now 8.
- Waits on:
  - the questions slide (the head sends it today, after the step 2 design note);
  - Code's Parts A and B (time, dense precision), which fill slide 7's last two rows and close T71.

## 2 November, code: the reliability figure

- From `sessions/tasks/2026-11-02_reliability_400.md`, Part 1. Two new files, nothing for Thomas
  to apply:
  - `phase1_logm/tools/step1/plot_collapses.py`; its command is in the docstring, and the defaults
    draw the figure: `python phase1_logm/tools/step1/plot_collapses.py`;
  - `phase1_logm/results/step1_reliability_400.png` (2100 x 1440).
- The figure: one row per run, a tick at each held-out collapse on the fraction of training, each
  row's start-up, cool-down and plateau shaded, and its collapses after start-up at the right end.
  The 26 seeds of T70 are sorted by those counts; seed 6000 and seed 7000 follow, each at 1300 and at
  400 epochs. On the right, each median model in times Chebyshev: a dot if usable, a cross if not.
  One hue; only seed 6000 at 1300 epochs is in the accent.
- Verdicts and median models come from `report_backbones.read_run`, the held-out values from its
  `HELD` pattern. Every number in the task file was re-measured and holds: 13 of 26, 175 collapses
  after start-up, seed 10000's last at epoch 335, the T69 table.
- Records told (as autospec-2-0-log-function-84); the head too.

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
