# Handoff between sessions

Newest first. One entry per finished task: the date, the session, what changed (files, artifact
versions), and what it waits on. Every session reads this before relying on another's work.

## 11 November, code (autospec-2-0-log-function-a3): depth and penalty runs, first 5 of 8

- **New results file** `phase1_logm/results/step2_depth_and_penalty.md`, from `t_curve.py` on s2_first plus
  `job_summary/2026-11-11/s2_T20_w0.3`, `s2_T15_w0.3` and `s2_T10_w1`. Tables:
  `job_summary/2026-11-11/step2_t_curve_partial.md`.
- **All 5 are usable** and took off at epochs 7 to 18. T = 20's training penalty spikes to 1.8e8 and 2.8e9 early, but
  nothing degenerates in the plateau (range at most 4.6).
- **A1 refuted.** At T = 20, Chebyshev with the true extremes reaches the learned error with 20 to 26 products from
  κ = 1e3 up. Its products per learned product fall from 1.6 to 1.8 (T = 10) to 1.0 to 1.3 (T = 20). The error does
  fall 4 to 9 times above κ = 1e3.
- **A2 holds marginally.** Failures go from 1.8% to 1.5 to 1.7%, all from κ = 1e2 to 1e3; below 1e2 they stay at 100%.
- **B refuted on seed 8000.** From 1e2 to 1e3, w = 1 has 75 failures against 74, and it is 0.2 to 0.33 digits worse
  from 1e2 to 1e4.
- **A3 (T = 6)** waits.
- **Waits on:** T = 15 seed 8100, w = 1 seed 8100, and both T = 6 seeds. Then rerun t_curve.py with all folders and
  update the file.
- **Pending with Thomas:** `sessions/tasks/2026-11-10_time_logm_note.md`. Two edits to `real_matrices.py` wait behind
  it.

## 11 November, code (autospec-2-0-log-function-5d): real matrices written up; the T-curve tool ready

- **Part 3 results and reading** are in `phase1_logm/results/step2_fixed_accuracy.md` ("Part 3", "Results"), from Thomas's
  run of 10 November 23:40 (`job_summary/2026-11-10/step2_real_matrices.md`). All 4 hypotheses hold; hypothesis 2 more
  sharply than predicted.
  - 8 of 11 matrices were fetched from NIST; gr_30_30, bcsstk27 and nasa2146 were not.
  - Within the training range (κ up to about 5e5), the learned error is 0.5 to 2.7 times that of built matrices of the
    same κ.
  - Above about κ = 1e6 every model fails (1138_bus 18% or more; bcsstk21 and bcsstk15 diverge).
  - 685_bus (κ 4.2e5, n 685) is on an edge: rerun on its own, seed 8100 also diverges. The scale draw u depends on the
    matrix's position in the folder.
  - Chebyshev with the true extremes is faster on the GPU on 3 of 4 measured matrices.
  - torch's float32 eigh returns NaN on bcsstk15.
  - 685_bus's timing rows were inflated about 3.5 times (rerun alone: learned 18 ms on the GPU and 93 ms on the CPU), and
    are not used.
- **New tool** `phase1_logm/tools/step2/t_curve.py`, for the runs of 10 November evening (T = 6, 15, 20 and penalty weight
  1). Smoke-tested with s2_first and an untrained T = 6 placeholder.
  - The learned error at T products, by band, beside the products Chebyshev-PS and ISS-NS need for it.
  - Failures against s_1024 and s_11, and mean digits by band, per model.
  - Models are tagged "q T<T> w<w> s<seed>". `kappa_bands.load_models` handles T ≠ 10, but names models by seed alone, so
    it cannot mix configurations of one seed.
  - Run, once the runs are copied: `python phase1_logm/tools/step2/t_curve.py --models job_summary/2026-11-10/s2_first
    job_summary/2026-11-11/<folders>`.
- **Pending with Thomas:** `sessions/tasks/2026-11-10_time_logm_note.md` (one docstring edit).
- **Queued until it is applied** (not given yet, to avoid stacking): two edits to `real_matrices.py`. Seed u by the
  matrix's name, not its position, and time one matrix per process.

## 10 November, code (autospec-2-0-log-function-ab, then -1f after a reload): fixed accuracy, parts 1 and 2, and Chebyshev in float32

- **Task:** `sessions/tasks/2026-11-10_fixed_accuracy.md`, parts 1 and 2, plus the head's two additions (Chebyshev in the
  timing table; Chebyshev by Paterson-Stockmeyer in float32). Results, with hypotheses written before each run:
  `phase1_logm/results/step2_fixed_accuracy.md`.
- **New tools** in `phase1_logm/tools/step2/`:
  - `fixed_accuracy.py`: products to reach a relative error by κ band; ISS-NS, the series (exact tail by Gauss-Laguerre),
    Chebyshev (FFT coefficients), least squares (oracle) and the learned models;
  - `cheb_ps.py`: Chebyshev by Paterson-Stockmeyer in the Chebyshev basis, exact product count (checked), and the
    float32 test;
  - `time_fixed_accuracy.py`: wall time to reach the learned accuracy, with a `--devices` option.
- **Tables** in `job_summary/2026-11-10/`: `step2_fixed_accuracy.md`, `step2_time_fixed_accuracy.md` (its GPU rows are
  invalid, see below), `step2_time_fixed_accuracy_gpu.md` (the GPU rerun), `step2_cheb_ps_float32.md`.
- **Findings:**
  - At the learned models' own accuracy, ISS-NS needs 35 to 55 products, but Chebyshev with the true extremes (the
    network's information) needs only 7 to 20. Against Chebyshev the learned recurrence is 1.2 to 2 times cheaper from
    κ = 3e2 up, level from 1e2 to 3e2, and more expensive below.
  - Float32 needs the same Chebyshev products as float64 at the learned accuracy.
  - In wall time, Chebyshev is as fast as the learned recurrence up to n = 2000 and slower at 4000; ISS-NS takes 1.4 to
    4.3 times the learned time.
  - The learned models meet 1e-3 only below κ = 1e3, and nothing at 1e-4 or tighter.
- **Timing artifact:** a GPU case timed right after scipy's logm runs 4 to 13 times slower. The first run's learned GPU
  rows were hit; the GPU rows were rerun on their own. Timing tools should not interleave logm with GPU cases.
- **Part 3 (real matrices):** the tool `phase1_logm/tools/step2/real_matrices.py` is built and smoke-tested on 2D Laplacian
  stand-ins (`job_summary/2026-11-10/step2_real_matrices_standin.md`), and the hypotheses are written. It waits on Thomas
  fetching 11 SuiteSparse matrices into `job_summary/real_matrices/`, since this machine gets HTTP 403. The list is in the
  results file, "Part 3".
- **Pending for Thomas:** one docstring edit, `sessions/tasks/2026-11-10_time_logm_note.md`.

## 10 November, code (autospec-2-0-log-function-41): step 2's first runs evaluated; ISS-NS baseline; timing

- **New tools** in `phase1_logm/tools/step2/`:
  - `kappa_bands.py`: by κ band and size; s_11, Chebyshev 11 and 36, and least-squares fits LS 11 and 36 per matrix;
    the Chebyshev-equivalent degree;
  - `dense_check.py`: dense SPD matrices against scipy logm, Oleg's inference condition;
  - `edge_grid.py`: mapped κ of 3e5 and 1e6, and the grid between and beyond the eigenvalues;
  - `iss_ns.py`: inverse scaling and squaring with Newton-Schulz roots, T62;
  - `time_logm.py`: wall time against logm and eigh.
- **Outputs** in `job_summary/2026-11-10/`: `step2_kappa_bands.md` (and its CSV), `step2_dense_check.md`,
  `step2_edge_grid.md`, `step2_iss_ns.md` (and `_configs.pt`), `step2_timing.md`.
- **Results:**
  - `phase1_logm/results/step2_first_runs.md`, "Results (10 November)": hypotheses 1, 4 and 5 hold. 3 holds except "most
    at large κ". 2 is refuted as written because Chebyshev 11 is not the optimum under a sum-of-squares loss; against
    LS 11 the linear arm is within 0.03 to 0.08 digits, so the pipeline check passes.
  - New file `phase1_logm/results/step2_baselines.md`: part A (ISS-NS; the learned 10 products are worth about 50 ISS
    products, and ISS has 0 failures from 45 products on) and part B (timing).
- **No edits to existing files.** Nothing is pending for Thomas.
- **Open:** Q22, the network fed the probe's estimates. A spectrum-aware Newton-Schulz (per-step coefficients from λmin)
  is not in the ISS search.

## 11 November, records (autospec-2-0-log-function-98): results slides for Michael's talk, first version (v3)

- New Slides artifact: https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj, version 3 (1794430872-a54f). It follows
  the 3-slide outline Thomas approved "for now, to be checked after future results"; head's message.
- No design system exists for the account, so it uses the weekly deck's look (IBM Plex Serif and Sans, the same
  colours).
- Slides:
  - Cover: a placeholder, since the title comes last.
  - Phase 0: three cards:
    - reproduced within 0.3% (F1);
    - under 3.4% change with a longer probe, against up to 2.7 times for Chebyshev (F18);
    - a Chebyshev given the probe's interval matches on 6 of 6 (F2).
    Headline: the advantage is the information.
  - Step 1: a new figure, `phase1_logm/results/step1_kappa_talk.png` (new tool
    `phase1_logm/tools/step1/plot_kappa_talk.py`, the same data as the weekly slide 16, log input only, y axis in
    series terms). Beside it, 12,000 to 18,000 terms on average, 8 times the best composition at κ = 1e6, and still
    below it under κ ≈ 6e3.
  - Step 2:
    - headline "On par with the best classical polynomial given the same spectral information", marked "to confirm";
    - a table from F37 and T88: products for the learned accuracy at 10 and 20 steps (Chebyshev 16 to 18 and 20 to 26;
      ISS-NS about 50 and 70 to 80);
    - a dashed placeholder panel for realistic dense matrices (T94, Thursday);
    - one "Open" line.
- Notes are bullets in Michael's voice, with no dashes. Not seen rendered.

## 11 November, records (autospec-2-0-log-function-62): Oleg's reply, realistic dense, depth and penalty (worklist v41)

- From the head's message after Oleg's reply to the recap. Script: scratchpad `wl/update_oleg_1111.py`, from v40.
- New items:
  - D151 (decided): Oleg's reply. Realistic dense matrices first, for Michael's talk; fixed accuracy not the main
    priority; only the results slides.
  - T94: step 2 on realistic dense matrices. It is Code's task (due Thursday 12 November, evening), placed before T88,
    with the head's hypotheses.
  - F37: more steps and a heavier penalty, from `phase1_logm/results/step2_depth_and_penalty.md`. A Partial banner
    stays until the last 3 runs land. Its content:
    - T = 20 lowers the error 4 to 9 times from κ = 1e3 up;
    - Chebyshev needs 1.6 to 1.8 times the learned products at T = 10, falling to 1.0 to 1.3 at T = 20, so A1 is
      refuted;
    - the failures fall only from κ = 1e2 to 1e3;
    - w = 1 does not reduce them (seed 8000).
- Notes on existing items:
  - T88: not the main priority (Oleg);
  - T90: the F37 result;
  - T91: scope reduced to 2 to 3 results slides;
  - T92: a Progress banner, sent to Oleg, who replied;
  - the status block gets an 11 November bullet.
- Next free labels: T95, Q23, F38, D152, A32.
- Michael's slides: a 3-slide outline is with Thomas (Phase 0, step 1, step 2 with a place for T94). The step 2 wording
  is his.

## 11 November, records (autospec-2-0-log-function-62): F36 from Code's Part 3 write-up (worklist v40)

- F36 is rewritten from Code -5d's Part 3 in `step2_fixed_accuracy.md`, and the Pending banner is lifted.
- Corrections to v39:
  - the in-range ratio is 0.5 to 2.7, and bcsstk10 matches the training-sizes set;
  - 685_bus is on an edge: seed 8100 also diverges with another norm-estimate draw;
  - 685_bus's timing rows are not used. On GPU, Chebyshev is faster on nos5, nos3 and bcsstk09 (1.3 to 1.7 times), and
    the learned recurrence is 1.1 times faster on bcsstk10. ISS-NS is faster than the learned recurrence on the same
    three;
  - for 1e-2, Chebyshev needs 13 to 53 products and ISS-NS 40 to 100;
  - eigh is 16 to 1800 times more accurate.
- F36 also notes the two `real_matrices.py` fixes waiting with Code. Script: scratchpad `wl/update_f36code_1111.py`.
- Last night's runs (CONTEXT item 7) are not in the worklist yet. They wait for Code's
  `step2_depth_and_penalty.md`, as the head asked.

## 11 November, records (autospec-2-0-log-function-20): F36 real matrices, T88 progress (worklist v39)

- Head's message (autospec-2-0-log-function-05). Sources: `job_summary/2026-11-10/step2_real_matrices.md` and
  CONTEXT.md item 5, "Part 3 result". Script: scratchpad `wl/update_real_1111.py`, from v38.
- F36, "Step 2 on real matrices", at the top of Findings. It has a Pending banner until Code writes Part 3 into
  `step2_fixed_accuracy.md`. Its contents:
  - 8 NIST matrices; the 3 that were not fetched are named;
  - the dense route equals the eigenvalue route;
  - within the training range, the errors match built matrices to a factor of 3 (Code's hypothesis 1), with the
    built band medians given for reference;
  - above κ ≈ 1e6 every model fails;
  - Chebyshev needs 9 to 17 products and is faster on GPU on 4 of 5 in-range matrices; inverse scaling and squaring is
    faster on the same four; torch float32 eigh gives NaN on bcsstk15.
  - Links to T66, D149, T93, D150, Q22 and T88.
  - Note against the head's wording: nos5's error is about 0.6 times the built band median, so "1 to 3 times" became
    "within a factor of 3".
- T88: a Progress banner, parts 1 to 3 done, with the products and time claims, slide 24b and F36.
- T89: a 10 November line on the fixed-accuracy qualification.
- Status, dated 11 November: the 50-products claim qualified by Chebyshev's 7 to 18, plus F36.
- Labels: next free T94, Q23, F37, D151, A32.
- Still open:
  - Thomas to confirm whether his page edits were lost in deck v135;
  - the outline of Michael's deck, waiting on Thomas's three choices;
  - the step 2 wording, held.

## 10 November, records (autospec-2-0-log-function-14): weekly deck v135, slide 24b and dated corrections on 23 and 24

- Head's message, after Code's confirmed `step2_fixed_accuracy.md`, parts 1 and 2 and the float32 check.
- New slide 24b, "Step 2: time to reach the same accuracy", placed after slide 24 and labelled "24b" so the presented
  numbering stays.
  - The rerun of part 2, at GPU float32 n = 1000, 2000 and 4000, and CPU float64 n = 2000.
  - Columns per method: products, time, and "relative error vs logm" in its own column. The methods are learned,
    Chebyshev with the true extremes, inverse scaling and squaring, and eigh.
  - Headline: Chebyshev is as fast up to n = 2000.
- Slide 23: the wall-time small print is replaced by an amber "Correction, 10 November" line (products against
  Chebyshev). The notes open with a correction block on products, wall time and accuracy. The headline is left as
  presented.
- Slide 24: an amber correction line under the takeaways, and a correction block in the notes (eigh rerun included).
- Cover notes: slide 24b added. deck.json: `nov10-speedacc` added to the order, keeping Thomas's formatting.
- Caution: the publish replaced deck.json, the cover, slide 23 and slide 24. A page save by Thomas (1794379024-2915)
  landed 3 s before it, and my copies came from version 1794353716-d428. Thomas was asked to check for lost page edits.
- Michael's deck: the step 2 slide stays on hold; no "5 times" and no unqualified "2 to 3 times faster".

## 10 November, records (autospec-2-0-log-function-14): T93 in the worklist (v38); step 2 claims on hold

- T93, "AutoSpec as a black box inside an ML framework": a future objective, not scheduled (Thomas, meeting of
  10 November, via the head). It sits under the longer horizon, after T78, and is linked to Q22, D150, T88, T78 and
  the 3 November notes.
- The meeting notes now have ids (`notes-1103`, `notes-1110`). The 10 November notes gain a line on T93.
- Script: scratchpad `wl/update_blackbox_1110.py`. Next free labels: T94, Q23, F36, D151, A32.
- On hold until Thomas decides (head's messages, after Code's `step2_fixed_accuracy.md`):
  - the step 2 products line ("5 times fewer");
  - the speed claims ("2 to 3 times faster"), in Michael's deck and on weekly slides 23 and 24.
  The reason: Chebyshev with the true extremes needs only 14 to 18 products from κ = 1e3 up, and is faster on GPU in
  Code's time-to-accuracy table, which is being rechecked. The head will send confirmed numbers.

## 10 November, records (autospec-2-0-log-function-14): the meeting of 10 November in the worklist (v37)

- From the head's brief `sessions/tasks/2026-11-10_records_meeting_and_talk.md`, part 1; sources: Thomas's recap and
  CONTEXT.md. Script: scratchpad `wl/update_meeting_1110.py`, from the live version 1794251300-7225.
- New items:
  - D150 (decided): Oleg's objective, uniform over κ;
  - T88 (compare at fixed accuracy, with the speed table), T89 (check step 2's first results, which lists them) and T90
    (the loss for uniformity), placed after T10;
  - T91 (Michael's talk deck) and T92 (the recap to Oleg and Shenghao), under Communication.
- Notes added:
  - "Progress" banners on T61 (first runs done) and T62 (ISS-NS measured);
  - a 10 November line on Q17 (against the 1024-term series, every band; the collapse-line part stays open);
  - meeting notes for 10 November (recording lost; from the recap);
  - status block dated 10 November.
- Labels used: T88 to T92 and D150. Next free: T93, Q23, F36, D151, A32.
- Step 2's first results are not yet recorded as Done items of their own; T89 lists them, pending Oleg's check.
- Next: the outline of Michael's talk deck is with Thomas (part 2). Part 3, slide 24's second table, waits on Code's
  `step2_fixed_accuracy.md`.

## 10 November, records (autospec-2-0-log-function-d6): step 2 speed slide 24 (deck v125)

- Thomas's request via the head: a new slide 24, "Step 2: speed", from `job_summary/2026-11-10/step2_timing.md` and
  `step2_baselines.md` part B.
  - Setup line, then the headline "Faster than the classical method at every size on CPU and from n = 2000 on GPU; for
    full accuracy, eigh". The head suggested "from n = 1000 (CPU)", but the file has the learned recurrence 1.4 times
    faster at n = 500 on CPU as well.
  - GPU float32 table (time and error; speedup 0.33, 1.1, 2.3 and 3.3 times) beside a CPU float64 table (with logm;
    speedup 1.4, 2.4, 3.2 and 3.1 times).
  - Three takeaways, and full notes.
- Slide 23's notes now point to slide 24 for the timing; its small-print line ends "(slide 24)".
- Renumbered: plan 25, questions 26. Cross-references on slides 15, 17, 23 and 26 and the cover order updated.
- Not seen rendered.

## 10 November, records (autospec-2-0-log-function-d6): step 2 slides 23 and 24 (deck v122)

- From the head's brief `sessions/tasks/2026-11-10_step2_slides.md` (Thomas's request, run while he sleeps).
- Slide 23, "Step 2: learning the logarithm".
  - Headline: "AutoSpec needs 5 times fewer products: 10 learned match 50 classical". It says "fewer products", not
    "cheaper", following the brief's rule, because part B's timing (`job_summary/2026-11-10/step2_timing_run.log`) shows
    the learned recurrence slower on GPU at n = 500 (26 against 8.6 ms) and about equal at n = 1000.
  - Sub-headline: about 2% fail, all below κ = 10³.
  - Table, all medians over the 10,240 dimension-1000 set, to match `step2_iss_ns.md`, which reports medians:
    - quadratic 2.01 to 2.23;
    - linear −0.31 and −0.29, on its held-out 640 for now, 52 to 54% worse;
    - ISS-NS at 10 products −0.85 and at 50 products 2.58;
    - Chebyshev 36: 0.84;
    - s_1024: 62 products.
  - Notes (3852 characters): the loss, the score, why s_1024, how "5 times" was measured, by κ band (means), failures,
    plain accuracy, timing, the linear arm against least squares, the caveats, the edge.
  - The brief quoted means (+1.93 to +2.16, −0.65, +0.89) next to ISS medians; the slide uses medians throughout.
- Slide 24, "Next: improving the model": the head's six items in order, labelled "plan, not decided", each with a fuller
  note.
- Questions are now slide 25:
  - new wide card 5, Q22 (the network's input at inference), with notes;
  - a step 2 line under Q17's notes.
- Cover order, and the references to the questions slide on slides 15 and 17, updated.
- Not seen rendered: slide 23 and the questions slide are the tightest vertically.
- Update, v124 (Code's final numbers, forwarded by the head; checked against `step2_kappa_bands.md` and `step2_timing.md`):
  - linear row: medians −0.02 and −0.00 on the 10,240 matrices, 50 to 54% worse; footnote removed;
  - the Chebyshev 36 row replaced by the best polynomial of degree 36 (least squares at the true eigenvalues): 1.26,
    0.7% worse; Chebyshev 36 moved to the notes;
  - one wall-time line on the slide (the head's wording), with the full timing table in the notes (3987 characters);
  - slide 24, item 6: the least-squares optimum is marked as measured; per-step overhead added.

## 9 November, records (autospec-2-0-log-function-d6): new slide 20, the log input (deck v120)

- Thomas noticed that the log input, the largest of the three changes, had no slide. New slide 20, "Changing to a log
  input", in the style of slides 18 and 19: raw against log cards, a table on the same four seeds (Part A means and
  bands, Part D failures), and notes (why, result, small κ, linear arm, the edge limitation, Q22).
- Renumbered: small κ 21, start-up 22, questions 23 (backups B1, B2 unchanged); every cross-reference updated.
- Also since v113: slide 13's notes explain 5 × 5 × 5 in plain words; slide 16's notes explain the small-κ weakness in
  plain words (degree against precision), with the (d + 1)²/10 bound under "If asked" (checked by the head).

## 9 November, records (autospec-2-0-log-function-d6): speaker notes rewritten from Thomas's run-through (deck v113)

- Thomas recorded a run-through of the 10 November deck; every nov10 slide's notes now follow his spoken order,
  with the explanations he asked for and corrections where he said something inaccurate.
- New order: 13 highlight, 14 block form (moved up, Thomas's suggestion), 15 baselines, 16 by κ, 17 robustness,
  18 cond penalty, 19 exact, 20 small κ, 21 start-up, 22 questions; backups B1 (flat states) and B2 (coefficients) at
  the end (the format has no hidden slides). Every footer number and cross-reference renumbered; deck.json has a
  section s6 for the backups.
- Slide changes beyond the notes: 14 gains the coefficient conclusion (12 of 130 redundant, others collapse);
  18 title typo; 19 says what q and l are; 20 (small κ) is now one table, cause / test / score / result, at κ 10² to
  3·10²; 21's headline names the two kinds of failure (stuck minimum with the warm-up, flat state without) and
  says what the warm-up is.
- New explanation in the notes (slides 15 and 16), Records' computation from Chebyshev's formula, not a run: a polynomial of
  degree d scores at most about (d + 1)²/10, reached once √κ is well above d; this matches 5 × 5 × 5 within 7% in
  every band and is why it flattens at about 1,560 while the learned recurrence keeps rising (worth about Chebyshev
  350 at κ = 10⁶; about 25 to 30 near κ = 56, where the 1024-term series needs about 70).
- Questions slide unchanged except numbering: Q16, Q17, Q19 still open in the worklist, A30 reconfirmed by Oleg for
  the logarithm (D149). Q22 (the network's input at inference) is open in Slack and not on the slide.

## 9 November, records (autospec-2-0-log-function-d6): Thomas's comments on slides 13 and 15 (deck v105)

- Slide 13 ("In Brief", Thomas's title): the first line says what the quadratic step does (degree 1024 in 10 products,
  against 10); the second gives the result as an equivalent Neumann series (12,000 to 18,000 terms) and names the
  10-product methods it beats; a table shows the three changes behind it (cond penalty removed, exact rescaling, log
  input) on the same four seeds, Part A's draw.
- Slide 15: new figure `phase1_logm/results/step1_kappa_methods.png` (new tool
  `phase1_logm/tools/step1/plot_kappa_methods.py`): one curve per configuration against 5 x 5 x 5, the floored
  1024-term series and Chebyshev 10, from the existing Part D and Part C CSVs. New headline and notes.
- Nothing waits on another session.

## 9 November, code (autospec-2-0-log-function-41): step 2 built; one batch of edits for Thomas

- **New files:**
  - `src/utils/logm_loss.py`: the series (s_1024 tabulated), δ_f = 2^-20, the scaling, the loss, the states range and
    its hinge, Chebyshev of log;
  - `src/train_logm_step2.py`: the trainer;
  - `src/scripts/train_logm_step2.sh` and `phase1_logm/slurm/step2.sbatch`;
  - `src/test/test_logm_loss.py` (14 tests);
  - `phase1_logm/tools/step2/floor_and_spread.py` and `range_margin.py`.
- **Results:**
  - `phase1_logm/results/step2_floor_and_spread.md`: δ_f measured; the spread of r argues for the log form; τ = 12
    with the 10% quantile leaves 6 decades over 45 healthy step 1 models, while the minimum leaves 1.4. It also corrects
    the draft's "below 7.5".
  - `phase1_logm/results/step2_first_runs.md`: hypotheses, smoke and launch commands. They go to the head first.
- **Edits for Thomas:** `sessions/tasks/2026-11-09_step2_edits.md` (12 edits in `plateau.py`, `report_backbones.py`
  and `logm_utils.py`; no edit to `logm_model.py`). On a scratch copy:
  - the tests pass;
  - `report_backbones.py` on job_summary gives byte-identical output;
  - a 12-epoch smoke run reports "usable, took off", with the check agreeing.
- **Pairing with step 1 checked for seed 8100:** the spectra and the starting network are identical.
- **Oleg's condition:** it holds for every scaling once the dense applier returns l1 (in the batch). The network's
  input (10 extreme eigenvalues) comes from a probe at inference, which is the embedding stage, as in step 1.
- Waits on: Thomas applying the batch and committing; the head's review of the hypotheses and launch commands.

## 8 November, code (autospec-2-0-log-function-73): the no-warm-up test evaluated; flat states; report fixes

- Results: `phase1_logm/results/step1_warmup.md`, "Results (8 November)" and "Next step". New tool
  `phase1_logm/tools/step1/warmup_eval.py`; outputs in `job_summary/2026-11-08/` (`*_w0001*`, `warmup_eval_w0001m.md`;
  the `_w0001fix` and `_w0001m` files are the corrected evaluation).
  - Take-off sooner on 9 of 10 seeds (median 12.5 against 43.5), no long low stage; quality unchanged on the 8 normal
    seeds. Two runs wrecked: 8500 never trained, 8300 ended at 147.
  - The wreck is a flat state: the polynomial degenerates into a spike at λmax (the states' range doubling each step),
    so the max-normalized residual is exactly 2 (or exactly 1) and every loss term is flat. Gradient = rounding noise,
    which Adam turns into random lr-sized steps, plus weight decay.
  - The same states appear in 21 of 91 quadratic logs, with the warm-up too (alone 8600: 241 epochs). Not the stuck
    seed's trap.
  - Step 1's loss is not redesigned (Thomas, 8 November). Step 2's loss has no such flat state, but the recurrence's
    degeneration can still starve the small eigenvalues of gradient. Carry over: WARMUP=0.1, the take-off check
    against s_11, and a log line counting degenerate matrices.
- The first evaluation used a nonstandard `index.txt` (seed first) and silently ran the models under rms; redone.
- Edits for Thomas: `sessions/tasks/2026-11-08_report_fixes.md` (7 edits: report_backbones reads the trainer's cool-down
  start and finds copied `<name>_plateau.json`; load_models fails on a model missing from index.txt; the trainer prints
  the lr as `%.6e`). New test `src/test/test_report_cooldown.py` (fails until applied). Checked on scratch copies: the
  fixed check agrees with all 61 copied plateau.json files; the old one started the plateau one epoch late on all 61
  (both schedules), changed median epochs, and no verdict.

## 7 November, code (autospec-2-0-log-function-73): the take-off condition and WARMUP applied

- At Thomas's request (relayed by the head; this batch only), Code applied `sessions/tasks/2026-11-07_takeoff_edits.md`
  itself, parts 1 and 2 (19 edits): `src/utils/plateau.py` (judge's `takeoff` argument), `src/train_logm_backbone.py`
  (the take-off line, Chebyshev 10 on the held-out half, logged and passed for the quadratic arm),
  `phase1_logm/tools/report_backbones.py` (the line, the reasons apart), `src/scripts/train_logm_backbone.sh` and
  `phase1_logm/slurm/backbone_loss.sbatch` (WARMUP, default 0.1).
- New test `src/test/test_plateau_takeoff.py`: 11 pass; the whole suite 47 pass.
- Rejudging `job_summary`: only combined seed 8100 changes (both copies), to not usable (no take-off).
- Hypotheses for tonight's no-warm-up runs (WARMUP=0.001, log input alone, seeds 8000 to 8900):
  `phase1_logm/results/step1_warmup.md`, with the launch command.
- The 200-epoch log-input-alone replay of seed 8100 took off at epoch 125 (`step1_stuck_seed.md`).

## 9 November, records (22): the 3 November meeting's comments applied to the deck

- Thomas asked to check Michael's, Oleg's and Shenghao's comments of 3 November against the new slides.
- Deck v92: slides 20 and 21 of v91 (text cards) replaced by one result slide, 20 "Training start-up": new figure
  `phase1_logm/results/step1_startup.png` (new tool `phase1_logm/tools/step1/plot_startup.py`; held-out score per
  epoch, with and without the warm-up; take-off epochs match Code's) and a small table. Slide 21 retitled "Where the
  loss is flat", with the residual formula (where the parameters enter) and L_obj / L_reg, not "guard". Objective
  stated on slides 19 to 21; slide 23 "collapses the model" reworded; slide 24's "(now 1%)" became "(1% planned)".
  Block, coefficients and questions are now 22 to 24; cross-references updated.

## 9 November, records (21, session autospec-2-0-log-function-d6): Oleg's reply; the deck for 10 November

- From the head's message, checked against CONTEXT.md, `step1_warmup.md`, `paired_eval_n7.md` and
  `step1_log_input_neu03.md`. Records line of `sessions/ACTIVE.md` updated.
- Worklist v36 (1794251300-7225): D145's banner removed (fixes applied, 51 of 51 tests, 61 agree); T86 done as
  **D148**; **D149** Oleg's reply of 9 November and Thomas's answer; **Q22** the network's input at inference (asked of
  Oleg); notes on D141, T61, F32; status dated 9 November.
- Deck v91 (step 1 only, no step 2): slide 16's table now raw input / log input (10 seeds) / log input with penalty
  0.3 (9 seeds) / 5 x 5 x 5, notes rewritten; new slides 20 (a run that never takes off: determinism, the stuck seed,
  the take-off rule), 21 (without the warm-up: take-off and plateau table) and 22 (flat states: the states' range by
  step); block, coefficients and questions renumbered 23 to 25; step 2 removed from slide 18 (the card and two note
  lines), slide 19's notes and slide 25's notes; cross-references, cover and highlight notes updated.
- Next free labels: T88, Q23, F36, D150, A32.

## 8 November, records (20): the no-warm-up test closed; flat states; step 1's loss not redesigned

- From the head's message, checked against `step1_warmup.md` ("Results (8 November)", "What carries over to step 2"),
  `sessions/tasks/2026-11-08_report_fixes.md` and the step 2 draft (section 5, section 9 item 7). Edge totals 216 and
  206 recounted from the per-seed numbers.
- Worklist v35: T87 done as **D146** (Code's numbers; the head's quick check marked superseded); **D147** Thomas's
  decision (step 1's loss not redesigned, work moves to step 2; WARMUP=0.1, states' range logged, hinge optional);
  **F35** confirmed and broadened (spike at λmax, 21 of 91 logs, both schedules, separate from F34), banner removed;
  D145 gains the report fixes with a pending banner (Thomas to apply); notes on D143 and T61; status updated.
- Next free labels: T88, Q22, F36, D148, A32.

## 8 November, records (19): take-off implemented; the no-warm-up test and its first result

- From the head's two messages, checked against `phase1_logm/results/step1_warmup.md`, commit 7e3e09f and the ten
  `plateau.json` of `job_summary/2026-11-08/q1300_inlog_w0001`.
- Worklist (one publish, after v32): D145's banner removed, implemented (commit 7e3e09f); **T87** the no-warm-up test
  (jobs 1095029 to 1095038, hypotheses), finished, kept open with a pending banner for Code's evaluation; **F35**
  provisional: the full learning rate at the start froze seed 8500 and set back 8300; status dated 8 November.
- Discrepancy sent to the head: the twins' median take-off, 29 in its message against 43.5 in `step1_warmup.md`.
  Resolved (head: its scratch window was one epoch short): v34 quotes Code's 56 over the 9 paired seeds and 43.5 over
  10, with a dated correction; the no-warm-up arm awaits Code's recount.
- Next free labels: T88, Q22, F36, D146, A32.

## 7 November, records (18): the 200-epoch replay; the rejudging

- From the head's message, checked against `step1_stuck_seed.md` (replay subsection) and
  `sessions/tasks/2026-11-07_takeoff_edits.md` (Rejudging).
- Worklist v32: D143's banner cleared and the replay added (takes off at epoch 125; 0 of 11 stuck without the penalty,
  1 of 11 with it; open whether the trap exists without it); F33 gains local determinism; D145 gains the rejudging
  (only combined 8100 changes; seed 6000 at 1300 now fails for both reasons), its banner now waits only on Thomas
  applying the edits.

## 7 November, records (17): stuck-seed verdict, penalty replication, take-off condition

- From the head's message, checked against CONTEXT.md, `step1_stuck_seed.md` and `step1_log_input_neu03.md`
  (the edge totals 96 and 319 recounted from the per-seed numbers).
- Worklist v31 (1794114182-eaf9):
  - T85 done as **D143** (escape tests, chaotic entry, the 13 runs' reliability); pending banner: Code's replay to
    epoch 200;
  - **F33** training is deterministic; **F34** the trap, entered by chance (1 in 20);
  - **D144** the penalty at 0.3 with the log input over 9 seeds: not a clear improvement; dated corrections on D142
    and F32 (the edge result does not replicate); D141 unchanged;
  - **D145** the take-off condition (Thomas), pending banner: Code's edits and the rejudging;
  - Q21 answered as **A31**; T61 notes w = 0.3 from the start with a take-off check;
  - **T86** the merged Slack message (drafted, Thomas sends); status section dated 7 November.
- Deck v89: slide 16's notes corrected (the penalty halves the edge failures, does not remove them; take-off rule).
- Next free labels: T87, Q22, F35, D146, A32.

## 7 November, code (autospec-2-0-log-function-73): the stuck seed; the 12 new runs evaluated

- **Stuck seed** (`phase1_logm/results/step1_stuck_seed.md`; scratch copy of the trainer only, no repository code
  changed):
  - P1: no variant frees the stuck model in 30 epochs (same loss, penalty off, guard off, lr 2e-3 with noise, lr 5e-5
    and 1e-5). A real trap once entered.
  - P2: the local replay does not reproduce the cluster (spectra differ in the fifth digit) and the outcome reverses
    (local combined run above 12 from epoch 15; local log-input-alone run still low at 40).
  - Reading, agreed by the head: cause 1, a chaotic entry, about 1 run in 20. The penalty neither holds it nor visibly
    raises the rate. My "GPU nondeterminism" remark was wrong (bit-identical rerun) and is corrected.
  - Start-up of all 20 log-input runs: new tool `phase1_logm/tools/step1/takeoff_summary.py`.
- **The 12 new runs** (`step1_log_input_neu03.md`, "Replication on seeds 8400 to 8900"; new tool
  `phase1_logm/tools/step1/paired_eval.py`; outputs `job_summary/2026-11-07/*_n7*` and `paired_eval_n7.md`):
  - failures at dimension 1000: combined 2.11 to 2.30%, alone 2.13 to 3.42% (lower with the penalty on 5 of 6);
  - large κ about 10% lower with the penalty;
  - **the penalty's clean edge does not replicate**: edge failures on 4 of 9 combined seeds (96 matrices) against 7 of 9
    alone (319); the 6 November reading is withdrawn.
- Running: the local log-input-alone replay to epoch 200 (does the trap exist without the penalty?).
- Waits on Thomas: the take-off condition (not written; would be before/after edits to `src/utils/plateau.py`).
  Uncommitted new files to commit: the results files above, `startup_trace.py`, `takeoff_summary.py`,
  `paired_eval.py`, `night_runs.py`, `plot_kappa_bands_inlog.py`, HANDOFF, ACTIVE.

## 6 November, records (16): the stuck-seed investigation; the step 2 draft

- From the head's message. Checked against CONTEXT.md, `sessions/tasks/2026-11-06_stuck_seed.md`,
  `step1_stuck_seed.md` and `DESIGN_STEP2_draft_2026-11-06.md`.
- **Worklist v30** (`1794019346-adbd`):
  - New **T85**, "Why seed 8100 did not take off". It records what is ruled out, the candidate causes,
    Code's local tests and their prediction, and the 13 cluster jobs, 1093045 to 1093057.
  - **Q21**: Thomas's position added.
  - **T61 and T60**: the revised step 2 draft, recorded as awaiting Thomas's approval, with its two points to
    confirm.
- Labels used: T85. Next free: T86, Q22, F33, D143, A31.
- Waits on: the 13 jobs and Code's escape tests; Thomas (offline for 24 h) on the draft.

## 6 November, head (autospec-2-0-log-function-dc): log input standard; stuck-seed investigation; step 2 draft

- **D141:** the log input is the standard configuration (Thomas). A Slack draft to Oleg and Shenghao is given
  to Thomas, in the conversation; whether it is sent is not recorded yet.
- **Log input plus penalty 0.3** (`job_summary/2026-11-06/q1300_inlog_neu03`, Code's
  `step1_log_input_neu03.md`):
  - 3 of 4 runs learned; seed 8100 never took off, yet passes D114;
  - fewer failures, and the edge failures are gone.
- **Stuck-seed investigation** (`sessions/tasks/2026-11-06_stuck_seed.md`):
  - the head's `dead_units.py` rules out a dead network;
  - Code's local escape tests and replay are running;
  - 13 cluster jobs, 1093045 to 1093057: combined seed 8100 again, and seeds 8400 to 8900 in both the
    combined configuration and the log input alone.
  - No `git pull` on the cluster until they finish.
- **Step 2:** revised design draft `phase1_logm/DESIGN_STEP2_draft_2026-11-06.md`, awaiting Thomas. Its
  section 9 lists the points to confirm.
- **New registry** `sessions/ACTIVE.md`, with a rule in CONTEXT.md: each session registers its name at start.
- Waits on: Code's escape tests, the 13 jobs, Thomas's return (offline 24 hours from 6 November).

## 6 November, records (15): the log input with the penalty at 0.3

- From the head's message. Checked against `step1_log_input_neu03.md` and the `plateau.json` of
  `q1300_inlog_neu03`: 1196.2, 7.2, 1584.5 and 1166.3, all marked usable.
- **Worklist v29** (`1794016457-7e54`):
  - **D142**, the four runs. It records the three that learned, the edge failures gone, and seed 8100,
    which never took off.
  - **Q21**: a run that never takes off passes the usability rule. The take-off condition is proposed to
    Thomas, not decided.
  - F32 and the status block point to both. D141 is unchanged.
- **Deck v87** (`1794016461-3821`): a notes bullet on slide 16.
- Labels used: D142, Q21. Next free: T85, Q22, F33, D143, A31.
- Waits on Thomas: the rerun of seed 8100 plus 2 new seeds; the rule change; whether the standard
  configuration becomes the log input with w = 0.3.

## 6 November, records (14): Code's evaluation recorded; the log input as standard

- The head's message on Code's evaluation had not been recorded before; it is done here, together with
  Thomas's decision.
- Sources:
  - `step1_composition_start.md` ("Results for B" and "Verdicts for B");
  - `step1_linear_log_and_neu03.md`;
  - CONTEXT.md, "Night result";
  - 8200's +14% (from 3e4 to 1e5) follows the head's correction of Code.
- **Worklist v28** (`1794015826-af6d`):
  - Banners lifted on D138, D139, D140 and F32. Each now has Code's evaluation.
  - D138 and F32 carry the edge limitation: on mapped spectra at κ 3e5 to 1e6 the residual reaches 1.
  - New **D141**: the log input is the standard configuration (Thomas, 6 November). It replaces D131's
    reference configuration. Oleg and Shenghao are asked by Slack.
  - Status updated.
- **Deck v86** (`1794015831-a229`):
  - Slide 13, the highlight: "With a log input it beats the best composition of low-degree polynomials on
    average at the same 10 matrix products, and by 5 to 10 times as many correct digits at κ = 10⁶."
  - Slide 14: rows "raw input (before)" 825 to 1153 and "log input (standard)" 1230 to 1797; a new
    headline.
  - Slide 15: a new figure, log input against the raw input (dashed) and the compositions.
- **New figure:** `phase1_logm/results/step1_kappa_bands_inlog.png`, drawn by the new tool
  `plot_kappa_bands_inlog.py`.
  - Below κ = 1e5 it uses `job_summary/2026-11-06/step1_robustness_night.csv`: Part D, dimension 1000,
    every method on the same matrices.
  - From 1e5 to 1e6 it uses Part C's natural sets.
  - In this figure the log-input median crosses 5 × 5 × 5 between κ ≈ 5.6e3 and 1.8e4.
  - At natural 1e5 and 3e5 the log-input median (6437, 9677) is slightly below the raw input's (6596,
    10290); it is above at 1e6.
- Labels used: D141. Next free: T85, Q21, F33, D142, A31.
- Waits on: the log input plus penalty 0.3 runs (4 seeds), and Oleg's and Shenghao's opinion.

## 6 November, records (13): the night's results recorded, as a headline

- Records is now `autospec-2-0-log-function-66` (in `sessions/ACTIVE.md`).
- From the head's message. Checked against CONTEXT.md ("Night result (6 November ...)", the head's
  `night_runs.py`) and the `plateau.json` of `q1300_inlog`, `l1300_inlog` and `q1300_neu03`, all usable, no
  collapse. The held-out values for w = 0.3 (865.6 and 1114.7) come from `plateau.json`.
- **Worklist v27** (`1793994061-1e1e`):
  - T81, T84 and T82 closed as **D138** (log input, quadratic), **D139** (log input, linear) and **D140**
    (w = 0.3). Each has a pending banner: the head's quick check, Code's full evaluation to follow.
  - New **F32**, the log-eigenvalue input. Its pending banner also says that the choice of reference
    configuration is Thomas's, after Code's evaluation.
  - Lines added to F26 and F27.
  - F30 gets the night check's baseline (63 to 71% below κ = 30) and CONTEXT's reproducibility note: the
    5 November figures came from another draw.
  - The status bullet is rewritten.
- **Deck v84** (`1793994075-920a`):
  - slide 19: the card's last line, the notes and the footer (D138, D139, D140, F32, replacing the
    T81, T82 and T84 links);
  - slide 14: a notes bullet on the log input, marked quick check.
  - The highlight and slides 14 and 15 still show the exact models. That is for Thomas, once he decides
    the reference configuration.
- Labels used: D138, D139, D140, F32. Next free: T85, Q21, F33, D141, A31.
- Waits on: Code's full evaluation (hedging, Part D), which lifts the banners; Thomas's choice of the
  reference configuration.

## 5 November (night), records (12): the night's runs recorded

- From the head's message and its entry below. Checked against CONTEXT.md ("flat regions", the linear-log
  and w = 0.3 hypotheses) and `phase1_logm/results/step1_composition_start.md`, which holds the log-input
  hypotheses and the reason the composition start is held.
- **Worklist v26** (`1793948861-52aa`):
  - T81 is running: jobs 1091314 to 1091317, seeds 8000 to 8300, with the head's and Code's hypotheses.
  - New **T84**, the linear arm with the log input, running: jobs 1091318 and 1091319, seeds 6000 and
    7000, with its hypothesis.
  - T82 is running: jobs 1091320 and 1091321, seeds 8000 and 8100, with its hypothesis.
  - T80 is held, not launched. The reason: epoch 1 drops the held-out score from 348.4 to 40.6, at a
    learning rate of 3.8e-6.
  - New finding **F31**, flat regions against the composition's needle. The structured step is recorded
    as "proposed, not decided". T77 points to F31, and the status "Now" bullet is updated.
  - The expected folders are `job_summary/2026-11-06/q1300_inlog/`, `l1300_inlog/` and `q1300_neu03/`.
- **Deck v82** (`1793948871-6bfa`):
  - slide 19: "Running: a log-eigenvalue input; the penalty at 0.3. Held: the start at 2 × 6"; notes and
    footer updated;
  - slide 21: an F31 bullet in the notes, and F31 in the footer.
- Labels used: T84, F31. Next free: T85, Q21, F32, D138, A31.
- Waits on: the eight jobs (T81, T84, T82).

## 6 November (evening), code (autospec-2-0-log-function-73): the log input with w = 0.3 evaluated

- Results: new `phase1_logm/results/step1_log_input_neu03.md`. New tool `phase1_logm/tools/step1/startup_trace.py`
  (the first epochs from a stdout log). `night_runs.py` now includes `q1300_inlog_neu03` and reads several Part D CSVs.
- Per-matrix CSVs in `job_summary/2026-11-06/`: `step1_robustness_inlog_neu03.csv`,
  `step1_condition_number_inlog_neu03.csv` and `step1_dense_grid_inlog_neu03.csv`.
- **Reliability: 3 of 4 learned.** Seed 8100 stayed at held-out 2 to 7 from epoch 20 to the end (plateau 7.23, 100%
  below the series), yet the rule called it usable.
  - It is the first Phase 1 run this low to pass. The lowest usable median before it is 140.6, of 68 quadratic logs.
    The only other run this low, seed 6000 at 1300 epochs (D116, 9.67), failed through collapses.
  - Its two one-change twins trained.
  - The logs (no gradient norms) do not show the penalty trapping it.
  - Proposed: rerun seed 8100 and one or two seeds; a take-off condition in the rule (Thomas's decision).
- **Quality over the three that learned:**
  - below the floored series at dimension 1000: 2.14 to 2.22%, against the log input's 2.32 to 2.69% (the head's
    hypothesis holds);
  - 1e2 to 3e2: 54 to 58%, against 63 to 81%; below 1e2: 100%;
  - large κ kept on 2 of 3 seeds (seed 8000 -27 to -39% from 1e3 up).
- **Edge:** at the mapped 1e6 set, 0, 0 and 0 of 640 at a residual of 1, against the log input's 2, 79 and 91.
- Waits on: Thomas committing the new files; decisions on the rerun and the rule.

## 6 November, code (autospec-2-0-log-function-73): the night's eight runs evaluated

- New tool: `phase1_logm/tools/step1/night_runs.py`. Its parts: usability, Part A, Part D from the robustness CSV,
  the linear arm against Chebyshev 12, the loss split, Parts C and F at κ = 1e5 to 1e6, and the effective interval.
- CSVs in `job_summary/2026-11-06/`:
  - `step1_robustness_night.csv`: Part D for exact, inlog, neu1, neu03, l1300_nocond and l1300_inlog;
  - `step1_condition_number_inlog.csv` and `step1_dense_grid_inlog.csv`: Parts C and F for B.
- **B (log input)** → `phase1_logm/results/step1_composition_start.md`, "Results for B" and "Verdicts for B".
  - 4 of 4 usable; held-out +19 to +120%.
  - Better than its twin in every band up to 3e4 on all four seeds, most from 1e3 to 3e4. From 3e4 to 1e5: +74, +40,
    +14 and -4%.
  - Small κ improves (1e2 to 3e2: failures 63 to 81%, against 86 to 100%; 3e2 to 1e3: 0%), but stays below 2 x 6
    from 1e2 to 3e2. Below 1e2: 100% failures, unchanged.
  - The hedging above 1e4 nearly goes: λmin / l_eff 1.15 to 1.33, against 1.48 to 7.47.
  - Robustness: no residual above 1 in Part D's 20,480 matrices; natural spectra up to 1e6 at most 2 of 640. But on
    spectra mapped to κ = 1e6, three seeds reach a residual of 1 on 29, 79 and 91 of 640, against 0, 1 and 5 for their
    twins. Seed 8000 goes from 60 to 2.
- **Linear log and w = 0.3** → new `phase1_logm/results/step1_linear_log_and_neu03.md`.
  - The linear arm is unchanged: the input is not its limit, and it does not hedge.
  - w = 0.3: 2.2% below the series at dimension 1000 (w = 1: 2.4 and 3.2%), 0% from 3e2 to 1e3, and no large-κ loss.
    Below 1e2: 100%.
- Waits on: Thomas committing the tool, the two results files and this entry; the head's decision on B as the
  reference.

## 5 November (night), code: composition start and log input; the small-κ results section

- **Batch** (`sessions/tasks/2026-11-05_composition_start.md`), applied by Thomas in commit 32f8ce9. Code checked
  that the 7 committed files are identical to the tested ones.
  - New: `src/model/logm_composition.py` (the 2 x 6 rewritten so nothing cancels in float32) and
    `src/test/test_logm_composition.py`. 29 of 29 tests pass in the autospec environment.
  - Options `--coeff_base comp_2x6` and `--input_transform log`, off by default. When on, they enter the checkpoint
    and cache paths (`shift_0.0_base_comp_2x6`, `shift_0.0_input_log`), the job script's DATA_DIR (`_comp_2x6`,
    `_inlog`), and the state dict as buffers. So `load_model` rebuilds every checkpoint from its weights.
- **Findings, in `phase1_logm/results/step1_composition_start.md`:**
  - The trainer's loss rates the 2 x 6 composition 10 to 20 times worse than the trained exact models, through L_reg
    alone, 99% of it from κ above 1e4. On L_obj alone it is the best model below 1e3 (0.0083, against arm 1's 0.0126
    and 0.0143).
  - A leaves the composition in its first epoch of training, at lr 3.8e-6: held-out 348.4, 40.6, -616.6 and 0.03 over
    epochs 0 to 3, with its own loss rising tenfold.
  - The cause is the composition's sensitivity: an absolute coefficient error of 1e-6, or a relative one of 1e-4,
    ruins it at large κ. So A is held. The structured version, learning each doubling's (a_k, b_k), is not built (the
    head's instruction).
  - B's log input is active: B's epoch-0 score equals its twin's only because r = 2 there.
- **Small-κ arms' results and verdicts**, in `phase1_logm/results/step1_small_kappa.md` (not committed yet):
  - Part D below κ = 1e3 for arms 1 and 2 and the exact twins, against 2 x 6 and 5 x 3;
  - failures at 2^-16 and 2^-24;
  - the effective interval;
  - the loss at κ < 1e3;
  - the head's linear check.
  New: without large κ the hedging largely goes (arm 1's λmin / l_eff is 1.00 and 1.01 from 3e2 to 1e3, against the
  twins' 2.19 and 3.02), yet its polynomial is still worth only degree 42 to 49 from 1e2 to 3e2. The CSVs are in
  `job_summary/2026-11-06/step1_robustness_arms.csv` and `step1_effective_interval_arms.csv`.
- Waits on: Thomas committing the two results files and this entry; then the B runs (jobs 1091314 to 1091317), for
  the evaluation listed in `step1_composition_start.md`.

## 5 November (night), head: the night's runs launched

- Commit 32f8ce9, pulled on the cluster:
  - Code's composition-start and log-input batch;
  - the small-κ results;
  - the Records catch-up brief.
- Jobs, all `--time=12:00:00` and 1300 epochs:
  - **B, log-eigenvalue input** (`INPUT_TRANSFORM=log`), quadratic, exact, log_ratio_exp: 1091314 to 1091317,
    seeds 8000 to 8300. Twins: `job_summary/2026-11-04/q1300_exact`.
  - **Linear arm with log input**, rms, log_ratio_exp: 1091318 and 1091319, seeds 6000 and 7000. Twins:
    `job_summary/2026-11-03/l1300_nocond`.
  - **Penalty at weight 0.3** (`log_ratio_exp_neu_0.3`), quadratic, exact: 1091320 and 1091321, seeds 8000 and
    8100 (T82). Twins: `q1300_exact` and `job_summary/2026-11-05/q1300_neu1`.
- The composition start (A) is held: it cannot hold its start (`step1_composition_start.md`).
- Hypotheses: `step1_composition_start.md` for B; CONTEXT.md for the linear-log and w = 0.3 runs.
- Head's offline check: the trained models are 100 to 10,000 times less sensitive to coefficient noise than
  the composition (CONTEXT.md, "flat regions").
- No `git pull` on the cluster until all eight finish.
- When they finish:
  - copy them into `job_summary/2026-11-06/` as `q1300_inlog/`, `l1300_inlog/` and `q1300_neu03/`;
  - run report_backbones and the head's comparison by κ band;
  - Records records them (T81, T82, the linear run).

## 5 November, records (11): the small-κ results recorded

- From the head's message. Checked against CONTEXT.md ("Result (5 November evening ...)") and the
  `plateau.json` of `job_summary/2026-11-06/q1300_k1e3/` and `q1300_h64/`. The 5 × 5 × 5 values by band
  (192, 328, 543) are the head's, from its scratch check.
- **Worklist v25** (`1793947030-bc2f`):
  - T79 closed as **D136**: both arms, the κ < 1e3 table, the verdicts (H1 refuted, H2 holds, Code's
    two predictions refuted), and the folders.
  - **D137**: step 2 starts on 6 November (Thomas).
  - **F30**: the linear arm also weakens at small κ. The head's √κ reading is labelled a hypothesis.
  - F26, F27 and F28: pending banners removed, each with a "5 November evening" line pointing to D136.
  - **T80** retitled "Start from the 2 × 6 composition" and **T81** "A log-eigenvalue input". Both are
    approved and marked "to run: job numbers to come", with their hypotheses (H_path or H_loss;
    hedging shrinks). The fallback is T82.
  - Q16 updated; a status bullet added for 5 November evening, and the "Now" bullet rewritten.
- **Deck v81** (`1793947037-c9c2`, after a v80 not mine):
  - slide 19's third card now holds the results ("Two runs, 5 November") and the next runs, "to run";
  - its notes have the verdicts, the failure rates and the linear arm;
  - its footer links D136, F30, T80 and T81.
- Labels used: D136, D137, F30. Next free: T84, Q21, F31, D138, A31.
- Waits on: the job numbers for T80 and T81, and Code's write-up in `step1_small_kappa.md`.

## 5 November, records (10): the record caught up to 5 November

- From `sessions/tasks/2026-11-05_records_catchup.md`. Thomas, asked first:
  - the announcement of D129 to D131 went to Oleg and Shenghao today, 5 November;
  - Shenghao has not answered Q20;
  - a dated correction goes on the Phase 0 record.
- **Worklist v23** (`1793935431-00dc`) and **v24** (`1793935944-6584`, one wording fix in D124).
  - **Closed:** T72, T73, T75, T76 became D123 to D126, each with its result and its hypothesis verdict.
    T77 stays open, with Part E added.
  - **Decided:**
    - D127: the 1024-term reference with its 2^-16 floor; it answers Q18, which becomes A30.
    - D128: report by κ band, against the optimum.
    - D129: no cond penalty. D130: exact, proposed for step 2. D131: the penalty is not the default.
      These three are marked announced 5 November.
  - **Runs** (median-model values from each `plateau.json`):
    - D123 is q1300, the T72 runs;
    - D132 l1300_nocond, D133 q1300_nocond, D134 q1300_exact, D135 q1300_neu1.
  - **Findings:**
    - F24 the cond penalty (with `step1_cond_penalty_collapses.png`);
    - F25 the rms rescaling;
    - F26 by κ (with the new figure);
    - F27 the penalty, F28 the 11-wide network, F29 the hedging.
    - Pending banners on F26, F27 and F28, waiting on the small-κ runs. F20's banner is resolved.
  - **To do:**
    - T79, the small-κ runs;
    - T80, start from the hand-set composition;
    - T81, a log-eigenvalue input, and T82, the penalty at 0.3;
    - T83, DESIGN_STEP2 (the head).
  - Q15, Q16, Q17 and Q20 updated. The status block is dated 5 November.
- **Phase 0 record v259** (`1793935599-7a2f`): a dated bullet, "5 November: a correction from Phase 1",
  at the top of "Where things stand". The width correction links F28. Nothing else changed.
  - A background agent did it: a republish needs every line of the 570 KB page read.
- **Deck v78** (`1793935913-228f`), slides 12 to 22, numbered on from 11:
  - 13: the highlight, its second sentence filled;
  - 14: T73's table, matched cost plus a matched-degree card;
  - 15: the κ figure;
  - 16: failures by band, exact against penalty against 5 × 5 × 5;
  - 17, new: the cond penalty, with a cropped `step1_cond_penalty_collapses.png` and the label "changed,
    announced 5 November";
  - 18, new: exact against rms, with step 2 as "proposed";
  - 19, new: small κ, with a "[Results: 6 November]" slot;
  - 20: the block form;
  - 21, new: seed 8200's coefficient table, the 12 redundant in grey;
  - 22: the questions. Q18 is now "agreed with Oleg" and links A30; Q17 asks which series.
  - Results come before what changed in training, so they are shown while Michael is there; each
    result slide names its objective.
- **New figure:** `phase1_logm/results/step1_kappa_bands.png`, by the new tool
  `phase1_logm/tools/step1/plot_kappa_bands.py` (reads Part A's CSV and Part C's CSV; prints its values).
- **Where the brief and the sources differ** (the sources were followed):
  - Composition count: Part A's file gives 637 sequences; CONTEXT and the brief say 618.
  - Held-out values: `plateau.json` gives 832.4 / 1249.5 / 1005.4 / 990.2 for the exact runs and
    944.2 / 982.2 / 817.4 / 687.2 for nocond. CONTEXT has 832.0 / 991.2 and 944.9 / 983.2 / 686.8.
  - The 51 to 54% share of L_obj is in `step1_condition_number.md`, not in `step1_dense_grid.md`.
  - Matrix products after Newton-Schulz: the file gives 34 and 31; the 3 November message quoted 36
    and 32.
  - λmin / l_eff: Part A's table gives 1.2 to 3.3 below κ = 1e3 (exact models). CONTEXT's 1.3 to 3.5 and
    1.5 to 7.5 seem to come from another set.
- **Waits on:**
  - the small-κ results (6 November): T79, F26 to F28, slide 19;
  - Thomas on Monday morning: the questions and a next-steps slide.
- Labels used: T79 to T83, D123 to D135, F24 to F29, A30. Next free: T84, Q21, F30, D136, A31.

## 5 November, head: the small-κ arms launched

- Commit 9d4e507, pulled on the cluster. All four runs are under `STATE_NORM=exact`, loss log_ratio_exp,
  1300 epochs, `--time=12:00:00`:
  - arm 1, training and held-out κ < 1e3 (MAX_KAPPA=1e3): jobs 1091007 and 1091008, seeds 8000 and 8100;
  - arm 2, the coefficient network 64 wide (MLP_BLOCK=relu_mlp_norm_hid, HID_DIM=64): jobs 1091009 and
    1091010.
- Hypotheses: `phase1_logm/results/step1_small_kappa.md`. Twins: `job_summary/2026-11-04/q1300_exact`.
- No `git pull` on the cluster until all four finish.
- When they finish:
  - copy into `job_summary/2026-11-06/q1300_k1e3/` and `q1300_h64/` as `quadratic_e1300_exact_k1e3_seed_*`
    and `quadratic_e1300_exact_h64_seed_*`, with index.txt;
  - report_backbones;
  - the head's comparison by κ band against the twins and the 2 x 6 and 5 x 5 x 5 compositions;
  - Code's Part D on κ < 1e3.
- Waits on: those four jobs.

## 5 November, code: the effective-interval diagnostic; the small-κ arms prepared

- **Batch 1 applied by Code at Thomas's request** (a one-time exception): the six tool edits of the entry below,
  identical to the tested versions. They compile and import.
- **The effective interval** (new tool `phase1_logm/tools/step1/effective_interval.py`, asked by the head).
  - Results in `phase1_logm/results/step1_effective_interval.md`; per matrix in
    `job_summary/2026-11-05/step1_effective_interval.csv`.
  - Measure: λmin / l_eff, where l_eff is the lowest point down to which the polynomial stays as good as on
    [λmin, λmax] (normalized residual within 0.5% of its maximum there). The compositions give 1.00 below κ = 1e4
    and 1.01 to 1.03 above: that is the method's floor.
  - The exact and penalty models act as if λmin were 1.3 to 3.5 times smaller below κ = 1e3, and 1.5 to 7.5 times
    above 1e4. So the head's hypothesis holds at small κ; "close to 1 at large κ" is refuted.
  - The Chebyshev-equivalent degree on the effective interval separates the interval from the quality on it. For
    the exact models:
    - 21 to 26 below κ = 1e2, against 124 available and 63 for the hand-set composition;
    - 38 to 106 from 1e2 to 1e3;
    - 160 to 360 above 1e4.
  - Reading: at small κ the polynomial is mainly poor on the interval it aims at, so the cause is optimization or
    competition between bands, not input resolution. The head was advised to keep arms 1 and 2; a log input would
    target the large-κ hedging.
- **The small-κ arms** (`sessions/tasks/2026-11-05_small_kappa.md`). Edits are built and tested in a scratch copy;
  the before/after edits are with Thomas.
  - `src/utils/generate_eigenspectrum.py`: `generate_linsolve(..., max_kappa=None)`, a rejection next to the
    second-eigenvalue test. With None the spectra are bit-identical, checked at sizes 100, 500 and 2000; the
    generator's source hash in provenance.json changes.
  - `src/train_logm_backbone.py`: `--max_kappa`.
    - It is appended to `spike_tag` as `_maxkappa_1000`, so it reaches the checkpoint path and both caches.
    - It is passed to the training and held-out draws: the head agreed the held-out set is filtered too.
    - It is recorded in provenance.json.
  - `src/scripts/train_logm_backbone.sh`: `HID_DIM` (default 16) and `MAX_KAPPA` (empty by default).
  - `phase1_logm/slurm/backbone_loss.sbatch`:
    - DATA_DIR gets `_k1e3` or `_h64` only when set;
    - the final `find` now also requires `*/shift_0.0/*` or `*/shift_0.0_maxkappa_*/*`, and `*/hid_dim_N/*`, so it
      cannot pick the original exact run's folder.
  - Smoke runs (5 epochs, 1,000 spectra per size, local GPU): both run to the end, with no NaN, and the plateau rule
    reads them.
    - Arm 1: every cache filtered (largest held-out κ 999.8).
    - Arm 2: the `hid_dim_64` folder, but see the next point.
  - **Arm 2 as planned changes nothing.**
    - `relu_mlp_norm` (`TwoLayerReluMLPwithNorm`, `src/model/modules.py`, line 124) ignores `hid_dim`: its hidden
      layer is `state_dim` = 11 wide. So every coefficient network so far, Phase 0's included, has 11 hidden units,
      not 16.
    - `load_model` builds models with the class default hid_dim=64 and loads them without error, which confirms it.
    - Fix, agreed with the head and built: a new block `relu_mlp_norm_hid` (`TwoLayerReluMLPwithNormHid`) that uses
      `hid_dim`, registered in `mlp_block_dict` and accepted by QuadraticBackbone. `relu_mlp_norm` stays unchanged.
    - `load_model` detects the width from `mlp.0.weight`. All 28 trained checkpoints still load, at width 11.
    - New tests in `src/test/test_logm_block.py` (4); 21 pass with the others.
    - Smoke run at width 64: first layer 64 x 11, no NaN, usable, and it reloads at width 64.
    - The baseline is 288 parameters per step; width 64 has 1,613.
    - Arm 2 is `MLP_BLOCK=relu_mlp_norm_hid HID_DIM=64`. Its edit goes to Thomas once the arm 1 batch is applied;
      then one commit, one pull, and the four jobs together.
  - Cost: at size 2000 only 0.6% of draws pass, so arm 1 spends about 1.5 to 2 hours generating spectra per job.
  - The hypotheses (the head's, Code's, the caveats) are in `phase1_logm/results/step1_small_kappa.md`, written
    before the runs. Code's arm 2 prediction is withdrawn: it assumed 16 units.
- The arm 1 edits were applied by Code at Thomas's request, a second one-time exception: the four files are
  identical to the tested versions; they compile and 17 tests pass.
- Waits on:
  - Thomas applying the block edit (`modules.py`, `model.py`, `logm_model.py`, `dense_precision.py`; sent as
    before/after);
  - then one commit and pull, and his go for the four jobs.

## 5 November, code: Parts A to F on the exact models; Part D on the penalty models

- **What ran** (session -24 on 4 November, finished and written by session -4b on 5 November, from a scratch copy
  with the tool edits below applied):
  - Parts A, C, D and E: `--models job_summary/2026-11-04/q1300_exact job_summary/2026-11-03/q1300_nocond
    job_summary/2026-11-03/l1300_nocond job_summary/2026-11-03/q1300 job_summary/2026-11-02/inference_ckpts`.
  - Part F: the exact, nocond and q1300 models.
  - Part D on the penalty models: `--models job_summary/2026-11-05/q1300_neu1 job_summary/2026-11-04/q1300_exact
    job_summary/2026-11-03/q1300_nocond job_summary/2026-11-02/inference_ckpts`.
  - `exact_checks.py` again, now with the exact models, and with the verdicts.
- **Files** in `phase1_logm/results/`:
  - replaced: `step1_matrix_product_baselines.md/.csv`, `step1_condition_number.md`, `step1_robustness.md`,
    `step1_robustness_failures.csv`, `step1_coefficients.md/.csv`, `step1_dense_grid.md`, `step1_exact_checks.md`;
  - new: `step1_robustness_neu1.md`, `step1_robustness_neu1_failures.csv`, `step1_penalty_robustness.md`.
  - The large CSVs are in `job_summary/2026-11-04/` (replaced; supersets of the earlier ones) and
    `job_summary/2026-11-05/step1_robustness_neu1.csv`.
  - New tool: `phase1_logm/tools/step1/penalty_robustness.py`, which pairs the penalty models with their exact
    twins from Part D's CSV, at the floors 2^-24 and 2^-16.
- **Part A.** It reproduces the head's numbers exactly.
  - Means 825.3, 1152.6, 952.4 and 1026.8; medians 336 to 851; float32 = float64.
  - Seed 8100's mean is above the 5 x 3 composition's (1152.6 against 1094.2).
  - κ 3e4 to 1e5: 2873 to 3641, against 2285 to 3219 under rms. Paired by seed, 8000 is lower than its twin (2873
    against 3080).
- **Part C.** Over 5 x 3 at κ = 1e6:
  - natural spectra 4.71, 8.21, 6.08 and 7.27 (rms 4.29 to 5.43);
  - mapped spectra 3.91, 8.21, 6.05 and 7.44 (rms 0.58, 3.49, 4.08 and 2.82).
  - Seed 8000's mapped drop is gone. From 1e5, mapped is within 20% of natural for every seed.
- **Part D, against the 1024-term series floored at 2^-24.**
  - Dimension 1000: 3.3, 2.8, 4.6 and 3.5% (rms 5.0 to 6.4%). Training sizes: 14, 13, 18 and 15% (rms 19 to 21%).
  - All failures are below κ = 1e3: 100% below 1e2, 26.5 to 44.2% from 1e2 to 1e3.
  - By size: 29 to 37% at size 100, 0.2 to 0.4% at size 2000.
  - No residual above 1 in either set (rms 0 to 3).
- **Part E.**
  - The step-1 ties hold in all 16 quadratic models: the tied last-layer rows are bitwise equal. A first run with 4
    threads showed differences of 1e-17 from the matrix product's rounding, and was redone with the default.
  - With their median coefficients the exact models keep 26, 57, 52 and 82% of their score (rms 13, 57, 51 and 20%).
  - Zeroing any coefficient at every step brings them to at most 0.07 of their score.
- **Part F.**
  - On the interval as at the eigenvalues: median ratio 1.00, and the same share above 5 x 3.
  - Below λmin, from κ = 1e5 to 1e6: 2794 to 6386, against 752 to 778 for 5 x 3.
- **Divergence: natural spectra only, not mapped ones.**
  - No exact model reaches a residual of 1 on natural spectra: Part D's two sets and Part F's natural sets.
  - On mapped spectra (Part A's 640 mapped to κ = 1e5, 3e5 and 1e6, used by Parts C and F), the residual at the
    eigenvalues reaches 1 on:
    - seed 8000: 18, 37 and 60 matrices;
    - seed 8300: 1 and 5 (3e5, 1e6); seed 8200: 1 (1e6); seed 8100: none.
  - Every one has its worst point at the top of the spectrum, where x P(x) falls below about 1e-6 of its maximum
    or crosses zero. Part F's "residual above 1" column counts only r > 1, so it missed most of them. They are
    what makes Part F's median ratio "nan" for those sets.
  - The rms twins at 1e6: 72, 78, 14 and 82. Exact seed 8000 has more at 1e5 (18 against 0) and 3e5 (37 against
    31).
  - Below λmin, x P(x) changes sign on 15, 20 and 28 matrices for seed 8000 and on at most 4 for the others; for
    the rms twins, 0 to 115.
- **The verdicts** are in `step1_exact_checks.md`, "After the runs".
  - The head's hypotheses hold: small κ improves; the large-κ gain holds without the scales, so rms was not needed.
  - Code's hold, except two predictions:
    - that the exact models would score below the rms models from 3e4 to 1e5 (refuted for 3 of 4 seeds);
    - that they would keep less of their score with median coefficients (refuted).
  - "No sign changes beyond the rms models" holds on natural spectra, but not for seed 8000 on mapped ones at 1e5
    and 3e5.
  - The four exact-trained models pass checks 1, 2 and 4: exact = none to 2.4e-13; their log scale is only 0.1
    to 9.7.
- **Part D on the penalty models** (`step1_penalty_robustness.md`).
  - Below the floored series, exact to penalty, paired by seed:
    - dimension 1000: 3.3 to 3.2%, 2.8 to 2.4%, 4.6 to 1.9%, 3.5 to 2.4% (seeds 8400 to 8700: 2.2 to 4.6%);
    - training sizes: 14.2 to 11.1%, 12.6 to 9.3%, 17.5 to 7.6%, 14.7 to 8.8% (8400 to 8700: 8.4 to 16.2%).
  - The gain is all from κ = 1e2 to 1e3: from 1e2 to 3e2, 86 to 100% fall to 41 to 95% at dimension 1000. Below
    1e2 every matrix still fails, for all 12 models.
  - The floor 2^-16 gives exactly the counts of 2^-24.
  - No residual above 1.
  - Mean score at dimension 1000: 832 to 968, 1167 to 720, 959 to 789, 1030 to 795.
  - Code's hypothesis (in `robustness.py`): within 2 points of each twin at dimension 1000 holds for 3 of 4 (8200
    drops 2.7 points). The rest holds.
- **Tool edits, applied by Code on 5 November at Thomas's request** (hypothesis text and the verdicts; the results
  above come from the edited versions):
  - `matrix_product_baselines.py`, `condition_number.py`, `robustness.py`, `coefficients.py`, `dense_grid.py`,
    `exact_checks.py`.
  - They are batch 1, now applied, so the small-κ edits can follow.

## 5 November, code: the per-matrix penalty, loss `log_ratio_exp_neu_<w>`

- **What it is.** Oleg's per-matrix penalty against the floored Neumann series.
  - `compute_linsolve_loss` adds w·mean max(0, 1 − ρ)² to log_ratio_exp's L_obj + L_reg, which are unchanged.
  - ρ = log r / log r_ref; r_ref = max((1 − λmin/λmax)^(2^T), NEU_FLOOR); `neumann_rho` in
    `src/utils/train_utils.py`.
  - The weight is read from the loss name after `_neu_`.
  - The trainer logs, per epoch: `Neumann 1024-term series: epoch mean penalty … | below it (rho < 1): selection
    k/640, held-out k/640`.
- **Floor: NEU_FLOOR = 2^-16 = 1.53e-5, measured** (`phase1_logm/tools/step1/neumann_penalty_checks.py`, results
  in `phase1_logm/results/step1_neumann_penalty_checks.md`).
  - The trainer's float32 residual of Chebyshev of degree 124, whose true residual is 2e-15 to 5e-11, reaches
    7.2e-7 (median) at κ = 10, 2.9e-6 at 30, 7.1e-6 at 60 and 9.06e-6 = 2^-16.75 at 100.
  - The hand-set composition under exact gets at most 6e-7 where it converges.
  - The series is below the floor for κ under about 92. 2^-24 is out of reach in float32.
- **Checks.**
  - The loss minus (log_ratio_exp + penalty) is 0.0, and L_obj, L_reg and r are bitwise identical.
  - Chebyshev 124 gets a penalty of 0 on Part A's 1280 matrices and Part D's 10,240 (smallest ρ 1.11 and 1.09).
  - The gradient is finite where ρ < 0.
  - On the exact models, the penalty at w = 1 is 1.7 to 2.2 times L_obj on Part A and 3.4 to 3.7 times on the
    training sizes. Its gradient is 2.3 to 3.6 times L_obj's.
  - `src/test/test_neumann_penalty.py` (5 tests); 17 tests pass with the existing ones.
- **Smoke runs** (log_ratio_exp against neu_1, exact, seed 8000).
  - They ran on the local GPU, not the CPU, and stopped at epoch 25 of 40 when session -24 ended.
  - At epoch 24, held-out 113.6 against 106.9; below the series on 159 against 190 of 640.
  - No NaN. The penalty is 2468 at epoch 0 (r > 1 at large κ, where log r_ref is about −1e-3) and 0.9 by epoch 3.
  - They are superseded by the cluster runs.
- Applied by Thomas (0ebe494) and launched by the head (jobs 1089543 to 1089550). The results are in the head's
  entry below and in Part D above.

## 5 November, head: the per-matrix penalty runs launched

- Jobs 1089543 to 1089550: quadratic, `STATE_NORM=exact`, loss `log_ratio_exp_neu_1` (Code's, commit
  0ebe494, floor 2^-16), 1300 epochs, `--time=12:00:00`.
  - Seeds 8000 to 8300 run first: the paired test against `job_summary/2026-11-04/q1300_exact`.
  - Seeds 8400 to 8700 follow, as the start of the large batch.
- The hypotheses are in CONTEXT.md (failures below 1%, large κ losing less than 20%, 4 of 4 usable).
  - The alternative: failures barely move, which would point to capacity rather than weighting.
- No `git pull` on the cluster until all 8 finish.
- When they finish:
  - copy into `job_summary/2026-11-05/q1300_neu1/` as `quadratic_e1300_neu1_seed_*`, with index.txt;
  - report_backbones;
  - the head's comparison with the exact twins;
  - Code's Parts A, C and D.
- Done (5 November), copied to `job_summary/2026-11-05/q1300_neu1/`.
  - 8 of 8 usable, held-out 608.5 to 978.2.
  - The penalty barely moves the failures (1.6 to 4.5%, against 1.9 to 4.4% under exact) and costs 15 to
    31% at large κ on 3 of 4 paired seeds. Details are in CONTEXT.md (head's scratch check on Part A's
    draw).
- Next for Code: `sessions/tasks/2026-11-05_small_kappa.md`, which waits on Thomas's go. It also lists
  what the closed Code session left unfinished: E and F on the exact models, the A, C and D result files,
  and Part D on the penalty models.

## 4 November, head: the rescaling test launched

- Jobs 1089288 to 1089291: quadratic, seeds 8000 to 8300, loss log_ratio_exp, 1300 epochs,
  `STATE_NORM=exact`, `--time=12:00:00`. These are twins of `job_summary/2026-11-03/q1300_nocond` with
  only the rescaling changed. The hypotheses are in `phase1_logm/results/step1_exact_checks.md`.
- Code's edits are applied (54b6b82), and the job script's spectra folder now includes STATE_NORM
  (d39dd9a). A first submission (1089279 to 1089282) ran on the old job script and was cancelled.
- No `git pull` on the cluster while these jobs run.
- When they finish:
  - copy into `job_summary/2026-11-04/q1300_exact/` as `quadratic_e1300_exact_seed_*`;
  - then report_backbones, loss_balance, plot_loss_pairs, and Code's Parts A, C, D and F on them.
- Done (4 November), copied to `job_summary/2026-11-04/q1300_exact/`. 4 of 4 usable, trainer held-out
  832.0, 1249.5, 1005.4 and 991.2. Head's scratch comparison with the rms twins is in CONTEXT.md:
  - the large-κ gain holds;
  - small κ is better;
  - 1.9 to 4.4% fail the floored 1024-term series, against 4.5 to 6.7%.
- Next for Code: Parts A, C, D, E and F on the exact models (briefed 4 November).

## 4 November, code: state_norm = exact, the polynomial of no rescaling without overflow

- **What it is.** A new rescaling mode, `exact`.
  - Each block is kept as p_i = q_i·exp(l_i), with l_i a log scale per block and spectrum (a scalar on a dense
    matrix).
  - `exact_step` forms the step's terms on the scale exp(m), m = max(0, l₁, l₂, l₃), where every factor is at
    most 1. The new p₁ is (lin + L·R)·exp(2m)/|c₄|, with L = L_true/exp(m) and R = R_true/exp(m).
  - Each block is then divided by its own rms (`rescale_blocks`, `block_rms`). That changes only rounding.
  - So P is state_norm='none''s P up to a positive factor. The polynomial depends only on the coefficients,
    that is, on the 10 eigenvalues the network sees.
  - On a dense matrix the rms is ‖Q‖_F/√n, so there is no extra matrix product.
  - Step 1 returns q₁: the loss ignores scale.
- **Files.**
  - Before/after edits for Thomas:
    - `src/model/logm_model.py`: the mode;
    - `src/utils/logm_utils.py`: the dense applier;
    - `src/train_logm_backbone.py`: `--state_norm` choices;
    - `phase1_logm/tools/step1/coefficients.py`: `merge_redundant` gets an `exact` path, since the `rms`
      blocks would merge wrongly;
    - `dense_grid.py`: the assert;
    - `report_step1.py`: the regex;
    - `phase1_logm/slurm/backbone_loss.sbatch`: STATE_NORM in DATA_DIR, so two modes with the same seed and
      loss can run at once.
  - No edit needed: `load_model` and the norm regexes of `report_backbones.py` and `matrix_product_baselines.py`
    already accept the mode, and the job script's find pattern matches the new folder (tested).
  - New files:
    - `src/test/test_logm_exact.py` (6 tests);
    - `phase1_logm/tools/step1/exact_checks.py`, results in `phase1_logm/results/step1_exact_checks.md` (the
      head's hypotheses and Code's, stated before the runs).
- **Tested** in a scratch copy of `src/` with the edits applied.
  - The 6 new tests pass, and the 6 existing ones still pass.
  - 1. `exact` equals `none` in float64, to at most 8.1e-13, wherever `none` stays finite. `none` overflows even
    in float64 for nocond seeds 8000 (631 of 640 matrices) and 8100 (all): their log scale reaches 2870.
  - 2. The fills (η = 1, 2, 4, same 10 visible eigenvalues) give identical coefficients and the same polynomial
    to 7e-13. Under `rms` the same polynomials move by 0.07 to 2.0, relative to their maximum.
  - 3. The hand-set composition, not corrected for any scale: 349.1 under `exact` and `none` (Chebyshev degree
    63: 349.1), −754.8 under `rms`.
  - 4. float32 forward and backward on κ = 1e6 spectra times 1.75, unpadded and padded with the mask: finite
    everywhere under `exact`.
    - Cases: a fresh model, a fresh model with random new rows, the 8 trained networks, and random coefficients
      of the trained models' size.
    - `none` fails in every case except the fresh model, which starts linear. `rms` stays finite.
  - Linear arm confirmed in code and by a test: its step has no fixed term, so `rms`, `none` and `exact` give
    the same P up to one factor per matrix.
  - Smoke run of the trainer (CPU, 40 epochs on 1,000 spectra per size):
    - no nan and no inf;
    - held-out −801 at epoch 0 (the initial linear model), then rising to 224;
    - plateau 0 collapses, usable; `report_backbones.py --check` reads it.
  - Parts A and F run on the smoke model:
    - the dense applier agrees to 7.7e-15 in exactly 10 products;
    - the fills change no score, by construction.
- **Cost.** On CPU an `exact` step takes about 2.4 times an `rms` step in wall time, though the profiler gives
  them the same operation time. Hence 8 h per job below rather than 5.
- **Step 2 would need the true scale** (not built; DESIGN_STEP2.md unchanged).
  - P = q₁·exp(l₁): `run_exact` returns l₁. The forward and `apply_quadratic_dense` would also return it (a
    scalar per matrix, no product).
  - The logarithm's loss would compare exp(l₁)·Q with log A without forming exp(l₁) in float32 when l₁ is large
    (for example, in float64 at the eigenvalue level, or saturating above a bound).
  - The network then sets the absolute scale through the coefficients (|c₄| and the fixed terms).
  - DESIGN_STEP2's "rms after every step except the last" becomes unnecessary: the output carries its true
    scale at every step.
- Waits on: Thomas applying the edits. Then the four runs, quadratic seeds 8000 to 8300, `log_ratio_exp`, 1300
  epochs, STATE_NORM=exact (the sbatch lines are in Code's message to the head).

## 4 November, code: Parts A, C, D and E rerun on the models without the cond penalty; Part F, the polynomial on a dense grid

- **What ran.**
  - Parts A, C, D and E: `--models job_summary/2026-11-03/q1300_nocond job_summary/2026-11-03/l1300_nocond
    job_summary/2026-11-03/q1300 job_summary/2026-11-02/inference_ckpts`.
  - The four result files in `phase1_logm/results/` are replaced. The large CSVs are in `job_summary/2026-11-04/`.
  - The four tools needed small edits: the head's hypotheses, Part A's composition search, 5 x 3 as Part C's
    reference, and two hard-coded sentences in Part E. They were tested and run from a scratch copy. Thomas has
    the before/after edits; the results above come from the edited versions.
  - New tool `phase1_logm/tools/step1/dense_grid.py` (Part F), run with
    `--models job_summary/2026-11-03/q1300_nocond job_summary/2026-11-03/q1300` (15 min). Results in
    `phase1_logm/results/step1_dense_grid.md`, per-matrix CSV in `job_summary/2026-11-04/`.
- **Part A.**
  - The new models' held-out mean scores are 951.8, 922.4, 775.2 and 720.0, the same in float32.
  - Their medians are much lower, 549, 482, 452 and 425: the mean is carried by the large κ. The median
    Chebyshev-equivalent degree is 69 to 80, below the 5 x 3 composition's 124.
  - The 5 x 3 composition's mean is 1.15 to 1.52 times theirs.
  - The linear models trained without the penalty score 14.1 and 14.1.
  - Composition search (new section):
    - 637 degree sequences fit in 10 products. Each degree is at least 2; a first step costs ps_count(d − 1), a
      later one 2 + ps_count(d − 1). The head counted 618.
    - They give 73 distinct degrees. The largest, 124, comes only from (5, 5, 5).
    - No sequence beats (5, 5, 5) on any of the 640 matrices, so it is the best in every band.
    - The column "times the model" now uses 5 x 3 instead of 2 x 6.
- **Part C** (the head's hypothesis holds on natural spectra; one seed declines on mapped spectra at 1e6). The
  new models' score over the 5 x 3 composition:

  | κ | Part A's draw (share of matrices above it) | Mapped | Natural |
  |---|---|---|---|
  | 1e3 to 1e4 | 0.35 to 0.45 (0%) | | |
  | 1e4 to 1e5 | 1.04 to 1.41 (39 to 67%) | | |
  | 3e4 | | 1.06 to 1.49 | 1.09 to 1.55 |
  | 1e5 | | 2.72 to 3.15 | 2.76 to 3.63 |
  | 3e5 | | 3.65 to 5.14 | 4.26 to 5.35 |
  | 1e6 | | 0.58 (seed 8000), 2.82 to 4.08 | 4.29 to 5.43 |

  - The speedup over Chebyshev degree 10 at natural κ = 1e6 is 552 to 699 (2.0 to 5.4 with the penalty).
  - Weighting: κ below 1e2 is 4.6% of the matrices and 51 to 54% of the new models' L_obj (25 to 30% with the
    penalty). κ below 1e3 is about 85% of their L_obj.
  - The linear models without the penalty get a residual above 1 on mapped spectra from κ = 3e5 (mean scores
    −24 to −177). On natural spectra they are fine (14.3).
- **Part D** (the head's hypothesis holds, except for a few outright failures at large κ).
  - Against the floored 1024-term series, the new models fail on 5.0, 5.0, 5.3 and 6.4% at dimension 1000, and
    on 19 to 21% of the training-size set. None meets 0.1%.
  - By band: 100% fail below κ = 1e2, 48 to 59% from 1e2 to 1e3, at most 0.1% above 1e3. The models trained
    with the penalty: 35 to 39% and 63 to 64%, unchanged.
  - Against the 10-term series: 1 to 3 failures per set of 10,240. The target is still met at 95% (upper
    bounds at most 0.089%).
  - **New: residual above 1** (x P(x) changes sign), all at κ 1e4 to 1e6. The models trained with the penalty
    have none.
    - Dimension 1000: 0, 1, 0, 0 matrices.
    - Training sizes: 1, 3, 0, 1 matrices.
    - Worst scores: −1949 (seed 8100, dimension 1000); −18849, −51627 and −812 (training sizes).
  - The above-1e3 failures against the 1024-term series are these matrices.
  - The linear model without the penalty, seed 7000: 6 failures of the 10-term series at dimension 1000
    (0.059%, upper bound 0.12%), 5 of them with a residual above 1. Over both sets, its residuals above 1 are
    all at κ 1e4 to 1e5.
- **Part E** (the structure survives).
  - a₀ = a₂ = a₃ and b₀ = b₂ = b₃ hold exactly at step 1 in 12 of 12 models. 12 coefficients are removable in
    each, with identical scores after merging.
  - The cause (three weights on the same block I, same gradient, zero start) does not depend on the loss.
  - The new models depend more on their per-spectrum coefficients. Given their median coefficients, they score
    126.5, 526.3, 395.0 and 146.7, that is 13 to 57% of their own (42 to 78% with the penalty).
  - Zeroing any coefficient, or any group, at every step brings every new model to at most 0.02 of its score.
- **Part F, new: the learned polynomial on its interval.** Code's hypotheses were written before the run; one
  was added after a 16-spectrum smoke test, as the file says.
  - **The gain above 3e4 is the polynomial's.**
    - Method: coefficients and every step's rms scale from the real spectrum; the polynomial evaluated on the
      eigenvalues, a geometric grid of 1e4 points and 2e4 Chebyshev nodes of [λmin, λmax].
    - Bound: for degree 1025 the nodes give the maximum on the interval to 0.3%; 4 times as many nodes change
      nothing.
    - Interval score over eigenvalue score: median 1.00 for every model and set.
    - The share above 5 x 3 is the same on the interval as at the eigenvalues, within 3 points: 95 to 100%
      from κ = 3e4 to 1e5, 99 to 100% on natural spectra from 1e5 to 1e6.
  - **But the polynomial depends on the interior of the spectrum, through the rms scales.**
    - Test: keep the 10 eigenvalues the network sees (so the coefficients are identical, checked) and replace
      the interior by top·(bottom/top)^(t^η).
    - **Geometric interior (η = 1).** The generator draws η from 2 to 4, so η = 1 is outside its family: on
      Part A's draw 41% of the eigenvalues lie in the top tenth of the log range and 3% in the bottom tenth.
      - Seeds 8000 and 8300: x P(x) changes sign on most matrices above κ = 1e3 (seed 8000: 258 of 343 from
        1e3 to 1e4, and all but one above 1e4).
      - Seed 8200: from about 3e4, and on nearly all matrices from 1e5, mapped or natural.
      - Seed 8100: no sign change on Part A's draw (at most 52 of 640 mapped at 1e6), but its scores fall to 45
        to 82, from 100 to 3219.
      - The models trained with the penalty also lose most of their score: 2 to 129, against 43 to 280. Seeds
        8100 and 8200 never change sign, seed 8000 on 3 matrices, seed 8300 on most above κ = 1e4.
    - **Within the family (η = 2 and 4), on Part A's draw.**
      - The new models keep 45 to 118% of their score, not within 20%, so Code's hypothesis is refuted.
      - The models trained with the penalty keep 81 to 123%.
      - From 1e5 the new models change sign on some mapped spectra (up to 539 of 640, seed 8300 at η = 2 and
        κ = 1e6) and on a few natural ones (up to 31 of 167).
  - **Below λmin, on [λmin/2, λmax].**
    - From κ = 3e4 the new models stay above the composition there too (from 3e4 to 1e5: 1708 to 2814,
      against 718). From 1e4 to 3e4, three of the four are above it.
    - Below 1e4 they are under it.
    - Sign changes appear on none of Part A's draw. They appear on mapped spectra from 1e5 (up to 115 of 640),
      and on 2 natural matrices at 1e6.
  - Reading: the coefficients were learned for the rms of the generator's spectra, whose mass sits near λmax.
    - On a dense matrix the applier computes the same rms from the matrix. So the result holds for matrices
      like the generator's.
    - A matrix with the same extremes and more eigenvalues near λmin gets a different polynomial, and the new
      models are much more sensitive to this than the old.
    - Whether Part D's sign changes at large κ are such spectra is not tested.
- Waits on: Thomas applying the edits to `matrix_product_baselines.py`, `condition_number.py`, `robustness.py`
  and `coefficients.py`.

## 3 November, code: baselines task rerun with the 1300-epoch models; Part D against the 1024-term series

- Parts A, C, D and E rerun with `--models job_summary/2026-11-03/q1300 job_summary/2026-11-02/inference_ckpts`:
  ten models, the 1300-epoch quadratic ones first. The four result files in `phase1_logm/results/` are
  replaced. The large CSVs are in `job_summary/2026-11-03/`.
- **The 1300-epoch plateau models (seeds 8000 to 8300) change no conclusion.**
  - Part A, held-out mean score: 151.7, 153.8, 153.5, 152.3, against 141.0 to 152.9 at 400 epochs and 156.6
    for seed 7000's final model. Paired by seed: 8000 gives 151.7 at 1300 epochs and 152.9 at 400; 8300
    gives 152.3 and 144.9.
  - Chebyshev-equivalent degree 40. The composition of degree 2 x 6 is 2.27 to 2.30 times them.
  - Part C: the speedup over Chebyshev of degree 10, mapped spectra, is 4.2 to 4.6 at κ = 1e3, 14.9 to 15.3
    at 1e4 and 23.6 to 25.0 at 3e4 (the peak). It falls to 11.7 to 13.8 at 1e5 and 1.9 to 5.4 at 1e6.
  - Part C weighting: κ below 1e2 is 4.6% of the training-like matrices and 25 to 30% of these models'
    L_obj.
  - Part E: each model's step 1 has a₀ = a₂ = a₃ and b₀ = b₂ = b₃. 12 coefficients are removable exactly
    in every model. The main tables still show seed 7000's final model, the first listed.
- **Part D, new column: below the 1024-term series** (the head's request). A matrix fails when its residual
  is above (1 − 1/κ)^1024, floored at float32 unit roundoff 2^-24 (κ below about 62). Hypothesis added
  before the run, in the file. Added references at the same 10 products, given the exact interval:
  - the compositions of degree 2 x 6 and 5 x 3;
  - Paterson-Stockmeyer, degree 36.

  | | Dimension 1000 (10,240) | Training sizes (10,240) |
  |---|---|---|
  | Quadratic models, all eight | 35 to 39% | 61 to 65% |
  | Linear models | 100% | 100% |
  | Composition, degree 63 | 0.34% | 1.2% |
  | Composition, degree 124 | 0 (meets 0.1% at 95%) | 0 (meets 0.1% at 95%) |
  | Paterson-Stockmeyer, degree 36 | 5.7% | 22% |

  - By band, every quadratic model: 100% below κ = 1e3, 53 to 60% from 1e3 to 1e4, at most 0.2% from 1e4
    to 1e5, then 20 to 85% from 1e5 to 1e6. Part C's decline past 3e4 explains the last band.
  - The hypothesis put every failure below κ ≈ 1e4. That does not hold, because of the 1e5 to 1e6 band.
  - By size: 93 to 98% at size 100, 12 to 35% at size 2000.
  - Degree 63's failures all lie between κ = 10 and 100, just above the floor.
  - The floor changes nothing for the models: below κ = 62 their residuals are far above 2^-24.
- **Against the 10-term series**, the new models fail on 0 or 1 matrix of 10,240 in each set, so they meet
  0.1% at 95%. Every failure is still at κ below 10.
- **The head's job script** `backbone_loss.sbatch` is checked and fine.
  - The run lookup and the spectra cache include the loss.
  - The trainer runs without `cond` in the loss name: its cond branches are guarded by `'cond' in` the
    name, and with `log_ratio_exp` the loss is L_obj + L_reg.
  - The held-out measure and the rule do not depend on the loss.
  - One cosmetic problem: `report_backbones.py`'s labels have no loss, so on the cluster the new runs
    print under the same names as Part 0's. They stay in separate configurations, because grouping is
    by path. The head passed the before/after edit to Thomas, to apply only after jobs 1086693 to 1086696
    (and any linear jobs queued with them) finish.
  - When copying the new models locally, give them distinct names (for example
    `quadratic_e1300_nocond_seed_8000_plateau_model.pth`): the step 1 tools name models by file name.
- Waits on: nothing for Code.

## 3 November, head: step 1's loss caps the accuracy; Part 0 done; a run without the cond penalty

- **Part 0 done** (Thomas): quadratic seeds 8000 to 8300 at 1300 epochs, jobs 1085894 to 1085897, 4 of 4
  usable. Median models' held-out log ratio 151.06 / 155.03 / 156.91 / 146.51. Local copies in
  `job_summary/2026-11-03/q1300/` (logs, `plateau_model.pth`, `plateau.json`, `index.txt`).
- **Finding** (new tool `phase1_logm/tools/step1/loss_balance.py`, results
  `phase1_logm/results/step1_loss_balance.md`, Part A's held-out draw):
  - Step 1's loss `log_ratio_exp_cond_8` includes L_struct = cond(P)/8000 per matrix. A good inverse
    has cond(P) close to κ, so this term is 5 to 100 times L_obj above κ = 1e3.
  - The only way to lower cond(P) is to be less accurate at λ_min: cond(P) ≥ (1 − r)κ. Against the
    exponential guard, the balance is at r* = 1 + ln(κ/120000)/15 (written before the comparison).
  - Every quadratic model (7 seeds, 400 and 1300 epochs) has cond(P)/κ = 1 − r to three digits in every
    κ band, and its median residual is within 0.01 to 0.02 of r* above κ = 3e3.
  - The trainer's loss: 0.285 to 0.288 for every model, 1.57 for Chebyshev degree 63 (score 349), 1.39 for
    degree 124 (score 1094). Without L_struct: models 0.107 to 0.127, degree 63 0.050, degree 124 0.0035.
  - The balance also predicts Part C's curve: score about κ ln(1.2e5/κ)/150, peak near 4e4, zero at 1.2e5.
- **New job script** `phase1_logm/slurm/backbone_loss.sbatch`: `backbone.sbatch` with `BACKBONE_LOSS` as a
  variable (default the step 1 loss). Proposed to Thomas: seeds 8000 to 8300 at 1300 epochs with
  `log_ratio_exp` (L_obj + L_reg, no cond penalty), paired with Part 0. Launched by Thomas: jobs
  1086693 to 1086696; linear seeds 6000 and 7000 the same way, jobs 1086703 and 1086704.
- Code's label edit to `report_backbones.py` is held by Thomas until these six jobs finish.
- Linear jobs done (4 November), in `job_summary/2026-11-03/l1300_nocond/`. Both seeds are usable with no
  collapse: held-out 14.13 and 14.04, against 11.9 and 9.9 with the penalty. On Part A's draw they reach
  99.5% and 99.1% of Chebyshev degree 11 for κ from 1e3 to 1e5, against 84% and 70% with the penalty
  (head's scratch check, not a repository tool). Under step 1's loss the old models score 0.76 and 0.81,
  against Chebyshev degree 11's 2.21, of which its cond term is 1.52. Their cond(P) is 3% of κ, against 100%
  for Chebyshev degree 11 and about 50% for the new models. Without the cond term the ranking is right:
  Chebyshev degree 11 0.690, the new models 0.692 and 0.693, the old ones 0.738 and 0.788.
- Stability, new tool `phase1_logm/tools/step1/plot_loss_pairs.py` (figure
  `phase1_logm/results/step1_cond_penalty_collapses.png`). It shows the held-out collapses of the same seeds
  under the two losses.
  - Linear arm, collapses after start-up: 456 and 700 with the penalty, 8 and 45 without, none past 72% of
    training.
  - Quadratic arm: 0 to 3 with the penalty, 0 or 1 without.
- Quadratic jobs done (4 November), in `job_summary/2026-11-03/q1300_nocond/`.
  - 4 of 4 usable. Held-out 944.9, 983.2, 817.4 and 686.8, against about 150 with the penalty. On Part A's
    draw 720 to 952: above the compositions of degree 63 and 80, below that of degree 124 (1094).
  - Twice the degree-124 composition from κ = 3e4 to 1e5, worse than the degree-63 one below 1e3.
  - Worse than the floored 1024-term series on 4.5 to 6.7%, all below κ = 1e3.
  - `step1_loss_balance.md` rerun with `--models job_summary/2026-11-03/q1300_nocond job_summary/2026-11-03/q1300`.
  - The by-band numbers come from the head's scratch check; details in CONTEXT.md.
- Next for Code: rerun Parts A, C, D and E on the new models, with
  `--models job_summary/2026-11-03/q1300_nocond job_summary/2026-11-03/l1300_nocond job_summary/2026-11-03/q1300 job_summary/2026-11-02/inference_ckpts`.
  That gives κ up to 1e6, the training sizes and the coefficients. Waits on Thomas's go-ahead.

## 3 November, code: step 1 against the 0.1% target (baselines task, Part D)

- New tool `phase1_logm/tools/step1/robustness.py`, about 50 s.
- Results in `phase1_logm/results/step1_robustness.md`, with the failing matrices in
  `step1_robustness_failures.csv`. The per-matrix CSV (14 MB) is in `job_summary/2026-11-03/`.
- Hypotheses stated before the run, in the file.
- Test sets, freshly seeded: 10,240 spectra at dimension 1000, and 2,048 at each training size.
- **Failures below the series** (score below 1), dimension-1000 set / training-size set:

  | Model | Dimension 1000 | Training sizes | Target met |
  |---|---|---|---|
  | quadratic seed 7000 | 1 | 2 | yes, 95% upper bound below 0.1% |
  | quadratic seed 8000 | 1 | 1 | yes, 95% upper bound below 0.1% |
  | quadratic seed 8300 | 1 | 1 | yes, 95% upper bound below 0.1% |
  | quadratic seed 9900 | 1 | 6 (0.059%) | on the observed rate only (upper bound 0.12%) |
  | linear seed 6000 | 2 | 14 (0.14%) | no |
  | linear seed 7000 | 4 | 21 (0.21%) | no |

- **Residual above 1:** none for the quadratic models; linear seed 7000 has 8, at sizes 100 to 1000 and
  κ 500 to 7,700.
- **Below the same matrix's Chebyshev degree 10:** quadratic models 0.15 to 0.25% (dimension 1000) and
  0.43 to 1.1% (training sizes).
- **Where:** every quadratic failure has κ between 1.5 and 2.9, at sizes 100 to 1000.
  - All are among the 55 matrices of the 20,480 with κ below 10.
  - The four quadratic models fail on the same two matrices (κ 1.8 at dimension 1000, κ 1.5 at size 100).
  - There the series' residual is already tiny (3e-4 and 2e-5), and the models' is 1e-3 to 1e-2.
  - The hypothesis's second part does not hold: the failures are at the smallest κ, none at size 2000 or
    at large κ.
- Waits on: the Part 0 models (rerun with `--models`).

## 3 November, code: step 1 by condition number (baselines task, Part C)

- New tool `phase1_logm/tools/step1/condition_number.py`, about 30 s; it uses Part A's functions.
- Results in `phase1_logm/results/step1_condition_number.md`. The per-matrix CSV (20 MB) is in
  `job_summary/2026-11-03/`, which git ignores.
- Hypotheses stated before the run, in the file.
- Every new draw reseeds the generator and its Sobol engine. Both are seeded at 42 on import, which is the
  state the trainer draws its training spectra from.
- **Training range:** κ reaches about 1e4 at sizes 100 and 200, 1e5 at size 1000, and 9.6e5 at size 2000.
  So 1e6 is the edge, and a dimension-1000 spectrum above 1e5 is a pair of size and κ that training never
  shows.
- **Prescribed κ.** Part A's spectra mapped by λ → λ^q, checked against natural spectra of the same κ.
  - Quadratic models' speedup over Chebyshev degree 10:
    - 1e3: 4 to 5
    - 3e3: about 8
    - 1e4: about 15
    - 3e4: 19 to 24 (the peak)
    - 1e5: 12 to 13
    - 3e5: 2.5 to 9
    - 1e6: 3 to 7
  - So the speedup does not keep growing: it falls from about 3e4, before the edge of the training range.
    The first hypothesis does not hold beyond 3e4.
  - Mapped and natural agree: within 3% for the references, and within about 10% for the quadratic models
    in almost every cell.
  - Exception: linear seed 7000 on mapped 3e5 and 1e6 (3.5 and −18.2, against 10 natural), a pair of size
    and κ that training never shows.
- **Part A's draw, finer bands** (below 1e2 / 1e2 to 1e3 / 1e3 to 1e4 / 1e4 to 1e5):
  - Quadratic speedup over Chebyshev: about 2 / 4 / 9 / 20.
  - Fraction of the optimum at 10 products: 0.2 to 0.3 / 0.17 to 0.24 / 0.31 to 0.33 / 0.56 to 0.65.
- **Weighting** (training-like spectra, 1000 per training size, the trainer's L_obj = 1/score):
  - κ below 1e2: 4.6% of the matrices, 27 to 35% of the quadratic models' L_obj (6 to 8 times per matrix).
  - κ below 1e3: 33% of the matrices, 59 to 70% of L_obj.
  - κ 1e4 to 1e5: 19.5% of the matrices, about 4.5% of L_obj.
  - Size 100 carries 30 to 35%.
  - The third hypothesis (a factor of 3 or more below 1e3) holds below 1e2, not for 1e2 to 1e3 (about 1.2).
- Waits on: the Part 0 models (rerun with `--models`). Next: Part D.

## 3 November, code: the quadratic transition's coefficients (baselines task, Part E)

- New tool `phase1_logm/tools/step1/coefficients.py`; results in `phase1_logm/results/step1_coefficients.md`
  and `.csv`.
- Set-up: the four quadratic models in `inference_ckpts`, on Part A's 640 held-out spectra (each spectrum
  gets its own coefficients).
- The file opens with the step in block-matrix form, for Records' slide.
- **12 of the 130 coefficients are redundant by construction**: 6 at step 1, 3 at step 2, 1 at step 3,
  2 at step 10.
  - At steps 1 to 3 some blocks are linearly dependent. At step 1, for example, p₁ = A and p₂ = p₃ = I.
  - At the last step, |c₄| and ρ do not change the score.
  - Checked by merging them on every spectrum: every model's score is unchanged to 6 digits.
  - At step 1, a₀ = a₂ = a₃ and b₀ = b₂ = b₃ in every model, since they get the same gradient from the
    same start.
- **Within a model**, the coefficients vary little over spectra (interquartile range about 0.01). The
  variation still matters: giving every spectrum the model's median coefficients drops the scores from
  141–157 to 64–106.
- **Across models**, the medians differ by as much as the values themselves. The four models found
  different recurrences, so the file gives each model's own table, not a median across models.
- **Zeroing without retraining:**
  - Any one coefficient at every step: the score collapses in every model, apart from scattered
    exceptions.
  - The minimal form (L = βA + a₁p₁, R = p₁) collapses too.
  - One coefficient at one step: the file gives a table of how many models keep 95% of their score.
- Beyond the 12, which coefficients could go can only be learned by retraining (for example,
  DESIGN_T57's minimal form). Not proposed as a run yet.
- Waits on: the Part 0 models. Rerun with `--models` including their folder; the first model listed is
  the one the main tables show.

## 3 November, records (9): the meeting of 3 November recorded; next week's slides started

- From `sessions/tasks/2026-11-03_meeting_record.md`, plus the head's message on Thomas's follow-up.
  Checked against the transcript (`Meeting transcript - 2026-11-03.md`); quotes are verbatim.
- Worklist versions 21 (id `1793736503-f739`) and 22 (id `1793736819-9eac`):
  - **To do:** T72 to T77 at the top of the logarithm group, after T10. T78, Michael's, Shenghao's
    and Oleg's directions for after the logarithm, in full, at the top of the horizon group.
  - **Open questions:** Q16 to Q19, as the brief lists them. Q20: the Polar Express-style baseline,
    asked of Shenghao on 3 November, open until he answers.
  - **Decided:** D119 to D122, at the end of the Done group "Phase 1: the matrix logarithm", with
    titles "DECIDED 3 Nov".
  - **A29:** the four questions of 3 November and their answers, in Answered. A labels are answered
    questions on this page, so the meeting itself is an unlabelled block in Meeting notes. It includes
    Thomas's follow-up message.
  - **F23 corrected:** the "weighs the most ill-conditioned" sentence is replaced. I re-measured on
    the same draw (seed 0, scratch `check_f23_correction.py`) and two of the brief's numbers differ:
    - At degree 10 the score by κ band is 11.4 / 12.0 / 12.1 (below 1000, 1000 to 10⁴, 10⁴ to 10⁵),
      not "12.0 to 12.1".
    - Degrees 10 to 40 score 12.0 / 42.8 / 90.8 / 154.2, a factor of 12.8 against 16 for a square.
    - Also recorded: degree 40 takes 11 products with Paterson-Stockmeyer; at degree 36 the
      residual by band is 0.15 / 0.68 / 0.94 and the score 95 / 128 / 135.
    - None of these is in a results file yet.
  - **Pointers:** a pending banner on F20 (waits on T73, D119). One-line pointers in T61, T62
    and D115. The status block is dated 3 November.
- Deck versions 71 (id `1793736745-ddad`) and 72 (id `1793736824-846e`):
  - Slide 5's notes: the corrected sentence plus the degree-40 bullet. Trimmed to 3995 characters by
    shortening five bullets and dropping the "Source" bullet (the footer links F23). The step 2 bullet
    now points to D122.
  - New section s5, "Weekly meeting, 10 November", after slide 11. Seven slides, numbered on from the
    first meeting's 11 (Thomas: one running deck), so 12 to 18. Version 73 (id `1793737109-ee5d`)
    made that change:
    - `nov10-cover` (12): only "Weekly meeting, 10 November".
    - `nov10-highlight` (13): the two-sentence highlight, the second a placeholder for T73.
    - `nov10-baselines` (T73), `nov10-kappa` (T75), `nov10-robust` (T76): title, "Objective: step 1's,
      the inverse" and a placeholder line.
    - `nov10-block`: the block form (T77), beside the linear one, with coefficients, products and
      degree; a placeholder for Part E's table. The paper's notation is mapped in the notes (below).
    - `nov10-questions`: "Questions (draft)", Q16 to Q19.
    - Results come before the block form, so they are shown before Michael leaves.
  - Notation against the paper (eq. 4, eq. 10 in Appendix A.1):
    - The paper's state (Aₖ, Bₖ, Cₖ) is our (p₃, p₂, p₁); its matrix is X, our A. Its Aₖ is the
      accumulator, a name clash.
    - Its Mₖ is our M with the blocks in reverse order, without the I block and without the 1/c. c₄
      comes from AutoSpec's code, not eq. 4.
    - Eq. 10 is purely quadratic. Ours is it with Iₖ = e₁uᵀ, Jₖ = I, Kₖ = v, added to the linear step.
- Waits on: Code's Parts A, C, D and E for the placeholders. Code reports Part A is done
  (`phase1_logm/results/step1_matrix_product_baselines.md`); not recorded until the head says how.
  Thomas, on Monday morning: the questions slide and a next-steps slide.
- Labels used: T72 to T78, Q16 to Q20, D119 to D122, A29. Next free: T79, Q21, F24, D123, A30.

## 3 November, code: step 1 against matrix-product methods (baselines task, Parts 0 and A)

- From `sessions/tasks/2026-11-03_step1_baselines.md`.
- **Part 0:** Thomas has the commands: check `squeue -u revol-24` first, then four `backbone.sbatch` jobs,
  quadratic seeds 8000 to 8300, `BACKBONE_EPOCHS=1300`, `--time=04:00:00`. These are T68's jobs with only
  the epochs changed. The copy commands come when the jobs finish. Waits on Thomas launching them.
- **Part A:**
  - New tool `phase1_logm/tools/step1/matrix_product_baselines.py`, about 25 s locally.
  - Results in `phase1_logm/results/step1_matrix_product_baselines.md` and `.csv` (1280 matrices × 19
    methods, one row each).
  - Same fresh draw as `chebyshev_ps.py`: Paterson-Stockmeyer degree 36 gives 127.1 again.
  - Models: the six checkpoints in `job_summary/2026-11-02/inference_ckpts/`.
- **Cost rule.** A product by a multiple of I is free. Each count comes from a dense run with a counter,
  and the dense result agrees with the eigenvalue version to 3e-15. Two counts differ from the brief:
  - Newton-Schulz from I/λmax has a free first step: 10 products give 6 steps (score 6.4), and 1024
    terms (10 steps) cost 18 products.
  - The trainer's Chebyshev of degree 10 costs 9 products.
- **Hypothesis revised before the run** (written in the results file). For the inverse, the greedy
  minimax step of degree d is the shifted T_d, and T_a(T_b) = T_ab. So the Polar Express-style composition
  is exactly Chebyshev of degree d^k − 1, at about 2 products per doubling.
  - Checked to 1e-7 or better against `chebyshev_iteration` at degrees 31 to 124 (4e-5 at 1023).
  - Stable on dense matrices up to condition number 1e6, in float64 and in float32.
- **Held-out means at 10 products (640 spectra):**
  - Chebyshev three-term: 12.0 at degree 10 (9 products), 14.2 at degree 11.
  - Paterson-Stockmeyer, degree 36: 127.1.
  - Newton-Schulz: 6.4.
  - Polar Express-style: 349 (d = 2, degree 63), 529 (d = 3, degree 80), 1094 (d = 5, degree 124).
  - Quadratic models: 156.6 (seed 7000, 1300 epochs), and 152.9 / 144.9 / 141.0 (400-epoch seeds 8000,
    8300, 9900).
  - Linear models: 11.9 and 9.9.
- **Reading:**
  - The quadratic arm is 1.1 to 1.2 times Paterson-Stockmeyer, at Chebyshev degree 39 to 41 by mean
    score.
  - The composition at d = 2 is 2.2 to 2.5 times the quadratic arm at the same 10 products.
  - The quadratic arm beats the 1024-term Neumann series (102.4, 18 products).
  - Chebyshev of degree 1024 (about 16,400) is reached by the composition at 18 products.
- **By condition number** (below 1e3 / 1e3 to 1e4 / 1e4 to 1e5): quadratic seed 7000 scores
  44 / 113 / 258, Chebyshev degree 10 scores 11 / 12 / 12, the composition at d = 2 scores
  208 / 346 / 397. The test draw has no matrix above 1e5.
- **To 1e-16:**
  - Finished by Newton-Schulz: quadratic arm 26 products (worst 32); the composition at 10 products
    then Newton-Schulz, 22 (worst 30).
  - The composition alone: 20 (d = 2) to 18 (d = 5); Newton-Schulz alone: 34.
- Waits on: the Part 0 models (rerun with `--models` on their folder); Shenghao's answer on the
  construction. Next: Part E, then Parts C and D.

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
