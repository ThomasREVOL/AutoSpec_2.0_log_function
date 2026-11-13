# Handoff between sessions

Newest first. One entry per finished task: the date, the session, what changed (files, artifact
versions), and what it waits on. Every session reads this before relying on another's work.

## 12 November, records (autospec-2-0-log-function-2b): LaTeX (Beamer) version of Michael's three slides

- New file `phase1_logm/slides/results_slides_beamer.tex`, in the style of the PRISM slides (default Beamer theme, 16:9, Latin Modern Sans, dark blue 1F4D79 structure colour sampled from the PRISM PDF, grey footer bar with page numbers, block titles in blue). Three frames matching the deck of 12 November (v78), speaker notes as `
ote{}` (hidden by default). Not compiled here (no TeX on this machine): the slide 3 frame is the one at risk of overflowing.

## 12 November, records (autospec-2-0-log-function-2b): Michael's slide 3 reorganised (deck v78)

- Thomas: explain inverse scaling and squaring, reorganise slide 3. Now: headline; a blue box defining the two classical methods; two equal panels (built matrices; realistic dense matrices at κ = 100 and 10,000, products from the T94 table: Chebyshev 9 to 10 and 15 to 17, ISS 45 and 45 to 50); the Open box. Errors at κ = 1,000, 100,000 and 1,000,000 are in the notes only. The page saved 3 minutes earlier had identical content, so no edits were lost this time.

## 12 November, records (autospec-2-0-log-function-2b): Michael's slide 3 edits (deck v76)

- Thomas: slide 3 table now has the error in the column headers ("10 products, relative error: 0.5 to 3%"), the error row deleted; "Open" line shortened (detail moved to the notes); "0 of 50 diverge" replaced as the panel highlight by "4.5 to 5 × fewer products" than inverse scaling and squaring (45 to 50 against our 10); the no-divergence fact stays in the notes. Slide 1 title is now "Testing AutoSpec Robustness" (Thomas); its notes heading follows.
- Warning for everyone: Thomas edits the deck in the page at the same time. Page saves landed 2 seconds before my publishes twice (v70, v76), so a publish of a whole slide file from a copy read minutes earlier can overwrite his latest edits. Re-read the live file right before editing and publish immediately, or use `edits` (old_str/new_str) on the publish.

## 12 November, records (autospec-2-0-log-function-2b): Michael's slide 3 finalised (deck v71)

- Head's message (Oleg: use method 1, the step 2 models with the interval input). Slide 3: headline "Robust on realistic dense matrices: 10 learned products match about 15 of the best classical polynomial and about 50 of inverse scaling and squaring" (still marked "to confirm"); right panel = T94's 25 realistic matrices, 0 of 50 diverge, median error 0.02%, 0.26%, 1.9%, 6.2% at κ = 100 to 100,000, Chebyshev 9 to 10 and 15 to 17 products, ISS 45 to 50 (from `step2_realistic_training.md`, rows s2int). Notes: why the interval input, the honest limit, moments as work in progress (C1 does not yet work on realistic matrices: it diverges there, 27 of 40 pairs), wall time, open points.
- Mistake to know about: I read slide 3 from a stale version (the tool had warned that a newer one existed) and overwrote it; Thomas's page edits to slide 3 made since then (probably the light-blue boxed style he applied to slides 1 and 2) were lost. I re-applied that style by analogy to the subtitle, the right panel and the Open line. Always re-read the live file and check the version before editing.

## 13 November, code (autospec-2-0-log-function-3d): richer inputs on WK's configuration set up (arms WKM, WKP)

- `phase1_logm/results/step2_wk_inputs.md`: hypotheses, smoke tests, launch and copy commands.
- **The arms:** WK plus 4 moments (WKM), and WK plus Oleg's per-step Ritz values (WKP). 2 seeds each, one arm after the
  other, after P.
- **Code:** no new training code. New evaluation tool `phase1_logm/tools/step2/step2w_eval.py` (built set, T94, held-out
  families).
- **Smoke test:** WKP starts at −2.5 digits over s_1024 at epoch 0, against about −10 for every other arm.
- **Waits on:** Thomas committing, pulling and submitting.

## 13 November, code (autospec-2-0-log-function-3d): WK confirmed on fresh held-out families

- `phase1_logm/results/step2_heldout_wk.md`; tool `phase1_logm/tools/step2/heldout_dense.py`; tables
  `job_summary/2026-11-13/heldout_dense.md`.
- **New families, built from local data:** an RBF kernel on CIFAR-10, and Shampoo factors of a CNN on MNIST. 13 matrices.
- **All 4 hypotheses hold:**
  - no divergence (WK, K, W, B, s2int);
  - WK beats s2int on all 9 matrices up to κ = 1e4 (median 0.33 to 0.36, as on T94);
  - level from 1e5 up (0.91, 0.98).
- **Slide numbers** (both test sets): WK's 10 products match 16 Chebyshev (true extremes, PS) and 60 ISS-NS products at
  κ = 1e3, and 20 and 50 at 1e4. Method 1 matches 14 to 16 and 45 to 50.
- **Next:** richer inputs on WK's configuration.

## 13 November, code (autospec-2-0-log-function-3d): K, W, WK and WM evaluated; WK is the best step 2 model

- Results in `step2_mix_and_width.md` and `step2_next_inputs.md`; tables in `job_summary/2026-11-12/step2k_eval.md` and
  `step2n_eval_WM.md`. All 8 runs are usable, with no divergence on T94's matrices.
- **Both causes of the mix's loss are real, and their fixes add up:**
  - κ matching cuts training failures from 21% to 6.5%, and gains about 2.5 times on T94 (K / B 0.39);
  - width 64 gains about 2 times (W / B 0.48, WK / K 0.47).
- **WK (64 wide, κ-matched mix, interval input):**
  - T94's matrices: 3.2 times more accurate than method 1 (s2int) at κ ≤ 1e4, on all 15 matrices; by κ, 6.2e-5,
    4.6e-4, 1.1e-2, 3.8e-2, 0.11;
  - built set: 1.2 to 1.8 times better than s2_first from κ = 3e2 to 1e5.
- **WM / C2:** 0.61 on T94. Width helps the moments too; the head's hypothesis holds, Code's is refuted.
- **For the head and records:** whether WK changes slide 3 (method 1 is s2int). It needs a fresh held-out family first.
- **Next:**
  - P (running, original mix) against R;
  - richer inputs retried on WK's configuration. They all trained normally; on the old mix and width they were not more
    accurate on realistic matrices than the interval input (C2 / A 1.07, Q / B 1.32, R / B 1.68), though C1 and Q gain
    on built spectra.

## 12 November, code (autospec-2-0-log-function-3d): arms WM and P built (task 2026-11-12_next_inputs)

- **Results file:** `phase1_logm/results/step2_next_inputs.md`, with hypotheses, launch and copy commands. The head's
  "arm W" is WM here: arm W (width 64, interval) is already running.
- **WM:** C2 with a 64-wide block. Existing code (`train_logm_step2k.py`, step2k.sbatch).
- **P (Oleg's per-step Ritz values):** each step reads the interval, 8 log Ritz values of A (R's input) and 8 Ritz
  values of the current main block q1 plus its scale. So P against R isolates the per-step refresh.
  - New files: `src/model/logm_perstep.py`, `src/train_logm_step2p.py`, `src/scripts/train_logm_step2p.sh`,
    `phase1_logm/slurm/step2p.sbatch`, `phase1_logm/tools/step2/step2n_eval.py`.
  - Smoke-tested.
- **Launched** (original mix, as the brief):
  - WM: 1103617 and 1103618;
  - P: 1103619 and 1103620, `--dependency=afterany` on WM;
  - 1103613 and 1103614 were WM duplicates, to be cancelled.
  - 1103436 and 1103437 (WK, W seed 8100) were kept and run first.
- **Open:** if K recovers B's loss, P's mix can still change before it starts (cancel, relaunch with KAPPA_MATCH=1).

## 12 November, code (autospec-2-0-log-function-3d): mix-against-width test built (arms K, W, WK)

- **Why:** the realistic mix has 26 to 34% of spectra below κ = 1e2 (generator: 0 to 12%). B's training set ends with 21%
  worse than s_1024 (s2_first: 7.5%).
- **New files only:** `src/utils/realistic_spectra_matched.py`, `src/train_logm_step2k.py`,
  `src/scripts/train_logm_step2k.sh`, `phase1_logm/slurm/step2k.sbatch`, `phase1_logm/tools/step2/step2k_eval.py`.
  Smoke-tested; K is paired with B.
- **The arms:**
  - K: the same shapes at the generator's κ;
  - W: width 64;
  - WK: both.
- **Width correction:** step 2 networks are 11 wide (`relu_mlp_norm` ignores `hid_dim`), not 16. Fixed in today's two
  results files.
- Hypotheses, launch and copy commands: `phase1_logm/results/step2_mix_and_width.md`.
- **Launched** at 8e70242:
  - 1103432 and 1103433: K, seeds 8000 and 8100;
  - 1103434: WK 8000; 1103435: W 8000;
  - 1103436: WK 8100; 1103437: W 8100.
- **Waits on:** the 6 runs. Then the copy loop at the end of `step2_mix_and_width.md` and `step2k_eval.py`.

## 12 November, code (autospec-2-0-log-function-3d): arms C1, C2, Q, R evaluated (R seed 8100 added since)

- **Results:** `step2_realistic_training.md` (C1, C2) and `step2_feature_inputs.md` (Q, R); tables in
  `job_summary/2026-11-12/step2r_eval.md`. All 11 copied runs are usable.
- **C1 (moments, usual spectra)** is the best T = 10 model on built spectra: 1.25 to 1.7 times lower error than
  s2_first from κ = 3e2 up (not paired). But it diverges on 37 of 50 realistic pairs.
- **Every arm trained on the realistic mix (A, B, C2, Q, R)** is worse than s2_first with the interval input (s2int), both
  on T94's matrices and on the built set. Q / B 1.32, R / B 1.68, C2 / A 1.07.
- For the slides, step 2 on realistic matrices = s2int.
- **Proposed next:** a wider network on the mix (hypothesis to be written).
- **All 12 runs are in and evaluated** (R seed 8100 included; usable, 1.29). Nothing waits on the cluster.

## 11 November, code (autospec-2-0-log-function-3d): arms Q and R (quantile and Ritz inputs) built for overnight

- **New files only:** `src/model/logm_features.py`, `src/train_logm_step2f.py` (imports `train_logm_step2r.py`
  unchanged), `src/scripts/train_logm_step2f.sh`, `phase1_logm/slurm/step2f.sbatch`. Smoke-tested locally.
- As arm B (realistic mix, interval input) plus 8 features: log-spectrum quantiles (Q) or Lanczos Ritz values (R).
- Hypotheses and launch commands: `phase1_logm/results/step2_feature_inputs.md`. `step2r_eval.py` and the copy task file
  cover Q and R.
- **Launched** at 1f1aa09 (the pull changed no file the C jobs use): jobs 1101926 (Q 8000), 1101927 (R 8000), 1101928
  (Q 8100), 1101929 (R 8100).
- **Waits on:** all 8 remaining runs (C1 8100, C2 8000 and 8100, Q, R), then the copy loop of
  `sessions/tasks/2026-11-11_step2r_copy.md` (12 models) and `step2r_eval.py` on all six arms.

## 11 November, code (autospec-2-0-log-function-3d): realistic training, arms A and B evaluated

- Results in `phase1_logm/results/step2_realistic_training.md` ("Results"); tables
  `job_summary/2026-11-12/step2r_eval_AB.md`. All 4 runs usable.
- **No divergence** for A or B on T94's 25 matrices, even at κ = 1e6. But the post-hoc interval input on s2_first
  (s2int) also has none, and it is as accurate or more: by κ 1e2 to 1e6, s2int 2.0e-4 to 0.12, A 1.8e-4 to 0.16, B
  2.3e-4 to 0.16.
- **B beats A** (A/B median 1.56): the extra extremes do not help even after training on realistic shapes.
- **Built set:** A is 1.6 to 4.3 times s2_first's error from κ = 1e2 up, B 1.8 to 2.0 times. Hypotheses 1, 3, 4 and 5
  are refuted; 2 holds.
- **Waits on:** C1 and C2 (jobs 1101659 to 1101662, running). Then the full copy loop of
  `sessions/tasks/2026-11-11_step2r_copy.md` and `step2r_eval.py` on all four arms.

## 11 November, records (autospec-2-0-log-function-98): Michael's deck v13, PRISM font, no cover

- Thomas's requests: card 2 of slide 1 reframed as "1.7 to 3 times less work than the classical method" (not "58% to 32%"); slide 2 subtitle explains why the quadratic step exists (the inverse is an introduction, the goal is harder problems paid in matrix-matrix products); the PRISM slides' font; no title slide.
- Font: the PRISM deck is Latin Modern Sans (Beamer default). Not on Google Fonts, so the deck uses CMU Sans Serif (Computer Modern Unicode, the same design, OFL), woff2 from the npm package `computer-modern` 0.1.3 via jsDelivr, uploaded as assets (regular and bold families). Superscript digits and some symbols are missing from it, so visible numbers on the slides are written plainly (10,000 rather than 10⁴); notes are unchanged. Cover slide deleted; deck.json has order phase0, step1, step2. Version 13.

## 11 November, records (autospec-2-0-log-function-98): Michael's deck v12, card 2 and two more classical methods

- Slide 1 (released by the other session): closing line now "Classical methods are sensitive to the scan; the learned one is far less so"; card 2 is now the family result of Phase 0 D80 (diffusion problems with 4, 16, 64 isolated small eigenvalues: AutoSpec needs 58%, 37%, 32% of Chebyshev's work at a 200-step scan), the 412-against-6,000 case moved to the notes as one problem.
- Slide 2: bars now include Newton-Schulz (26, 28, 30) and the Neumann series by Paterson-Stockmeyer (184, 295, 411, cut with "…"). New tool `phase1_logm/tools/step1/classical_products_at_learned_accuracy.py`, result `phase1_logm/results/step1_classical_products.md` (derived from the learned residual by arithmetic, same models and matrices as `step1_cheb_fixed_accuracy.md`). Version 12.

## 11 November, records (autospec-2-0-log-function-98): Michael's deck v11, no "step" names, inverse slide redone

- Thomas's instructions: no "Step 1 / Step 2" in the slides (people do not know them), do not undervalue AutoSpec, and avoid "series terms" as a metric. Slide 2 is now "Learning to invert a matrix": bars of matrix products needed for the same accuracy (learned 10 against Chebyshev with the true λmin and λmax: 20, 24, 28 for κ 1e3 to 1e4, 1e4 to 3e4, 3e4 to 1e5; from `step1_cheb_fixed_accuracy.md`), "2 to 3 ×", and "10 vs 18" against Newton-Schulz (the 1024-term iteration costs 18 products; the learned recurrence is above it from κ of a few hundred, from the weekly deck's kappa figure). The κ curve is gone from the slide (file `phase1_logm/results/step1_kappa_talk.png` kept as a possible backup). Slide 3 is "Learning the matrix logarithm", columns "10 products" and "20 products". deck.json section text updated. Slide 1 (phase0.html) untouched. Version 11 (1794443584-5e16 was the page save before it).

## 11 November, slide-1 session (Claude, at Thomas's request): results deck, slide 1 rewritten

- **Deck** https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj, version 7 (1794442880-8d2a). Only
  `project/slides/phase0.html` was published; the other slides are untouched.
- **New slide:** "AutoSpec holds up when its view of the matrix is rough". No "Phase 0" label. Subtitle:
  retrained from scratch, within 0.3% of the published model. Two cards: a five times longer scan (AutoSpec
  under 3.4%, Chebyshev up to 2.7 times slower) and a misleading scan (AutoSpec 412 steps, Chebyshev unsolved
  after 6,000). Closing line: classical methods get the same exact eigenvalue range as the network in the next
  slides.
- **Cut:** the 2.2% and 10-of-11 reproduction, and the "advantage is the information" headline and 6-of-6 card
  (D103 now in the speaker notes, under "If asked", framed as AutoSpec finding the strategy automatically).
- **Sources:** Phase 0 record F1, F18, D73, D90, D103, F4. Nothing outside the record or the repository.

## 11 November, code (autospec-2-0-log-function-43): depth and penalty runs complete (8 of 8)

- `phase1_logm/results/step2_depth_and_penalty.md` rewritten with all 8 runs; tables in
  `job_summary/2026-11-11/step2_t_curve.md`. All usable, 0 collapses.
- **A1 refuted** (Chebyshev / T falls from 1.7 to 2.3 at T = 6 to 1.0 to 1.3 at T = 20, κ ≥ 1e3). **A2 holds
  marginally** (1.8% to 1.5 to 1.7%). **A3 holds** (T = 6: 1.9 to 9.7 times T = 10's error, 3.4 and 5.1% failures).
  **B refuted on both seeds** (seed 8100: 0.63 digits worse, 96 failures against 73 from κ = 1e2 to 1e3).
- **Evaluation of the 8 realistic-training runs is ready:** new tool `phase1_logm/tools/step2/step2r_eval.py` (built set
  and T94's 25 matrices, with Chebyshev-PS products, against s2_first as trained and with the interval input). It was
  checked on the smoke models: s2_first matches T94 per seed to 2e-11. Copy and run commands:
  `sessions/tasks/2026-11-11_step2r_copy.md`.
- **Waits on:** the 8 jobs finishing, then Thomas's copy into `job_summary/2026-11-12/`.

## 11 November, code (autospec-2-0-log-function-43): realistic-shape training built (arms A, B, C1, C2)

- **New files only, no edit batch:** `src/utils/realistic_spectra.py`, `src/model/logm_moments.py`,
  `src/train_logm_step2r.py`, `src/scripts/train_logm_step2r.sh`, `phase1_logm/slurm/step2r.sbatch`.
- Smoke-tested locally (A, B, C1).
- Hypotheses and launch commands: `phase1_logm/results/step2_realistic_training.md`.
- **Waits on:** Thomas committing, pulling and launching 8 runs.
- **T94 done:** final table in `phase1_logm/results/step2_realistic_dense.md`. As trained, 52 of 150 model-matrix pairs
  diverge, 38 of them at κ ≤ 1e5. The interval variant has none, CIFAR-10 held out included.
- **Step 1 against Chebyshev-PS done:** `phase1_logm/results/step1_cheb_fixed_accuracy.md` (Chebyshev needs 8 to 32 products for the
  learned 10, a ratio of 0.8 to 3.2 growing with κ). Waits on the launch of the 8 realistic runs and the last 3 depth runs.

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

## 11 November, records (autospec-2-0-log-function-98): same-information comparison on Michael's step 1 slide (v6)

- Head's message, from `step1_cheb_fixed_accuracy.md`. Added a "2 to 3 times fewer products than Chebyshev given the true λmin and λmax, from κ = 1e3 up; cheaper below κ = 1e2" block beside the composition comparison, and the per-band counts (8, 11, 15, 20, 24, 28, 32) in the notes, with the note that step 2 uses the same baseline (lead 0.7 to 1.8 times). Version 6 (1794436474-0977). Not seen rendered; the right column is now longer.

## 11 November, records (autospec-2-0-log-function-98): draft realistic-matrix panel on the step 2 slide (v5)

- Head's message: T94's final results in `step2_realistic_dense.md`. The step 2 slide's dashed panel now carries a "draft" pill, "52 of 150 trained models diverge (38 of 120 inside the training range)", and the cause (an isolated top eigenvalue the training spectra never had); the notes explain it. The interval input is mentioned only as a diagnostic, not the method (Thomas).
- Version 5 (1794436375-8386). Retraining arms A, B, C1, C2 (results tomorrow midday) decide the final panel.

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


## Older entries

Entries before 11 November (and the full file as of 11 November) are in `sessions/history/HANDOFF_until_2026-11-11.md`.
