# Step 2, Plan B: a precise network first, then the spectrum's shape

Code (autospec-2-0-log-function-fb), 16 November. Task `sessions/tasks/2026-11-16_plan_b.md` (head, chosen by Thomas).
Hypotheses written before any evaluation.

## Why

The oracle check (`step2_oracle.md`) found that, given only λmin and λmax, the best coefficients beat WK about 5 times at
κ ≤ 1e4 on realistic matrices, while staying within 0.1 to 6% of WK's own coefficients: the network sets them
imprecisely. The per-matrix oracle beats that interval optimum a further 1.7 to 3.7 times (the shape's worth). Every
shape input so far went through WK's imprecise map. Plan B makes the map precise first (stages 1 and 2), then adds the
shape (stage 3).

## Stage 1: the coefficient table

### Method

**Build** (`phase1_logm/tools/step2/coeff_table.py`, outputs in `job_summary/2026-11-16/plan_b/`):
- **Rows:** 123 values of κ, 20 per decade, from 10^0.1 (1.26) to 10^6.2 (1.6e6), at λmax = 0.5. WK's training spectra
  span κ = 1.5 to 1.2e6 (its log: 1.53 to 1.19e6 over the five sizes), and the test matrices reach 1e6.
- **Fit of a row:** Part 3's budget. 128 spectra of WK's mix (`oracle_interval.shape_pool`, seed 31: half generator,
  half realistic shapes, dimension 1000) set to that interval; Adam 600 steps, then L-BFGS 5 × 50. Objective: mean over
  the spectra of the log squared relative error, float64.
- **Two families:** every row is fitted twice, from WK seed 8000's coefficients for that interval and from seed 8100's.
  Coefficients interpolated across the two families diverge (Part 3b), so each family is kept whole.
- **Family choice, on training spectra only:** each row of each family is scored on 128 fresh spectra of the mix (seed
  32, the choice pool). Each interval between neighbouring rows takes one family; the assignment with at most two
  switches (so at most one island, as the grid's κ = 112 to 200) that minimises the summed mean log error at the rows
  is kept. This extends the task's "one family or one switch" by one switch, because the grid showed an island.
- **Use:** A is rescaled to λmax = 0.5 with its true λmax (log A = log(A / 2λmax) + log(2λmax) I, exact). The
  coefficients are interpolated linearly in log κ between the two rows of κ's interval (one family), and clamped to the
  end rows outside the table.

**Evaluation** (`phase1_logm/tools/step2/coeff_table_eval.py`), the float32 recurrence as every arm:
- **Realistic matrices:** T94's 25 and the 13 held-out, float32 dense recurrence.
  - Table / WK (WK as everywhere: the norm-estimate scaling), and table / "WK rescaled" (WK on the same rescaled A as
    the table).
  - Table / method 1, table / Part 3's interval optimum (the cost of interpolation and of the fixed scale), table /
    per-matrix oracle.
  - The products Chebyshev-PS (true extremes) and ISS-NS need to match the table (`realistic_dense.products`, as Part 1).
- **Built set:** `kappa_bands.py`'s 10,240 spectra, float32 diagonal recurrence.
  - Band medians as `step2r_eval.built` (the methods_by_kappa rows), and Chebyshev's products by its rule.
  - The share worse than s_1024 per band (floored at n δ_f², as Part 1).
  - ISS-NS products on Part 1's 366-spectrum sample.
- **In distribution:** 256 fresh spectra of the mix (seed 33, a third pool) at κ log-uniform in [2, 1e6], λmax = 0.5:
  table against WK rescaled.
- "table" rows (T94, heldout, built) are appended to `job_summary/2026-11-15/methods_by_kappa.csv`.

Nothing is chosen on T94 or the held-out matrices: the rows, the families and the switches come from the fit and choice
pools only, and the evaluation is run once.

### Hypotheses (before the evaluation)

**The head's:**
1. Realistic matrices at κ ≤ 1e4: table / WK below 0.3 (the interval optimum gives about 0.2).
2. Table within 1.3 times of Part 3's interval optimum at every κ.
3. Between κ = 1e2 and 3e2, fewer failures against s_1024 than WK's 28%; below 1e2, still most of them (the oracle fails
   there).
4. Chebyshev-PS needs more products to match the table than to match WK (16, 20, 25 at κ = 1e3, 1e4, 1e5).

**Code's:**
- **C1 (on 1): holds, about 0.25.** The interval optimum gives 0.20 (1 / 5.1). The table loses a little to interpolation
  (at 20 rows per decade, less than the grid's 13% at 10) and to fit noise (about 1.2 times, Part 3b), so the median
  table / WK is 0.22 to 0.28 at κ ≤ 1e4. Above, about 0.35 (1e5) and 0.5 (1e6).
- **C2 (on 2): holds for the medians per κ, not per matrix.** Median table / interval optimum 1.0 to 1.3 at every κ;
  some single matrices above 1.3 (fit noise alone reaches 1.22). The table can also beat Part 3 on a matrix, since its
  family choice differs from Part 3's per-matrix "best start after Adam".
- **C3 (on 3): holds, but the gain is modest.** Between 1e2 and 3e2 the per-spectrum oracle still fails on 12% (Part 1
  sample), and a table cannot beat the oracle, so 15 to 25% on the full built set. Below 1e2 more than 80%.
- **C4 (on 4): holds.** Chebyshev needs about 19, 25 and 28 products at κ = 1e3, 1e4, 1e5 (the oracle needs 19, 27 to
  28 and 30 to 36). So per product the table leads Chebyshev about 1.9 to 2.8 times from 1e3 up, against 1.6 to 2.5 for WK.
- **C5 (WK rescaled):** WK on A rescaled to λmax = 0.5 is within 1.2 times of WK as usual (λmax = 0.5 is the centre of
  its training scales, u = 1), so the table's gain is not a scaling effect.
- **C6 (built set):** table / WK 0.4 to 0.7 per band from 1e2 up (between the oracle's 0.28 to 0.44 and 1: the table is
  fitted on the mix, half realistic shapes, not on the generator alone). Below 1e2, 0.5 to 1: the grid did not reach
  there and step 1 showed the precision limit at small κ.
- **C7 (in distribution):** table / WK rescaled about 0.15, 0.2, 0.3, 0.35 and 0.4 in the bands from below 1e2 to 1e6, as
  Part 3's in-distribution ratios; the table worse than WK on fewer than 5% of spectra.
- **C8 (families):** the choice keeps seed 8100 over most of the range, with a seed 8000 island near κ = 112 to 200.

### Results

(to come)

## Stage 2: fine-tuning the same network for precision (code ready; Thomas launches after the meeting)

### Method

**Trainer** `src/train_logm_step2ft.py` (new; job script `phase1_logm/slurm/step2ft.sbatch`). It starts from a finished
run's plateau model (WK, seeds 8000 and 8100) and keeps everything else:
- **The same loss and the same spectra.** It reads the init run's options from its log and rebuilds its training set and
  test set with the same calls in the same order: the same generator subset (from the run's spectra cache), the same
  realistic batches, the same scale draws u. The usability rule and its log lines are unchanged, so
  `report_backbones.py --check` judges the runs.
- **The init model is scored first** on the same test set ("Initial evaluation"), so each run reports its own gain.
- **Adam phase:**
  - Learning rate: a linear warm-up from 1e-7 to 1e-5 over 20 epochs (1,000 steps), then cosine down to 1e-7 at epoch
    400. 1e-5 is where WK's schedule ended (its eta_min), and the run goes 100 times lower. With Adam the step size is
    about the learning rate whatever the gradient, so at 1e-5 the parameters keep moving by about 1e-5 per step. Given
    how sensitive the error is to the coefficients (0.1% off costs 2 to 5 times), that motion alone can keep WK
    imprecise.
  - The warm-up is needed: in the smoke test without it, the first epoch at 1e-5 threw WK seed 8100 back from 2.77 to
    2.22 digits on the held-out half (a fresh Adam has no averaged moments, so its first steps move every parameter by
    about the learning rate), and it took 5 epochs to recover.
  - Batches of 2000 instead of 500, built from the same 100,000 training spectra: half the gradient noise, at the same
    cost per epoch.
  - No weight decay (WK: 0.01), which pulls the weights away from the loss's optimum.
  - The cool-down (learning rate below a tenth of the highest) starts at epoch 326, so the plateau is about the last 37
    epochs.
- **L-BFGS phase (optional, on by default in the job script):** from the plateau median model, full-batch L-BFGS
  (strong Wolfe, 10 rounds of 50 iterations) on a fixed sample of 20,000 training spectra. Deterministic steps, the usual
  finish when a small network must be precise. It saves `lbfgs_model.pth`: the round with the best selection-half
  objective, usable if its held-out evaluation is no collapse and above the take-off line.
- **Options** for later arms: `--dtype double` (float64 network and recurrence), `--scale_eps 0` (the exact scaling).

**Smoke tests (local, 16 November, WK seed 8100, 1 copy of the spectra, 6 and 8 epochs):**
- The rebuild is exact: the init model scores 2.773056 on the held-out half, WK's own logged plateau value, although the
  test set was regenerated (no spectra cache locally), so the random draws replay WK's.
- The plateau rule, `plateau_model.pth`, the L-BFGS phase and `report_backbones.py --check` (USABLE, exit 0) all work.
- Too short to say anything about the gain.

**Launch (Thomas, on the cluster, after committing the new files and `git pull`):**

    sbatch --export=ALL,FT_SEED=8000 phase1_logm/slurm/step2ft.sbatch
    sbatch --export=ALL,FT_SEED=8100 phase1_logm/slurm/step2ft.sbatch
    sbatch --export=ALL,FT_SEED=8000,FT_EPS=0 phase1_logm/slurm/step2ft.sbatch
    sbatch --export=ALL,FT_SEED=8100,FT_EPS=0 phase1_logm/slurm/step2ft.sbatch

- The job script finds WK's run folder by its path (hidden width 64, interval input, κ-matched mix, 1300 epochs, the
  seed) and exits with code 2 if it is missing.
- It needs WK's spectra cache `data/logm_step2k_runs/quadratic_T10_hid64_real0.5_interval_kmatch_w0.3_e1300_seed_<seed>`.
  If the cache is missing, the trainer warns and regenerates the spectra; the local smoke test shows this still
  reproduces WK's draws.
- Copy back each run's `stdout.log`, `plateau_model.pth`, `lbfgs_model.pth` and `plateau.json` (under
  `checkpoints/randnla/logm_step2/finetune/`).

**Proposed jobs (4, the cluster's limit):**
- **FT, seeds 8000 and 8100:** as above, WK's scaling (u uniform in [0.5, 1.5]).
- **FTX, seeds 8000 and 8100:** the same with the exact scaling (`FT_EPS=0`): every spectrum divided by 2λmax, as the
  table.
  - The network then reads λmax = 0.5 always, so it has to learn a function of κ alone (the table's problem), not of
    (λmin, λmax).
  - Using it needs the true λmax, which the interval input already assumes.
  - This tests whether part of WK's imprecision is the scale dimension it must also cover.
- Each job is about 3 hours: an epoch costs as much as one of WK's (about 20 s), so 400 epochs take about 2.3 hours, and
  the L-BFGS phase about 40 minutes.

**Judging** (after the runs), with the same columns as stage 1: first on the built set against the table (the gap is the
same in distribution as on realistic matrices), then T94 and the held-out matrices. FTX must be evaluated with the exact
scaling.

### Hypotheses (before any run)

**The head's:**
1. Fine-tuned / WK below 0.5 on built spectra at κ = 1e3 to 1e4, closing at least half of WK's gap to the table in
   digits.
2. The same ratio on realistic matrices within 1.5 times of the built one.
3. No divergence on any realistic matrix; both seeds usable.

**Code's:**
- **D1 (on 1): marginal.** The Adam phase alone gives 0.6 to 0.8 of WK's error on built spectra at κ = 1e3 to 1e4; the
  L-BFGS phase brings it to 0.4 to 0.6. So about half of the gap to the table in digits, not more.
  - Why a gain: WK sits within 0.1 to 6% of the table's coefficients, and its four seeds differ 2 to 3.5 times in
    quality. Both point to an imprecise endpoint rather than a wrong function.
  - Why not all of it: each step's network has one hidden layer of 64 ReLU units, a piecewise-linear function of the
    input with at most 64 kinks, about 10 per decade of κ. The table, interpolated between rows 20 per decade apart,
    already loses some precision; the network cannot follow the curve more finely than its kinks allow.
- **D2 (on 2): holds** (the oracle check found the same gain on realistic matrices as in distribution).
- **D3 (on 3): holds.** Fine-tuning from a usable model at a low learning rate should not collapse; the L-BFGS model
  might, and is judged on its own.
- **D4 (FTX against FT):** FTX gains more, 1.2 to 1.5 times FT's error, because it has one input dimension fewer to
  cover.
- **Capacity check (planned, local, after the table):** regress WK's architecture on the table's coefficients
  (distillation by least squares) and score it on the choice pool. If even that stays far from the table (more than 1.5
  times), stage 2 cannot close the gap with this network, and the fallback should widen it rather than only distill.

## Stage 3: the AutoSpec network with the shape (design only; build after stage 2)

**Architecture:** coefficients = base(λmin, λmax) + s · σ ⊙ correction(features).
- **Base:** the table (fixed), or the stage 2 network if it ends more precise than the table.
- **σ:** one fixed scale per step and coefficient (T × 13), the spread of "oracle minus base" over a training sample
  (below), so the correction network works in units where 1 is a typical correction.
  - A relative correction (base × (1 + ...)) would leave the coefficients near zero uncorrectable.
- **s:** a small output scale, so that the correction network's own imprecision costs little.
  - The oracle check shows why it matters: 0.1% off in the coefficients costs 2 to 5 times in error.
  - s is set to cover about the 99th percentile of the needed corrections; the correction network's last layer starts
    at zero, so training starts exactly at the base.
- **Correction network:** one per step, as now (one hidden layer). It reads the interval and shape features:
  - log moments, log(tr(Aᵏ)/n) − k log λmax for k = 1 to 4 (scale-free; the C1, C2 and WKM arms used log tr(Aᵏ)/n).
    tr(A) and tr(A²) = ‖A‖F² need no product; tr(A³) = ⟨A, A²⟩ and tr(A⁴) = ‖A²‖F² need A², one product;
  - and/or log quantiles or Ritz values from a short Lanczos probe (matrix-vector products only), as arms Q and R.
- **Training:** end to end with the step 2 loss on WK's mix, base frozen when it is the table. The same precision regime
  as stage 2 (low learning rate, large batches, L-BFGS finish), since the correction must be as precise as the base.

**Optional pretraining of the correction:**
- Run the per-spectrum oracle (Part 1's fit) on training spectra only, starting from the table's coefficients, so that
  each target stays in the table's family at its κ.
- Fit the correction to predict (oracle − table) / (s σ) from the features (least squares), then train end to end.
- **Cost:** Part 1's oracle on the built sample took 5.2 s per spectrum on this laptop (RTX 3050 Ti): 4 starts, 2000
  Adam steps, 10 × 50 L-BFGS, chunks of 64 with joint L-BFGS. From one start, about 1.5 to 2 s. A 3090 is several times
  faster, so about 0.5 s per spectrum.
  - 10,000 spectra spread over κ is about 1.5 hours on one 3090, or 25 minutes as 4 jobs.
  - The time to fit the correction is negligible.
- **Risk:** the oracle's targets are fitted to single spectra, so they are noisy where the error is flat in some
  coefficient directions. Pretraining only gives a start; the end-to-end loss decides.

**Judging:**
- Against the table (does the shape add anything?), the stage 2 network and WK, on T94 and the held-out matrices, with
  the stage 1 columns.
- Against classical methods given the same spectral information: Chebyshev-PS with the true extremes, and the per-matrix
  oracle as the upper bound (Part 1: the shape is worth 1.7 to 3.7 times at most over the interval optimum).
- **Cost of the moments, stated:**
  - **Default: exact moments, charged as one product.** A² gives tr(A³) and tr(A⁴), so the method uses 11 products, and
    every comparison with WK, the table and Chebyshev-PS is at 11 against 10. If the gain is small, it is also compared
    with a table or network of 11 steps.
  - **Alternative: Hutchinson estimates** with m probe vectors, z'A³z and z'A⁴z from A z and A² z: 2m matrix-vector
    products, no matrix product. tr(A) and tr(A²) = ‖A‖F² stay exact and free. The comparison then stays at 10 products,
    but the inputs are noisy (relative error of order 1/√m), and the training must use the same noisy estimates (as
    Q22's noisy probe). This is only worth it if the exact-moment version shows a gain.
