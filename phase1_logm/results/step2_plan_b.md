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

### Results (17 November, 02:20)

Tables: `job_summary/2026-11-16/plan_b/table_eval.md` (and `.json`, `table_by_kappa.csv`); the 17 "table" rows are
appended to `methods_by_kappa.csv`. Fit log `fit.log`, rows `table_rows.json`, table `table.json`. The evaluation ran
once, after the table was fixed.

**The table.** 123 rows, both families fitted. The choice (on the choice pool) keeps seed 8000's family below κ = 28 and
seed 8100's from 28 up: one switch, no island. Summed mean log error over the rows: chosen −2007, seed 8100 alone −1971,
seed 8000 alone −1879.

**Realistic matrices (float32 dense recurrence; median per-matrix ratio).**

| κ | T94: table error | table / WK | table / method 1 | table / interval optimum | table / oracle | held-out: table / WK | table / interval optimum | table / oracle |
|---|---|---|---|---|---|---|---|---|
| 1e2 | 5.4e-6 | 0.12 | 0.03 | 1.62 | 2.53 | 0.04 | 0.85 | 2.49 |
| 1e3 | 5.9e-5 | 0.10 | 0.03 | 0.56 | 1.21 | 0.10 | 0.77 | 1.05 |
| 1e4 | 2.7e-3 | 0.24 | 0.10 | 1.06 | 3.27 | 0.27 | 1.18 | 3.72 |
| 1e5 | 1.7e-2 | 0.46 | 0.27 | 1.35 | 2.85 | 0.35 | 1.05 | 1.74 |
| 1e6 | 5.3e-2 | 0.47 | 0.43 | 1.04 | 1.86 | 0.44 | 0.98 | 1.05 |
| κ ≤ 1e4 | 5.9e-5 | **0.13** | **0.04** | 0.96 | 2.53 | **0.10** | 1.02 | 3.46 |

- **Reliability:** the table beats WK and method 1 on all 25 T94 matrices and all 13 held-out ones; nothing diverges;
  the float32 dense error equals the float64 diagonal one (median 1.00, at most 1.01).
- **Quality:** 8 to 10 times better than WK at κ ≤ 1e4 on realistic matrices (0.13 on T94, 0.10 held-out), 25 to 33
  times better than method 1, and 2 to 3 times better than WK from 1e5 up. WK run on the same rescaled A as the table
  is within 0.83 to 1.15 of WK as usual, so the gain is not the scaling.
- The table realizes the interval optimum of Part 3 (fitted per matrix's interval): ratio 0.96 and 1.02 at κ ≤ 1e4. The
  per-matrix oracle stays 1 to 3.7 times better: that is what the shape can still add.
- **Products to match** (Chebyshev-PS with true extremes / ISS-NS, median per κ, T94): table 12 / 50, 19 / 80, 24 / 80,
  30 / 60, 37 / 100 at κ = 1e2 to 1e6; WK 10 / 45, 16 / 60, 20 / 50, 25 / 60, 26 / 70. Held-out: 12, 19, 24, 27, 38
  Chebyshev products. Per learned product, Chebyshev now needs 1.2 times at 1e2, 1.9 at 1e3, 2.4 at 1e4, 2.7 to 3.0 at
  1e5 and 3.7 to 3.8 at 1e6.

**Built set (10,240 spectra, float32 diagonal recurrence).**

| κ band | spectra | table | table / WK | table / method 1 | Chebyshev for table (WK) | worse than s_1024: table (WK) |
|---|---|---|---|---|---|---|
| below 1e2 | 107 | 5.6e-5 | 0.31 | 0.21 | 8 (8) | 91.6% (100%) |
| 1e2 to 3e2 | 208 | 1.1e-4 | 0.34 | 0.32 | 12 (10) | 17.8% (33.7%) |
| 3e2 to 1e3 | 734 | 1.4e-4 | 0.26 | 0.16 | 16 (14) | 0.0% (0.3%) |
| 1e3 to 1e4 | 5399 | 1.1e-3 | 0.36 | 0.20 | 20 (16) | 0.0% (0.0%) |
| 1e4 to 3e4 | 2563 | 4.4e-3 | 0.37 | 0.25 | 23 (18) | 0.0% (0.0%) |
| 3e4 to 1e5 | 1223 | 1.1e-2 | 0.45 | 0.37 | 23 (18) | 0.0% (0.0%) |
| above 1e5 | 6 | 1.8e-2 | 0.43 | 0.46 | 26 (18) | 0.0% (0.0%) |

- The worse-than-s_1024 shares are the same in float64 (91.6% and 17.8%): not float32 arithmetic.
- **Oleg's target (D150):** met from κ = 3e2 up (0 of 9,925 spectra worse); not met from 1e2 to 3e2 (17.8%, WK 33.7%)
  nor below 1e2 (91.6%).
- ISS-NS on Part 1's 366-spectrum sample: 40, 45, 60, 70, 80, 70, 60 products to match the table per band (WK 40 to 55).

**In distribution (256 fresh spectra of WK's mix, λmax = 0.5).** Table / WK rescaled, median (90th percentile): 0.16
(0.60) below 1e2, 0.30 (0.43), 0.34 (0.47), 0.46 (0.85), 0.54 (1.03) from 1e5 to 1e6. Worse than WK on 13 of 256
spectra, 6 of them among the 55 above 1e5.
- These rows come from a second run of this set alone (02:20). The pool's generator half draws from a module-level
  generator, so the first run, which drew it after the realistic and built sets, saw other spectra: 0.17, 0.31, 0.34,
  0.47, 0.54, the same picture. The rerun's pool is the one `table_reach.py` uses (fresh process).

**One family throughout (the yardstick of a network fine-tuned from one WK seed).** Table with seed 8100's family / WK
s8100: 0.62 on built spectra at κ = 1e3 to 1e4, 0.53 in distribution, 0.25 to 0.35 on realistic matrices at 1e3 to
1e4. Seed 8000's family is much weaker in the middle: 1.27 (worse than WK s8000) on built spectra at 1e3 to 1e4, 0.89
in distribution, 0.29 to 0.51 on realistic matrices. So the fits started from seed 8000 settle in a poorer basin from
κ ≈ 3e2 up, and seed 8000's fine-tuned networks have little to gain against their own family there.

**Hypotheses.**
- Head's 1 (table / WK below 0.3 at κ ≤ 1e4 on realistic matrices): **holds**, 0.13 and 0.10.
- Head's 2 (within 1.3 times of the interval optimum at every κ): **holds on the held-out matrices** (0.77 to 1.18),
  **not on T94 at κ = 1e2 (1.62) and 1e5 (1.35)**; 0.96 at κ ≤ 1e4. Single matrices reach 2.42.
- Head's 3 (fewer failures than WK between 1e2 and 3e2; most still fail below 1e2): **holds**, 17.8% against 33.7%
  (WK's 28% elsewhere was a per-seed count; here WK is the median of the two seeds' floored errors); 91.6% below 1e2.
- Head's 4 (Chebyshev needs more products to match the table than WK): **holds**, 19, 24, 30 at κ = 1e3, 1e4, 1e5
  against 16, 20, 25.
- C1 (about 0.25 at κ ≤ 1e4): **refuted, in the table's favour** (0.13, 0.10). The interval optimum's 0.20 was itself
  a Part 3 fit at a smaller budget per matrix; the table matches it on the median and beats it at 1e3.
- C2 (medians 1.0 to 1.3 at every κ, single matrices above): **mostly holds**; T94 at 1e2 (1.62) is outside, and at 1e3
  the table is better than the interval optimum (0.56).
- C3 (15 to 25% between 1e2 and 3e2; more than 80% below 1e2): **holds** (17.8%, 91.6%).
- C4 (Chebyshev about 19, 25, 28 at 1e3, 1e4, 1e5): **holds** (19, 24, 27 to 30).
- C5 (WK rescaled within 1.2 times of WK): **holds** (0.83 to 1.15 on realistic matrices, 0.89 to 1.12 on built
  spectra).
- C6 (built table / WK 0.4 to 0.7 from 1e2 up; 0.5 to 1 below): **refuted, in the table's favour** (0.26 to 0.45;
  0.31 below 1e2).
- C7 (in distribution 0.15 to 0.4; worse than WK on fewer than 5%): **partly**. 0.16 to 0.34 up to 1e4 as predicted,
  but 0.46 and 0.54 above, and worse than WK on 5.1% (11% above 1e5).
- C8 (seed 8100 over most of the range, a seed 8000 island near κ = 112 to 200): **refuted**. One switch at κ = 28, no
  island.

**Reading.**
- Stage 1 gives a method: the same 10 products and the same input as WK (λmin and λmax), 8 to 10 times more accurate
  at κ ≤ 1e4 on realistic matrices, with no failure from κ = 3e2 up on the built set. The precision of the coefficient
  map was worth almost an order of magnitude, as the oracle check predicted.
- It uses a table of 123 × 130 numbers instead of a network. Whether that is allowed as "the method" is Q24 (open).
- Below κ = 3e2 the target is still not met. The side check above shows that even per-spectrum coefficients fail on
  about half the spectra below 1e2, where s_1024 sits at the float32 floor.
- Next: `table_reach.py` (running, both seeds) tells whether WK's 64-wide network can carry the table's precision.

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

**Launched by Thomas on 16 November (evening), the four jobs below.** The trainer, the job script and what they import
are frozen until the runs are copied back.

**Copy back (when the four jobs are done), on the cluster:**

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
OUT=~/autospec_project/step2ft_copy; rm -rf $OUT
for ARM in "FT 0.5" "FTX 0"; do
  set -- $ARM; mkdir -p $OUT/s2ft_$1
  for S in 8000 8100; do
    D=$(find checkpoints/randnla/logm_step2/finetune -path "*_seed_$S/*" -path "*/eps_$2_dtype_single*" -name plateau.json -printf '%h\n' | head -1)
    [ -z "$D" ] && { echo "missing: $1 seed $S"; continue; }
    STEM=step2ft_$1_seed_$S
    cp $D/stdout.log $OUT/s2ft_$1/${STEM}_stdout.log
    cp $D/plateau.json $OUT/s2ft_$1/${STEM}_plateau.json
    cp $D/plateau_model.pth $OUT/s2ft_$1/${STEM}_plateau_model.pth
    echo "${STEM}_plateau_model.pth $D/plateau_model.pth" >> $OUT/s2ft_$1/index.txt
    [ -f $D/lbfgs_model.pth ] && cp $D/lbfgs_model.pth $OUT/s2ft_$1/${STEM}_lbfgs_model.pth
  done
done
find $OUT -name '*.pth' | wc -l
grep -h "^Plateau\|^Fine-tuning gain\|^L-BFGS: " $OUT/*/*_stdout.log
```

Expected: `8` (4 plateau models and 4 L-BFGS models; fewer if an L-BFGS phase improved nothing). Then, locally:

```powershell
scp -r "revol-24@gpu-gw.enst.fr:~/autospec_project/step2ft_copy/*" job_summary/2026-11-17/
```

**The four jobs (4, the cluster's limit):**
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

### Results from the training logs (17 November, 00:00; the full evaluation against the table follows stage 1)

The four runs finished and were copied to `job_summary/2026-11-17/s2ft_FT` and `s2ft_FTX`.
- **Reliability:** all four are usable: no collapse, took off, 0 of 640 held-out spectra worse than s_11.
- **Quality:** on the trainer's own held-out half (640 generator spectra, dimension 1000; the mean digits over s_1024,
  in squared error), with the error ratio 10^(−gain/2):

| run | init (WK, the run's scaling) | plateau median model | error ratio | L-BFGS model | error ratio |
|---|---|---|---|---|---|
| FT s8000 | 2.122 | 2.137 | 0.98 | 2.139 | 0.98 |
| FT s8100 | 2.773 | 2.790 | 0.98 | 2.791 | 0.98 |
| FTX s8000 | 2.193 | 2.239 | 0.95 | not written (no gain) | |
| FTX s8100 | 2.839 | 2.953 | 0.88 | 2.954 | 0.88 |

- **Fine-tuning gains 2% (FT) and 5 to 12% (FTX), not the 2.5 to 5 times the table offers.**
  - A lower learning rate, 4 times larger batches, no weight decay and 400 more epochs leave WK where it was.
  - At the peak learning rate (1e-5, epoch 20) FT seed 8100 wandered down to 2.64, then came back to its start as the
    rate fell. So WK's imprecision is not end-of-training gradient noise: WK sits near a minimum of its own training
    loss.
- **The L-BFGS phase did not test what it was meant to.** In all four runs it moved in its first round, then stopped:
  the sample loss is identical from the second round on.
  - In float32, a loss averaged over 20,000 spectra cannot resolve changes below about 1e-7 relative. The strong Wolfe
    line search then fails, so the phase stalls.
  - A float64 run (`--dtype double`) would be needed to test it.
- **FTX gains more than FT on both seeds (D4 holds),** but the scale dimension explains only a small part of the gap.
- **Hypotheses:**
  - Head's 1 (fine-tuned / WK below 0.5 at κ = 1e3 to 1e4 on built spectra): refuted on the trainer's held-out half
    (0.88 to 0.98 over all κ). The per-band built evaluation follows.
  - Code's D1 (Adam alone 0.6 to 0.8): refuted.
  - Head's 3 and Code's D3: both seeds usable. Divergence on realistic matrices is checked in the full evaluation.
- **What it means:** the gap between WK and the table is structural. Either one hidden layer of 64 ReLU units per step
  cannot represent the table's map precisely enough, or training ends in a local minimum away from it.
  - The task's fallback, distillation from the table, only helps in the second case.
  - `table_reach.py` tells the two apart: WK's network optimized in float64 by full-batch L-BFGS on the table's own
    objective at λmax = 0.5. It runs once the table is done.
- **Caveat:** the trainer's held-out half is generator spectra. The table's own gain there is measured by stage 1's
  built-set evaluation (to come); if it is small on generator spectra, the comparison must be made per band and on
  realistic matrices (`ft_eval.py`).

### Full evaluation of FT, FTX, FT64L and W256 (17 November, 08:45)

Tool `ft_eval.py`; tables `job_summary/2026-11-17/ft_eval.md` (and `.json`, `ft_by_kappa.csv`); 68 rows (arms FT, FTX,
FT64L, W256) appended to `methods_by_kappa.csv`. Each arm's model per seed was fixed by its trainer's verdict before any
test matrix was seen: the L-BFGS model where the log says usable (FT both seeds, FTX s8100, FT64L both), else the plateau
model (FTX s8000, which has no L-BFGS model; W256). W256 (`step2k`, width 256) is included here because it answers the
same question: can a network trained like WK get closer to the table?

**Realistic matrices at κ ≤ 1e4 (float32 dense recurrence; median per-matrix ratio; T94 / held-out).**

| model | / WK of the same seed | / chosen table | / method 1 |
|---|---|---|---|
| FT s8000 | 0.98 / 0.98 | 6.1 / 11.9 | 0.40 / 0.41 |
| FT s8100 | 0.96 / 0.95 | 4.6 / 3.7 | 0.21 / 0.25 |
| FTX s8000 | 0.79 / 0.89 | 7.5 / 11.3 | 0.33 / 0.37 |
| FTX s8100 | 0.47 / 0.59 | 2.4 / 2.6 | 0.13 / 0.10 |
| FT64L s8000 | 1.09 / 0.99 | 6.1 / 8.0 | 0.37 / 0.36 |
| FT64L s8100 | 0.52 / 0.64 | 2.7 / 3.0 | 0.14 / 0.10 |
| W256 s8000 | 0.73 / 0.66 | 6.9 / 5.8 | 0.31 / 0.26 |
| W256 s8100 | 0.71 / 0.60 | 3.5 / 3.2 | 0.16 / 0.14 |
| table (stage 1) | 0.13 / 0.10 (both seeds) | 1 | 0.04 / 0.03 |

- No model diverges on any of the 38 matrices.
- The gains of FTX s8100 and FT64L s8100 come from κ = 1e2 to 1e3 (T94: 0.31 to 0.50 of WK there; 0.71 to 0.80 at 1e4;
  0.78 to 1.21 above). W256 gains at every κ from 1e4 up (0.53 to 0.73, both sets), unevenly at 1e3 (0.36 to 1.03), and
  not at 1e2 (seed 8000 2.22 on T94, 1.88 held-out).
- Every network stays 2.4 to 12 times above the table on realistic matrices at κ ≤ 1e4.

**Built set (10,240 spectra; median over the two seeds of the band medians).**

| κ band | FT / WK | FTX / WK | FT64L / WK | W256 / WK | W256 / table | worse than s_1024: FT, FTX, FT64L, W256 (WK, table) |
|---|---|---|---|---|---|---|
| below 1e2 | 0.95 | 0.66 | 0.76 | 1.04 | 3.31 | 100, 99.1, 98.1, 100% (100, 91.6%) |
| 1e2 to 3e2 | 0.98 | 0.67 | 1.05 | 0.66 | 1.95 | 33.7, 27.9, 34.1, 30.8% (33.7, 17.8%) |
| 3e2 to 1e3 | 0.96 | 0.71 | 0.88 | 0.56 | 2.13 | 0.3, 0.1, 0.1, 0.1% (0.3, 0%) |
| 1e3 to 1e4 | 0.98 | 0.94 | 0.97 | 0.55 | 1.55 | 0 (0, 0) |
| 1e4 to 3e4 | 0.99 | 0.94 | 0.93 | 0.55 | 1.51 | 0 |
| 3e4 to 1e5 | 0.99 | 0.93 | 0.99 | 0.58 | 1.28 | 0 |
| above 1e5 | 1.00 | 0.91 | 1.01 | 0.61 | 1.42 | 0 |

- Against each seed's own family table on built spectra at κ = 1e3 to 1e4: FT 0.77 and 1.58, FTX 0.75 and 1.47, FT64L
  0.77 and 1.55, W256 0.35 and 1.34 (seed 8000 and 8100). Seed 8000's family table is the weak one (stage 1), so only
  seed 8100's ratios measure the distance to a good table.
- In distribution (report pool, λmax = 0.5), against the same seed's WK at κ = 1e3 to 1e4: FT 0.97 and 0.99, FTX 0.95
  and 0.91, FT64L 0.99 and 0.97, W256 0.43 and 0.74.
- Chebyshev-PS products to match (T94, median over seeds): W256 10, 17, 21, 29, 32 at κ = 1e2 to 1e6; FT, FTX and FT64L
  10 to 11, 16 to 17, 20, 25 to 26, 27 to 28 (WK 10, 16, 20, 25, 26; table 12, 19, 24, 30, 37).

**Hypotheses.**
- Head's 1 (fine-tuned / WK below 0.5 on built spectra at κ = 1e3 to 1e4): **refuted**, 0.94 to 0.98 for every
  fine-tuning arm.
- Head's 2 (the realistic ratio within 1.5 times of the built one): **holds for FT** (0.95 to 0.98 on both); **not for
  FTX and FT64L seed 8100**, whose realistic gain (0.47 to 0.64) is about twice their built one at 1e3 to 1e4 (0.92 to
  0.97), because it sits at κ = 1e2 to 1e3.
- Head's 3 (no divergence, both seeds usable): **holds** for every arm.
- D1 (Adam 0.6 to 0.8, L-BFGS 0.4 to 0.6 of WK on built spectra at 1e3 to 1e4): **refuted** (0.98).
- D2 (the same gain on realistic matrices as in distribution): **holds for FT**; FTX and FT64L, see head's 2.
- D3 (fine-tuning does not collapse): **holds.**
- D4 (FTX gains more than FT, FT / FTX 1.2 to 1.5): **holds in direction**, 1.04 on built spectra at 1e3 to 1e4 and
  1.1 to 2.0 on realistic matrices at κ ≤ 1e4.
- W256 (both usable; W256 / WK 0.6 to 0.8 on built spectra at 1e3 to 1e4 and on T94 at κ ≤ 1e4; 1.5 times or more from
  the table): **holds**, slightly better than predicted on built spectra (0.55; seeds 0.44 and 0.84), 0.71 to 0.73 on
  T94, 1.55 times the table on built spectra and 3.5 to 6.9 times on T94.

**Reading.**
- Fine-tuning WK's network does not make it precise: Adam (FT), float64 L-BFGS (FT64L) and the exact scaling (FTX) leave
  it at 0.91 to 1.0 of WK from κ = 1e3 up. This is what the capacity verdict predicts: the optimizer moves the few kinks
  WK has.
- The exact scaling (FTX) helps below κ = 1e3 (0.66 to 0.71 on built spectra, 0.47 to 0.59 on realistic matrices for
  seed 8100). There the network no longer has to cover λmax as a second input.
- Width is the only network change that pays across κ: W256 is 0.55 to 0.61 of WK from κ = 3e2 up on built spectra and
  0.60 to 0.73 on realistic matrices at κ ≤ 1e4, with no divergence. It is still 1.3 to 1.6 times the table on built
  spectra from κ = 1e3 up (2 to 3.3 below), and 3 to 7 times on realistic matrices at κ ≤ 1e4: the table gains most
  where realistic matrices sit.
- None of the networks reduces the failures against s_1024 from κ = 1e2 to 3e2 much (28 to 34%, table 18%).
- The table remains the method of Plan B. Among networks, W256 is the best so far; the running W256 seeds 8200, 8300 and
  W1024 test whether that holds and whether width keeps paying.

## Side check: the per-spectrum oracle below κ = 1e2 (`oracle_depth.py`)

**T = 10, 17 November 00:30** (`job_summary/2026-11-16/plan_b/oracle_depth_T10.json`). This uses Part 1's 60 built
spectra below κ = 1e2 (κ 3.7 to 99.7), its 4 starts and its 2000 Adam steps; only the L-BFGS differs. Here it is 1000
iterations with one history and one step per spectrum (`coeff_table.lbfgs_batched`), against one L-BFGS on the summed
objective in Part 1.

| κ | spectra | worse than s_1024: refit (Part 1) | median oracle error: refit (Part 1) |
|---|---|---|---|
| below 10 | 6 | 1 (6) | 6.9e-7 (2.5e-5) |
| 10 to 30 | 8 | 2 (8) | 4.2e-7 (4.6e-5) |
| 30 to 100 | 46 | 29 (42) | 4.3e-6 (7.6e-5) |
| all | 60 | 32 (56) | 2.6e-6 (6.9e-5) |

- float32 and float64 give the same counts (32 and 32); s_1024 sits at the float32 floor on 38 of the 60.
- **Answer to the task's question:** with the right coefficients, 10 steps already beat s_1024 on about half the
  spectra below κ = 1e2, and on 11 of 14 below κ = 30. Part 1's "56 of 60" was an under-converged fit (correction noted
  in `step2_oracle.md`). The batched L-BFGS was about 10% worse than strong-Wolfe fits on the table test, so 32 is if
  anything an overcount.
- WK's median error on these spectra is 2.0e-4, so the headroom in distribution below κ = 1e2 is about 80 times.

**T = 15 and 20, 17 November 01:47** (`job_summary/2026-11-16/plan_b/oracle_depth.json`). Same 60 spectra, same
procedure (2000 Adam steps on every start, best start, 1000 separate L-BFGS iterations). Starts: T = 15, the two depth
runs `s2_T15_w0.3` (5+5 input, built spectra); T = 20, `s2_T20_w0.3` and WK20 (4 starts). No hypothesis was written
before this run; the task asked only whether depth lets the recurrence beat s_1024 below κ = 1e2.

| κ | spectra | s_1024 at the float32 floor | worse than s_1024: T = 10, 15, 20 | median oracle error (float32): T = 10, 15, 20 |
|---|---|---|---|---|
| below 10 | 6 | 6 | 1, 0, 1 | 6.9e-7, 5.0e-7, 4.5e-7 |
| 10 to 30 | 8 | 8 | 2, 4, 6 | 4.2e-7, 7.9e-7, 1.7e-6 |
| 30 to 100 | 46 | 24 | 29, 29, 21 | 4.3e-6, 4.5e-6, 1.4e-6 |
| all | 60 | 38 | 32, 33, 28 | 2.6e-6, 3.0e-6, 1.2e-6 |

- float32 and float64 give the same counts at every depth.
- **T = 20 against T = 10, per spectrum:** median ratio 0.32, better on 45 of 60 (0.25 at κ = 30 to 100, but 2.6 at
  10 to 30). T = 15 against T = 10: median 1.06, better on 29 of 60.
- **Where the failures are:** 27 of T = 20's 28 failures (25 of T = 10's 32) are spectra where s_1024 reaches the
  float32 floor (relative error about 8e-7). There, "beating s_1024" means reaching float32 precision. The failing
  oracles are a median 2.2 times s_1024's error at T = 20 (quartiles 1.6 and 3.6, at most 6.1); at T = 10, 3.6 times
  (at most 35). 20 spectra fail at every depth, all at κ ≥ 22, 19 of them at the floor.
- **Caution, the fits are local.** A 20-step recurrence can in principle do whatever a 10-step one does, yet T = 20 is
  worse than T = 10 on 15 spectra (up to 8 times), and T = 15, with 2 starts trained on the old built spectra, is no
  better than T = 10. The oracle's numbers depend on the starts: they are upper bounds on the error the recurrence can
  reach, and lower bounds on the room.
- **Answer:** depth helps the oracle about 3 times at the median (T = 20), but cuts failures only from 32 to 28 of 60.
  Below κ = 1e2 the target asks for float32 precision on the spectra where s_1024 attains it, and even the per-spectrum
  oracle at T = 20 stays about 2 times above it on about half of them. Beating s_1024 on every spectrum there is
  therefore not a matter of depth. What remains is a better fit (more starts, the table as a start), or a target that
  allows a small factor above the float32 floor where s_1024 sits on it (a decision for the head and Oleg, not a
  result).

### Next tests: capacity or local minimum (hypotheses written 17 November, before any run)

**Local, `table_reach.py`:** WK's 64-wide network, from WK's weights, optimized in float64 by full-batch L-BFGS on the
table's objective at λmax = 0.5. It is scored on fresh training spectra (the report pool, seed 33), not the fitted ones,
per κ band, against the same seed's single-family table.
- **Head's:**
  1. Within 1.3 times of the table's error at every κ from 3e2 to 1e5. Then capacity is enough, the gap is
     optimization, and the fix is distillation or float64 training.
  2. If it stalls above 2 times from WK's weights: rerun from a start first regressed onto the table's coefficients.
     Within 1.3 times from there means a local minimum (same fix, distillation); still above 2 times means capacity
     (stage 3's table plus correction, or a wider network).
  3. Below κ = 3e2 the network stays furthest from the table (the oracle check's precision loss was largest at small
     κ, 7.2 times at 1e2 in distribution).
- **Code's:**
  - R1 (on 1): between the two, 1.3 to 2 times the table at κ = 1e3 to 1e5. Width 16 to 64 already halved the error
    (W / B 0.48), so capacity still matters at 64; but the float64 smoke test shows L-BFGS keeps moving the network
    where float32 stalled, so part of the gap is optimization.
  - R2 (on 3): agree.

**table_reach, first run (17 November 02:20; `table_reach_s<seed>_wk_k64.json` and `.log`): could not test the
hypotheses.** It used the default pool, 64 values of κ × 32 spectra.
- Training objective (mean log squared relative error over the 2,048 fit spectra), 10 rounds of 50 L-BFGS iterations:
  - seed 8000: from WK's −13.22 to −13.93, against −14.28 for its family's table (68% of the gap closed);
  - seed 8100: from −13.63 to −14.30, against −15.48 (36% closed);
  - still falling at round 10 for both.
- On the fresh report pool, optimized / WK per band was 0.87, 1.16, 1.06, 1.04, 1.01 (seed 8000) and 0.93, 1.13, 1.05,
  1.02, 1.01 (seed 8100), from below 1e2 to 1e5 to 1e6: no gain.
- Why: the network reads only κ (λmax is 0.5 throughout), so the pool gave it 64 distinct inputs. It fitted those 64
  points and did not improve between them. The objective's progress measured that fit, not the network's reach.

**table_reach from WK's weights (17 November 02:40; `table_reach_s<seed>_wk.json` and `.log`).** `--n_kappa 2048
--per_kappa 1` (every spectrum at its own κ, same cost), 20 rounds of 50 iterations.
- Training objective: seed 8000 from −12.87 to −13.42 (table −13.90; 53% of the gap closed), seed 8100 from −13.58 to
  −14.08 (table −15.23; 30%). Both still falling, but slowly (seed 8100: −13.96 at round 10, −14.08 at round 19).
- Report pool (fresh), per band:

| κ band | spectra | seed 8100: optimized / table | WK / table | optimized / WK | seed 8000: optimized / table | WK / table | optimized / WK |
|---|---|---|---|---|---|---|---|
| below 1e2 | 72 | 2.21 | 3.05 | 0.69 | 3.65 | 5.63 | 0.64 |
| 1e2 to 1e3 | 45 | 2.15 | 2.86 | 0.75 | 1.50 | 1.80 | 0.81 |
| 1e3 to 1e4 | 48 | 1.72 | 1.90 | 1.00 | 1.13 | 1.04 | 1.05 |
| 1e4 to 1e5 | 36 | 1.66 | 1.56 | 1.01 | 1.37 | 1.27 | 1.04 |
| 1e5 to 1e6 | 55 | 1.52 | 1.54 | 0.97 | 1.03 | 1.05 | 0.97 |

- Seed 8100 is the informative seed: seed 8000's own family table is weak from κ ≈ 3e2 up (WK s8000 / table 1.04 to
  1.27 there), so "near the table" means little for it.
- The optimization helps only below κ = 1e3 (0.64 to 0.81 against WK). From 1e3 up it does not move the network at all
  (0.97 to 1.05), and seed 8100 stays 1.5 to 1.7 times above its table.
- **Head's 1 (within 1.3 times from 3e2 to 1e5): fails** (seed 8100: 2.15, 1.72, 1.66). **Head's 3 (furthest below
  3e2): holds.** **R1 (1.3 to 2 times at 1e3 to 1e5): holds for seed 8100.**
- Following the head's 2, the regressed start runs next (`--start regress`, same pool and rounds).

**Regressed start (head's hypothesis 2; 17 November 03:00).** Tools: `table_reach.py --start regress` (end to end,
`table_reach_s<seed>_regress.json`), `table_reach_coeffs.py` (the regression alone, relative coefficient error,
`table_reach_coeffs_s<seed>.json`), `table_knots.py` (WK's pieces and what K kinks can carry, `table_knots.json`).

The regression alone (least squares onto the family table's coefficients, 20 rounds of 50 L-BFGS iterations, from WK's
weights). Report pool, per band, relative coefficient error ‖C − C_table‖ / ‖C_table‖ (median) and error of log A /
table:

| κ band | seed 8100: WK coefficients | regressed | error: regressed / table (WK / table) | seed 8000: WK | regressed | error: regressed / table (WK / table) |
|---|---|---|---|---|---|---|
| below 1e2 | 6.1e-4 | 6.0e-3 | 574 (3.05) | 3.3e-4 | 4.3e-3 | 699 (5.63) |
| 1e2 to 1e3 | 8.4e-4 | 7.2e-3 | 172 (2.86) | 1.2e-3 | 4.0e-3 | 386 (1.80) |
| 1e3 to 1e4 | 7.6e-3 | 7.3e-3 | 30 (1.90) | 1.0e-2 | 4.9e-3 | 34 (1.04) |
| 1e4 to 1e5 | 1.4e-2 | 7.4e-3 | 17 (1.56) | 1.1e-2 | 3.8e-3 | 1297 (1.27) |
| 1e5 to 1e6 | 1.8e-2 | 8.4e-3 | 3.5e5 (1.54) | 9.4e-3 | 3.1e-3 | 33 (1.05) |

- The regression gets every band to 0.3 to 0.8% of the table's coefficients, which is worse than WK below κ = 1e3 and
  2 to 3 times better above. The error of log A then becomes 17 to 3.5e5 times the table's. Coefficient precision of
  0.5% in this uniform norm is far from enough: the error is very sensitive to some directions in coefficient space
  (0.1% costs 2 to 5 times, oracle check), and least squares does not weight them.
- End to end from that start (seed 8100, 20 rounds): 13.2, 5.9, 3.0, 1.6, 1.3 times the table per band; training
  objective −12.41, against −14.08 from WK's weights. Worse than WK below 1e4.
- So the regressed start is a worse start than WK's, and the test as designed cannot separate a local minimum from a
  capacity limit. Read literally, the head's rule 2 ("still above 2 times means capacity") would say capacity. The next
  check shows that reading is wrong.

**What separates them: the network's pieces along κ.** At λmax = 0.5 the interval input depends on log κ alone, so
each step's network (Linear, ReLU, Linear) is a continuous piecewise-linear function of log κ with at most one kink per
hidden unit. Conversely, any such function with K kinks is exactly a network with K units.
- **WK's pieces:** per step, the hidden units with a kink inside log10 κ ∈ [0.3, 6]: seed 8000 9, 7, 11, 4, 2, 4, 6, 3,
  7, 9; seed 8100 9, 3, 8, 11, 9, 7, 5, 4, 5, 4. Only 4 to 22 of the 64 units are active anywhere along that line. WK's
  coefficient map has 1 to 2 pieces per decade.
- **What K kinks can carry:** the family table resampled at K evenly spaced knots, linear in between (the knot values
  are the table's, not refitted, so these are upper bounds), / full table, per band from below 1e2 to 1e5 to 1e6:

| K (per decade) | seed 8100 | seed 8000 |
|---|---|---|
| 8 (1.1) | 35, 12.6, 5.9, 1.7, 1.2 | 98, 70, 7.5, 4.4, 3.2 |
| 16 (2.5) | 9.7, 5.2, 3.2, 2.1, 0.97 | 12.5, 5.7, 1.5, 1.2, 8.8 |
| 32 (5.1) | 4.6, 1.8, 1.9, 1.1, 1.1 | 7.3, 2.4, 0.92, 1.08, 1.7 |
| 64 (10.3) | 1.94, 1.12, 1.02, 0.98, 1.11 | 1.77, 1.70, 1.24, 1.00, 1.49 |

- **Verdict: the network can represent the table but cannot reach it.** 64 units with their kinks spread over the range
  carry seed 8100's table within 1.12 times from κ = 1e2 up (1.94 below, an upper bound). WK uses 2 to 11 kinks per step,
  about what 8 to 16 knots give, and its error against the table (3.05, 2.86, 1.90, 1.56, 1.54) is of that size.
- Units inactive over the whole κ range (42 to 60 of 64 per step) get no gradient from spectra in that range.
  - Units active over the whole range (active minus kinked: 2 to 14 per step) do get gradient and could in principle move
    a kink inside (head's note).
  - In practice no optimizer started from WK's weights has added pieces: they move the few kinks there are. This fits every result so far: FT × 0.98, FTX × 0.88 to
  0.95, table_reach nothing from κ = 1e3 up, the regression no better.
- **Implication for distillation against stage 3:** distillation into WK's weights cannot work. A fresh 64-unit network
  with its kinks spread over log κ (about 10 per decade) should come within about 1.1 times of the table from 1e2 up,
  but such a network is in effect a learnable table. Stage 3 with the table as base is the shorter path; distillation
  would only buy "the method is a network" (Q24). W256 will show whether a wider network trained as WK keeps more units
  alive (`table_knots.py` can count its pieces once it is copied back).
- Seed 8000's regressed run is still running; it cannot change this verdict (its family table is the weak one).

**Cluster, two arms (existing code, no change), launched by Thomas on 17 November about 00:00: jobs 1107896 and
1107897 (W256, seeds 8000 and 8100), 1107898 and 1107899 (FT64L, seeds 8000 and 8100).** Their code (`step2k.sbatch`,
`train_logm_step2k.py`, `train_logm_step2r.py`, `step2ft.sbatch`, `train_logm_step2ft.py` and their imports) is frozen
until they are copied back.
- **W256:** WK's configuration at width 256 (`step2k.sbatch`, HID_DIM=256), seeds 8000 and 8100, 1300 epochs (about 4
  to 6 hours). It tests capacity directly.
  - Code's hypotheses: both seeds usable; W256 / WK 0.6 to 0.8 on built spectra at κ = 1e3 to 1e4 and on T94 at
    κ ≤ 1e4; still 1.5 times or more from the table.
- **FT64L:** float64 L-BFGS on WK's own training loss (`step2ft.sbatch`, FT_DTYPE=double, exact scaling).
  - The Adam phase is made inert (10 epochs at learning rate 1e-8), so the L-BFGS model starts from WK.
  - Then 20 rounds of 50 iterations on 20,000 training spectra, seeds 8000 and 8100, about 3 hours.
  - It tests whether tonight's L-BFGS stall was the float32 limit.
  - Smoke test (local, 2,000 spectra, 3 rounds of 10): the sample loss fell every round (−5.225, −5.245, −5.283),
    where float32 stopped after one.
  - Code's hypotheses: the loss keeps falling over the 20 rounds; held-out gain 0.05 to 0.15 digits (error × 0.85 to
    0.95); usable. A much larger gain would make float64 training the fix.

**Copy back (when the four jobs are done; FT64L first, about 3 hours, W256 about 4 to 6), on the cluster.** First check
that `squeue -u revol-24` no longer lists the jobs to copy: FT64L writes `plateau.json` before its L-BFGS phase, so a
copy taken while it runs would miss the L-BFGS model. The script can run twice (FT64L as soon as it ends, then again for
W256); each run copies everything finished.

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
OUT=~/autospec_project/step2w_copy; rm -rf $OUT; mkdir -p $OUT/s2ft_FT64L $OUT/s2k_W256
for S in 8000 8100; do
  D=$(find checkpoints/randnla/logm_step2/finetune -path "*_seed_$S/*" -path "*/eps_0_dtype_double*" -name plateau.json -printf '%h\n' | head -1)
  if [ -z "$D" ]; then echo "missing: FT64L seed $S"; else
    STEM=step2ft_FT64L_seed_$S
    cp $D/stdout.log $OUT/s2ft_FT64L/${STEM}_stdout.log
    cp $D/plateau.json $OUT/s2ft_FT64L/${STEM}_plateau.json
    cp $D/plateau_model.pth $OUT/s2ft_FT64L/${STEM}_plateau_model.pth
    echo "${STEM}_plateau_model.pth $D/plateau_model.pth" >> $OUT/s2ft_FT64L/index.txt
    [ -f $D/lbfgs_model.pth ] && cp $D/lbfgs_model.pth $OUT/s2ft_FT64L/${STEM}_lbfgs_model.pth
  fi
  D=$(find checkpoints/randnla/logm_step2/quadratic_T10_exact_input_log/relu_mlp_norm_hid_hid_256 -path "*/real_0.5_in_interval_kmatch/*" -path "*/seed_$S/*" -name plateau_model.pth -printf '%h\n' | head -1)
  if [ -z "$D" ]; then echo "missing: W256 seed $S"; else
    STEM=step2k_W256_seed_$S
    cp $D/plateau_model.pth $OUT/s2k_W256/${STEM}_plateau_model.pth
    cp $D/stdout.log $OUT/s2k_W256/${STEM}_stdout.log
    echo "${STEM}_plateau_model.pth $D/plateau_model.pth" >> $OUT/s2k_W256/index.txt
  fi
done
find $OUT -name '*.pth' | wc -l
grep -h "^Plateau\|^L-BFGS: " $OUT/*/*_stdout.log
```

Expected: `6` (FT64L: 2 plateau and 2 L-BFGS models; W256: 2 plateau models). Then, locally:

```powershell
scp -r "revol-24@gpu-gw.enst.fr:~/autospec_project/step2w_copy/*" job_summary/2026-11-17/
```

Evaluation: `ft_eval.py` (arms FT, FTX, FT64L, W256; a missing arm is skipped).

**From the training logs (copied back 17 November, 07:20; `job_summary/2026-11-17/s2ft_FT64L`, `s2k_W256`).** Digits over
s_1024 on the trainer's held-out set (squared error, so the error ratio is 10^(−Δ/2)):

| run | start | kept model | Δ digits | error ratio | usable |
|---|---|---|---|---|---|
| FT64L s8000 | 2.193 (WK, exact scaling) | L-BFGS round 0: 2.202 | +0.009 | 0.99 | yes |
| FT64L s8100 | 2.839 | L-BFGS round 15: 2.888 | +0.049 | 0.95 | yes |
| W256 s8000 | WK s8000: 2.122 | plateau median: 2.731 | +0.609 | 0.50 | yes, no collapse |
| W256 s8100 | WK s8100: 2.773 | plateau median: 3.061 | +0.288 | 0.72 | yes, no collapse |

- **FT64L:** in float64 the L-BFGS sample loss keeps falling over the 20 rounds (seed 8000 −4.27 to −4.65, seed 8100
  −5.49 to −5.94; float32 stalled after one round), but the held-out digits do not follow: seed 8000's best round is the
  first, and seed 8100 gains 0.05 digits. Code's hypotheses: the loss keeps falling, **holds**; held-out gain 0.05 to
  0.15 digits, **fails** (0.009 and 0.049); usable, **holds**. So the float32 stall was a precision effect, but removing
  it does not make WK more precise: float64 training is not the fix. This fits the kink count: the optimizer can only
  move the few kinks the network has.
- **W256:** both seeds usable, W256 / WK 0.50 and 0.72 on the held-out set (Code's 0.6 to 0.8: about right). Kinks
  inside log10 κ ∈ [0.3, 6] per step (`table_knots.py --pieces_of`): seed 8000 25, 20, 18, 18, 8, 12, 13, 10, 10, 7;
  seed 8100 24, 27, 15, 6, 12, 8, 15, 10, 6, 4 (WK: 2 to 11). Units active in the range: 16 to 90 of 256. Four times the
  units give about twice the kinks; most units still never switch on along κ.
- Full evaluation against the table (realistic matrices, built set, in distribution): `ft_eval.py`, after the built
  refit.

**Next cluster arms, launched by Thomas on 17 November about 07:45 (laptop clock; existing code, `step2k.sbatch`, no
change; hypotheses written before the launch).** `step2k.sbatch`, `train_logm_step2k.py`, `train_logm_step2r.py` and
their imports are frozen until these four are copied back. Does width keep paying, and is W256's gain robust across seeds? This matters if a table may not be part of the
method (Q24): then the method needs a network that is precise along κ.
- **W256, seeds 8200 and 8300**, paired with WK's own seeds 8200 and 8300 (held-out 2.12 and 3.02;
  `job_summary/2026-11-16/s2s_WKs`).
  - Hypotheses: both usable; W256 / WK of the same seed 0.5 to 0.8 on the held-out set, as seeds 8000 and 8100;
    W256's spread across the four seeds smaller than WK's (2 to 3.5 times).
- **W1024, seeds 8000 and 8100.**
  - Hypotheses: both usable. Four times the units gave about twice the kinks (WK to W256), so again 1.5 to 2 times
    W256's kinks, and W1024 / W256 0.7 to 0.9 on the held-out set. Still 1.5 times or more above the table on built
    spectra at κ = 1e3 to 1e4.
  - If W1024 / W256 is near 1, width has stopped paying, and a precise network needs its units spread along log κ (an
    initialization or a fixed basis), not more of them.
  - Added at the head's request after the launch, before any result:
    - **Learning-rate caveat.** W1024 keeps learning rate 5e-4 (`STEP2_LR` unset, `train_logm_step2k.sh`'s default),
      so it is a pure width test, as W256 was. With Adam in the standard parametrization the output can move up to about
      width times faster per step, and 1024 is 16 times WK's width. If W1024 collapses or misses the take-off line, that
      reads as the learning rate, not as a width verdict; the rerun is `STEP2_LR=0.000125`.
    - **Kinks** (`table_knots.py --pieces_of`): about 1.5 to 2 times W256's per step (roughly 10 to 50), with the
      share of active units staying low.
- Launch, on the cluster (no `git pull` needed; the code W256 ran with):

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
for S in 8200 8300; do sbatch --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=$S,HID_DIM=256,KAPPA_MATCH=1 phase1_logm/slurm/step2k.sbatch; done
for S in 8000 8100; do sbatch --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=$S,HID_DIM=1024,KAPPA_MATCH=1 phase1_logm/slurm/step2k.sbatch; done
```

- Copy back (when `squeue -u revol-24` no longer lists them), on the cluster, then `scp` as before into
  `job_summary/2026-11-17/`:

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
OUT=~/autospec_project/step2w2_copy; rm -rf $OUT
for ARM in "W256s 256 8200 8300" "W1024 1024 8000 8100"; do
  set -- $ARM; mkdir -p $OUT/s2k_$1
  for S in $3 $4; do
    D=$(find checkpoints/randnla/logm_step2/quadratic_T10_exact_input_log/relu_mlp_norm_hid_hid_$2 -path "*/real_0.5_in_interval_kmatch/*" -path "*/seed_$S/*" -name plateau_model.pth -printf '%h\n' | head -1)
    [ -z "$D" ] && { echo "missing: $1 seed $S"; continue; }
    STEM=step2k_$1_seed_$S
    cp $D/plateau_model.pth $OUT/s2k_$1/${STEM}_plateau_model.pth
    cp $D/stdout.log $OUT/s2k_$1/${STEM}_stdout.log
    echo "${STEM}_plateau_model.pth $D/plateau_model.pth" >> $OUT/s2k_$1/index.txt
  done
done
find $OUT -name '*.pth' | wc -l
grep -h "^Plateau" $OUT/*/*_stdout.log
```

  Expected `4`. Locally: `scp -r "revol-24@gpu-gw.enst.fr:~/autospec_project/step2w2_copy/*" job_summary/2026-11-17/`.

**From the training logs (copied back 17 November, about 12:50; `job_summary/2026-11-17/s2k_W256s`, `s2k_W1024`).** All
four usable: no collapse in the plateau, take-off line passed. Digits over s_1024 on the trainer's held-out set (it
depends on the seed, so compare within a seed):

| run | same seed's WK | same seed's W256 | run | error / WK | error / W256 |
|---|---|---|---|---|---|
| W256 s8200 | 2.121 | | 2.376 | 0.75 | |
| W256 s8300 | 3.024 | | 2.929 | 1.12 | |
| W1024 s8000 | 2.122 | 2.731 | 2.213 | 0.90 | 1.82 |
| W1024 s8100 | 2.773 | 3.061 | 2.551 | 1.29 | 1.80 |

- **W256, four seeds:** W256 / WK 0.50, 0.72, 0.75, 1.12. Hypothesis "0.5 to 0.8 on both new seeds" holds for 8200,
  fails for 8300 (WK s8300 is WK's best seed).
- **W1024:** about 1.8 times worse than W256 on both seeds, level with WK. Hypothesis "W1024 / W256 0.7 to 0.9"
  **fails**. Not a collapse and not overfitting: the training loss is also worse (mean over the last epoch: W1024 −3.62 and
  −4.96 against W256's −4.99 and −6.00). Along training (held-out digits): W1024 is level with W256 when the cool-down
  starts (epoch 1061: 1.97 against 1.96 for seed 8000; 2.23 against 2.60 for seed 8100) and then gains much less (0.25
  and 0.31 digits against 0.78 and 0.46). Its plateau is quiet (standard deviation 0.014 to 0.029 digits against 0.04
  to 0.05), so it is not the end-of-training noise a too large step would give; the kink count (below) tells whether
  the large early steps killed units.

**Evaluation (`width_eval.py`), hypotheses written before it runs.** Same sets as `ft_eval.py`; WK of every seed is
run by the same code, so each ratio is paired.
- The training-log ranking carries over: W1024 / W256 of the same seed 1.3 to 2 on realistic matrices at κ ≤ 1e4 and
  on the built set from κ = 1e3 up.
- W256 s8200 / WK s8200 0.6 to 0.9 and W256 s8300 / WK s8300 0.8 to 1.3 on realistic matrices at κ ≤ 1e4; the spread
  of W256's four seeds there smaller than WK's (the trainer's held-out sets differ by seed, so the realistic sets
  judge the spread).
- Every network 2 times or more above the table on realistic matrices at κ ≤ 1e4; no divergence.
- Kinks: W1024 fewer than the 10 to 50 per step predicted above if the early steps killed units; units active along κ
  a smaller share than W256's (16 to 90 of 256).

**Kinks (`table_knots.py --pieces_of ... --seeds`, 17 November 13:10; `job_summary/2026-11-16/plan_b/table_knots_*.json`).**
Kinks inside log10 κ ∈ [0.3, 6], summed over the 10 steps, with the held-out digits of the training log:

| seed | WK (64) | W256 | W1024 |
|---|---|---|---|
| 8000 | 62 (2.12) | 141 (2.73) | 182 (2.21) |
| 8100 | 65 (2.77) | 127 (3.06) | 262 (2.55) |
| 8200 | 59 (2.12) | 114 (2.38) | |
| 8300 | 63 (3.02) | 151 (2.93) | |

- W1024 per step: seed 8000 27, 23, 48, 15, 17, 10, 6, 11, 12, 13; seed 8100 97, 9, 6, 42, 14, 20, 19, 17, 23, 15.
  Units active in the range: 11 to 79 and 11 to 342 of 1024 (median over steps about 35, against W256's 17 to 23 of
  256 and WK's 11 to 13 of 64).
- The prediction (1.5 to 2 times W256's kinks, roughly 10 to 50 per step) holds: 1.3 and 2.1 times. The early steps
  did not kill W1024's units, so "fewer pieces" does not explain its worse error (refuted).
- **Within a seed the kink count does not predict the error:** W1024 has the most kinks and is 1.8 times worse than
  W256; W256 s8300 has 2.4 times WK s8300's kinks and is 1.12 times worse. WK has about 60 kinks at every seed. W1024 averages 18 and 26 kinks per
  step; the table resampled at 16 and 32 evenly spaced knots loses 1.0 to 5.2 and 1.1 to 1.9 times from κ = 1e2 up
  (seed 8100's family), and a network may place its kinks where they are needed. So W1024 has the pieces to come within
  about 2 times of the table; where the kinks sit and how precisely the slopes are set matter more than their number.
  The capacity verdict (WK cannot add pieces from its weights) stands; "more units give a more precise network" does
  not.

**Evaluation (`width_eval.py`, 17 November 14:00; tables in `job_summary/2026-11-17/width_eval.md`, rows W1024 and
W256x4 appended to `methods_by_kappa.csv`).** WK of all four seeds rerun by the same code; WK s8000 and s8100 match
stage 1's errors (median ratio 1.000, range 0.991 to 1.006).

Realistic matrices at κ ≤ 1e4, median per-matrix ratio (T94 / held-out):

| seed | W256 / WK | W1024 / WK | W1024 / W256 | WK / table | W256 / table | W1024 / table |
|---|---|---|---|---|---|---|
| 8000 | 0.73 / 0.66 | 1.44 / 1.09 | 1.79 / 1.98 | 6.1 / 11.9 | 6.9 / 5.8 | 16.1 / 17.8 |
| 8100 | 0.71 / 0.60 | 0.93 / 0.98 | 1.80 / 1.72 | 4.1 / 3.7 | 3.5 / 3.2 | 4.0 / 3.6 |
| 8200 | 0.77 / 0.75 | | | 9.3 / 14.5 | 9.9 / 8.2 | |
| 8300 | 1.13 / 1.10 | | | 3.3 / 3.0 | 4.0 / 5.9 | |

- No divergence: 0 of 38 for each of the 10 models.
- The gap to the table sits at small κ. Per κ on T94, the best network (W256 s8100) / table is 14.3, 3.5, 1.8, 1.1,
  1.2 at κ = 1e2 to 1e6 (held-out 23.4, 3.2, 1.7, 1.3, 1.2). Every model is 4.6 to 64 times above the table at
  κ = 1e2.
- W1024 s8100 is the best model at κ = 1e2 (/ table 4.6 and 7.9; / WK 0.37 and 0.27), and W1024 s8000 the worst (42.6
  and 63.8). Neither is consistent across seeds.
- Chebyshev-PS products to match (median over seeds, T94): WK 10, 16, 20, 25, 27; W256 10, 16, 21, 27, 29; W1024 10,
  15, 20, 26, 30 (table 12, 19, 24, 30, 37).

Built set (10,240 spectra), median over seeds of the band medians, / table; worse than s_1024 per seed:

| κ band | WK (4 seeds) | W256 (4 seeds) | W1024 (2 seeds) | worse: WK | W256 | W1024 | table |
|---|---|---|---|---|---|---|---|
| below 1e2 | 3.67 | 2.84 | 6.63 | 98 to 100% | 100% | 96 to 100% | 91.6% |
| 1e2 to 3e2 | 3.00 | 2.04 | 3.71 | 33 to 36% | 26 to 32% | 29 to 41% | 17.8% |
| 3e2 to 1e3 | 3.93 | 2.13 | 5.01 | 0.3 to 0.7% | 0.1 to 0.3% | 0.1 to 1.5% | 0 |
| 1e3 to 1e4 | 2.78 | 1.64 | 2.90 | 0 | 0 | 0 | 0 |
| 1e4 to 3e4 | 2.74 | 1.82 | 2.47 | 0 | 0 | 0 | 0 |
| 3e4 to 1e5 | 2.17 | 1.58 | 1.90 | 0 | 0 | 0 | 0 |
| above 1e5 | 2.29 | 1.77 | 1.96 | 0 | 0 | 0 | 0 |

- Per seed from κ = 1e3 up, W256 / WK: 0.44 to 0.57 (8000), 0.60 to 0.84 (8100), 0.73 to 0.77 (8200), 1.05 to 1.38
  (8300). The best seeds are near the table there: WK s8300 1.11 to 1.68, W256 s8100 0.95 to 1.34.
- W1024 / W256 from κ = 1e3 up: 1.15 to 2.02 (8000, falling with κ), 1.69 to 1.85 (8100). In distribution, W1024 /
  W256 1.14 to 2.37 per band.

**Hypotheses.**
- W1024 / W256 1.3 to 2 on realistic matrices at κ ≤ 1e4 and on built spectra from κ = 1e3 up: **holds** on realistic
  matrices (1.72 to 1.98) and for seed 8100 on built spectra (1.69 to 1.85). For seed 8000 it holds only up to κ = 3e4
  (1.50 to 2.02); above, 1.15 and 1.26.
- W256 s8200 / WK 0.6 to 0.9 (0.77, 0.75) and W256 s8300 / WK 0.8 to 1.3 (1.13, 1.10): **hold**.
- W256's spread over seeds smaller than WK's: **not supported**. Max / min of the seeds' ratio to the table at κ ≤ 1e4:
  2.82 against 2.82 on T94, 2.60 against 4.80 held-out (W1024: 4.01, 4.95).
- Every network 2 times or more above the table at κ ≤ 1e4, no divergence: **holds** (3.0 to 17.8 over the 10 models; 0 of 38).
- Kinks: see above (more kinks, not fewer).

**Reading.**
- Width 256 helps on three of four seeds (0.6 to 0.8 of WK on realistic matrices) and not on the fourth (1.1, against
  WK's best seed). Over four seeds W256 / WK is 0.75 (T94) and 0.71 (held-out) at κ ≤ 1e4.
- Width 1024 with WK's learning rate is 1.7 to 2 times worse than W256 and level with WK, with more kinks and a worse
  training loss: it is under-optimized, not short of pieces. The head's rerun (`STEP2_LR=0.000125`) tests whether the
  learning rate is the cause. It was written for a collapse or a missed take-off, neither of which happened; it still
  applies, since a too large step for this width is the simplest explanation of a worse training loss. It matters only
  if Q24 rules out the table.
- The network–table gap is at κ = 1e2 to 1e3. From κ = 1e4 up the best seeds come within 1.1 to 1.8 times of the table
  on realistic matrices, and W256 s8100 within 0.95 to 1.34 times from 1e3 up on built spectra. At κ = 1e2 every network is 4.6 to
  64 times above it. Which seed is good also changes with κ. A network-only method would have to fix the small-κ end
  first; the table already does.
- The table remains Plan B's method and stage 3's base.

### T105: W1024 at learning rate 1.25e-4 (17 November night)

Copied to `job_summary/2026-11-17/s2k_W1024lr`; evaluated with `netarm_eval.py`'s functions through a driver (W1024lr
against W1024 at 5e-4, W256 and WK of the same seed; tables `job_summary/2026-11-17/w1024lr_eval/netarm_eval.md`). Both
seeds usable, no collapse, no divergence (0 of 38).

- Trainer's held-out half (digits over s_1024): 1.92 (s8000), 2.42 (s8100); W1024 at 5e-4 2.21, 2.55; WK 2.12, 2.77;
  W256 2.73, 3.06.
- Realistic matrices at κ ≤ 1e4 (T94 / held-out): W1024lr / W1024 0.92 / 1.02 (s8000), 1.26 / 1.47 (s8100); / WK 1.32 /
  1.12, 1.45 / 1.15; / W256 2.10 / 2.05, 2.07 / 2.06; / table 6.9 / 12.3, 9.9 / 7.8.
- Built from κ = 1e3 up: / W1024 1.15 to 1.72; / W256 1.9 to 2.9. Worse than s_1024 at 1e2 to 3e2: 25.5%, 19.2%.
- Bends: 126 to 294 per step, 350 to 500 of 1,024 units active (totals 1,832 and 2,167; W1024 at 5e-4 179 and 260).
- **Reading:** the smaller step keeps about 4 times more units alive and gives 10 times more bends, and the network is no
  better (worse from κ = 1e3 up). The learning rate is not why W1024 trails W256. Bends again do not predict error.
  Width beyond 256 does not pay at either learning rate.

## Network arms: spread initialisation and two hidden layers

Task `sessions/tasks/2026-11-17_network_arms.md` (head, 17 November evening, approved by Thomas). Can a network carry
the table's precision? The capacity check found that WK's units are mostly never on along κ; width added kinks without
precision (W1024). Arm S places the switch points; arm D adds a hidden layer (Oleg's suggestion). These matter if Q24
rules out the table, and because the method should stay a network as far as possible.

### Design (17 November, before any run)

**Code (all new files; step2k's trainers, job script and imports untouched, T105 runs on them):**
- `src/model/logm_planb.py`: the table reader `CoeffTable` (identical to `coeff_table.Table`: max difference 0), the
  spread first layer, the output layer equal to a broken line, arm D's block and backbone.
- `phase1_logm/plan_b/table.json` (copy of `job_summary/2026-11-16/plan_b/table.json`, so the cluster has it) and
  `phase1_logm/plan_b/spread_knots.json` (the knots).
- `src/build_logm_spread_init.py` (S-table's start), `src/train_logm_step2n.py` (S-random, D; imports
  `train_logm_step2k.py` and replaces its model and run name), `phase1_logm/slurm/step2n.sbatch` (every arm),
  `phase1_logm/tools/step2/spread_check.py` (the family, the knots and the reproduction).

**Input and scale (arm S).** A rescaled with its true λmax (`scale_eps 0`), the interval input. Each unit's first-layer
weights are +σ/(5 ln 10) on the five λmax entries, −σ/(5 ln 10) on the five λmin entries, 0 on the constant, bias
−σ kⱼ: the pre-activation is σ (log10 κ − kⱼ) whatever the scale, on above the knot. σ = 1 per decade, the slope scale
of the default initialisation along log10 κ.

**Knots: 64, chosen on the choice pool, not evenly spaced.** Evenly spaced knots (10.3 per decade) lose 7.6 times below
κ = 28 and 5.0 below 1e2 against the chosen table on the choice pool (seed 8100's family; 1.21 from 1e2 to 1e3, 1.02
to 1.07 above). So the 64 knots are table rows kept by backward elimination: from all 123 rows, remove one at a time
the interior row whose removal raises the summed log squared error least, on the choice pool's 128 shapes at 16 κ
each (log10 κ uniform in [0.1, 6.2]), end rows kept. Per decade from log10 κ = 0.1: 13, 15, 15, 10, 5, 5, 1 (spacing
0.05 to 0.55 decades). On the fresh report pool, / chosen table: 2.44 below κ = 28, 1.48 below 1e2, 1.00, 1.00, 0.95,
1.00 per decade from 1e2 (even knots: 6.04, 4.11, 1.12, 1.02, 0.98, 1.11). Unit 0 (k = 0.1) is on over the whole range
and carries the linear term; the unit at k = 6.2 is on only above the range and makes the line constant there (the
table's clamp); the output bias is the value at 0.1, the constant below. S-random uses the same layer.

**Family (S-table): seed 8100's throughout.** The chosen table switches family at κ = 28 and a network is continuous,
so one family. On the choice pool, / chosen table (below 28, below 1e2, then per decade from 1e2): family 8000 1.00,
1.00, 2.44, 4.38, 2.17, 2.03; family 8100 2.25, 1.15, 1.00, 1.00, 1.00, 1.00. So 8100: its cost is below κ = 28
only.

**S-table's start** (`build_logm_spread_init.py`): the broken line through seed 8100's table at the 64 knots, exactly
(float64: max |network − broken line| 1.3e-13 over κ = 1 to 10^6.5; float32 network / its table on the report pool:
median 1.0000, 0.95 to 1.14 per spectrum, coefficients within 4e-7 relative). Every weight is set, so the start does
not depend on the seed. On the trainer's held-out set (exact scaling, seed 8000's draw) the start scores 3.29 digits
over s_1024 (WK s8000 2.12 with its own scaling).

**Training.**
- **S-table:** `train_logm_step2ft.py` unchanged, from that start, in FTX's regime: exact scaling, 400 epochs,
  batches of 2,000, warm-up to 1e-5 over 20 epochs then cosine to 1e-7, no weight decay, L-BFGS 10 × 50 on 20,000
  spectra. Seeds 8000 and 8100 share the start; the seed picks WK's training spectra of that seed (WK's cache on the
  cluster) and the batch order. Pair: FTX of the same seed (same regime, from WK's weights).
- **S-random:** `train_logm_step2n.py --spread`: WK's recipe (κ-matched mix, lr 5e-4, 1300 epochs, batches of 500,
  weight decay 0.01) with exact scaling. The output layer is WK's starting one for that seed, and the spread layer
  draws nothing, so the training spectra and batch order are WK's of that seed.
- **D:** `train_logm_step2n.py --hid2 64 --hid_dim 64`: WK's configuration and recipe (usual scaling ε = 0.5). Widths
  64 and 64: 5,773 parameters per step, against WK's 1,613 and W256's 6,413 (0.9 times W256, so D against W256 is
  depth against width at about equal size). Learning rate 5e-4, as WK: with Adam a step changes a unit's input by up to
  about fan-in times the learning rate, D's largest fan-in is 64 (WK's), W256 trained well at 256 and W1024 did not at
  1024; so W1024's problem does not apply, whatever T105 finds.
- **Control WK0: WK's recipe with exact scaling and the usual random first layer**, 2 seeds (launched by Thomas with
  the S arms, 17 November evening). S-random
  changes two things at once (spread layer, exact scaling); exact scaling alone moved WK s8100 to 0.47 to 0.59 in FTX.
  WK0 separates them. Same trainer (no `--spread`), its own spectra cache; `step2k.sbatch` cannot run it, because its
  run tag has no ε and its first command deletes WK's spectra cache, which S-table needs.

**Launched by Thomas, 17 November evening** (`step2n.sbatch`, `--partition=3090,P100`): S_table and S_random, seeds 8000
and 8100, then WK0, seeds 8000 and 8100. D waits until stage 3 is launched. Copy back when done: the script below the
results, to come.

**Smoke tests (local, 17 November):** S-random and D, one epoch each (seed 8000; starting held-out −9.0 and −6.2 digits,
WK's −11.2); S-table, build plus one fine-tuning epoch ("Initial evaluation" 3.29, epoch 0 3.28; the L-BFGS phase was
smoke-tested with FT).

### Hypotheses (before any run)

**The head's** (brief): 1. S-table within 1.3 times of the table at realistic κ ≤ 1e4 and on built spectra from κ = 1e2
up (within 2 below 1e2), both seeds. 2. S-random uses most of its 64 units in the range (at least 3 times WK's 4 to 22
active) and beats W256 (S-random / W256 below 0.8 at realistic κ ≤ 1e4), but stays 1.5 to 3 times above the table.
3. D / W256 between 0.7 and 1.3 at realistic κ ≤ 1e4. 4. A network "carries the table" only if within 1.3 times of it at
realistic κ ≤ 1e4 on both test families and both seeds.

**Code's:**
- C1. S-table keeps its start: trained / start 0.85 to 1.1 at realistic κ ≤ 1e4 and on built spectra from κ = 1e2 up,
  0.7 to 1.0 below 1e2 (where the one-family start is weakest); L-BFGS adds under 0.03 digits (as FT). So S-table /
  table 0.9 to 1.2 at realistic κ ≤ 1e4 (head's 1 holds there), but 1.3 to 2.5 on built spectra below 1e2 (head's "within
  2" may fail, from the family).
- C2. S-random: usable on both seeds; after training 25 to 50 kinks per step inside log10 κ ∈ [0.3, 6] (WK 6, W256 13)
  and 40 to 64 of 64 units active there. S-random / WK of the same seed 0.4 to 0.8, / W256 0.7 to 1.1, / table 2 to 5 at
  realistic κ ≤ 1e4: placement helps, the slopes stay imprecise under Adam at 5e-4. So head's 2 holds for the units, is
  uncertain for "below 0.8 of W256".
- C3. D: usable on both seeds; 15 to 60 breakpoints per step (activation-pattern changes along log κ); D / W256 0.8 to
  1.5 at realistic κ ≤ 1e4.
- C4. No divergence in any arm. Built, worse than s_1024 from 1e2 to 3e2: S-table 15 to 22%, S-random and D 25 to 35%.
- C5 (if WK0 runs). WK0 / WK 0.5 to 0.9; S-random / WK0 0.6 to 1.0.

### Results

**S-table, from the training logs (copied back 17 November; `job_summary/2026-11-17/s2n_S_table`).** Both runs complete
(400 epochs, plateau, L-BFGS), on WK's training spectra (no warning: WK's cache was there). Digits over s_1024 on the
trainer's held-out half (exact scaling):

| seed | start | plateau median | error / start | L-BFGS (best round) | usable |
|---|---|---|---|---|---|
| 8000 | 3.287 | 3.481 | 0.80 | 3.482 (round 0) | yes, no collapse |
| 8100 | 3.293 | 3.485 | 0.80 | 3.489 (round 0) | yes, no collapse |

- The network started at the table does not lose its precision: it gains 0.19 digits on both seeds (error 0.80 of the
  start) in the stage 2 regime. FTX, the same regime from WK's weights, reached 0.95 and 0.88 of WK's error on its own
  held-out set; here the start is already at the table's precision and still moves.
- L-BFGS stalls after one round on both seeds (sample loss flat from round 1), as in FT: float32 loss.

**S-table, full evaluation (`netarm_eval.py`; tables in `job_summary/2026-11-17/netarm_eval.md`).** The arm's model is the
L-BFGS model (usable on both seeds). S_start is the untrained start (the same network for both seeds). WK, W256 and FTX
are rerun by the same code.

Realistic matrices, median per-matrix ratio to the chosen table (T94 / held-out):

| model | κ = 1e2 | 1e3 | 1e4 | 1e5 | 1e6 | κ ≤ 1e4 |
|---|---|---|---|---|---|---|
| S_start | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.04 / 0.93 | 0.99 / 0.99 | 1.00 / 1.00 |
| S_table s8000 | 1.11 / 1.26 | 2.55 / 2.63 | 1.14 / 1.16 | 1.10 / 1.35 | 1.08 / 1.15 | 1.16 / 1.26 |
| S_table s8100 | 0.95 / 1.02 | 1.62 / 1.58 | 1.17 / 1.17 | 1.14 / 1.15 | 1.09 / 1.15 | 1.07 / 1.17 |
| best other network (W256 s8100) | 14.3 / 23.4 | 3.5 / 3.2 | 1.8 / 1.7 | 1.1 / 1.3 | 1.2 / 1.2 | 3.5 / 3.2 |

- At κ = 1e3 training made every realistic matrix worse than the table for seed 8000 (8 of 8, 1.21 to 3.72) and 7 of 8
  for seed 8100 (0.95 to 2.25); the start is at 1.00 on each.
- S_table / WK at κ ≤ 1e4: 0.22 and 0.31 (T94), 0.21 and 0.35 (held-out); / W256 0.31 to 0.53. No divergence (0 of 38).
- Chebyshev-PS products to match (T94): S_table 12, 18, 24, 30, 35; S_start 12, 19, 24, 30, 37 (the table's).

Built set (10,240 spectra), band median / chosen table; worse than s_1024 (table):

| model | below 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | 1e3 to 1e4 | 1e4 to 3e4 | 3e4 to 1e5 | above 1e5 |
|---|---|---|---|---|---|---|---|
| S_start | 1.17 | 1.01 | 1.07 | 1.02 | 1.14 | 0.92 | 0.98 |
| S_table s8000 | 0.96 | 0.81 | 0.85 | 0.85 | 0.81 | 0.76 | 1.04 |
| S_table s8100 | 0.94 | 0.82 | 0.85 | 0.83 | 0.81 | 0.77 | 0.97 |
| worse than s_1024, S_table (table) | 90.7% (91.6%) | 16.8% (17.8%) | 0 (0) | 0 | 0 | 0 | 0 |

**Bends:** S_table keeps 61 to 62 per step, 63 units active in log10 κ ∈ [0.3, 6] (start 62); WK 2 to 11, W256 4 to 27.

**Hypotheses.**
- Head's 1 (S-table within 1.3 of the table at realistic κ ≤ 1e4 and on built spectra from κ = 1e2 up, within 2 below
  1e2, both seeds): **holds** (1.07 to 1.26; 0.76 to 1.04; 0.94 to 0.96), but not per κ: 1.6 to 2.6 at κ = 1e3.
- Head's 4 (a network carries the table: within 1.3 at realistic κ ≤ 1e4, both families, both seeds): S_table
  **holds** (1.07 to 1.26), and so does the untrained start (1.00), which is exactly the table at 64 knots.
- C1 (trained / start 0.85 to 1.1 at realistic κ ≤ 1e4): **fails**, worse: 1.07 to 1.26 (and 1.6 to 2.6 at κ = 1e3). On
  built spectra from 1e2 up it fails the other way: 0.71 to 0.84 (except above 1e5, 0.99 to 1.07), better than predicted.
  "1.3 to 2.5 times the table below 1e2 on built" fails: 0.94 to 0.96 (the one-family start costs only 1.17 there).
  L-BFGS under 0.03 digits: holds.
- C4 for S-table (no divergence; 15 to 22% worse than s_1024 from 1e2 to 3e2): **holds** (0 of 38; 16.8%).

**Reading.**
- **A 64-unit network carries the table exactly** when its switch points are placed: the start, with every weight set
  from the table, is 1.00 times the table on realistic matrices and within 1.17 on built spectra. So WK's architecture
  is not the limit; the trained placement and slopes are (the capacity verdict). This bears on Q24: the table can be
  written as WK's network, weights set rather than trained.
- **Training it further on the mix trades realistic shapes for generator spectra:** 15 to 24% better on built spectra
  (the training generator's distribution), 7 to 26% worse on realistic matrices at κ ≤ 1e4 and 1.6 to 2.6 times worse at
  κ = 1e3. The table rows were fitted on 128 spectra per κ, half generator and half realistic shapes; end-to-end training
  on WK's κ-matched mix weights them by the loss, and the realistic test shapes (isolated tops, bulk near λmin) are not
  the training mix's. For stage 3 (trained end to end on the same mix), this is the risk the distance term (μ > 0) is
  for; the validation pool should include realistic shapes (the stage 3 trainer's does: the mix's realistic generator,
  not the test families).
- **Which network carries the table (for Q24):** the start, whose weights are set from the table, not trained. S_table
  stays within 1.3 of the table on the aggregates (1.07 to 1.26), but training made it worse than its own start on the
  realistic test families.

**Validation by component (head's addendum to the stage 3 brief; `valid_components.py`, 17 November).** Can a pool drawn
from the training mix see what S_table lost? S_table / its start, median per-spectrum ratio per band, on fresh draws of
the mix's two components (exact scaling, float32; training-side spectra, not the test families):

| component | below 1e2 | 1e2 to 1e3 | 1e3 to 1e4 | 1e4 to 1e5 | above 1e5 | all |
|---|---|---|---|---|---|---|
| generator (1,280; torch seed 4242), s8000 / s8100 | 0.80 / 0.78 | 0.79 / 0.79 | 0.81 / 0.80 | 0.81 / 0.81 | none | 0.81 / 0.80 |
| realistic shapes of the mix (1,280, κ-matched; seed 4343), s8000 / s8100 | 0.75 / 0.81 | 0.91 / 0.91 | 0.96 / 0.98 | 0.99 / 0.98 | 1.17 / 1.11 (5 spectra) | 0.96 / 0.97 |
| spectra per band (generator; realistic) | 12; 42 | 135; 103 | 688; 668 | 445; 462 | 0; 5 | |

- On the mix's realistic shapes the gain shrinks (0.91 to 0.99 from κ = 1e2 to 1e5, against 0.80 on generator spectra)
  but does not turn into a loss, while on the realistic test families S_table is 1.6 to 2.6 times worse than its start at
  κ = 1e3. The test families' shapes (isolated tops, bulk near λmin) are outside what the mix's realistic generator draws.
- So **a pool drawn from the mix cannot choose μ**: S_table is better on both parts (head's addendum, second case). The
  start / chosen table on the realistic part: 1.32 below 1e2 (the one-family cost), 0.94 to 1.00 above.

**S-random, full evaluation (17 November night; `job_summary/2026-11-17/s2n_S_random`; `netarm_eval.py`, tables in
`netarm_eval.md`, the S_table-only tables kept in `netarm_eval_S_table_only.md`).** Both seeds usable, no collapse
(plateau held-out 3.257 and 2.744 digits, exact scaling), no divergence (0 of 38). Plateau models (WK's recipe has no
L-BFGS).

| model | realistic κ ≤ 1e4: / table (T94 / held-out) | / WK | / W256 | built 3e2 to 1e5: / table | worse than s_1024, 1e2 to 3e2 |
|---|---|---|---|---|---|
| S_random s8000 | 2.65 / 2.65 | 0.32 / 0.35 | 0.43 / 0.61 | 1.00 to 1.17 | 29.8% |
| S_random s8100 | 4.37 / 4.47 | 0.80 / 0.81 | 1.24 / 1.36 | 1.64 to 2.11 | 19.2% |

- Per κ (s8000, T94 / held-out): 13.6 / 18.5 at 1e2, 2.65 / 2.65 at 1e3, 1.58 / 1.64 at 1e4, 1.39 / 1.45 at 1e5.
- Bends: 9 to 25 per step (s8000, total 143), 1 to 19 (s8100, total 109; one step has a single bend); units active 14
  to 39 and 3 to 25 of 64 (WK 4 to 22). The spread start does not survive WK's recipe: most units die or merge.
- Chebyshev-PS to match (T94): 11, 17, 22, 27, 32 at κ = 1e2 to 1e6 (WK 10, 16, 20, 25, 26; table 12, 19, 24, 30, 37).

**Hypotheses (S-random).**
- Head's 2: "most of its 64 units in use (at least 3 times WK's 4 to 22)": **fails** (3 to 39). "/ W256 below 0.8 at
  realistic κ ≤ 1e4": holds for s8000 (0.43, 0.61), fails for s8100 (1.24, 1.36). "1.5 to 3 times above the table":
  s8000 holds (2.65), s8100 fails (4.4).
- C2: usable holds; 25 to 50 bends per step and 40 to 64 active units **fail** (9 to 25; 3 to 39); / WK 0.4 to 0.8:
  s8000 below (0.32, 0.35), s8100 at the edge (0.80, 0.81); / W256 0.7 to 1.1: both seeds outside (0.43 to 0.61; 1.24
  to 1.36); / table 2 to 5 holds. C4 (25 to 35% at 1e2 to 3e2): s8000 holds (29.8%), s8100 lower (19.2%).
- Head's 4: no trained network carries the table (best: S_random s8000, 2.65).

**Reading (S-random).** Seed 8000 is the best trained network so far on realistic matrices (2.65 times the table; W256's
best seed 3.2 to 3.5) and matches the table on built spectra from κ = 3e2 to 1e5; seed 8100 is worse than W256 of its
seed. As with WK, the seed matters more than the arm. Spread placement and exact scaling change together here; WK0
(running) separates them (C5).

**WK0, the control (WK's recipe with exact scaling; 18 November night; `netarm_eval.md`, the earlier tables kept in
`netarm_eval_before_WK0.md`).** Both seeds usable, no collapse (held-out 2.81, 2.89 digits), no divergence (0 of 38).

| model | realistic κ ≤ 1e4: / table (T94 / held-out) | / WK | / W256 | built 3e2 to 1e5: / table | worse than s_1024, 1e2 to 3e2 |
|---|---|---|---|---|---|
| WK0 s8000 | 2.95 / 3.03 | 0.59 / 0.61 | 0.79 / 1.12 | 1.51 to 2.90 | 29.8% |
| WK0 s8100 | 6.39 / 8.16 | 1.29 / 1.56 | 2.01 / 2.13 | 1.45 to 2.53 | 29.8% |
| S_random / WK0, s8000 | 0.56 / 0.57 | | | 0.37 to 0.67 | |
| S_random / WK0, s8100 | 0.70 / 0.61 | | | 0.65 to 1.43 | |

- Bends: WK0 49 and 56 in all (units active 7 to 24), like WK (62, 65); S_random 109 and 143.
- Chebyshev-PS to match (T94): WK0 10, 17, 21, 26, 29.
- C5 (WK0 / WK 0.5 to 0.9; S-random / WK0 0.6 to 1.0): the first holds for seed 8000 (0.59, 0.61) and fails for seed
  8100 (1.29, 1.56: exact scaling hurts it); the second holds (0.56 to 0.70; seed 8000 just below 0.6).
- **Reading:** on realistic matrices the spread start helps both seeds against its own control (S_random / WK0 0.56 to
  0.70 at κ ≤ 1e4). Exact scaling alone helps seed 8000 (0.59 to 0.61 of WK) and hurts seed 8100 (1.29 to 1.56). For
  seed 8000, S_random's 0.32 to 0.35 of WK splits about evenly between the two in log terms (0.59 × 0.56); for seed
  8100 the spread's gain (0.61 to 0.70) is partly cancelled by scaling. On built spectra the spread helps seed 8000 at
  every band from 3e2 up (0.37 to 0.67) and seed 8100 only from 3e2 to 1e3 (0.65).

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

## Stage 3: build, hypotheses and results

Task `sessions/tasks/2026-11-17_stage3.md` (Thomas's go, 17 November evening; worklist T98), with the head's addendum
after S_table. Everything below was written before any stage 3 run.

### Build (17 November; new files only, nothing the running step2k or step2n jobs read is changed)

- `src/model/logm_stage3.py` (`TableCorrection`): coefficients = table(κ) + s · σ ⊙ correction. The chosen table (stage 1,
  `phase1_logm/plan_b/table.json`), frozen in float64 outside the state dict; σ and s from
  `phase1_logm/plan_b/stage3_scales.json`. One correction network per step (Linear, ReLU, Linear; 64 hidden units), last
  layer at zero. A rescaled with its true λmax (λmax = 0.5).
- Inputs (all scale-free, of order 1): x0 = (log10 κ − 3.15)/3.05 always; **M** adds φₖ = −(log(tr(Aᵏ)/n) − k log λmax) /
  (k ln κ), k = 1 to 4 (where the k-th moment sits between λmax, 0, and λmin, 1; 11 products); **K** (the control of the
  addendum) reads x0 alone (10 products); **P** adds A's 8 Ritz values (log(ritz/λmax)/ln κ), the current main block's 8
  Ritz values and l1/10 at every step (as arm P, without gradient through the features).
- `src/train_logm_stage3.py`: WK's training spectra of the seed (WK's cache, as S_table), exact scaling; loss = step 2
  loss + μ · mean ‖(c − c_table)/σ‖²; stage 2's regime: batches of 2,000, warm-up to 1e-5 over 20 epochs, cosine to 1e-7
  at 400, no weight decay, then L-BFGS 10 × 50 on 20,000 spectra. Logged per epoch: the generator halves (the usability
  rule) and a pool of 640 realistic shapes of the mix.
- **Peak learning rate, chosen on training-side pilots (local, M, μ = 0, seed 8000, 10,000 spectra, 30 epochs with a
  3-epoch warm-up and cosine to 1e-7; the real scales).** With s = 20 an Adam step moves every coefficient together, and
  a fresh Adam's first steps move each weight by about the learning rate. Peak 1e-4: the mix's realistic-shape pool fell
  from the table's 4.097 digits to 3.38 (epoch 5) and ended at 4.03 (worse than the table; generator held-out 3.310
  against 3.302). Peak 1e-5: low point 3.94, end 4.107 (above the table; generator 3.306). So 1e-5, stage 2's own value.
- `phase1_logm/slurm/stage3.sbatch` (FEATURES, MU, STEP2_SEED), `phase1_logm/tools/step2/stage3_scales.py` (σ, s),
  `stage3_eval.py` (evaluation), `valfam_dense.py` (the validation family).
- **Smoke tests (local, placeholder scales):** M, K and P, one epoch each: the model with zero correction reproduces the
  table exactly on all three sets (largest |log r − the table's| 0.0), then trains; P, 6 epochs: plateau, L-BFGS, model
  files and `report_backbones.py --check` (USABLE) all work.

**σ and s** (`stage3_scales.py`): the per-spectrum oracle from the chosen table's coefficients (so it stays in the table's
family) on 384 spectra of WK's mix (shape pool seed 41, log10 κ uniform in [0.1, 6.2]); Adam 500 steps at 1e-3, then
L-BFGS 500 iterations per spectrum. σ = 1.4826 × median |oracle − table| per step and coefficient; s = the 99th
percentile of |oracle − table| / σ. Results (17 November, 46 minutes locally):
- oracle / table on the pool (float32): 0.04, 0.15, 0.32, 0.33, 0.50 below κ = 1e2, per decade, above 1e5 (the built
  refit's room, as expected).
- |oracle − table| / |table|: median 1.7%, 90th percentile 32%, 99th 270%: heavy tails (coefficients near zero, flat
  directions of single-spectrum fits). σ / median |table| per step 0.4% to 8%; median σ per step 0.005 to 0.026.
- **s = 20.1** (90th percentile of |D|/σ 6.8, 99.9th 46.8): an output of 1 is a 99th-percentile correction, a median
  correction is an output of about 0.03.
- Rule (b)'s value: mean gain log e²_table − log e²_oracle 4.22 (float32; median 3.34), mean ‖D/σ‖² 3,666 (median 440,
  tail-dominated), so **μ_b = 5.75e-4**; the μ grid is 1.92e-4, 5.75e-4, 1.73e-3. At μ_b the median spectrum's penalty
  at its own oracle correction is 0.25 against a gain of 3.3: the term binds on the large corrections.

**The fallback rule for μ, (b), fixed before any stage 3 result:** μ_b = 0.5 × mean over the σ pool of (log e²_table −
log e²_oracle) / mean over the σ pool of ‖(oracle − table)/σ‖². At the oracle's corrections the distance term then costs
half the accuracy gain they bring (both in the loss's units: log r is a log squared error). The formula was written after
the validation family was built and checked (σ was still being fitted), before μ is chosen and before any stage 3 run.

**The validation family** (head's decision (a); `valfam_dense.py`, `job_summary/2026-11-17/valfam_dense/`, frozen with
SHA-256 in `bases.json` before any stage 3 result). Neither T94 nor held-out; local MNIST and CIFAR-10 files only (no
download):
- `cifar_lap`: Laplacian kernel exp(−‖x − y‖/σ) on 2,000 CIFAR-10 images (σ the median pairwise distance); the test
  families have RBF kernels only. Its own κ is 4.5e3, so only κ = 1e2 and 1e3 are reachable.
- `cmlp_shampoo_L`, `cmlp_shampoo_R`: Shampoo factors of the first layer of a 3072-512-10 MLP trained on CIFAR-10 (300
  Adam steps of batch 128; n = 512 and 3,072); the test families' Shampoo factors come from models trained on MNIST.
- T94's κ grid (1e2 to 1e6 by a ridge shift): 12 matrices.
- **The one check (head's step 3): S_table / its start, per κ (medians; s8000, s8100):** 1.76, 0.94 at κ = 1e2; **2.85,
  1.86 at 1e3**; 1.16, 1.19 at 1e4; 0.81, 1.00 at 1e5; 1.16, 1.16 at 1e6 (both Shampoo factors 1.9 to 7.6 at κ = 1e3;
  the start / table 0.97 to 1.20 everywhere). **It shows S_table's loss**, as the test families do, so μ is chosen on it
  (rule (b) is not used).

**Choosing μ (written before any run):** M with μ = 0 and three values μ_b/3, μ_b, 3 μ_b on seed 8000. The μ > 0 arm is
the value with the lowest median error ratio to the table over the validation family's matrices at κ ≤ 1e4; then that μ
on seed 8100, and for K (same μ as M, per the addendum). P at μ = 0 first. The family has 8 matrices at κ ≤ 1e4, 6 of
them Shampoo factors (the Laplacian kernel reaches only 1e2 and 1e3), so the choice leans on Shampoo shapes.

**Does the grid reach S_table's kind of drift? (head's check, 17 November, before any μ run; `drift_check.py`,
`job_summary/2026-11-16/plan_b/stage3_drift_check.json`).** On WK's mix at its training sizes (256 generator and 256
κ-matched realistic spectra per size, exact scaling, float32), S_table against its start: drift d = mean ‖(c_S_table −
c_start)/σ‖² and the step 2 loss gain g it bought on the mix; μ_stop = g / d is about the weight at which that move stops
paying. One σ entry is dead and left out (the last step's ρ, which only updates a block no later step reads: the oracle
never moves it, σ sits at the 1e-8 floor; in stage 3 its correction is scaled to nothing, so it does not matter there).

| | d mean | d median | d 90th | g (loss) | g (log e² alone) | μ_stop = g / mean d | g / median d |
|---|---|---|---|---|---|---|---|
| S_table s8000 | 31,561 | 18,316 | 98,921 | 0.363 | 0.242 | 1.15e-5 | 1.98e-5 |
| S_table s8100 | 28,523 | 18,978 | 83,041 | 0.358 | 0.231 | 1.25e-5 | 1.89e-5 |

- S_table's drift is large in σ units (about 12 σ per coefficient against the oracle's needed corrections of about 1.5 σ:
  mean ‖D/σ‖² 3,666 on the σ pool) and cheap in loss. μ_stop is 1.2e-5 to 2.0e-5, **10 to 17 times below the grid's
  lowest value** (1.92e-4): every grid value would stop a drift of S_table's kind outright (at 1.92e-4 it would cost 3.5 to
  6 against a gain of 0.36), and the grid chooses only how much of the oracle-like corrections to allow.
- **Grid extended downward on the same spacing (factor 3), so that it spans μ_stop: 2.1e-5 and 6.4e-5 added**; the grid is
  2.1e-5, 6.4e-5, 1.92e-4, 5.75e-4, 1.73e-3 (M seed 8000). The selection rule is unchanged (lowest median ratio to the
  table over the validation family's 8 matrices at κ ≤ 1e4). Against the chosen table instead of the start, d's median
  is 20,000 (its mean, 1.6e6, is the start's family offset below κ = 28).
- The extension was approved by the head. A caution for the reading (head): S_table moved far in σ units for little loss,
  so much of its move was probably along flat directions (coefficients compensating each other), yet it still cost 1.6 to
  2.6 times on test shapes; the σ-distance is a crude measure of harm. If the validation family picks the lowest μ, the
  results will say so.

**Job order (head, by what each result decides):** 1. M and K at μ = 0, seeds 8000 and 8100 (K is the control M is judged
against). 2. M seed 8000 at μ_b/3, μ_b, 3 μ_b. 3. P at μ = 0, both seeds. 4. The chosen μ on M seed 8100 and on K, both
seeds, once 2 is in. Arm D after all of these.

### Hypotheses (before any run)

**The head's** (brief and addendum): 1. M / table 0.5 to 0.85 at realistic κ ≤ 1e4, both families, both seeds. 2. No κ
band (realistic or built) with a median ratio to the table above 1.1, for either μ. 3. Fewer failures than the table's
17.8% from κ = 1e2 to 3e2 (built). 4. P no better than M on realistic matrices, no longer worse than the table. 5. μ > 0
and μ = 0 within 1.2 times on realistic matrices; if μ > 0 is better, on the held-out family. 6. K like S_table: better
than the table on built spectra, K / table 0.9 to 1.3 at realistic κ ≤ 1e4. 7. M / K below 0.85 at realistic κ ≤ 1e4 on
both families and both seeds. And the head's caution: the mix's realistic generator does not draw the test shapes, so
M's correction is trained on shapes unlike T94's and held-out's; if M gains on built spectra and fails on realistic
matrices, that is the first explanation to test.

**Code's:**
- D1. At μ = 0, M and K behave like S_table: built / table 0.6 to 0.85 from κ = 1e2 up (M below K by 0.85 to 1.0
  there), realistic / table 0.95 to 1.4 at κ ≤ 1e4, with the loss concentrated at κ = 1e3 (1.3 to 2.5). So head's 1
  fails at μ = 0 and head's 2 fails at κ = 1e3; head's 6 holds.
- D2. M / K at realistic κ ≤ 1e4: 0.8 to 1.1 (the moments describe the bulk, which is where the test shapes differ from
  the mix, so they may help a little; the correction is trained on the mix's shapes, so not much). Head's 7 likely fails.
- D3. The chosen μ > 0 keeps M within 1.1 of the table in every realistic κ band and keeps half or more of μ = 0's gain on
  built spectra; M (μ > 0) / table 0.85 to 1.05 at realistic κ ≤ 1e4.
- D4. Failures from κ = 1e2 to 3e2 (built): M and K 13 to 17% at μ = 0, 15 to 18% at μ > 0 (table 17.8%).
- D5. P at μ = 0: P / M 0.9 to 1.2 at realistic κ ≤ 1e4; no divergence in any arm.
- D6. Every arm usable on both seeds; L-BFGS adds under 0.03 digits.

### Results: first runs (17 November night)

Copied back: M and K at μ = 0 (seeds 8000, 8100) and M at μ = 1.92e-4 (seed 8000), in `job_summary/2026-11-17/s3_<arm>`.
Still running or queued: M seed 8000 at μ = 2.1e-5, 6.4e-5, 5.75e-4, 1.73e-3; P at μ = 0 (both seeds). Tools:
`stage3_eval.py` (T94, held-out, built; tables `stage3_eval.md`) and the new `stage3_select.py` (the validation family
and the μ choice; tables `stage3_valfam.md`). The committed `stage3_eval.py` joins the trainer's logged scales and table
paths (relative to `src/`) to the repository root, so it cannot load a real run; these tables were made with
`stage3_select.load_stage3` swapped in (same evaluation otherwise), and the fix is with Thomas.

**Training logs.** All five usable (no collapse, took off). L-BFGS adds at most 0.0001 digits (M s8100: no round
improved; plateau model used). Digits over s_1024 on the trainer's held-out half (generator spectra), table → plateau:
M 3.302 → 3.346 (s8000), 3.305 → 3.355 (s8100); K 3.302 → 3.334, 3.305 → 3.339; M at μ = 1.92e-4 3.302 → 3.346. On the
mix's realistic shapes: 4.091 to 4.097 → 4.100 to 4.122. The distance at the last epoch, mean ‖(c − c_table)/σ‖²: M 3.9
and 4.9, K 19.8 and 31.5, M at μ = 1.92e-4 0.93. S_table moved 31,600 in the same units, and the oracle's corrections
average 3,700 (drift check). **The correction stays near zero.**

**Realistic matrices** (float32 dense), median per-matrix ratio to the table at κ ≤ 1e4:

| model | T94 | held-out | validation family | M / K, same seed (T94 / held-out) |
|---|---|---|---|---|
| M μ = 0, s8000 | 1.02 | 1.03 | 1.11 | 0.99 / 0.96 |
| M μ = 0, s8100 (plateau) | 1.03 | 1.02 | 1.11 | 1.03 / 1.01 |
| K μ = 0, s8000 | 1.03 | 1.03 | 1.06 | |
| K μ = 0, s8100 | 1.03 | 1.03 | 1.08 | |
| M μ = 1.92e-4, s8000 | 1.01 | 1.02 | 1.11 | μ = 1.92e-4 / μ = 0: 1.00 / 1.00 |

- Per κ on T94 and held-out: 0.94 to 1.22 (above 1.1: K s8000 at 1e2 held-out 1.22; M at 1e5 held-out 1.16 to 1.18;
  2 to 3 matrices per κ there). Worst single matrix 1.11 to 1.85. No divergence (0 of 38 in every arm).
- Validation family per κ: 0.87 to 1.16, except K s8000 at 1e2 (1.41). The largest per-matrix ratios (3.2 to 13) are
  Shampoo R at κ = 1e2, where the table's error is 6.8e-7, near float32's floor.
- / WK 0.08 to 0.28, / W256 0.15 to 0.36, / oracle 2.6 to 3.7, / method 1 0.03 to 0.05: the table's numbers. Chebyshev-PS
  to match: the table's (T94: 12, 19, 24, 30, 36).

**Built set** (10,240 spectra; float32 diagonal), band median / table: 0.92 to 0.97 for every arm from κ = 1e2 to 1e5,
0.93 to 0.94 below 1e2; above 1e5 (6 spectra only) M 0.87 to 0.89, K 1.00 to 1.01. Worse than s_1024 from 1e2 to 3e2
(208 spectra): 35 or 36 in every arm (16.8 to 17.3%), against the table's 37 (17.8%). Below 1e2 (107 spectra): 91.6%
(μ = 1.92e-4: 92.5%); float32-relative target 90.7% (table 91.6%).

**μ choice so far (provisional, 1 of 5 grid values):** μ = 1.92e-4, median / table 1.106 at κ ≤ 1e4 against μ = 0's
1.110, between two models identical within 1%.

**Hypotheses.**
- Head's 1 (M / table 0.5 to 0.85 at realistic κ ≤ 1e4): **refuted** (1.01 to 1.03).
- Head's 2 (no band above 1.1): **fails narrowly** on held-out (1.16 to 1.18 at κ = 1e5, 1.22 for K s8000 at 1e2) and on
  the validation family at 1e2; holds on T94 and built.
- Head's 3 (fewer failures than the table's 17.8% at 1e2 to 3e2): 1 or 2 spectra of 208 fewer, not a result.
- Head's 5 (μ > 0 and μ = 0 within 1.2): **holds** (1.00). Head's 6 (K better than the table on built, 0.9 to 1.3 on
  realistic): **holds** (0.95 to 0.97; 1.03). Head's 7 (M / K below 0.85): **refuted** (0.96 to 1.03).
- D1 (M and K drift like S_table): **refuted**, they hardly move (built 0.92 to 0.97; realistic at κ = 1e3 0.99 to
  1.05). D2 (M / K 0.8 to 1.1): holds. D4 (13 to 17%): at the edge (16.8 to 17.3%). D6: holds.
- Head's 4 and D5 wait for P; D3 for the grid.

**Reading.**
- Stage 3 as configured is the table plus a correction that stays near zero: no harm anywhere (unlike S_table), and
  only 3 to 8% gained on built spectra, none on realistic matrices. The moments add nothing measurable over κ alone.
- The room in distribution is there (built oracle / table about 0.16 to 0.48 from κ = 1e2 up), and stage 3 realizes
  almost none of it. The learning-rate pilot showed the other side: at 1e-4 the correction moved, and the mix's
  realistic-shape validation fell below the table (4.097 to 3.38 digits mid-run, 4.03 at the end). Trained end to end
  on this mix, the correction either barely moves or drifts.
- **At lr 1e-5 the μ grid cannot decide anything.** The distance is too small for μ to bind (μ·d is at most about 1e-3,
  against a loss near −7.7), and μ = 1.92e-4 equals μ = 0 within 1%. The other grid values will give the same model,
  and the validation family will choose by noise.
- Options for the head:
  - (a) Let the queued grid and P finish (already queued), but skip step 4 (the chosen μ on M s8100 and K), which would
    reproduce μ = 0.
  - (b) A stage 3 that moves: lr 1e-4 with μ on the grid, where μ binds (the regime the distance term was designed
    for), chosen on the validation family.
  - (c) Fit the correction the way the table was fitted: regress the correction network on per-spectrum oracle
    corrections (D/σ) over the mix, then check on the validation family. The table worked because it was fitted per κ,
    not trained end to end; (c) applies that to the shape. It needs more oracle fits (384 took 46 minutes locally).

### Results: P, and the four other lr 1e-5 grid values (finished before the cancel; 18 November night)

`stage3_eval.py` (with Thomas's loader fix) and `stage3_select.py`; tables `stage3_eval.md`, `stage3_valfam.md` (the first
runs' tables kept as `*_first_runs.md`). All usable, no divergence (0 of 38 and 0 of 12 in every arm).

**The lr 1e-5 grid (M seed 8000 at μ = 2.1e-5, 6.4e-5, 5.75e-4, 1.73e-3):** the same model as μ = 0, as predicted:
trainer's held-out 3.3453 to 3.3460 (μ = 0: 3.3457); T94 / table 1.01 at κ ≤ 1e4 for all, held-out 1.03, built 0.93 to
0.96. **On the validation family they still spread from 1.02 to 1.12** (median / table at κ ≤ 1e4; μ = 2.1e-5 lowest,
1.020, with a worst matrix of 1.22 against 3.0 to 4.7 for the others). Models identical on training spectra differ by up
to 10% there, through a few matrices near float32's floor (Shampoo R at κ = 1e2): that is the family's noise level for
choosing μ. The lr 1e-5 choice stays moot (head's decision).

**P (per-step Ritz values, μ = 0, both seeds):**

| | T94, κ ≤ 1e4 | held-out, κ ≤ 1e4 | validation family, κ ≤ 1e4 | built 1e2 to 1e5 |
|---|---|---|---|---|
| P / table, s8000 / s8100 | 1.02 / 1.02 | 1.04 / 1.65 | 1.27 / 1.22 | 0.95 to 0.98 |
| P / M (same seed) | 1.00 / 0.99 | 1.05 / 1.40 | | |
| P / K (same seed) | 1.03 / 1.03 | 1.02 / 1.54 | 1.15 / 1.24 | |

- Per κ: worse at κ = 1e2 (T94 1.55 for s8000; held-out 1.82, 1.73) and at 1e3 on held-out for s8100 (1.94); worst
  single matrix 1.6 to 3.6 (validation family 4.5 to 6.9). Worse than the table on 10 of 15 T94 matrices (M: 11) and 7
  to 8 of 9 held-out at κ ≤ 1e4.
- **P's gain on the mix's realistic shapes (4.16 and 4.13 digits, against M's 4.12 and the table's 4.10) does not
  transfer:** it is worse than M and K on held-out (s8100) and on the validation family.
- Hypotheses: head's 4 (P no better than M on realistic matrices, no longer worse than the table): the first part holds
  (P / M 0.99 to 1.40), the second fails (1.02 to 1.65; validation family 1.22 to 1.27). D5 (P / M 0.9 to 1.2 at
  realistic κ ≤ 1e4, no divergence): holds on T94 and held-out s8000, fails on held-out s8100 (1.40); no divergence holds.
- Chebyshev-PS to match: the table's (P costs its Lanczos probes on top).

### Head's decisions after the first runs (17 November, late night)

1. **The lr 1e-5 grid is cancelled** (the 4 values not yet copied: 2.1e-5, 6.4e-5, 5.75e-4, 1.73e-3). With μ·d at most
   1e-3 they are the same model, so there is no hypothesis left to test. The provisional μ choice (1.92e-4) is **moot**,
   and step 4 (the chosen μ on M s8100 and K) is not run. P at μ = 0 continues (both seeds), to complete the arm set.
2. **Run (b): a stage 3 that moves.** Peak lr 1e-4, same warm-up (20 epochs) and cosine to 1e-7, 400 epochs, L-BFGS as
   before; M seed 8000 at μ = 0 and at the five grid values (6 jobs). μ is chosen on the validation family by the
   written rule (lowest median ratio to the table over its 8 matrices at κ ≤ 1e4, μ > 0 only); then M seed 8100 and K
   (both seeds) at the chosen μ. Run folders carry the lr (`..._lr_0.0001_to_1e-07_...`), so they do not collide with
   the 1e-5 runs (`..._lr_1e-05_...`); copies go to `job_summary/2026-11-17/s3_<arm>_lr1e-4`.
3. **(c) waits for a local transfer diagnostic**, which also bears on (b): the per-spectrum oracle, from the table, on
   the validation family's 12 matrices (evaluation only; nothing is trained on them). (i) Their D/σ against the
   384-spectrum pool's at matching κ: cosine with the nearest-κ pool spectra and with the pool's mean correction there.
   (ii) A simple regressor from M's features to D/σ, fitted on the pool only and applied to the validation family: the
   share of the oracle's gain realized (log e² with table + predicted correction, against the table and the oracle). If
   (ii) realizes nothing or loses, corrections learned from the mix do not transfer: neither (b) nor (c) can work, and
   the next lever is the training distribution (more realistic families in training, with T94, held-out and the
   validation family kept out). Reported before (c) is built.
4. Arm D is queued after (b)'s first 6 jobs.
5. (Added 17 November, night; approved by the head before any (b) result.) The lr 1e-5 grid runs and P had all finished
   before the cancel; (b) and D were submitted afterwards. To save a day, the follow-ups were submitted in advance at
   every μ: M seed 8100 and K seeds 8000 and 8100 at lr 1e-4 and all six μ values (18 jobs). The rule is unchanged: μ
   is chosen on M seed 8000 alone; the headline uses only the chosen μ's runs; the others are labelled "run in advance,
   not used for the choice" and reported in a separate table below the chosen μ's row, so that no best-of-6 is read as
   the result.
6. **Tie rule for (b)'s μ choice (head, 18 November night, before any (b) result was copied back):** among the μ > 0
   values (M seed 8000, lr 1e-4), take the largest μ whose median / table at κ ≤ 1e4 on the validation family is within
   10% of the lowest median (ratio ≤ 1.10 × the lowest). Why: models identical on training spectra (the lr 1e-5 grid)
   spread from 1.02 to 1.12 on that family, through a few matrices near float32's floor, so differences under 10% are
   the family's noise; within the noise, the model closest to the table is preferred. All six rows are reported, with
   the lowest and the chosen marked. (`stage3_select.py` applies it to every lr; for lr 1e-5 the choice stays moot.)

### Hypotheses for run (b) (before any run)

**The head's:**
- Hb1. At μ = 0, M drifts like S_table: built 0.75 to 0.9 of the table, realistic 1.05 to 1.3 at κ ≤ 1e4, worst near
  κ = 1e3.
- Hb2. At the chosen μ, M / table 0.9 to 1.05 on T94 and held-out at κ ≤ 1e4: no real gain, because the mix lacks the
  test shapes.
- Hb3. M / K at the chosen μ 0.9 to 1.1.

**Code's:**
- B1. At μ = 0 the correction moves much further than at lr 1e-5 (final distance 100 to 1,000 for M, against 3.9; still
  well below S_table's 31,600, because the correction's output is scaled by s·σ); built / table 0.8 to 0.92; realistic
  / table 1.0 to 1.2 at κ ≤ 1e4 on T94 and held-out, worst at κ = 1e3 (up to 1.5); validation family 1.1 to 1.4.
- B2. μ binds: the final distance falls at least 10 times from μ = 0 to μ = 1.73e-3. The validation family picks one of
  the two largest values (5.75e-4, 1.73e-3), the ones that keep M closest to the table; at that μ, M / table 0.97 to
  1.08 on T94 and held-out at κ ≤ 1e4 and 0.9 to 0.98 on built spectra.
- B3. M / K at the chosen μ 0.95 to 1.05.
- B4. All runs usable, no divergence; L-BFGS adds under 0.03 digits.

### Transfer diagnostic (head's step 3; `stage3_transfer.py`, 17 November late night)

Oracle per matrix on the validation family's 12 matrices, from the table, with the pool's settings (Adam 500, L-BFGS
500, float64, at the eigenvalues; evaluation only). Tables `job_summary/2026-11-17/stage3_transfer.md`. Oracle / table
(median): pool 0.19 (κ ≤ 1e4: 0.10); validation family 0.27 (κ ≤ 1e4: 0.24); dense float32 at κ ≤ 1e4 0.25.

**Hypotheses (Code, before running):** (i) cosine with the pool's mean D at that κ 0.0 to 0.4, with single nearest-κ
spectra median 0.0 to 0.4; (ii) in distribution ridge-M realizes 20 to 50% of the oracle's gain (knn-M less), the
κ-only controls under 15%; on the validation family every regressor under 20%, losing on some matrices.

**(i) Direction of the corrections.** ‖D‖ in σ units is of the pool's size at the same κ (0.3 to 149 against 5 to 105).
Cosine with the pool's mean D over the 10 nearest-κ pool spectra: 0.13 to 0.88 (median 0.5); with single nearest-κ
spectra: median 0.10 to 0.80 per matrix. So the validation family's corrections point roughly where the mix's do. My
(i) fails (higher than 0.0 to 0.4).

**(ii) as specified: regressors fitted on D by squared distance** (ridge-M, knn-M, ridge-K, knn-K) **lose everywhere,
including in distribution:** pool cross-validation error / table 21 to 2,968 (median), worse on 97 to 100% of spectra;
validation family 26 to 1.7e5. So this part cannot measure transfer: the regressors fail before any shift.

**Why (sanity checks on the pool, `transfer_sanity` in the session's scratchpad):**
- Table + σ·D reproduces each oracle exactly (the code is right).
- Along the straight line from the table to a spectrum's own oracle, the error rises: error / table at t = 0.1, 0.25,
  0.5, 0.75, 0.9 of the way: 2.4, 5.7, 7.9, 5.7, 2.2 (median; 90th percentile up to 1,400 at the midpoint), worse
  than the table on 75 to 89% of spectra. Each oracle sits in its own basin, separated from the table's by a barrier.
- A neighbour's correction (nearest κ in the pool) applied as is: 3.4 times worse (median), worse on 74%; the mean of
  the 10 nearest: 40 times worse; 1% of either: 1.01 to 1.03.
- So corrections cannot be averaged, interpolated or regressed in coefficient space. **Option (c) as designed (regress
  the correction on oracle corrections) cannot work, whatever the training distribution.** This is also why the
  regressed start of the capacity test failed (0.3 to 0.8% coefficient error, 17 to 3.5e5 times the table's error).

**(ii) redone with the regressors fitted on the loss** (`--part loss`): the same linear maps (ridge-M's degree-2 basis
of M's 5 features; ridge-K's cubic in x0), from zero (the table), Adam on the pool's mean float32 log e² (cosine to lr /
100, best training value kept), 1,500 steps. Learning rate chosen on the pool's training loss only (400 steps): M gains
nothing at 1e-4, 0.079 at 1e-5, 0.079 at 1e-6; K 0.074, 0.075, 0.057; so 1e-5. Hypotheses (Code, written in the tool
before the run): in distribution M error / table 0.85 to 0.97 (stage 3's 0.92 to 0.97 at lr 1e-5) and K 0.95 to 1.0;
validation family 0.95 to 1.15 for both; the share of the oracle's gain realized under 15% everywhere.

**Results (`stage3_transfer_loss.md`):**

| regressor | pool, training folds: mean log e² gain | pool CV: error / table (median; worse); share of the oracle's gain (pooled) | validation family κ ≤ 1e4: error / table (worse); dense | validation family, all 12 |
|---|---|---|---|---|
| loss-M (2,709 weights) | 0.12 to 0.19 | 1.00 (48%); −0.02 | 1.21 (100%); 1.21 | 1.13 (100%) |
| loss-K (516 weights) | 0.08 to 0.17 | 1.00 (46%); −0.02 | 1.16 (100%); 1.15 | 1.08 (100%) |
| oracle | | 0.19 | 0.24; 0.25 dense | 0.27 |

- In distribution, the gain on the training folds does not reach held-out pool spectra: the median is unchanged, and
  the pooled share is slightly negative (a few hundred spectra are too few for these maps; stage 3's network, trained
  on WK's 10,000 spectra, kept a small gain in distribution: 0.92 to 0.97 on built spectra).
- On the validation family both lose on every matrix (Shampoo R at κ = 1e2: 4.7 to 5.9; at 1e3: 1.95 to 2.15).
- My hypotheses: in distribution M 0.85 to 0.97 **fails** (1.00); validation family 0.95 to 1.15 holds for K (1.08 to
  1.16), fails for M at κ ≤ 1e4 (1.21); share under 15% holds (about 0).

**Reading (transfer diagnostic).**
- **By the head's criterion, corrections learned from the mix do not transfer:** fitted on the loss, they realize
  nothing in distribution beyond the training spectra (this pool) or a few percent (stage 3's network), and they lose 8
  to 21% on the validation family. Stage 3 at lr 1e-5 shows the same pattern (built 0.92 to 0.97, validation family
  1.06 to 1.11). The next lever named by the head is the training distribution.
- **A second obstacle, independent of the distribution:** the oracle's 4 to 10 times lie across a barrier from the
  table (the straight path rises 8 times at its midpoint), and each spectrum's oracle is in a different place
  (neighbours' corrections lose). A correction that starts at the table and varies smoothly with the features reaches
  almost none of that room, even in distribution. So more realistic training families can fix the sign on realistic
  matrices, but would not by themselves let a smooth correction from the table reach the oracle's room.
- Option (c) as designed (regressing on oracle corrections) is ruled out by the first part, whatever the distribution.
- For run (b): it trains the same kind of map end to end, so the head's Hb2 (no real gain on T94 and held-out) is the
  expected outcome.

**Head's decision on the diagnostic (17 November, late night):** (c) as designed is ruled out; training families are on
hold (at best they fix the sign); (b) and D stay queued. The per-matrix oracle was the wrong ceiling for stage 3: it
measures room that no method sharing coefficients across spectra can reach. The right ceiling is the one that worked for
κ: the best common coefficients for a group of spectra with similar features, fitted in loss pointwise. Next: a
feature-conditional table.

### Feature-conditional table (head's design, 17 November late night; `feature_table.py`; written before any fit)

- κ = 1e2, 1e3, 1e4 (λmax 0.5). Two scalar features, each used separately ("2D" = κ and one feature):
  - φ1 = −log(mean(λ/λmax)) / ln κ, the first scale-free log moment, which places the bulk (exact from the trace on a
    dense matrix);
  - isolation of the top = θ5/θ1, the 5th and 1st Ritz values of a 16-step Lanczos (full reorthogonalization) from a
    Gaussian start with a fixed seed; on a dense matrix the same Lanczos on the matrix (16 matrix-vector products).
- Bins: quartile edges per κ and feature from 2,048 fresh mix spectra at that κ (half generator, half realistic shapes,
  `oracle_interval.shape_pool`, seed 51). Cells: from another 2,048 (seed 52), 128 at random within each bin (numpy seed
  55; the pool lists its generator half first, so "the first 128" would have filled cells with generator spectra; caught
  by the smoke run, before any real fit), so a cell's generator/realistic composition follows the mix in that bin. 24
  cells (3 κ × 2 features × 4 bins).
- Fits, all from the chosen table's row at that κ (seed 8100's family), the table rows' Adam (600 steps, lr 3e-3,
  cosine) then batched L-BFGS (250 iterations), float64, mean log squared relative error:
  - 2D: one set per cell (128 spectra);
  - 1D-512: per κ and feature, on the union of its 4 cells;
  - 1D-128 (head's sample-size control): per κ, 2 independent draws of 128 spectra at random from the union of that κ's
    cells (not binned).
- A spectrum or matrix gets its cell by its own feature value; values beyond the end edges go to the end bins, and a
  value outside the range of its bin's fit spectra is flagged (extrapolation).
- Evaluation: (a) 512 fresh mix spectra per κ (seed 53), generator and realistic parts separately, float32 recurrence at
  the eigenvalues; the share of the per-spectrum oracle's gain realized on a 64-per-κ subset (32 generator, 32
  realistic; oracle from the table, the pool's settings: Adam 500, batched L-BFGS 500); (b) the validation family's 8
  matrices at those κ, dense float32 (eigenvalue-level share from the transfer diagnostic's oracles); (c) T94 and
  held-out at those κ, for the record only.
- Main comparison: 2D / 1D-128 (same sample size, only the binning differs); also 1D-512 / 1D-128 (sample size), 2D /
  1D-512 and 1D-512 / table (the noise of row fitting).
- How it decides (head): no gain on held-out mix spectra: these features carry no shareable information, stage 3 with
  summary features is done, and the shape question moves to features that locate eigenvalues; gain in distribution but
  not on the validation family: the training distribution is the lever after all; gain on both: the obstacle is training
  the correction network, and a feature-conditional table (or a network with its weights set from it) is the way.

**Hypotheses (before any fit).** The head's: 2D / 1D refit (512) 0.85 to 1.0 on held-out mix spectra, 0.95 to 1.2 on
the validation family; 1D refit / table 0.95 to 1.05 on held-out mix spectra.

Code's:
- F1. 1D-512 / table 0.97 to 1.03 on held-out mix spectra.
- F2. Held-out mix, 2D / 1D-512: φ1 0.9 to 1.0; isolation 0.85 to 1.0, the gain on the realistic part rather than the
  generator part. 2D / 1D-128: φ1 0.85 to 1.0, isolation 0.8 to 1.0; 1D-512 / 1D-128 0.9 to 1.0, the two draws within
  5% of each other.
- F3. Validation family, 2D / 1D-512 0.95 to 1.25 for both features; most Shampoo matrices land in an end bin of
  isolation.
- F4. The share of the per-spectrum oracle's gain realized by 2D on held-out mix spectra is under 15%.

**Head's point for the reading (written after the launch, before any result).** The smoke run's bins showed that each
feature nearly labels which half of the mix a spectrum came from (φ1's lower two quartiles all generator, upper two all
realistic; isolation's lowest quartile all realistic). So a 2D gain in distribution can be a family effect (one row for
generator spectra, one for realistic shapes) rather than finer shape information. Reported for that: 2D / 1D-128 per bin
on the generator and realistic parts separately (a gain only in the bins nearly pure in one family is the family
effect); on the validation family, whether a gain comes from the realistic-only bins (isolation bin 0, φ1 bins 2 and 3),
which would mean "a row fitted on realistic shapes only beats the mixed row on realistic matrices", a cheaper lever than
new training families. Only if there is a gain: a proposed follow-up with bins within the realistic part alone (not run).

#### Results (17 to 18 November night; tables `job_summary/2026-11-17/feature_table/feature_table.md`, 2 h 10 min)

**κ = 1e2 is excluded: the fits that mix in the most extreme realistic spectra could not move.** Both 1D-512 refits, one
of the two 1D-128 draws and the φ1 bin-3 cell (bulk at λmin) ended exactly at their start (the table row); every other
fit moved, at every κ. Reproduced on the 1D-512 φ1 group (start −21.6203, as in the run): no spectrum has a non-finite
value or gradient, but the gradient norm is 3.2e4 and any step raises the mean log e² (by 9 for a step of norm 3e-4
along −g; to −5.9 for Adam's first step). So at κ = 1e2 a 2D/1D ratio mostly says which fits could move (2D / 1D-128
0.33 to 0.41 there, not read). The verdict below uses κ = 1e3 and 1e4, where every fit moved.

**(a) Held-out mix spectra** (512 per κ; median per-spectrum ratios; all / generator / realistic):

| κ | feature | 2D / 1D-128 (main) | 2D / 1D-512 | 1D-512 / 1D-128 | 1D-512 / table | 2D / table |
|---|---|---|---|---|---|---|
| 1e3 | φ1 | 0.82 / 0.82 / 0.82 | 0.85 / 0.86 / 0.83 | 0.96 | 0.75 / 0.72 / 0.99 | 0.66 / 0.62 / 0.76 |
| 1e3 | iso | 0.84 / 0.83 / 0.86 | 0.87 / 0.86 / 0.88 | 0.97 | 0.76 / 0.73 / 0.97 | 0.69 / 0.63 / 0.86 |
| 1e4 | φ1 | 0.87 / 0.87 / 0.76 | 0.81 / 0.82 / 0.78 | 1.07 | 0.68 / 0.64 / 0.97 | 0.54 / 0.52 / 0.69 |
| 1e4 | iso | 0.90 / 0.90 / 0.85 | 0.88 / 0.88 / 0.86 | 1.02 | 0.65 / 0.61 / 0.93 | 0.58 / 0.54 / 0.68 |

- The two 1D-128 draws differ by 3 to 10% (d0 / d1 1.10 at 1e3, 1.03 at 1e4); sample size matters little (1D-512 /
  1D-128 0.96 to 1.07).
- **Per bin (2D / 1D-128; head's family-effect check):** the generator-only bins (φ1 0 and 1) 0.82 (1e3) and 0.87 (1e4);
  the realistic-only bins: φ1 bin 2 0.87, 0.93 but **φ1 bin 3 (bulk near λmin) 0.63, 0.49** and isolation bin 0 0.69,
  0.62; the mixed isolation bin 1 (18 to 19% generator) 1.04, 0.98, worse for its generator members (1.17, 1.48); the
  isolation bins 2 and 3 (about 90% generator) 0.82 to 0.91.
- **The refit alone beats the table by 25 to 35% in distribution, on the generator part only** (realistic 0.93 to 0.99):
  a second round of Adam and L-BFGS from the table row (on 128 or 512 fresh spectra) finds better common coefficients
  for generator spectra than the table rows hold.
- Share of the per-spectrum oracle's gain realized (64-spectrum subset per κ; median; pooled): 1D-128 0.30; 0.12 (1e3),
  0.45; 0.23 (1e4); 2D 0.46 to 0.50; 0.34 to 0.36 (1e3), 0.52 to 0.58; 0.34 to 0.41 (1e4).

**(b) Validation family at κ = 1e3 and 1e4** (5 matrices: cifar_lap 1e3, Shampoo L and R at 1e3 and 1e4; dense
float32): 2D / 1D-128 **0.62** (φ1; 0.37 to 1.15) and **0.63** (isolation; 0.55 to 1.05); 2D / table 0.68 and 0.68;
1D-512 / table 1.00 and 0.96; 1D-128 / table 1.03. Share of the oracle's gain realized (eigenvalue level, median): 2D
0.22 (φ1), 0.26 (isolation); 1D 0.00 to 0.02.
- Every gain comes from realistic-only bins: under φ1 all five matrices are in bins 2 or 3 (Shampoo R above bin 3's fit
  range: an extrapolation, yet 0.37 and 0.49); under isolation cifar_lap and Shampoo R are in bin 0 (0.55 to 0.63) and
  Shampoo L in the mixed bin 1 (1.05 at 1e3, 0.66 at 1e4). Shampoo L at 1e3 gains under neither feature (1.15, 1.05).
- With κ = 1e2 included (8 matrices, where the 1D baselines did not train): 2D / 1D-128 0.87 and 0.64.

**(c) For the record only** (κ = 1e3 and 1e4): T94 (10 matrices) 2D / 1D-128 0.84 (φ1), 0.95 (isolation), 2D / table
0.79, 0.83; held-out (6) 0.87, 0.94 and 0.83, 0.94.

**Hypotheses (κ = 1e3 and 1e4).**
- Head's: 2D / 1D refit 0.85 to 1.0 on held-out mix spectra: **holds** for isolation (0.87, 0.88), φ1 just below
  (0.845, 0.81: a larger gain); 0.95 to
  1.2 on the validation family: **refuted**, a larger gain (0.62 to 0.65); 1D refit / table 0.95 to 1.05 on held-out
  mix spectra: **refuted** (0.65 to 0.76; generator 0.61 to 0.73, realistic 0.93 to 0.99).
- F1 (1D-512 / table 0.97 to 1.03): **refuted**, as the head's.
- F2: 2D / 1D-512 φ1 0.9 to 1.0 fails (0.81, 0.85), isolation 0.85 to 1.0 holds (0.87, 0.88); "the gain on the
  realistic part rather than the generator part" fails (both parts gain); 2D / 1D-128 φ1 0.85 to 1.0: 0.82 (fails),
  0.87 (holds); isolation 0.8 to 1.0 holds (0.84, 0.90); 1D-512 / 1D-128 0.9 to 1.0 holds at 1e3 (0.96, 0.97), not at
  1e4 (1.02, 1.07); draws within 5%: fails at 1e3 (10%), holds at 1e4 (3%).
- F3 (validation family 2D / 1D-512 0.95 to 1.25): **refuted** (0.62, 0.65). "Most Shampoo matrices in an end bin of
  isolation": Shampoo R yes (bin 0), Shampoo L no (bin 1).
- F4 (share of the oracle's gain under 15%): **refuted** in distribution (median 0.46 to 0.58, pooled 0.34 to 0.41);
  validation family 0.22 and 0.26.

**Reading.**
- By the head's rule, **gain on both**: on held-out mix spectra (10 to 18% against an unbinned row of the same size)
  and more on the validation family (37 to 38%). So the features carry shareable information, and the obstacle in stage
  3 was training the correction network, not the information. A feature-conditional table, or a network with its
  weights set from it, is the way.
- **But much of it is the family label.** In distribution, the generator-only bins gain 13 to 18% from a generator-only
  row, and the mixed bin gains nothing. On the validation family every gain comes from realistic-only bins: a row
  fitted on realistic shapes of that kind beats the mixed row on realistic matrices (the head's cheaper lever). Within
  the realistic part, φ1 bin 3 (bulk near λmin) gains 37 to 51% and bin 2 7 to 13%, a hint of shape information beyond
  the label, but measured against a mixed row, not a realistic-only one.
- The table rows are under-optimized for generator spectra (a refit gains 25 to 35% there) but not for realistic
  matrices (1D refit / table 0.96 to 1.03 on the validation family).
- Caveats: 5 validation matrices from 3 bases (Shampoo L at 1e3 gains nothing); Shampoo R's φ1 is an extrapolation;
  κ = 1e2 is open (the fits cannot move there with this procedure).

**Proposed follow-up (head's point 3; not run):** bins within the realistic part alone, at κ = 1e3 and 1e4:
realistic-only 1D rows (1D-R-128, 2 draws; 1D-R-512) and realistic-only 2D cells (quartiles of φ1 and of isolation
within the mix's realistic shapes), the same fitting, evaluated on held-out realistic spectra and on the validation
family. 2D-R / 1D-R-128 tests shape information beyond the family label; 1D-R / 1D-128 (mixed) on the validation family
tests the cheaper lever directly. About 1 h 15 min locally. κ = 1e2 separately: whether a smaller Adam step (lr 3e-5,
since the landscape there needs steps below 1e-4) lets the mixed groups move, tested first on the stuck groups.

### Follow-ups (head's approval, 18 November night)

Head's points: the headline baseline is the table (X / table first in every table; X / 1D-128 and X / 1D-R-128 are the
controls that isolate binning); two independent draws of 128 per realistic-only cell and for 1D-R-128, with the spread
reported. Head's hypotheses: R1. A realistic-only row (1D-R-512) beats the table on the validation family at κ = 1e3 and
1e4, 0.7 to 0.9: most of the 2D gain is the label. R2. Realistic-only cells add little beyond that row: 2D-R / 1D-R-128
0.9 to 1.0 on held-out realistic spectra, 0.85 to 1.1 on the validation family. R3. At κ = 1e2 a smaller step lets the
stuck groups move, but they gain under 10% (the float32 floor region).

**κ = 1e2, answered by probes before any fit (`step_probe`, `kink_probe` in the session's scratchpad; the stuck 1D-512 φ1
group, reproduced exactly):**
- No learning rate helps: from the start (the table row), steps of norm 1e-4 down to 1e-7 along −g all raise the mean
  log e² (+6.9 down to +0.016), and so do Adam-like sign steps (lr 8.8e-6 to 8.8e-9).
- Not a float32-floor cusp: no spectrum of the group is below the float32 floor (the worst at −16 to −19.5 absolute,
  against −20.8), and flooring changes nothing.
- Not a kink either: at steps of 1e-11 and 1e-9 the change is exactly the gradient's (±3.2e-7 at 1e-11). The valley is
  smooth but extremely narrow: curvature about 4e12 along the gradient, so the best step is about 1e-8 and gains about
  1e-4. The curvature comes from 5 of the 512 spectra (per-spectrum gradient norm up to 1.2e7, against a median of
  8.8e3), all realistic shapes with the bulk at λmin (φ1 0.95 to 0.98, isolation 0.011 to 0.016); along −g at 1e-7 they
  rise by 0.42 on average, the other 507 by 0.012.
- So a mixed row at κ = 1e2 is pinned by its most extreme realistic shapes, and no optimizer setting moves it. **R3's
  first clause is refuted without a fit**; no κ = 1e2 refit is run. At κ = 1e2 separating the families is forced: the
  generator-only cells there reached 0.26 to 0.32 of the (stuck) 1D rows on held-out generator spectra.

**Realistic-only rows and cells (`feature_table_r.py`), design written before any fit:** κ = 1e3 and 1e4; realistic shapes
only (`realistic_spectrum`, the mix's realistic generator): quartile edges of φ1 and isolation from 2,048 (seed 61);
cells from another 2,048 (seed 62), two disjoint draws of 128 per bin (numpy seed 65); 1D-R-128: two disjoint draws of
128 (seed 66); 1D-R-512: two disjoint draws of 512 (seed 67); the same fitting as the first run (from the table row; Adam
600 at 3e-3; L-BFGS 250). Evaluation: 512 held-out realistic spectra per κ (seed 63); the validation family's 5 matrices at
κ = 1e3 and 1e4 (dense float32; the share of the oracle's gain from the transfer diagnostic's oracles); T94 and held-out for
the record. Compared also with the first run's mixed fits (1D-128, 1D-512, 2D). A draw-averaged result is the geometric
mean of its two draws' errors.

Code's hypotheses (with R1, R2): RA1. 1D-R-512 / table 0.70 to 0.90 on the validation family (as R1), 0.80 to 0.95 on
held-out realistic spectra. RA2. 2D-R / 1D-R-128 0.85 to 1.0 on held-out realistic spectra (φ1's bulk-at-λmin bin keeps
a gain within the realistic part), 0.85 to 1.1 on the validation family; a cell's two draws within 10% of each other on
held-out realistic spectra. RA3. 1D-R-512 / the mixed 1D-512 0.85 to 0.95 on held-out realistic spectra.

#### Results: realistic-only rows and cells (18 November night; `job_summary/2026-11-17/feature_table_r/feature_table_r.md`, 26 min)

All 40 fits moved. Realistic-only edges: φ1 0.61, 0.81, 0.86 (κ = 1e3) and 0.51, 0.66, 0.71 (1e4); isolation 0.014,
0.062, 0.28 and 0.007, 0.039, 0.23.

**X / table** (medians of per-spectrum or per-matrix ratios; draw-averaged entries are geometric means of two draws):

| | held-out realistic, κ = 1e3 / 1e4 (512 each) | validation family (5, dense) | T94 (10), record | held-out (6), record |
|---|---|---|---|---|
| mixed 1D-512 (first run) | 1.00 / 0.96 | (1.00) | | |
| mixed 2D φ1 / isolation (first run) | 0.74 / 0.68; 0.85 / 0.67 | 0.68; 0.68 | 0.79; 0.83 | 0.83; 0.94 |
| **1D-R-512 (realistic-only row)** | **0.75 / 0.64** | **0.56** | **0.78** | **0.73** |
| 1D-R-128 | 0.83 / 0.73 | 0.61 | 0.86 | 0.81 |
| 2D-R φ1 | 0.66 / 0.60 | 0.77 | 0.75 | 0.84 |
| 2D-R isolation | 0.69 / 0.65 | 0.67 | 0.74 | 0.81 |

Controls: 2D-R / 1D-R-128 (binning within the realistic part, same sample size) 0.91 / 0.79 (φ1) and 0.88 / 0.81
(isolation) on held-out realistic spectra, **1.08 and 1.09 on the validation family** (T94 0.94, 0.85; held-out 1.00,
0.95); 1D-R-512 / mixed 1D-512 0.69 / 0.66 on held-out realistic spectra, 0.54 on the validation family; 1D-R-512 /
1D-R-128 0.91 / 0.92. Spreads between draws (d0 / d1): 1D-R-128 1.00, 0.96; 1D-R-512 1.00, 1.12 (validation family
0.95 to 1.08 per matrix); 2D-R 0.94 to 1.01.

- Validation family per matrix, 1D-R-512 / table: cifar_lap 1e3 0.59, Shampoo L 1e3 1.02, L 1e4 0.56, R 1e3 0.53, R 1e4
  0.39. Share of the oracle's gain realized (eigenvalues, median): 1D-R-512 0.40, 1D-R-128 0.34, 2D-R 0.18 to 0.22,
  mixed 2D 0.22 to 0.26.
- Per realistic bin (held-out realistic, 2D-R / 1D-R-128): the gain is in the moderate shapes, not the extreme ones:
  φ1 bins 0 and 1 (bulk away from λmin) 0.45 to 0.70, bins 2 and 3 (bulk near λmin) 0.81 to 1.09; isolation bins 2 and
  3 (top less isolated) 0.48 to 0.74, bins 0 and 1 0.92 to 1.01.

**Hypotheses.** R1 (1D-R-512 / table 0.7 to 0.9 on the validation family; most of the 2D gain is the label): the label
part **holds and more** (the realistic-only row beats every binned variant there), the range is **refuted on the low
side** (0.56). R2 (2D-R / 1D-R-128 0.9 to 1.0 held-out realistic, 0.85 to 1.1 validation family): holds at κ = 1e3
(0.88, 0.91), larger gain at 1e4 (0.79, 0.81); validation family holds (1.08, 1.09). RA1: refuted, larger gains (0.56;
0.75, 0.64). RA2: 1e3 holds, 1e4 below; "φ1's bulk-at-λmin bin keeps a gain" **refuted** (the gain is in the other
bins); validation family holds; draws within 10% holds (0.94 to 1.01). RA3 (0.85 to 0.95): refuted, larger (0.69, 0.66).

**Reading.**
- **The transferable gain is the family label, and a single realistic-only row carries it:** 0.56 of the table on the
  validation family (4 of 5 matrices gain 41 to 61%; Shampoo L at 1e3 is level), 0.78 and 0.73 on T94 and held-out (for
  the record), with the same 10 products and inputs as the table. The mixed refit does nothing for realistic matrices
  (1.00): it is the training shapes, not more fitting, that help.
- **Shape bins within the realistic part do not transfer:** they help the mix's own held-out realistic spectra (9 to
  21% at equal sample size) and lose 8 to 9% on the validation family. φ1 and isolation carry no shareable information
  beyond "realistic or not", as far as these 5 matrices can tell.
- What this suggests for the method: a table fitted on realistic shapes only (or one table per family, chosen by a
  feature: on the first run's bins every T94, held-out and validation matrix falls in a realistic-only φ1 bin). Open:
  κ below about 3e2, where realistic rows meet the pinning shapes (bulk at λmin) of the κ = 1e2 probe; and how the
  realistic generator's shapes cover real matrices (Shampoo L at 1e3 gains little under any variant: 0.93 to 1.21).
- Head's check: 1D-R-512 is above the table on 3 of 21 matrices (Shampoo L at 1e3 in the validation family; mnist_cov
  at 1e3 and shampoo_L at 1e4 in T94).

### Realistic-only table and family selector (head's approval, 18 November; `realistic_table.py`; written before any fit)

**Design.**
- **Realistic-only table (RT):** every row of the chosen table (123 rows, log10 κ 0.1 to 6.2, 20 per decade) refitted
  on 512 realistic shapes (`realistic_spectrum`, torch Generator seed 71, the same base shapes set to each row's κ,
  λmax 0.5), from the current row, keeping the current family choice (seed 8000's below κ = 28, 8100's above; the row at
  the switch is fitted once per family). Fitting as the feature-table runs (Adam 600 at 3e-3, cosine; batched L-BFGS
  250; float64; mean log squared relative error). Each row's start and end objective is recorded; a row whose end equals
  its start did not move (the pinning of the κ = 1e2 probe).
- **Generator rows (G):** the same refit on 128 generator spectra per row (`generate_linsolve`, the mix's generator
  half), a second job.
- **Family selector (SEL):** φ1 = −log(tr(A) / (n λmax)) / ln κ (the trace: no product) routes a matrix to the
  realistic rows (φ1 ≥ θ(κ)) or to the generator rows. θ is fixed on training spectra only: at 25 values of log10 κ
  (0.1 to 6.1 by 0.25, and 6.2), 1,024 generator and 1,024 realistic fresh spectra each (seeds 81, 82); θ is the
  threshold with the fewest misclassified spectra (the middle of the gap when they separate); the misclassification
  rate is reported; θ(κ) is interpolated linearly in log10 κ.
- **Generator rows' choice:** the current table or G, picked on fresh generator spectra only (1,024, log10 κ uniform in
  [0.1, 6.2], seeds 83, 84): G is taken if its median per-spectrum error ratio to the table is below 1 over those
  spectra; per-band medians reported. Until G is fitted, SEL uses the current table as its generator rows (SEL-T); then
  SEL-G if chosen.
- **Evaluation, as stage 1:** the validation family (main, every κ; dense float32, all 12 matrices); T94 and held-out
  (per κ and at κ ≤ 1e4; nothing chosen on them; **they are the final test**); the built set per band with failures
  against s_1024 and the float32-relative target below 1e2; Chebyshev-PS products to match (T94, held-out);
  divergences. RT alone, SEL-T (and SEL-G), against the table.

**Hypotheses.** The head's: RT1. RT / table on the validation family at κ ≤ 1e4 0.5 to 0.8; on T94 and held-out at κ ≤
1e4 0.65 to 0.9; above 1e4 smaller gains (0.8 to 1.0). RT2. Below κ = 3e2 the rows gain little or cannot move
(pinning). RT3. On the built set RT alone is 1.2 to 2 times worse than the table; with the selector the built set is no
worse than the table (better if the generator refit rows hold up out of sample). RT4. No divergence; Oleg's target still
met from κ = 3e2 up on the built set with the selector.

Code's:
- C-RT1. Every row from κ = 3e2 up moves; some rows below 3e2 do not, most below κ = 1e2.
- C-RT2. RT / table on the validation family: 0.5 to 0.7 at κ = 1e3 and 1e4 (the 1D-R-512 gave 0.56), about 1.0 at
  1e2 (pinned or at the float32 floor), 0.6 to 0.95 above 1e4.
- C-RT3. T94 and held-out at κ ≤ 1e4: 0.7 to 0.85 (the 1e3-1e4 record gave 0.78 and 0.73; κ = 1e2 dilutes).
- C-RT4. Built set: RT alone 1.3 to 2.5 times the table from 1e3 up and more failures than 17.8% at 1e2 to 3e2; SEL-T
  0.95 to 1.05 of the table in every band (built spectra go mostly to the generator rows); SEL-G 0.65 to 0.8 from 1e3 up.
- C-RT5. θ separates the mix's halves with under 2% misclassified from κ = 1e2 up, more below κ = 10.
- C-RT6. G is chosen (median 0.65 to 0.8 of the table on fresh generator spectra).

**Change before any evaluation (18 November):** the low-κ rows fitted far too slowly (12 rows from log10 κ 0.1 to 0.65
done; one chunk of 3 rows took 4 h, against about 90 s per row at κ = 1e3 to 1e4). RT and G now refit only rows from
κ = 1e2 up; below, both keep the current table (where the κ = 1e2 probe found mixed rows pinned anyway). The 12 low-κ
refits already done are not used.

#### Results: realistic-only table and selector (19 November, 01:03; `job_summary/2026-11-18/realistic_table/realistic_table.md`)

- Fits: RT 85 rows (κ ≥ 1e2) on 512 realistic shapes, all moved except log10 κ 2.0, 2.05, 2.45; G 85 rows on 128
  generator spectra, all moved. θ separates the mix's halves exactly from κ ≈ 200 up (2.5 to 2.8% misclassified below
  κ = 50). Generator rows: G / table 0.75 on fresh generator spectra (0.46 to 0.70 per band from 1e2 up): **G chosen**.
- TAB check: 1.00 everywhere (0.98 to 1.02 on two κ = 1e2 matrices near the float32 floor).
- Every realistic matrix is routed to the realistic rows, so on the three dense families RT = SEL-T = SEL-G:

| X / table | 1e2 | 1e3 | 1e4 | 1e5 | 1e6 | κ ≤ 1e4 | worse than the table |
|---|---|---|---|---|---|---|---|
| validation family (main) | 1.00 | 0.59 | 0.64 | 0.71 | 0.84 | 0.83 | 1 of 12 |
| T94 (final test) | 1.00 | 0.78 | 0.97 | 0.86 | 0.92 | 1.00 | 3 of 15 at κ ≤ 1e4 |
| held-out (final test) | 1.00 | 0.76 | 0.89 | 0.82 | 0.90 | 0.89 | 1 of 9 at κ ≤ 1e4 |

  No divergence. Chebyshev-PS to match: T94 12, 20, 24, 30, 38; held-out 12, 20, 24, 29, 39 (table 12, 19, 24, 30, 37
  and 12, 19, 24, 27, 38).
- Built set (band median / table; worse than s_1024): RT alone 1.26 to 3.28 from 1e2 up, 22.1% at 1e2 to 3e2; SEL-T =
  the table; **SEL-G 0.27 (1e2 to 3e2), 0.57 to 0.74 above, failures 11.5% at 1e2 to 3e2 (table 17.8%), 0 from 3e2
  up**; below 1e2 SEL-G 95.3% (table 91.6%: the G row at κ = 1e2 enters the interpolation just below it).
- Hypotheses: RT1 holds on the validation family (0.59 to 0.84; 0.83 at κ ≤ 1e4 because κ = 1e2 is pinned) and on
  held-out (0.89); T94 at κ ≤ 1e4 1.00 (fails; 0.78 at 1e3, 0.97 at 1e4), above 1e4 0.82 to 0.92 (holds). RT2 holds
  (no gain at 1e2). RT3 holds (RT alone 1.3 to 3.3 times worse; SEL-T = table; SEL-G better). RT4 holds (no
  divergence; D150 met from 3e2 up with SEL-G). C-RT2, C-RT4 (SEL-G 0.57 to 0.74 from 1e3 up), C-RT5 (θ exact from
  κ ≈ 200), C-RT6 hold; C-RT3 (T94, held-out 0.7 to 0.85) holds for held-out only.
- **Reading:** SEL-G (realistic rows for realistic matrices, generator refits otherwise, chosen by φ1 from the trace)
  improves on the table everywhere from κ = 1e3 up: 0.59 to 0.84 on the validation family, 0.76 to 0.97 on the final
  test families, 0.57 to 0.74 on built spectra, same 10 products, no new failure from 3e2 up. Nothing changes at
  κ = 1e2. The gain on T94 at κ = 1e4 is small (0.97).

### Results: run (b), stage 3 at lr 1e-4, and arm D (19 November; `job_summary/2026-11-17/stage3_valfam.md`, `stage3_eval.md`, `netarm_eval.md`; earlier tables kept as `*_before_lr1e-4.*`)

**μ choice (validation family, M seed 8000, tie rule):** median / table at κ ≤ 1e4: μ = 0 1.065 (reference); 2.1e-5
1.018 (lowest); 6.4e-5 1.066; 1.92e-4 1.060; 5.75e-4 1.061; **1.73e-3 1.103 (chosen: the largest within 10% of the
lowest)**.

**Chosen μ (1.73e-3), all usable, no divergence; X / table at realistic κ ≤ 1e4 (s8000 / s8100):**

| | validation family | T94 (final test) | held-out (final test) | built 1e2 to 1e5 |
|---|---|---|---|---|
| M | 1.10 / 1.18 | 1.05 / 1.05 | 1.04 / 1.05 | 0.88 to 0.91 |
| K | 1.21 / 1.21 | 1.10 / 1.09 | 1.11 / 1.14 | 0.91 to 0.94 |

Failures at 1e2 to 3e2: 16.8% for every arm (table 17.8%).

**Run in advance, not used for the choice** (the other five μ, both seeds, M and K): M / table at κ ≤ 1e4 1.02 to 1.15
(validation family), 1.00 to 1.09 (T94), 1.01 to 1.34 (held-out); K 1.07 to 1.28, 0.99 to 1.44, 0.96 to 1.88; built
0.88 to 0.94 for all.

- Hypotheses: Hb1 (μ = 0 drifts like S_table: built 0.75 to 0.9, realistic 1.05 to 1.3, worst near 1e3): built 0.89 to
  0.91 (edge), realistic 1.04 to 1.12 with κ = 1e3 the worst on the validation family (1.13, 1.23): **holds weakly** (a
  far smaller drift than S_table). Hb2 (M / table 0.9 to 1.05 at the chosen μ on T94, held-out): **holds** (1.04,
  1.05). Hb3 (M / K 0.9 to 1.1): T94 0.95, 0.96; held-out 0.94, 0.92; validation 0.91, 0.98: **holds**. B1 (distance
  100 to 1,000, built 0.8 to 0.92, realistic 1.0 to 1.2): built and realistic hold. B2 (one of the two largest μ is
  chosen; M 0.97 to 1.08 realistic, 0.9 to 0.98 built): holds. B3 (M / K 0.95 to 1.05): about, held-out 0.92 to 0.94
  just below. B4: holds.
- **Reading: stage 3 trained end to end on the mix gains on built spectra (about 10%) and loses 4 to 18% on realistic
  matrices at every μ and lr tried; the moments help a little against K (M / K 0.91 to 0.98). Stage 3 is closed; the
  realistic-only table with the selector (above) is the better route.**

**Arm D (two hidden layers 64 × 64, WK's recipe; both seeds usable, held-out 2.13, 3.01, no divergence):** realistic
κ ≤ 1e4, T94 / held-out: D / table 5.88 / 6.86 (s8000), 3.58 / 3.61 (s8100); D / WK 1.11 / 0.92, 0.92 / 0.77; D / W256
1.59 / 1.64, 1.26 / 1.25. Built: D / table 2.67 to 4.11 (s8000), 0.99 to 2.67 (s8100); failures at 1e2 to 3e2 34 to 38%.
Bends 101, 73. Head's 3 (D / W256 0.7 to 1.3): holds for s8100, fails for s8000; C3 (0.8 to 1.5) the same. **A second
hidden layer does no better than width 256; T107 can close.**
