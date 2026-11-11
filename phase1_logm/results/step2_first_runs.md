# Step 2: the first runs (hypotheses, written before the launch)

Code, 9 November, for the head and then Thomas. The design is `phase1_logm/DESIGN_STEP2.md` (section 8); the
measurements behind the numbers below are in `step2_floor_and_spread.md`.

## The runs

The settled configuration:
- **Configuration:** exact state with the true scale, log input, loss log r + 0.3 max(0, log r)² against s_1024 floored
  at δ_f = 2^-20, scaling ε = 0.5, 1300 epochs with the 130-epoch warm-up, range logged and the hinge off.
- **Rule:** a collapse is a plateau evaluation with more than 1% of the held-out matrices worse than s_11, and the
  take-off line is s_11.
- **Quadratic arm:** seeds 8000 to 8300, paired with `job_summary/2026-11-06/q1300_inlog` (the same spectra and starting
  network).
- **Linear arm:** seeds 6000 and 7000, paired with `job_summary/2026-11-06/l1300_inlog`.
- Same seed, same spectra and starting network: checked locally for seed 8100 (dimension 100 spectra and the network
  equal step 1's, bit for bit). The training subset follows from repeating step 1's random draws, which was not tested
  directly.

References on the held-out half (digits over s_1024). The test set depends on the seed, as in step 1 (it is drawn
after the training spectra), so each run prints its own; on seed 8000's (quadratic smoke run), and 6000's in brackets:

| reference | held-out objective |
|---|---|
| s_11 (the take-off line) | -1.82 (-1.90) |
| Chebyshev 11, exact interval | -0.63 (-0.70) |
| Chebyshev 36, exact interval | +0.89 (+0.87) |

## Hypotheses (section 8, with numbers)

1. **Both arms train.** All 6 runs are usable and take off; the take-off comes in the warm-up (the smoke run passed the
   line at epoch 1).
2. **Both beat s_11 clearly.**
   - The linear arm ends within 0.1 digits of Chebyshev 11 (held-out objective -0.73 to -0.53). Its optimum at that
     degree is Chebyshev 11 on the exact interval, as in step 1, where it reached 99% of it.
   - It is worse than s_1024 on more than 90% of the held-out matrices (Chebyshev 11: 639 of 640).
3. **The quadratic arm beats the linear arm by more than 1 digit**, most at large κ.
   - Its held-out objective is above 0 (better than s_1024 on average) and plausibly near or above Chebyshev 36 (+0.89).
   - It is worse than s_1024 on fewer than half of the held-out matrices.
4. **Failures against s_1024 concentrate at small κ.** More than 90% of the quadratic arm's lie below κ = 1e3, where the
   floored reference is 6 to 10 decades beyond any 10-product method (`step2_floor_and_spread.md`, section 2).
5. **No degeneration in the plateau.** No held-out matrix has a states range above 12 decades (10% quantile) in the
   plateau. Transient ones in the first epochs are possible (the smoke run had one at epoch 1).

What the runs can test: all five, with the usual limit of 4 and 2 seeds. They cannot test the 1-in-20 trap rate.

After the runs (Code): Part D's failures by κ band and size, the edge (spectra mapped to κ = 3e5 and 1e6), and the dense
grid between and beyond the eigenvalues, with tools adapted to the logarithm.

## Order

1. Thomas applies `sessions/tasks/2026-11-09_step2_edits.md` and runs the tests, commits (with the new files listed
   there and below), and pulls on the cluster.
2. **The 6 runs, submitted at once, with no separate smoke job** (head, 9 November, so that results exist before the
   meeting of 10 November). Slurm queues the 2 beyond the 4-job limit.

```bash
for S in 8000 8100 8200 8300; do sbatch --time=24:00:00 --export=ALL,TRANSITION=quadratic,STEP2_SEED=$S phase1_logm/slurm/step2.sbatch; done
for S in 6000 7000; do sbatch --time=24:00:00 --export=ALL,TRANSITION=linear,STEP2_SEED=$S phase1_logm/slurm/step2.sbatch; done
```

   - **Time limit.** `--time=24:00:00` rather than the job script's 12 hours (MaxWall is 36 h). A step 2 epoch took about
     1 minute locally against about 0.5 for step 1 on the same GPU. Step 1's 1300-epoch jobs took about 6 hours on the
     cluster, so step 2's may come near 12.
3. **The first job's check, after about 15 minutes.** The training log is not the Slurm output: it is the run's
   `stdout.log` under `checkpoints/randnla/logm_step2/`. For seed 8000:

```bash
tail -n 30 "$(find checkpoints/randnla/logm_step2 -path '*quadratic*' -path '*seed_8000*' -name stdout.log)"
```

   Expected:
   - "Training set: (200, 500, 2003)";
   - the reference lines and a "Take-off line" of about -1.8 to -1.9;
   - at epoch 0, a held-out objective of about -10 to -11 (quadratic; the linear arm starts at about -4.5);
   - then the objective rising and "worse than s_11" falling within the first few epochs;
   - nothing in the run's `stderr.log` but a PyTorch deprecation warning.
   On any problem (a traceback, a NaN, an objective that does not move), cancel all 6 with `scancel` and send me the
   log. The full first epoch, data generation included, should take a few minutes.
4. No `git pull` on the cluster until all 6 finish. Each job ends with `report_backbones.py --check`, which exits 1 for a
   run that is not usable, so Slurm then marks the job FAILED. That is a verdict, not a crash.

## Results (10 November)

Code, at the head's request, on the 4 quadratic plateau models (`job_summary/2026-11-10/s2_first/`, jobs 1097972 to
1097975), and then the 2 linear ones (jobs 1097976 and 1097977, "The linear arm" below). Tools (new):
`phase1_logm/tools/step2/kappa_bands.py`,
`dense_check.py` and `edge_grid.py`. Their full tables are in `job_summary/2026-11-10/step2_kappa_bands.md` (with a CSV
of every matrix), `step2_dense_check.md` and `step2_edge_grid.md`.

Scoring, as in the trainer's held-out evaluation:
- spectra divided by 2 est, with est = λmax u;
- X = q1 exp(l1) in float32;
- digits over s_1024 = -log10 r, both errors floored at n δ_f².
References on the same matrices, in float64 with the same floor: s_11, and Chebyshev on the exact interval at degrees 11
and 36. Chebyshev 36 costs 10 products by Paterson-Stockmeyer (F23), so it is the cost-matched reference with the network's
information.

Two fresh sets, as step 1's Part D: 10,240 spectra of dimension 1000, and 2,048 at each training size. The dimension-1000
set's overall means, 1.93, 2.08, 2.16 and 1.96 (seeds 8000 to 8300), agree with the plateau medians in the logs (1.92,
2.09, 2.17 and 2.00).

### The hypotheses

1. **Holds for the quadratic arm** (head's read of the logs). All 4 runs are usable with 0 collapses, and take off at
   epochs 8, 14, 5 and 5, in the warm-up.
2. **Refuted as written, because the reference was wrong; the purpose (a pipeline check) holds.** See "The linear arm"
   below.
   - The linear arm ends 0.4 digits above Chebyshev 11, not within 0.1 of it.
   - It is within 0.03 to 0.08 digits of the true optimum of degree 11 (overall, both sets), the least-squares fit.
   - It is worse than s_1024 on 50 to 54% at dimension 1000, not on more than 90%.
3. **Holds, except "most at large κ".**
   - The objective is 1.9 to 2.2 digits over s_1024 at dimension 1000: 1.0 to 1.3 digits above Chebyshev 36 (+0.89) and
     2.6 to 2.8 above Chebyshev 11 (-0.65).
   - Worse than s_1024 on 1.7 to 1.9% of the matrices at dimension 1000, and 7.1 to 7.9% on the training sizes (Chebyshev
     36: 1.0% and 3.8%).
   - It beats the linear arm by 2.2 to 2.4 digits overall. The gap is largest at moderate κ (3.4 to 3.7 digits from 3e2
     to 1e3) and smallest at large κ (1.35 to 1.6 from 3e4 to 1e5), so "most at large κ" is refuted.
4. **Holds.** Every failure against s_1024 at dimension 1000 has κ below 1e3, on all four seeds. On the training sizes,
   all but 2 of 730 to 807 per seed are below 1e3 (one of 8200's is above κ = 1e5, one of 8300's from 1e3 to 1e4).
5. **Holds** (head's read of the logs). In the plateau the largest range is 2.3 to 3.6 decades. Ranges above 12 occur
   only in early epochs.

### By κ band (dimension 1000, 10,240 spectra)

Digits over s_1024 (mean), and the share of matrices worse than s_1024:

| κ band | matrices | s_11 | Chebyshev 11 | Chebyshev 36 | models (4 seeds) | models worse than s_1024 | Chebyshev 36 worse |
|---|---|---|---|---|---|---|---|
| below 1e2 | 107 | -10.0 | -5.7 | -0.25 | -4.6 to -4.1 | 100% | 35% |
| 1e2 to 3e2 | 208 | -5.8 | -3.1 | 0.90 | 0.11 to 0.50 | 28 to 39% | 21% |
| 3e2 to 1e3 | 734 | -3.3 | -1.4 | 1.25 | 2.25 to 2.60 | 0.3 to 0.7% | 2.7% |
| 1e3 to 1e4 | 5399 | -1.8 | -0.58 | 1.03 | 2.23 to 2.55 | 0 | 0 |
| 1e4 to 3e4 | 2563 | -1.2 | -0.35 | 0.69 | 1.77 to 1.98 | 0 | 0 |
| 3e4 to 1e5 | 1223 | -1.0 | -0.28 | 0.53 | 1.54 to 1.77 | 0 | 0 |
| above 1e5 | 6 | -0.93 | -0.23 | 0.47 | 1.39 to 1.65 | 0 | 0 |

- The training sizes give the same picture band by band; the means differ by less than 0.1 digit from κ = 3e2 up. The
  higher failure rate there (7.1 to 7.9%) comes from their larger share of small κ. By size: 16 to 18% at size 100, 13
  to 14% at 200, 5 to 6% at 500, 1.5 to 1.6% at 1000, and 0.05 to 0.15% at 2000.
- **Chebyshev-equivalent degree.** The degree at which Chebyshev on the exact interval reaches the model's error, as the
  median of up to 256 matrices per band:

  | κ band | below 1e2 | 1e2 to 3e2 | 3e2 to 1e3 | 1e3 to 1e4 | 1e4 to 3e4 | 3e4 to 1e5 | above 1e5 |
  |---|---|---|---|---|---|---|---|
  | degree | 18 to 21 | 31 to 33 | 48 to 52 | 61 to 68 | 74 to 83 | 84 to 98 | 89 to 108 |

  The models are above Chebyshev 36 from κ = 3e2 up and below it under 3e2.
- **Small κ, the same weakness as in step 1.** Over both sets, the median digits are:

  | κ | models | Chebyshev 11 | Chebyshev 36 |
  |---|---|---|---|
  | below 10 | -5.5 to -4.9 | -1.0 | at the floor |
  | 10 to 30 | about -5.3 | -5.8 | at the floor |
  | 30 to 1e2 | -4.9 to -4.2 | -6.8 | at the floor |

  So below κ = 10 the models are about 4 digits worse than Chebyshev 11.
- **Worse than s_11.** A few matrices are worse than s_11, all with κ below 5: 1 of 10,240 at dimension 1000 (the same
  matrix for every seed, κ = 1.8, 4.6 to 7.1 digits worse than s_11), and 1 to 6 of 10,240 on the training sizes. Such
  near-constant spectra are rare in training. This is well under the 1% collapse line.

### The dense check (Oleg's inference condition)

Setup:
- 14 dense SPD matrices of dimension 1000, 2 per κ band, with random eigenvectors.
- A is divided by 2 est, with est simulated as λmax u.
- The network reads the true extreme eigenvalues (Q22 is open).
- `apply_quadratic_dense(..., state_norm='exact', return_scale=True)` gives log A = q1 exp(l1) + log(2 est) I, which is
  compared with scipy `logm` in float64. logm agrees with Q diag(log λ) Q^T to 1e-14 to 3e-13.

Results:
- **The dense route equals the eigenvalue route** to 0.001 digits in float32 and 0.000 in float64, with 10 matrix products
  for every matrix. Float32 gives the same digits as float64 to 2 decimals, so the arithmetic is not the limit anywhere:
  the small-κ weakness is the polynomial's.
- **Relative Frobenius error** ‖log A_model − logm(A)‖_F / ‖logm(A)‖_F over the four models:

  | κ | relative error |
  |---|---|
  | below 1e3 | 8e-5 to 9e-4 |
  | 1e3 to 1e4 | 1e-3 to 7e-3 |
  | 1e4 to 3e4 | 1.4 to 1.9% |
  | 3e4 to 1.1e5 | 2.3 to 5.4% |

  This is the plain-language accuracy. At large κ, "1.5 digits over s_1024" still means a few percent, because s_1024
  itself is poor there.
- So everything in the computation can be formed from the matrices alone, except the network's input.

### The edge and the dense grid

**Edge.** 640 spectra of dimension 1000 mapped to κ = 3e5 and 1e6, as in step 1's Part F:
- Mapped to 3e5: mean 1.17 to 1.30 digits (Chebyshev 36: 0.35). Worse than s_1024 on 0 to 3 of 640, and each of these is
  also worse than s_11.
- Mapped to 1e6: mean 0.44 to 1.02 digits (Chebyshev 36: 0.29). Worse than s_1024 on 9, 42, 9 and 44 of 640, and worse than
  s_11 on 8, 8, 0 and 12 (up to 1.9%, above the collapse line's 1%). No error is non-finite.
- As in step 1, mapped dimension 1000 at κ = 1e6 is a pairing of size and κ that training never shows. Seed 8200 is clean
  there.

**Grid.** 512 spectra, X evaluated in float64 with the network's float32 coefficients, each set of points in its own
run:
- **Between the eigenvalues, nothing is hidden.** The largest error on the interval is at an eigenvalue for every band
  (ratio 1.00). The rms error on a geometric grid is 1.1 to 1.6 times the rms at the eigenvalues (Chebyshev 36: 1.6 to
  1.7), because the eigenvalues cluster near λmax.
- **Below λmin, down to λmin/2:**
  - from κ = 1e3 up, the largest error grows 1.5 to 4 times (Chebyshev 36: 1.2 to 1.9), and stays below Chebyshev 36's
    in absolute terms (0.5 to 1.9 against 1.2 to 4.2);
  - below κ = 1e3 it grows 1.3 to 19 times.
- **Above λmax, up to 1.25 λmax, the seeds differ widely.** Median ratio to the largest error at the eigenvalues:
  - 8200 and 8300: 0.1 to 12;
  - 8100: up to 660 at κ 1e2 to 3e2;
  - 8000: 50 to 1e10 in most bands;
  - Chebyshev 36 (for comparison): 1e11 to 1e13.

  Training never puts an eigenvalue above the input's largest, so nothing constrains X there. It matters for Q22: if the
  probe underestimates λmax, seed 8000 fails.

### The linear arm, and the true optimum of each degree

Head's logs: both runs are usable with 0 collapses, plateau medians -0.311 and -0.293 digits over s_1024, and worse than
s_11 on 0 of 640.

**The reference.** Hypothesis 2 took Chebyshev 11 as the linear arm's optimum, by analogy with step 1. But step 2's e_rec
is a sum of squares over the eigenvalues, so the best polynomial of degree d on a matrix is the **discrete least-squares
fit (LS d)** of log at its own eigenvalues, with equal weights. It is weighted by where the eigenvalues sit (mostly near
λmax), not the near-minimax Chebyshev interpolant (the head's reading, confirmed). `kappa_bands.py` now computes LS 11 and
LS 36 per matrix, in float64, in a Chebyshev basis, with the same floor. LS d uses the whole spectrum, so it bounds every
polynomial of degree d.

Dimension 1000, mean digits over s_1024:

| κ band | Chebyshev 11 | LS 11 | linear 6000 / 7000 | Chebyshev 36 | LS 36 | quadratic (4 seeds) |
|---|---|---|---|---|---|---|
| below 1e2 | -5.74 | -5.52 | -6.26 / -6.11 | -0.25 | -0.05 | -4.6 to -4.1 |
| 1e2 to 3e2 | -3.14 | -2.94 | -3.02 / -2.98 | 0.90 | 1.25 | 0.11 to 0.50 |
| 3e2 to 1e3 | -1.36 | -1.07 | -1.13 / -1.10 | 1.25 | 1.59 | 2.25 to 2.60 |
| 1e3 to 1e4 | -0.58 | -0.15 | -0.19 / -0.17 | 1.03 | 1.39 | 2.23 to 2.55 |
| 1e4 to 3e4 | -0.35 | 0.14 | 0.10 / 0.12 | 0.69 | 1.16 | 1.77 to 1.98 |
| 3e4 to 1e5 | -0.28 | 0.22 | 0.18 / 0.20 | 0.53 | 1.05 | 1.54 to 1.77 |
| all | -0.65 | -0.21 | -0.26 / -0.24 | 0.89 | 1.29 | 1.93 to 2.16 |

Worse than s_1024 at dimension 1000: LS 11 47.6%, linear 53.8% and 50.2%, LS 36 0.7%, quadratic 1.7 to 1.9%. On the
training sizes, the overall means are LS 11 -0.73, linear -0.81 and -0.77, LS 36 1.32, and quadratic 1.63 to 1.80.

- **The pipeline check passes. The linear arm reaches its optimum** within 0.02 to 0.08 digits in every band from κ = 1e2
  up, on both sets. Below κ = 1e2 it falls 0.5 to 0.75 digits short of LS 11, step 1's small-κ weakness once more. So the
  step 2 trainer, loss and evaluation work: where the answer is known, training finds it.
- **Chebyshev is not the optimum under this loss.** Chebyshev 11 is 0.2 to 0.5 digits below LS 11 from κ = 3e2 up, and
  Chebyshev 36 is 0.35 to 0.55 below LS 36. **LS 36 is the better cost-matched reference** for the quadratic arm: a
  polynomial of degree 36 costs 10 products by PS, though LS 36 needs the whole spectrum to fit.
- **The quadratic arm against LS 36:**
  - above it by 0.6 to 0.9 digits overall;
  - above it from κ = 3e2 up, by 0.4 to 1.2 digits;
  - below it under 3e2: by 0.75 to 1.1 digits from 1e2 to 3e2, and by about 4 below 1e2;
  - LS 36 has fewer failures against s_1024 (0.7% against 1.7 to 1.9%).
- **A caveat on the Chebyshev-equivalent degrees.** They measure against Chebyshev interpolation, which this loss does
  not favour: the linear arm, of degree 11, scores as Chebyshev 11 to 13 below κ = 1e3 and 16 to 27 above. So the
  quadratic arm's 62 to 108 above κ = 1e3 overstate its degree in the least-squares sense, by a factor of roughly 1.5 to
  2.5 if the linear arm's ratio carries over (not measured).

### Not yet measured

- The network fed the probe's estimates instead of the true extremes (Q22).
- Inverse scaling and squaring, and the timing, are in `step2_baselines.md`.
