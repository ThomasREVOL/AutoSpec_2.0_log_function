# Step 2 with spectral feature inputs: log-spectrum quantiles and Lanczos Ritz values (arms Q and R)

Code (autospec-2-0-log-function-3d), 11 November evening. Written before the launch. These are the two input methods
kept for later in CONTEXT.md, run overnight at Thomas's request so the GPUs stay busy.

## Why

Arms A and B (`step2_realistic_training.md`) showed that the 4 extra extremes of the usual input do not help: after
training on realistic shapes, the interval input (B) is 1.56 times more accurate than the 5 + 5 input (A) on T94's
matrices. But the extra extremes say little about the bulk, which is where realistic matrices differ from the
generator's (an isolated top, and most eigenvalues near λmin). AutoSpec's point is to use more than λmin and λmax. So
the question is whether information that does describe the bulk helps. C1 and C2 (moments) ask it with moments; Q and R
ask it with two other summaries.

## What is new (new files only; nothing used by the running C1 and C2 jobs changes)

- `src/model/logm_features.py`: two subclasses of `MomentBackbone` (logm_moments.py). Only the K extra numbers the
  network reads change:
  - **Q, quantiles:** log λ at the levels (j + 1/2)/K, j = 0 to K−1, over the real eigenvalues (padding excluded).
    At inference: a spectral density estimate (stochastic Lanczos quadrature or the kernel polynomial method),
    matrix-vector products only.
  - **R, Ritz values:** log of the K Ritz values of K Lanczos steps from a Gaussian start vector. At inference this is
    exactly K matrix-vector products with A. In training, a fresh start vector per spectrum, from the model's own
    generator; in evaluation, a fixed one.
  - Checked: the quantiles of a padded spectrum with its mask equal the unpadded ones exactly; the Ritz values span the
    spectrum (8 values from 0.97 to 0.0035 on a log-uniform spectrum from 1 to 1e-4); evaluation is deterministic.
- `src/train_logm_step2f.py`: `train_logm_step2r.py` imported unchanged, with one more option `--features quantiles |
  ritz`. The run folder's segment is `_quantiles8` or `_ritz8`, so these runs do not share folders with C1 and C2.
- `src/scripts/train_logm_step2f.sh` and `phase1_logm/slurm/step2f.sbatch`: as step2r, with FEATURES, MOMENTS = 8 and
  INPUT_MODE = interval by default.
- Smoke test (local, 2 epochs, 5,000 spectra per size): both start and learn. Held-out −6.3 (Q) and −10.0 (R) digits over
  s_1024 at epoch 0, then −1.11 and −1.26 at epoch 1. No error.
- Evaluation: `phase1_logm/tools/step2/step2r_eval.py` knows the arms Q and R.

**Configuration:**
- As arm B: realistic share 0.5, interval input, T = 10, w = 0.3, 1300 epochs, seeds 8000 and 8100.
- Plus K = 8 features. 8 so that the quantiles have a resolution of 1/8 of the spectrum.
- Pairing: each arm compares with B, but is not paired with it. The wider network consumes torch's random stream
  differently, as for C1 and C2.

## Hypotheses (before the launch)

1. **Training.** All 4 runs are usable and take off. The held-out score on the generator's spectra is within 0.3 digits of
   B's (1.28 and 1.64).
2. **No divergence** on T94's 25 matrices at κ ≤ 1e5, as for B.
3. **Q and R against B on T94's 25 matrices:** the median per-matrix error ratio is 0.67 to 1, that is, at most 1.5 times
   better. That is the scale of what the whole spectrum buys at a fixed degree: the least-squares optimum beats
   Chebyshev by 0.35 to 0.55 digits, about 1.5 times in error. A larger gain would mean the features do more than shape a
   fixed-degree fit. A ratio above 1 would repeat A's lesson: the network cannot use the information it is given.
   - The prior from A and B is against any gain. This run tests whether that came from the input (extremes say little
     about the bulk) or from the network.
4. **Q against R:** Q is at least as accurate as R on the realistic matrices. The quantiles describe the bulk, where
   these matrices differ from the generator's; 8 Ritz values resolve the top (including an isolated one) and the bottom
   but see the bulk only coarsely.
5. **Built set:** Q and R are within 1.2 times of B in every band. On the generator's smooth spectra, λmin and λmax
   already fix the shape.

## Launch (Thomas)

1. Commit and push the new files: `src/model/logm_features.py`, `src/train_logm_step2f.py`,
   `src/scripts/train_logm_step2f.sh`, `phase1_logm/slurm/step2f.sbatch`. Also, if you wish, this file,
   `phase1_logm/tools/step2/step2r_eval.py` and the session files.
2. On the cluster, check before pulling that nothing the running jobs use changes:
   ```bash
   cd ~/autospec_project/AutoSpec_2.0_log_function
   git fetch
   git diff --stat HEAD origin/main
   ```
   - The list must not contain `src/train_logm_step2r.py`, `src/model/logm_moments.py`, `src/model/logm_model.py`,
     `src/utils/`, `src/scripts/train_logm_step2r.sh` or `phase1_logm/tools/report_backbones.py`. Their job script
     calls report_backbones at the end.
   - Then `git pull`. Running Python processes have already loaded their code, and a pull that only adds files does not
     touch them.
3. Submit (they wait for free slots: the queue allows 4 of your jobs at once):
   ```bash
   for S in 8000 8100; do
     sbatch --time=24:00:00 --export=ALL,STEP2_SEED=$S,FEATURES=quantiles phase1_logm/slurm/step2f.sbatch
     sbatch --time=24:00:00 --export=ALL,STEP2_SEED=$S,FEATURES=ritz phase1_logm/slurm/step2f.sbatch
   done
   ```
4. Optional check, about 15 minutes after the first one starts:
   ```bash
   tail -n 5 "$(find checkpoints/randnla/logm_step2 -path '*real_0.5_in_interval_quantiles8/*' -path '*seed_8000*' -name stdout.log)"
   ```
   Expected: "Training set: (200, 500, 2003)", then an epoch 0 objective of about −6 to −10, rising after.

The copy commands for the morning are in `sessions/tasks/2026-11-11_step2r_copy.md`, which now covers the arms Q and R
too.

## Results, 12 November

- **Jobs:** 1101926 to 1101929, all 4 seeds. Tables: `job_summary/2026-11-12/step2r_eval.md`, with all arms.

### Training

| run | plateau median, digits over s_1024 | take-off epoch | plateau range, max | evaluations above τ = 12 | largest training penalty |
|---|---|---|---|---|---|
| Q, seed 8000 | 1.58 | 5 | 3.5 | 5 (the last at epoch 33) | 906 (epoch 34) |
| Q, seed 8100 | 1.58 | 8 | 2.6 | 6 (the last at epoch 50) | 360 (epoch 17) |
| R, seed 8000 | 1.19 | 6 | 3.4 | 18 (the last at epoch 27) | 1.3e3 (epoch 3) |
| R, seed 8100 | 1.29 | 11 | 3.0 | 14 (the last at epoch 17) | 600 (epoch 7) |
| B, 8000 / 8100 | 1.64 / 1.28 | 14 / 8 | 4.1 / 3.8 | | |

All usable, none collapsed.

### T94's 25 realistic matrices

| | divergences, κ ≤ 1e5 | κ = 1e6 | median error, κ = 1e2 / 1e3 / 1e4 / 1e5 / 1e6 |
|---|---|---|---|
| s2int | 0 of 40 | 0 of 10 | 2.0e-4 / 2.6e-3 / 1.9e-2 / 6.2e-2 / 0.12 |
| B | 0 of 40 | 0 of 10 | 2.3e-4 / 4.1e-3 / 2.0e-2 / 6.5e-2 / 0.16 |
| Q | 0 of 40 | 1 of 10 | 1.8e-4 / 5.9e-3 / 3.4e-2 / 6.5e-2 / 0.15 |
| R | 0 of 40 | 0 of 10 | 1.3e-4 / 8.8e-3 / 3.6e-2 / 8.1e-2 / 0.18 |

The divergence of Q is seed 8100 on mnist_cov at κ = 1e6.

Per matrix at κ ≤ 1e5 (20 matrices):
- Q / B: median 1.32 (0.66 to 3.41); above 1 on 14.
- R / B: median 1.68 (0.37 to 4.89); above 1 on 14.

### Built set: median error per band (median over seeds)

| κ band | B | Q | Q / B | R | R / B |
|---|---|---|---|---|---|
| below 1e2 | 1.9e-4 | 4.7e-4 | 2.5 | 3.0e-4 | 1.6 |
| 1e2 to 3e2 | 5.8e-4 | 5.9e-4 | 1.0 | 9.2e-4 | 1.6 |
| 3e2 to 1e3 | 1.5e-3 | 1.7e-3 | 1.1 | 3.6e-3 | 2.4 |
| 1e3 to 1e4 | 1.1e-2 | 9.4e-3 | 0.85 | 1.5e-2 | 1.4 |
| 1e4 to 3e4 | 3.5e-2 | 2.6e-2 | 0.74 | 3.3e-2 | 0.94 |
| 3e4 to 1e5 | 5.7e-2 | 3.9e-2 | 0.68 | 4.8e-2 | 0.84 |

### Hypotheses

1. **Training (within 0.3 digits of B): holds for Q; for R, on one seed of two.**
   - Q scores 1.58 and 1.58, against B's 1.64 and 1.28.
   - R scores 1.19 and 1.29. Seed 8100 is level with B's, seed 8000 is 0.45 below. The runs are not paired.
2. **No divergence at κ ≤ 1e5: holds.** Q has 1 divergence at κ = 1e6.
3. **Q and R against B on the realistic matrices (0.67 to 1): refuted, both worse.** Q / B is 1.32 and R / B is 1.68.
   This repeats A's lesson: on the realistic mix, the network does not turn the extra information into accuracy.
4. **Q at least as accurate as R: holds.**
5. **Built set (within 1.2 times of B in every band):**
   - Q: refuted below κ = 1e2 (2.5 times worse). Within 1.2 from 1e2 to 1e3, and 1.2 to 1.5 times *better* from 1e3 up.
   - R: refuted. It is 1.4 to 2.4 times worse below κ = 1e4, and 0.84 to 0.94 times B's error above.

### Reading

- **Neither the quantiles nor the Ritz values help on the realistic matrices.** Both arms are trained on the realistic
  mix, like A, B and C2, and every one of these is worse there than s2_first with the interval input.
- **The only gains are on the generator's spectra:** Q from κ = 1e3 up (against B), and C1's moments (against
  s2_first, `step2_realistic_training.md`).
- **So the limit is the realistic training mix with this network, not the inputs.** It is also possible that the extra
  inputs would need a wider network to be used.
- **Next test:** `step2_mix_and_width.md`. It separates the mix's κ distribution from the network's width. The
  coefficient blocks are 11 wide, not 16: `relu_mlp_norm` ignores `hid_dim`.
