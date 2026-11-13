# Step 2 on the realistic mix: its κ distribution against the network's width (arms K, W, WK)

Code (autospec-2-0-log-function-3d), 12 November. Written before the launch.

## Why

Every arm trained on the realistic mix (A, B, C2, Q, R; `step2_realistic_training.md`, `step2_feature_inputs.md`) is
worse than s2_first with the interval input:
- on T94's realistic matrices, B is 1.59 times s2int's error (median per matrix);
- on the built set, B is 1.8 to 2.0 times s2_first's error from κ = 1e2 up.
Two candidate causes, both measured before this run.

**1. The mix's κ distribution.** `realistic_spectra.py` draws a target κ log-uniform in [1e1, 1e6], and κ ends at or
below it. Share of spectra by κ (400 per size):

| size | source | below 1e2 | 1e2 to 1e3 | 1e3 to 1e4 | 1e4 to 1e5 | above 1e5 |
|---|---|---|---|---|---|---|
| 100 | realistic | 34% | 26% | 20% | 14% | 5% |
| 100 | generator | 12% | 50% | 38% | 0% | 0% |
| 500 | realistic | 28% | 24% | 18% | 20% | 9% |
| 500 | generator | 2% | 31% | 56% | 10% | 0% |
| 2000 | realistic | 26% | 20% | 23% | 20% | 11% |
| 2000 | generator | 0% | 1% | 12% | 53% | 35% |

- Below κ = 1e2, no step 2 model beats s_1024 (100% fail in every arm), so those spectra give a positive log r and the
  quadratic penalty.
- At the last epoch, B's training set has 21% of spectra worse than s_1024 and a mean penalty of 4.1. s2_first's has
  7.5% and 1.6 (seed 8000).
- So the mix may spend the network's effort on spectra it cannot fit, at the cost of the rest. This fits B being better
  than s2_first below κ = 1e2 (1.9e-4 against 2.4e-4) and worse above.

**2. Capacity.**
- The coefficient blocks are 11 wide: `relu_mlp_norm` ignores `hid_dim`, found 5 November.
- But in step 1, width 64 did not help (`step1_small_kappa.md`, arm 2). So this is the weaker suspect.

## What is new (new files only)

- `src/utils/realistic_spectra_matched.py`: the same realistic shapes, with the generator's κ distribution at each size.
  - κ is drawn from 21 stored quantiles of log10 κ of `generate_linsolve`, measured on 2,000 spectra per size.
  - It is then set exactly: a ridge when the shape's κ is above the target, a power λ^p when below.
  - Checked (400 per size, sizes 100, 500, 2000): the 5%, 25%, 50%, 75% and 95% quantiles of log10 κ are within 0.15
    of the generator's, except the 5% quantile at size 500 (1.79 against 2.14, where the lowest bin is wide). λ5/λmax
    still spreads from about 0 to 0.86, so the isolated tops are kept.
  - It does not call `generate_linsolve`, whose module-level generator would change the run's training spectra.
- `src/train_logm_step2k.py`: `train_logm_step2r.py` imported unchanged, plus `--kappa_match`. With it,
  `generate_realistic` becomes the matched version and the run folder gains `_kmatch`.
- `src/scripts/train_logm_step2k.sh` and `phase1_logm/slurm/step2k.sbatch`:
  - as step2r, with HID_DIM and KAPPA_MATCH, and the interval input by default;
  - HID_DIM other than 16 selects `relu_mlp_norm_hid`, the block that uses it.

**Arms.** All use the realistic share 0.5, the interval input (B's), T = 10, w = 0.3, 1300 epochs, seeds 8000 and 8100.

| arm | width | realistic κ | compares with | paired? |
|---|---|---|---|---|
| K | 11 (relu_mlp_norm) | generator's | B | yes: same starting network, same generator subset, same batch order; only the realistic half differs |
| W | 64 (relu_mlp_norm_hid) | as B | B | no (another network) |
| WK | 64 | generator's | K | no |

Unchanged: the test set and the usability rule (the generator's spectra), and the evaluation
(`phase1_logm/tools/step2/step2k_eval.py`: the built set and T94's 25 matrices, against s2_first, s2int and B).

## Hypotheses (before the launch)

1. **Training.** All 6 runs are usable and take off.
   - K's training set has 7 to 12% of spectra worse than s_1024 at the last epoch (B: 21%; s2_first: 7.5%).
   - K's held-out score on the generator's spectra is 1.7 or more on both seeds (B: 1.64 and 1.28; s2_first: 1.92 and
     2.09).
2. **K against B, built set:** K is within 1.3 times of s2_first's error in every band from κ = 1e2 up (B: 1.8 to 2.0
   times).
3. **K against B, T94's matrices:**
   - no divergence at κ ≤ 1e5;
   - median per-matrix K / B of 0.8 or less over the matrices at κ ≤ 1e4;
   - K / s2int between 0.8 and 1.2 there: training on realistic shapes then matches, but may not beat, the post-hoc
     interval input.
   - At κ = 1e5 and 1e6, K may be worse than B on the families of size 784 to 1000. The generator, and so K's realistic
     half, reaches κ = 1e5 only at size 1000, and 1e6 only at 2000.
4. **Width (W against B, WK against K):** no gain. The median per-matrix ratio is between 0.8 and 1.2 on T94's matrices,
   and the band ratios are between 0.8 and 1.2 on the built set. A ratio below 0.8 would mean capacity matters on the mix,
   unlike in step 1.

**Reading.**
- If K recovers and W does not: the mix's κ distribution was the cause. The fix is to draw realistic shapes at the
  generator's condition numbers.
- If neither recovers: the cause is elsewhere, for instance the shapes themselves, or the share 0.5.

## Smoke test (local, full training size, 1 epoch, seed 8000)

- B (rerun through the new trainer), K and W all run. The training set is (200, 500, 2003).
- **B and K are paired.** Their generator subsets are identical (the same per-size κ lines), and so is their held-out
  score at epoch 0 (−10.80, the same starting network). Their training losses differ through the realistic half:
  penalty 228 for B, 187 for K.
- **W is 64 wide** (Linear 11 → 64 → 13). It starts at −11.20.
- `step2k_eval.py` runs end to end on these models, and on B it reads the last-epoch training figures measured by hand
  (21.1% and 4.12).
- **Earlier smoke tests never exercised the realistic generator.** They ran at 5,000 spectra per size, which keeps one
  batch per size, and round(0.5 × 1) = 0. The full runs did use it: A differs from s2_first, and B's training set has
  21% of spectra worse than s_1024.

## Launch (Thomas)

1. Commit and push the new files: `src/utils/realistic_spectra_matched.py`, `src/train_logm_step2k.py`,
   `src/scripts/train_logm_step2k.sh`, `phase1_logm/slurm/step2k.sbatch` and `phase1_logm/tools/step2/step2k_eval.py`.
   Also, if you wish, this file and the session files. No job is running, so the pull is safe.
2. On the cluster: `git pull`, then submit. K goes first: it is paired with B and is the main test.
   ```bash
   cd ~/autospec_project/AutoSpec_2.0_log_function
   for S in 8000 8100; do
     sbatch --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=$S,KAPPA_MATCH=1 phase1_logm/slurm/step2k.sbatch
   done
   for S in 8000 8100; do
     sbatch --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=$S,HID_DIM=64,KAPPA_MATCH=1 phase1_logm/slurm/step2k.sbatch
     sbatch --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=$S,HID_DIM=64 phase1_logm/slurm/step2k.sbatch
   done
   ```
3. Check, about 15 minutes after the first job starts:
   ```bash
   tail -n 5 "$(find checkpoints/randnla/logm_step2 -path '*real_0.5_in_interval_kmatch/*' -path '*seed_8000*' -name stdout.log)"
   ```
   Expected: an epoch 0 objective of about −10, rising after.

## Copy (when all 6 have finished)

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
OUT=~/autospec_project/step2k_copy; rm -rf $OUT
for ARM in "K relu_mlp_norm_hid_16 real_0.5_in_interval_kmatch" "W relu_mlp_norm_hid_hid_64 real_0.5_in_interval" \
           "WK relu_mlp_norm_hid_hid_64 real_0.5_in_interval_kmatch"; do
  set -- $ARM; mkdir -p $OUT/s2k_$1
  for D in $(find checkpoints/randnla/logm_step2/quadratic_T10_exact_input_log/$2 -path "*/$3/*" -name plateau_model.pth -printf '%h\n'); do
    STEM=step2k_$1_$(basename $D)
    cp $D/plateau_model.pth $OUT/s2k_$1/${STEM}_plateau_model.pth
    cp $D/stdout.log $OUT/s2k_$1/${STEM}_stdout.log
    echo "${STEM}_plateau_model.pth $D/plateau_model.pth" >> $OUT/s2k_$1/index.txt
  done
done
find $OUT -name '*.pth' | wc -l
```
Expected: `6`. Locally: `scp -r "revol-24@gpu-gw.enst.fr:~/autospec_project/step2k_copy/*" job_summary/2026-11-12/`.

## Results, 13 November

- **Jobs:** 1103432 to 1103437, all usable, none collapsed. Models in `job_summary/2026-11-12/s2k_K`, `s2k_W`, `s2k_WK`.
- **Tables:** `job_summary/2026-11-12/step2k_eval.md`.
- **Check:** s2 and s2int reproduce T94's errors per seed.

### Training

| arm | held-out, digits over s_1024 (8000 / 8100) | training spectra worse than s_1024, last epoch | training penalty |
|---|---|---|---|
| B | 1.64 / 1.28 | 21.1 / 20.3% | 4.12 / 3.96 |
| K | 1.83 / 1.94 | 6.3 / 7.1% | 1.40 / 1.48 |
| W | 1.80 / 1.99 | 19.0 / 19.2% | 4.11 / 4.30 |
| WK | **2.12 / 2.77** | 6.4 / 6.5% | 1.32 / 1.36 |
| s2_first | 1.92 / 2.09 | 7.5% (8000) | 1.64 (8000) |

### T94's 25 realistic matrices

- **Divergences:** none in any arm (0 of 50 each).
- **Median error over the 5 families, per κ:**

| κ | s2int (method 1) | B | K | W | WK |
|---|---|---|---|---|---|
| 1e2 | 2.0e-4 | 2.3e-4 | 3.5e-5 | 8.1e-5 | 6.2e-5 |
| 1e3 | 2.6e-3 | 4.1e-3 | 1.7e-3 | 1.7e-3 | **4.6e-4** |
| 1e4 | 1.9e-2 | 2.0e-2 | 2.3e-2 | 1.6e-2 | **1.1e-2** |
| 1e5 | 6.2e-2 | 6.5e-2 | 5.6e-2 | 5.4e-2 | **3.8e-2** |
| 1e6 | 0.12 | 0.16 | 0.14 | 0.13 | 0.11 |

- **Median per-matrix ratio** (range; matrices with the ratio below 1):

| pair | κ ≤ 1e4 (15 matrices) | κ 1e5 and 1e6 (10) |
|---|---|---|
| K / B | 0.39 (0.12 to 1.11; 14 below 1) | 0.87 (0.68 to 0.95; 10) |
| K / s2int | 0.67 (0.13 to 1.40; 14) | 1.10 (0.58 to 2.20; 4) |
| W / B | 0.48 (0.28 to 0.76; 15) | 0.86 (0.70 to 0.95; 10) |
| WK / K | 0.47 (0.27 to 5.42; 13) | 0.70 (0.58 to 0.85; 10) |
| **WK / s2int** | **0.31 (0.13 to 0.77; 15)** | 0.90 (0.41 to 1.51; 6) |

### Built set: median error per band (median over seeds)

| κ band | s2 | B | K | W | WK | WK / s2 | Chebyshev products for WK's error |
|---|---|---|---|---|---|---|---|
| below 1e2 | 2.4e-4 | 1.9e-4 | 2.2e-4 | 2.0e-4 | 1.8e-4 | 0.74 | 8 |
| 1e2 to 3e2 | 3.3e-4 | 5.8e-4 | 4.1e-4 | 3.5e-4 | 3.3e-4 | 1.01 | 10 |
| 3e2 to 1e3 | 7.9e-4 | 1.5e-3 | 8.4e-4 | 7.7e-4 | 5.2e-4 | 0.66 | 14 |
| 1e3 to 1e4 | 5.4e-3 | 1.1e-2 | 6.0e-3 | 5.7e-3 | 3.1e-3 | 0.56 | 16 |
| 1e4 to 3e4 | 1.8e-2 | 3.5e-2 | 2.2e-2 | 2.3e-2 | 1.2e-2 | 0.68 | 18 |
| 3e4 to 1e5 | 3.0e-2 | 5.7e-2 | 4.1e-2 | 4.2e-2 | 2.5e-2 | 0.83 | 18 |
| above 1e5 (6) | 4.2e-2 | 8.1e-2 | 6.1e-2 | 6.2e-2 | 4.3e-2 | 1.02 | 18 |

Worse than s_1024 overall: K 1.8 / 1.8%, W 1.8 / 1.8%, WK 1.8 / 1.7%, B 1.9 / 2.1%, s2 1.8%. Below κ = 1e2, every arm is
still worse than s_1024 on every matrix.

### Hypotheses

1. **Training: holds.**
   - All 6 runs are usable.
   - K's training spectra worse than s_1024 fall to 6.3 and 7.1%. That is just under the predicted 7 to 12%, and level
     with s2_first's 7.5%.
   - K's held-out score is 1.83 and 1.94 (line 1.7).
2. **K within 1.3 times of s2_first from κ = 1e2 up: holds to κ = 3e4** (1.06 to 1.26). Above, it is 1.38 (3e4 to
   1e5) and 1.45 (the 6 matrices above 1e5).
3. **K against B on T94's matrices: holds, and beyond the prediction.**
   - No divergence.
   - K / B is 0.39 at κ ≤ 1e4 (line 0.8).
   - K / s2int is 0.67 there: K beats method 1 instead of matching it (the predicted range was 0.8 to 1.2).
   - The caveat at κ = 1e5 and 1e6 did not materialise: K / B is 0.87 there, below 1 on all 10 matrices.
4. **Width gives no gain: refuted.**
   - W / B is 0.48 on T94's matrices at κ ≤ 1e4, and 0.50 to 0.77 by band on the built set from 1e2 up.
   - WK / K is 0.47 and 0.51 to 0.83.
   - Unlike in step 1, the 11-wide coefficient network was a limit for step 2 on the mix.

### Reading

- **Both suspected causes were real, and their fixes add up:**
  - Matching the mix's κ distribution removes the excess of unfittable spectra: training failures go from 21% to 6.5%.
    Alone, it gains about 2.5 times on the realistic matrices at κ ≤ 1e4.
  - Widening the coefficient network to 64 gains about 2 times, on either mix.
- **WK (wide, κ-matched) is the best step 2 model so far, on both test sets:**
  - on T94's realistic matrices it is 3.2 times more accurate than method 1 (s2int) at κ ≤ 1e4, better on all 15
    matrices, with no divergence;
  - on the built set it is 1.2 to 1.8 times more accurate than s2_first from κ = 3e2 to 1e5, and level elsewhere;
  - Chebyshev with the true extremes needs 16 to 18 products for its 10-product accuracy from κ = 1e3 up.
- **Caveat on selection:** T94's matrices served as the test set for every mix arm, and WK was not chosen on them; it
  was hypothesis-driven. Its lead holds on every matrix up to κ = 1e4. A fresh held-out family would still be the clean
  confirmation before WK replaces method 1 in a talk.
- **Next: the richer inputs on WK's configuration.**
  - Moments, quantiles and Ritz values all trained normally (every run usable). On the old mix with the 11-wide network,
    none was more accurate on the realistic matrices than the interval input with the same training (C2 / A 1.07, Q / B
    1.32, R / B 1.68).
  - They do help on built spectra: C1 is up to 1.7 times better than s2_first, and Q is 1.2 to 1.5 times better than B
    from κ = 1e3 up.
  - Since the old mix and width held every arm back, they are worth retrying on WK's configuration. P (per-step Ritz
    values) is still running on the old mix.
