# Step 2: WK's reliability (seeds 8200 and 8300) and WK at 20 steps

Code (autospec-2-0-log-function-fb), 15 November evening, at Thomas's request. Written before the launch.

## Why

- **WK** is the best step 2 model: 64-wide coefficient network, realistic mix with the generator's κ distribution,
  interval input; `step2_mix_and_width.md`, `step2_heldout_wk.md`.
  - On realistic matrices up to κ = 1e4 it is about 3 times more accurate than method 1, on T94 and on fresh held-out
    families.
  - It rests on 2 seeds, with held-out scores 2.12 and 2.77.
- **Two more seeds** measure its reliability (usable runs out of runs trained) and the spread of its quality, which a talk
  needs; CONTEXT's usability rule asks for both, reported separately.
- **WK at T = 20** gives the best model's curve of accuracy against cost on realistic matrices. On the old setup, T = 20
  cut the built-set error 4 to 9 times, while Chebyshev with the true extremes kept up (its products per learned
  product fell from 1.6 to 1.8 at T = 10 to 1.0 to 1.3 at T = 20; `step2_depth_and_penalty.md`).

## Runs

No new code. All on WK's configuration (`phase1_logm/slurm/step2k.sbatch` with HID_DIM=64, KAPPA_MATCH=1, the interval
input by default, realistic share 0.5, w = 0.3, 1300 epochs).

| runs | seeds | steps T | compared with |
|---|---|---|---|
| WK, more seeds | 8200, 8300 | 10 | WK seeds 8000, 8100 |
| WK20 | 8000, 8100 | 20 | WK (T = 10), same seeds; not paired, since the network has twice as many step blocks |

## Hypotheses (before the launch)

**More seeds:**
1. Both runs are usable and take off, so WK's reliability is 4 of 4.
2. Their held-out scores lie between 1.9 and 2.9 (seeds 8000 and 8100: 2.12 and 2.77).
3. On T94's matrices and the held-out families at κ ≤ 1e4, each new seed alone has a median per-matrix ratio to method 1
   (s2int) below 0.5, and the 4-seed median lies between 0.25 and 0.45 (2 seeds: 0.31 on T94, 0.36 held-out).
4. No divergence on either realistic test set.
5. On the built set, each new seed is within 1.3 times of WK's 2-seed band medians from κ = 3e2 up.

**WK20:**
1. Both runs are usable and take off.
2. Built set, from κ = 1e3 up: WK20 / WK between 0.1 and 0.3, as on the old setup (T20 / T10 0.11 to 0.25).
3. Realistic matrices at κ ≤ 1e4 (T94 and held-out): median per-matrix WK20 / WK between 0.2 and 0.5. The gain is
   smaller than on built spectra, because the realistic shapes are harder for a polynomial in λ.
4. Chebyshev keeps up: from κ = 1e3 up on realistic matrices, Chebyshev-PS needs 1.0 to 1.5 times WK20's 20 products to
   match it (WK at T = 10: 1.6 to 2.0).
5. No divergence at κ ≤ 1e5.

**Evaluation (to be written before the copy):** a wrapper of `step2r_eval.py` like `step2w_eval.py`, with arm names
that separate the seeds and the depths (WK and WK20), on the built set, T94 and the held-out families, with the
Chebyshev-PS and ISS-NS products.

## Launch (Thomas)

The cluster already has every file these runs use (commit 349faa8), so no `git pull` is needed.

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
S1=$(sbatch --parsable --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=8200,HID_DIM=64,KAPPA_MATCH=1 phase1_logm/slurm/step2k.sbatch)
S2=$(sbatch --parsable --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=8300,HID_DIM=64,KAPPA_MATCH=1 phase1_logm/slurm/step2k.sbatch)
for S in 8000 8100; do
  sbatch --time=24:00:00 --partition=3090,P100 --dependency=afterany:$S1:$S2 --export=ALL,STEP2_SEED=$S,HID_DIM=64,KAPPA_MATCH=1,STEP2_T=20 phase1_logm/slurm/step2k.sbatch
done
echo WK seeds: $S1 $S2
squeue -u revol-24 -o "%.10i %.2t %.10M %.12P %.30R"
```

- The two WK20 jobs wait for the two seed jobs, so at most 2 of these run at once.
- If P seed 8100 (1105532) is still running and only 2 GPUs are free, the seed jobs share the queue with it.
- Expected durations: about 4 to 6 hours per T = 10 run, and 8 to 12 hours per T = 20 run.

Check, about 15 minutes after the first jobs start:

```bash
tail -n 5 "$(find checkpoints/randnla/logm_step2/quadratic_T10_exact_input_log/relu_mlp_norm_hid_hid_64 -path '*real_0.5_in_interval_kmatch/*' -path '*seed_8200*' -name stdout.log)"
```

Expected: the "Training set" line, then an epoch 0 objective around −4 to −12, rising after.

## Copy (when the 4 runs have finished)

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
OUT=~/autospec_project/step2s_copy; rm -rf $OUT
for ARM in "WKs quadratic_T10_exact_input_log 8200 8300" "WK20 quadratic_T20_exact_input_log 8000 8100"; do
  set -- $ARM; mkdir -p $OUT/s2s_$1
  for S in $3 $4; do
    D=$(find checkpoints/randnla/logm_step2/$2/relu_mlp_norm_hid_hid_64 -path "*/real_0.5_in_interval_kmatch/*" -path "*/seed_$S/*" -name plateau_model.pth -printf '%h\n' | head -1)
    [ -z "$D" ] && { echo "missing: $1 seed $S"; continue; }
    STEM=step2s_$1_seed_$S
    cp $D/plateau_model.pth $OUT/s2s_$1/${STEM}_plateau_model.pth
    cp $D/stdout.log $OUT/s2s_$1/${STEM}_stdout.log
    echo "${STEM}_plateau_model.pth $D/plateau_model.pth" >> $OUT/s2s_$1/index.txt
  done
done
find $OUT -name '*.pth' | wc -l
```

Expected: `4`. Then, locally:

```powershell
scp -r "revol-24@gpu-gw.enst.fr:~/autospec_project/step2s_copy/*" job_summary/2026-11-16/
```

## Results (16 November, Code)

- **Models:** `job_summary/2026-11-16/s2s_WKs` and `s2s_WK20`. Tables: `job_summary/2026-11-16/step2s_eval.md`, from
  `phase1_logm/tools/step2/step2s_eval.py`: the built set, T94's 25 matrices and the 13 held-out matrices, with the
  Chebyshev-PS and ISS-NS products.
- **Training:** all 4 runs are usable, with no collapse in the plateau, and all took off.
  - Held-out scores: WK seed 8200 2.12 and seed 8300 3.02 (seeds 8000 and 8100: 2.12 and 2.77); WK20 seed 8000 2.73
    and seed 8100 3.63.
  - Both WK20 logs have a block of NUL bytes near epochs 755 to 761, a storage glitch. The lines after it, including
    the plateau verdict, are intact.

### WK's 4 seeds

Median per-matrix ratio of each seed's error to method 1 (s2int); on the built set, each seed's band-median error over
the median of seeds 8000 and 8100.

| | seed 8000 | seed 8100 | seed 8200 | seed 8300 | 4-seed arm median |
|---|---|---|---|---|---|
| T94, κ ≤ 1e4 | 0.42 | 0.22 | 0.46 | 0.25 | 0.33 |
| held-out, κ ≤ 1e4 | 0.46 | 0.27 | 0.49 | 0.25 | 0.37 |
| T94, κ = 1e5 and 1e6 | 0.98 | 0.82 | 1.15 | 0.60 | 0.88 |
| built, κ = 1e3 to 1e4 (against the 2-seed median) | 1.42 | 0.58 | 1.42 | 0.40 | |

- **Reliable.** No divergence on any realistic matrix: 0 of 100 model-matrix pairs on T94, 0 of 52 held-out.
  - Every seed beats method 1 on all 15 T94 matrices at κ ≤ 1e4.
  - Held-out at κ ≤ 1e4, every seed beats it on all 9 matrices except seed 8100 (8 of 9).
- **The quality varies between seeds,** 2 to 3.5 times.
  - Seeds 8000 and 8200 have held-out scores of 2.12 and 2.12. Seeds 8100 and 8300 have 2.77 and 3.02.
  - On the built set at κ = 1e3 to 1e4, the better pair is 2.4 to 3.5 times more accurate than the other; on realistic
    matrices, about 2 times.
  - With 4 seeds, two groups cannot be told from a continuous spread.
- **The 2-seed numbers used so far stand.** WK / method 1 with 4 seeds is 0.33 on T94 and 0.37 held-out, against 0.31
  and 0.36 with 2 seeds.

### WK20 (20 steps) against WK (10 steps)

| | T94 | held-out |
|---|---|---|
| WK20 / WK, arm medians, κ ≤ 1e4 | 0.54 (12 of 15 below 1) | 0.51 (8 of 9) |
| same seeds (8000; 8100), κ ≤ 1e4 | 0.61; 0.54 | 0.52; 0.72 |
| WK20 / WK, arm medians, κ = 1e5 and 1e6 | 0.55 (10 of 10) | 0.60 (4 of 4) |
| WK20 / method 1, κ ≤ 1e4 | 0.19 (15 of 15) | 0.18 (9 of 9) |

- **Built set:** WK20 / WK is 0.42 to 0.52 from κ = 3e2 to 1e5, and 0.75 below 1e2.
- **At κ = 1e2 the extra steps buy nothing** on realistic matrices: median 5.5e-5 against 6.9e-5 on T94. Seed 8100 is
  worse than WK seed 8100 on some matrices, up to 6.8 times.

**Chebyshev-PS products needed to match each model on T94's matrices.** The held-out values are the same at κ = 1e2 to
1e4; at 1e5 they are 22 and 25.

| κ | 1e2 | 1e3 | 1e4 | 1e5 | 1e6 |
|---|---|---|---|---|---|
| to match WK (10 products) | 10 | 16 | 20 | 25 | 27 |
| to match WK20 (20 products) | 10 | 17 | 22 | 29 | 32 |
| Chebyshev products per WK product | 1.0 | 1.6 | 2.0 | 2.5 | 2.7 |
| Chebyshev products per WK20 product | 0.50 | 0.85 | 1.10 | 1.45 | 1.60 |

### Hypotheses

**More seeds:**
1. **4 of 4 usable: holds.**
2. **Held-out between 1.9 and 2.9: partly.** Seed 8200's 2.12 is inside. Seed 8300's 3.02 is above, on the good side.
3. **Each new seed's ratio to method 1 below 0.5, and the 4-seed median between 0.25 and 0.45: holds.**
   - Seed 8200: 0.46 on T94, 0.49 held-out. Seed 8300: 0.25 and 0.25.
   - 4-seed median: 0.33 and 0.37.
4. **No divergence: holds.**
5. **Each new seed within 1.3 times of the 2-seed band medians from κ = 3e2 up: refuted, both ways.**
   - Seed 8200 is 1.21 to 1.42 times, above 1.3 from κ = 1e3 to 3e4.
   - Seed 8300 is 0.40 to 0.87 times.
   - Seeds 8000 and 8100 were already 2.4 times apart, so a 1.3-times band was too narrow.

**WK20:**
1. **Usable and took off: holds.**
2. **Built set from κ = 1e3 up, WK20 / WK between 0.1 and 0.3: refuted.** It is 0.44 to 0.56, so depth gains about 2
   times here, not the 4 to 9 times of the old setup.
3. **Realistic matrices at κ ≤ 1e4, WK20 / WK between 0.2 and 0.5: marginal.** It is 0.54 on T94 and 0.51 held-out.
   "Smaller gain than on built spectra" is refuted: the gain is about the same (0.44 to 0.56 built).
4. **Chebyshev keeps up, at 1.0 to 1.5 times WK20's products from κ = 1e3 up: partly.**
   - In the range at κ = 1e4 and 1e5 (1.10; 1.45 on T94, 1.25 held-out).
   - Below it at 1e3 (0.85, so Chebyshev needs fewer products than WK20), and above it at 1e6 (1.60).
   - WK at T = 10 is 1.6 and 2.0 at κ = 1e3 and 1e4, as predicted.
5. **No divergence at κ ≤ 1e5: holds.**

### Reading

- **WK is reliable:**
  - 4 of 4 runs usable;
  - no divergence on any realistic matrix;
  - every seed beats method 1 on every realistic matrix up to κ = 1e4, with one exception (seed 8100 on one held-out
    matrix).

  Its quality varies 2 to 3.5 times between seeds, and the 2 seeds used so far sit in the middle.
- **Depth is not where the learned method gains.**
  - 20 steps cut the error about 2 times, and Chebyshev with the true extremes keeps pace.
  - Per product, WK20 is behind Chebyshev at κ ≤ 1e3 and 1.1 to 1.6 times ahead from 1e4.
  - The learned recurrence's advantage is with few products: WK at T = 10 is 1.6 to 2.7 times ahead from κ = 1e3.
- **Precise coefficients are worth more than more steps** (`step2_oracle.md`).
  - At κ = 1e3 to 1e4 on realistic matrices, coefficients fitted per matrix at T = 10 are about 10 times better than
    WK, while WK20 is about 2 times better.
  - In distribution, the interval-only coefficient table of the κ grid is 2.5 to 3.3 times better than WK. WK20 is 1.8
    to 2.3 times better on built spectra, at twice the products.
  - These come from different spectrum sets, so the comparison is approximate.
