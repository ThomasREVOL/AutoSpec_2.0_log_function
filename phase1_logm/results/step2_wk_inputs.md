# Step 2: richer inputs on WK's configuration (arms WKM and WKP)

Code (autospec-2-0-log-function-3d), 13 November, at Thomas's request. Written before the launch.

## Why

- **WK** (64-wide coefficient network, realistic mix with the generator's κ distribution, interval input) is the best
  step 2 model (`step2_mix_and_width.md`, `step2_heldout_wk.md`). On realistic matrices up to κ = 1e4 it is about 3 times
  more accurate than method 1, on T94's matrices and on fresh held-out families. But it reads only λmin and λmax.
- **The richer inputs have only been tested under the old training,** an 11-wide network on a mix with too many low-κ
  spectra. All of them trained normally. On the built spectra:
  - moments helped (C1: up to 1.7 times better than s2_first);
  - quantiles helped (Q: 1.2 to 1.5 times better than B from κ = 1e3 up).
  On the realistic matrices, none beat the interval input with the same training (C2 / A 1.07, Q / B 1.32, R / B 1.68).
- WK's training removed what held every arm back, so the question can now be asked fairly: does spectral information
  beyond λmin and λmax improve on WK? This is AutoSpec's point (CONTEXT.md, Thomas, 11 November).

## Arms

Both are WK's configuration plus one input: realistic share 0.5, κ-matched, `relu_mlp_norm_hid` 64 wide, interval input,
T = 10, w = 0.3, 1300 epochs, seeds 8000 and 8100.

| arm | added input | model | trainer and job script |
|---|---|---|---|
| WKM | the 4 moments log tr(Aᵏ)/n, k = 1 to 4 (C1's) | MomentBackbone | `train_logm_step2k.py`, step2k.sbatch, MOMENTS=4 |
| WKP | Oleg's per-step Ritz values: 8 log Ritz values of A, and at each step 8 Ritz values of the current main block plus its log scale (as arm P) | PerStepRitzBackbone | `train_logm_step2p.py`, step2p.sbatch |

- No new training code: both trainers already pass HID_DIM, KAPPA_MATCH and MOMENTS through.
- New evaluation tool `phase1_logm/tools/step2/step2w_eval.py` (`step2r_eval.py` unchanged underneath). It covers three
  test sets: the built set, T94's 25 matrices and the held-out families of `heldout_dense.py`. It gives each arm's ratio
  to WK and to s2int, and the products Chebyshev and ISS-NS need to match each arm.
- **Not paired with WK:** the wider input changes the starting network.
- **Inference cost:**
  - WKM: the moments from Hutchinson's estimator, k matrix-vector products per probe. With 10 probes that is about 40
    matrix-vector products, well under 1% of one product at n = 1000.
  - WKP: 88 matrix-vector products (arm P).
  - In training and evaluation the moments are exact; WKP's Lanczos is exact, as at inference.
- **Arm P** (per-step Ritz values on the old mix and width, jobs 1103619 and 1103620) finishes first. It tells whether
  the per-step refresh helps R; WKP asks the same on WK.

## Hypotheses (before the launch)

1. **Training:** all 4 runs are usable and take off, with held-out scores of 1.9 or more (WK: 2.12 and 2.77).
2. **No divergence** on T94's matrices or on the held-out families, at any κ.
3. **WKM against WK, built set:** a ratio of 0.6 to 0.9 in every band from κ = 3e2 to 1e5. C1's gain over s2_first was
   1.25 to 1.7 there, and WK's training keeps the generator's half.
4. **WKM against WK, realistic matrices** (T94 and held-out families, κ ≤ 1e4): a median per-matrix ratio of 0.7 to 1.0.
   - The moments now come from κ-matched realistic shapes the network has trained on, so they should no longer push it
     out of distribution.
   - The gain should be smaller than on built spectra, since WK already does well there.
   - Refuted if above 1: then moments do not carry over to realistic shapes even with this training.
5. **WKP against WK** (built set and both realistic test sets, κ ≤ 1e4): a median ratio of 0.6 to 0.9. Seeing what the
   earlier steps did lets a step correct imprecise coefficients, as PRISM refits its coefficient. Refuted if above 0.9:
   the per-step refresh adds nothing WK does not already get.
6. **Below κ = 1e2:** every arm is still worse than s_1024 on every built matrix. No input tried so far has changed that.

## Smoke tests (local, full training size, 2 epochs, seed 8000)

- The launchers build the expected commands:
  - WKM: `train_logm_step2k.py --hid_dim 64 --mlp_block relu_mlp_norm_hid --input_mode interval --moments 4
    --kappa_match`;
  - WKP: `train_logm_step2p.py`, the same options with `--moments 8`.
- **Both run.** The network inputs are 15 (WKM) and 28 (WKP) wide, then 64, then 13. The logs carry `kappa_match: true`
  and, for WKP, `features: perstep_ritz`.
- **Held-out score at epochs 0 and 1:**
  - WKM: −11.38, −9.57;
  - WKP: −2.49, −1.88, already at the take-off line (−1.87). Every other arm started near −10, so the per-step input
    gives a much better starting recurrence. (The 11-wide P smoke test started at −8.77.)
- **WKP's −2.49 at epoch 0 is benign** (head's sanity check, 13 November):
  - **It is the untrained network.** The learning rate is 0 throughout epoch 0, because the linear warm-up starts at 0
    and the scheduler steps per epoch. That is also why B and K score identically at epoch 0.
  - **It comes from the random start, not the features.** Each untrained model was rebuilt as the trainer builds it and
    scored on 512 built spectra (digits over s_1024):

    | model | seeds 8000 to 8700 |
    |---|---|
    | WK | −11.2, −4.7, −11.6, −8.5, −8.3, −9.4, −8.9, −6.9 |
    | WKM | −11.4, −6.1, −10.6, −3.0, −8.1, −8.8, −8.1, −5.6 |
    | WKP | −2.6, −7.0, −6.7, −8.2, −5.5, −8.2, −5.6, −6.2 |
    | P (11 wide) | −8.7, −8.4, −11.5, −11.0, −8.1, −7.5, −8.9, −6.7 |

    Seed 8000 is WKP's lucky draw, as seed 8300 is WKM's. WKP starts somewhat better on average (median −6.5 against
    −8.7 for WK), but the ranges overlap.
  - **Ablations at seed 8000:** with the state's log scale zeroed WKP scores −2.23; with the state's Ritz values zeroed,
    −2.80. The per-step features do not explain the start. The mean size of the linear coefficients is also similar to
    WK's (about 1.0 against 1.3).
  - **No use of the target or of anything unavailable at inference:**
    - `PerStepRitzBackbone.forward` reads only A (the scaled eigenvalues), the model input (the interval), the padding
      mask (training only) and its own Gaussian probe;
    - the state it runs is the recurrence on A with the network's own coefficients;
    - l1 is the state's Frobenius-norm scale, which the exact rescaling already uses at inference;
    - the module imports nothing from `logm_loss` (log λ, s_1024).
    At inference the same features come from Lanczos on A and on each step's X.
- **`step2w_eval.py` runs end to end** on the three test sets with these models. WK's held-out ratio to s2int, 0.36 at
  κ ≤ 1e4, matches `step2_heldout_wk.md`.

## Launch (Thomas)

**GPU budget:** 2 at a time. WKM first, then WKP, each after the earlier arm's 2 jobs have ended. If P (1103619 and
1103620) is still running, WKM waits for it.

1. Commit and push: `phase1_logm/tools/step2/step2w_eval.py` and this file (no training file changes). Then `git pull` on
   the cluster.
2. Submit:
   ```bash
   cd ~/autospec_project/AutoSpec_2.0_log_function
   M1=$(sbatch --parsable --time=24:00:00 --partition=3090,P100 --dependency=afterany:1103619:1103620 --export=ALL,STEP2_SEED=8000,HID_DIM=64,KAPPA_MATCH=1,MOMENTS=4 phase1_logm/slurm/step2k.sbatch)
   M2=$(sbatch --parsable --time=24:00:00 --partition=3090,P100 --dependency=afterany:1103619:1103620 --export=ALL,STEP2_SEED=8100,HID_DIM=64,KAPPA_MATCH=1,MOMENTS=4 phase1_logm/slurm/step2k.sbatch)
   for S in 8000 8100; do
     sbatch --time=24:00:00 --partition=3090,P100 --dependency=afterany:$M1:$M2 --export=ALL,STEP2_SEED=$S,HID_DIM=64,KAPPA_MATCH=1 phase1_logm/slurm/step2p.sbatch
   done
   echo WKM: $M1 $M2
   ```
   If P has already finished and Slurm rejects the dependency on 1103619 and 1103620, drop that `--dependency` from the
   two WKM lines.
3. Check, about 15 minutes after each arm starts:
   ```bash
   tail -n 5 "$(find checkpoints/randnla/logm_step2 -path '*hid_64*' -path '*real_0.5_in_interval_mom4_kmatch/*' -path '*seed_8000*' -name stdout.log)"
   tail -n 5 "$(find checkpoints/randnla/logm_step2 -path '*hid_64*' -path '*real_0.5_in_interval_psritz8_kmatch/*' -path '*seed_8000*' -name stdout.log)"
   ```

## Copy (when the 4 runs have finished)

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
OUT=~/autospec_project/step2w_copy; rm -rf $OUT
for ARM in "WKM real_0.5_in_interval_mom4_kmatch" "WKP real_0.5_in_interval_psritz8_kmatch"; do
  set -- $ARM; mkdir -p $OUT/s2w_$1
  for D in $(find checkpoints/randnla/logm_step2/quadratic_T10_exact_input_log/relu_mlp_norm_hid_hid_64 -path "*/$2/*" -name plateau_model.pth -printf '%h\n'); do
    STEM=step2w_$1_$(basename $D)
    cp $D/plateau_model.pth $OUT/s2w_$1/${STEM}_plateau_model.pth
    cp $D/stdout.log $OUT/s2w_$1/${STEM}_stdout.log
    echo "${STEM}_plateau_model.pth $D/plateau_model.pth" >> $OUT/s2w_$1/index.txt
  done
done
find $OUT -name '*.pth' | wc -l
```

Expected: `4`. Then, locally:

```powershell
scp -r "revol-24@gpu-gw.enst.fr:~/autospec_project/step2w_copy/*" job_summary/2026-11-13/
```

Code then runs `phase1_logm/tools/step2/step2w_eval.py --models job_summary/2026-11-13/s2w_WKM
job_summary/2026-11-13/s2w_WKP`.

## Results, 15 November

- **Runs:**
  - jobs 1105528 to 1105531, at 349faa8, all four at once after the cluster's shutdown of 13 to 15 November (no
    dependency);
  - all usable, none collapsed;
  - models in `job_summary/2026-11-13/s2w_WKM` and `s2w_WKP`.
- **Tables:** `job_summary/2026-11-13/step2w_eval.md` (built set and T94) and `step2w_eval_heldout.md`.
- **Check:** s2 and s2int reproduce T94's eval.json per seed to 2e-11.

### Training

| run | held-out, digits over s_1024 | take-off epoch | plateau range, max | evaluations above τ = 12 | last epoch: training spectra worse than s_1024, penalty |
|---|---|---|---|---|---|
| WKM, seed 8000 | 2.81 | 4 | 4.4 | 3 (the last at epoch 23) | 6.8%, 1.58 |
| WKM, seed 8100 | 2.23 | 5 | 3.6 | 0 | 6.4%, 1.45 |
| WKP, seed 8000 | 2.20 | 2 | 5.1 | 1 (epoch 5) | 9.4%, 2.50 |
| WKP, seed 8100 | 2.34 | 4 | 2.9 | 1 (epoch 1) | 8.2%, 2.08 |
| WK, 8000 / 8100 | 2.12 / 2.77 | 4 / 1 | 3.4 / 4.3 | 4 (the last at epoch 21) / 1 (epoch 353) | 6.4 / 6.5%, 1.32 / 1.36 |

### Realistic matrices: median error per κ (median over seeds, then over matrices)

| κ | T94 s2int | T94 WK | T94 WKM | T94 WKP | held-out s2int | held-out WK | held-out WKM | held-out WKP |
|---|---|---|---|---|---|---|---|---|
| 1e2 | 2.0e-4 | 6.2e-5 | 1.9e-4 | 1.1e-3 | 1.6e-4 | 6.5e-5 | 1.2e-4 | 5.6e-4 |
| 1e3 | 2.6e-3 | 4.6e-4 | 7.2e-4 | 2.4e-3 | 1.7e-3 | 4.7e-4 | 5.1e-4 | 3.1e-3 |
| 1e4 | 1.9e-2 | 1.1e-2 | 1.2e-2 | 1.5e-2 | 2.5e-2 | 9.5e-3 | 1.0e-2 | 1.3e-2 |
| 1e5 | 6.2e-2 | 3.8e-2 | 4.4e-2 | 4.3e-2 | 5.0e-2 | 4.6e-2 | 5.9e-2 | 4.1e-2 |
| 1e6 | 0.12 | 0.11 | 0.17 | 0.16 | 0.13 | 0.12 | 0.35 (1 matrix) | 0.23 (1 matrix) |

**Divergences:** none for WKM or WKP, on either test set (0 of 50 on T94, 0 of 26 on the held-out families). The worst
single error is 0.59 (WKM, shampoo_L at κ = 1e6).

**Median per-matrix ratio** (range; matrices with the ratio below 1):

| pair | T94, κ ≤ 1e4 (15) | T94, κ 1e5 and 1e6 (10) | held-out, κ ≤ 1e4 (9) | held-out, κ 1e5 and 1e6 (4) |
|---|---|---|---|---|
| WKM / WK | 1.31 (0.97 to 22; 1) | 1.26 (0) | 1.12 (0.81 to 2.7; 2) | 1.27 (0) |
| WKP / WK | 4.14 (1.23 to 52; 0) | 1.43 (1) | 2.94 (1.36 to 67; 0) | 1.39 (2) |
| WKM / s2int | 0.45 (14) | 1.23 (4) | 0.41 (9) | 1.47 (1) |
| WKP / s2int | 1.69 (6) | 1.07 (4) | 1.71 (4) | 1.24 (2) |
| WK / s2int | 0.31 (15) | 0.90 (6) | 0.36 (9) | 0.94 (3) |

### Built set: band-median error, and ratio to WK

| κ band | WK | WKM | WKM / WK | WKP | WKP / WK |
|---|---|---|---|---|---|
| below 1e2 | 1.8e-4 | 2.2e-4 | 1.22 | 4.7e-4 | 2.61 |
| 1e2 to 3e2 | 3.3e-4 | 3.0e-4 | 0.92 | 6.7e-4 | 2.05 |
| 3e2 to 1e3 | 5.2e-4 | 3.9e-4 | 0.75 | 1.2e-3 | 2.23 |
| 1e3 to 1e4 | 3.1e-3 | 3.0e-3 | 0.97 | 3.7e-3 | 1.21 |
| 1e4 to 3e4 | 1.2e-2 | 1.1e-2 | 0.94 | 1.1e-2 | 0.88 |
| 3e4 to 1e5 | 2.5e-2 | 2.1e-2 | 0.83 | 1.9e-2 | 0.76 |
| above 1e5 (6) | 4.3e-2 | 2.9e-2 | 0.68 | 2.8e-2 | 0.66 |

Worse than s_1024 overall: WKM 1.7 / 1.7%, WKP 2.4 / 2.0% (WK 1.8 / 1.7%).

**WKP and its random probe.** WKP was evaluated on 1,024 built spectra with 4 probe seeds. The per-matrix error varies by
a median factor (max over min) of:
- 1.31 to 1.41 below κ = 1e3;
- 1.18 to 1.21 from 1e3 to 1e4;
- 1.05 to 1.08 above.

The probe's noise is real at small κ, but it explains only part of WKP's 2 to 4 times loss there.

### Hypotheses

1. **Training: holds.** All 4 runs are usable, with held-out scores 2.20 to 2.81 (line 1.9).
2. **No divergence: holds,** on T94 and on the held-out families, at every κ.
3. **WKM / WK of 0.6 to 0.9 on the built set, every band from κ = 3e2 to 1e5: refuted in the middle.** It holds from 3e2 to
   1e3 (0.75) and from 3e4 to 1e5 (0.83). From 1e3 to 3e4 it is 0.94 to 0.97, about level. The 6 matrices above 1e5 give
   0.68.
4. **WKM / WK of 0.7 to 1.0 on the realistic matrices at κ ≤ 1e4: refuted, worse.** It is 1.31 on T94 and 1.12 on the
   held-out families. Moments do not carry over to realistic shapes even with WK's training.
   - WKM still beats method 1 there (0.45 and 0.41).
   - At κ = 1e5 and 1e6 it is worse than method 1 (1.23 and 1.47).
5. **WKP / WK of 0.6 to 0.9: refuted, worse, except at large κ on built spectra.**
   - On realistic matrices at κ ≤ 1e4 it is 4.14 (T94) and 2.94 (held-out), worse than method 1 (1.69 and 1.71).
   - On the built set it is 1.2 to 2.6 below κ = 1e4 and 0.66 to 0.88 above.
   This is the pattern P showed against R on the old training (gains on built spectra from κ = 1e3 up, P / R 0.32 to
   0.59), but here the small-κ loss dominates.
6. **Below κ = 1e2, worse than s_1024 on every built matrix: holds within one matrix.** WKM seed 8000 is at 99.1% (1 of
   107), and WK seed 8100 at 98.1%. Every other model is at 100%.

### Reading

- **With WK's training, neither richer input improves on WK on realistic matrices.** WK, with λmin and λmax alone, stays
  the best step 2 model there, on T94 and on the held-out families.
- **Moments (WKM)** are close to WK everywhere on built spectra, with gains only at the edges (0.68 to 0.83). They lose
  1.1 to 1.3 times on realistic matrices, and more at κ = 1e5 and 1e6.
- **Per-step Ritz values (WKP)** help at large κ on built spectra (0.66 to 0.88 above 1e4) and hurt below, by 2 to 4 times
  on realistic matrices.
  - At small κ, where step 1 showed that the precision of the coefficients is what limits, the random probe adds noise
    to them: the error varies 1.3 to 1.4 times across probes. That is one cause, but not the whole loss.
  - The 28-wide input may also make the small-κ coefficients harder to learn. Not tested.
- **For AutoSpec's point** (use more than λmin and λmax): on step 2, extra spectral information has so far paid only on
  spectra like the training ones (C1, Q, and WKM and WKP at large κ), never on realistic matrices against the same
  training with the interval input.
- **Possible next steps** (proposals, hypotheses to be written first):
  - WKP with the Ritz values averaged over 2 or 3 probes, to remove the probe noise;
  - per-step features only at the later steps, leaving the first steps as WK's.
