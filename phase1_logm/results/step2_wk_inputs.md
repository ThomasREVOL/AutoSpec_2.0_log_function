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

## Results

(To come.)
