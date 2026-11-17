# Step 2: moments with a wider network (arm WM) and per-step Ritz values (arm P)

Code (autospec-2-0-log-function-3d), 12 November. Task `sessions/tasks/2026-11-12_next_inputs.md`, from the head and
approved by Thomas, after Oleg's reply. Written before the launch.

The head's brief calls the first arm "W". It is **WM** here, because arm W of `step2_mix_and_width.md` (width 64,
interval input, jobs 1103435 and 1103437) is already running.

## Arm WM: moments on the realistic mix with a 64-wide coefficient network

**Configuration:**
- As C2 (realistic share 0.5, the 5 + 5 input, 4 moments log tr(Aᵏ)/n), with `relu_mlp_norm_hid` 64 wide.
- C2's coefficient blocks were 15 wide: `relu_mlp_norm` takes the input's width (11 + 4) and ignores `hid_dim`.
- Existing code: `train_logm_step2k.py` passes `--hid_dim`, `--mlp_block` and `--moments` through to
  `train_logm_step2r.py`'s MomentBackbone. No new file is needed.
- Not paired with C2: another network.

**Hypotheses (Code's, before the launch).** The head's hypothesis is that WM beats C2 and A on the realistic matrices
and stays within 1.3 times of C1 on built spectra. Code's prior is lower:
- in step 1, width 64 changed nothing;
- the realistic mix's κ distribution is the first suspect for every mix arm's loss (`step2_mix_and_width.md`).

1. **Training:** both runs are usable and take off.
2. **On T94's matrices at κ ≤ 1e4, WM / C2 is between 0.8 and 1.2** (median per-matrix ratio): width does not fix the
   mix. A ratio below 0.8 would mean width matters on the mix, and the head's hypothesis would hold.
3. **On the built set, WM is 1.5 times C1's error or more from κ = 1e3 up**, as C2 is (C2 / C1: 1.7 to 4.1 there). The
   head's 1.3 would need width to recover what the mix cost.
4. **No divergence at κ ≤ 1e5**, as C2.

Arm W (width 64, interval input, the same mix; running) tests width without moments. Together, W / B and WM / C2 say
whether width helps with either input.

## Arm P: Oleg's per-step Ritz values

**Idea (Oleg, 12 November):** "at each iteration you could enrich the spectral probe with few additional Ritz values of
the state matrix at that iteration". The coefficients of step t then depend on what the recurrence has done so far, as
PRISM refits its coefficient to the evolving spectrum, instead of all coming from one look at A.

**Which state matrix: the main block p1**, the current approximation X_t = q_t(A) of the exact state (stored as
q1 exp(l1)).
- It is what the recurrence returns at the end, so its spectrum shows directly how the current polynomial maps A's
  eigenvalues: where it is flat, and how far its extremes are from where log A's should be.
- The other blocks (p2, the previous p1; p3, a running combination) are intermediate. The gap X_t − log A, the ideal
  feedback, is not available at inference.

**Input of step t** (state width 28):
- the interval (λmax ×5, λmin ×5, logs; B's input, the safer on realistic matrices);
- the 8 log Ritz values of A (arm R's input);
- the 8 Ritz values of q1 after step t − 1, divided by its rms. They are fed as they are, not as logs, since X_t can
  have either sign. At step 0, q1 = A.
- its log scale l1;
- a 1.

**Why this design:**
- P contains everything R reads, so **P against R isolates the per-step refresh**: same mix, same interval input, same 8
  Ritz values of A.
- The Ritz values come from 8 Lanczos steps from one Gaussian vector, the same for A and every step of a pass.
- The features are computed without gradient (`src/model/logm_perstep.py` explains why). The network learns to react to
  the state, but not how its coefficients change later features.

**Cost at inference:**
- 8 matrix-vector products with A and 8 with each step's X: 88 n² operations for T = 10, against 10 n³ for the
  products, so 0.9% at n = 1000.
- These products are sequential. To count in the cost table: 10 products plus 88 matrix-vector products.

**Training spectra:** the realistic mix, as A, B, C2 and R. T = 10, w = 0.3, 1300 epochs, seeds 8000 and 8100.

**New files only:**
- `src/model/logm_perstep.py`: PerStepRitzBackbone, a subclass of QuadraticBackbone with MomentBackbone's constructor
  arguments;
- `src/train_logm_step2p.py`: imports `train_logm_step2k.py` (so `--kappa_match` works) and puts PerStepRitzBackbone in
  MomentBackbone's place. The run folder's segment is `_psritz8`.
- The job script is `phase1_logm/slurm/step2p.sbatch`.

**Hypotheses (before the launch):**
1. **Training:** both runs are usable and take off. The held-out score on the generator's spectra is within 0.3 digits
   of R's (1.19 and 1.29).
2. **No divergence at κ ≤ 1e5** on T94's matrices.
3. **P against R, T94's matrices at κ ≤ 1e4:** median per-matrix P / R between 0.6 and 0.9.
   - Step 1's lesson is that the network sets its coefficients imprecisely. Seeing the result of the earlier steps lets
     a step correct that, as PRISM does. But the realistic mix still costs accuracy, so the gain is moderate.
   - Refuted if P / R is above 0.9: the per-step Ritz values add nothing the network uses. A gain beyond 0.6 would mean
     the feedback does more than correct coefficient errors.
4. **P against s2int** (the slides' method 1) on T94's matrices: P does not beat it (median P / s2int of 1 or more). No
   mix arm has so far.
5. **Built set:** P / R below 0.9 in every band from κ = 1e3 up.

## Smoke tests (local, full training size, 2 epochs, seed 8000)

- **Unit check (P):** the coefficients are finite on padded realistic spectra, gradients reach every step's network, and
  evaluation is deterministic.
- **P:** the state is 28 wide (Linear 28 → 28 → 13), and the log carries "features": "perstep_ritz". Held-out −8.77 then
  −5.06 at epochs 0 and 1. The real runs at epoch 1: B −8.46, R −10.17.
- **WM:** 64 wide (Linear 15 → 64 → 13). Held-out −11.37 then −10.52 (C2's real run: −8.86 at epoch 1).
- Both trainings' penalties rise over the first epochs, as in the real runs (C2: 251 to 802, R: 221 to 789).
- The launcher builds the expected command for P: `train_logm_step2p.py --hid_dim 16 --mlp_block relu_mlp_norm
  --input_mode interval --moments 8`.

## GPU budget and launch (Thomas)

**Budget:** 2 GPUs once the 4 jobs now running (1103432 to 1103435) finish, one arm of 2 seeds at a time.
- Two jobs of `step2_mix_and_width.md` are still queued: 1103436 (WK, seed 8100) and 1103437 (W, seed 8100). They will
  take the 2 GPUs first unless they are cancelled.
- Your call:
  - keep them, so W and WK have both seeds, and WM then P follow;
  - or cancel them (`scancel 1103436 1103437`), so WM starts first and W and WK rest on seed 8000.

**Mix:**
- The κ-matched K runs finish about when the GPUs free up.
- If K recovers B's loss (hypotheses 1 to 3 of `step2_mix_and_width.md`), WM and P are better run on the κ-matched mix:
  add `KAPPA_MATCH=1` to both commands. The evaluation names them WMk and Pk, and the hypotheses above then compare them
  with C2 and R all the same.
- Code says which before the launch.

**Steps:**
1. Commit and push the new files:
   - `src/model/logm_perstep.py`, `src/train_logm_step2p.py`, `src/scripts/train_logm_step2p.sh`;
   - `phase1_logm/slurm/step2p.sbatch`, `phase1_logm/tools/step2/step2n_eval.py`;
   - this file.
   Then `git pull` on the cluster. No running job uses a changed file.
2. WM first, then P once WM's 2 jobs have ended (`--dependency`, so only 2 run at a time):
   ```bash
   cd ~/autospec_project/AutoSpec_2.0_log_function
   W1=$(sbatch --parsable --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=8000,HID_DIM=64,MOMENTS=4,INPUT_MODE=extremes phase1_logm/slurm/step2k.sbatch)
   W2=$(sbatch --parsable --time=24:00:00 --partition=3090,P100 --export=ALL,STEP2_SEED=8100,HID_DIM=64,MOMENTS=4,INPUT_MODE=extremes phase1_logm/slurm/step2k.sbatch)
   for S in 8000 8100; do
     sbatch --time=24:00:00 --partition=3090,P100 --dependency=afterany:$W1:$W2 --export=ALL,STEP2_SEED=$S phase1_logm/slurm/step2p.sbatch
   done
   echo WM: $W1 $W2
   ```
3. Check, 15 minutes after each arm starts:
   ```bash
   tail -n 5 "$(find checkpoints/randnla/logm_step2 -path '*hid_64*' -path '*real_0.5_in_extremes_mom4/*' -path '*seed_8000*' -name stdout.log)"
   tail -n 5 "$(find checkpoints/randnla/logm_step2 -path '*real_0.5_in_interval_psritz8/*' -path '*seed_8000*' -name stdout.log)"
   ```

## Copy (when the 4 runs have finished)

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
OUT=~/autospec_project/step2n_copy; rm -rf $OUT
for ARM in "WM relu_mlp_norm_hid_hid_64 real_0.5_in_extremes_mom4" "P relu_mlp_norm_hid_16 real_0.5_in_interval_psritz8"; do
  set -- $ARM; mkdir -p $OUT/s2n_$1
  for D in $(find checkpoints/randnla/logm_step2/quadratic_T10_exact_input_log/$2 -path "*/$3*/*" -name plateau_model.pth -printf '%h\n'); do
    STEM=step2n_$1_$(basename $D)$(echo $D | grep -q kmatch && echo _kmatch)
    cp $D/plateau_model.pth $OUT/s2n_$1/${STEM}_plateau_model.pth
    cp $D/stdout.log $OUT/s2n_$1/${STEM}_stdout.log
    echo "${STEM}_plateau_model.pth $D/plateau_model.pth" >> $OUT/s2n_$1/index.txt
  done
done
find $OUT -name '*.pth' | wc -l
```
Expected: `4`. Locally: `scp -r "revol-24@gpu-gw.enst.fr:~/autospec_project/step2n_copy/*" job_summary/2026-11-12/`, then
Code runs `phase1_logm/tools/step2/step2n_eval.py --models job_summary/2026-11-12/s2n_WM job_summary/2026-11-12/s2n_P`.

## Results: arm WM, 13 November (P running: jobs 1103619 and 1103620)

- **Jobs:** 1103617 and 1103618. Models in `job_summary/2026-11-12/s2k_WM`. Tables:
  `job_summary/2026-11-12/step2n_eval_WM.md`.
- **Training:** both usable. Held-out 1.97 and 1.56 (C2: 1.26 and 1.35).
- **T94's matrices:**
  - no divergence;
  - median error by κ, 1e2 to 1e6: WM 2.0e-4, 3.5e-3, 1.9e-2, 6.8e-2, 0.15 (C2: 1.9e-4, 7.8e-3, 3.2e-2, 0.10, 0.22);
  - median per-matrix WM / C2: 0.61 at κ ≤ 1e4 (12 of 15 below 1), and 0.73 at κ 1e5 and 1e6 (10 of 10).
- **Built set:** WM / C2 is 0.52 to 0.73 by band. WM / C1 is 1.2 to 2.8.

**Hypotheses:**
1. **Training: holds.**
2. **WM / C2 between 0.8 and 1.2: refuted.** It is 0.61: width helps the moment input on the mix. The head's hypothesis
   holds instead: WM beats C2 and A (WM / A 0.66) on the realistic matrices.
3. **WM 1.5 times C1's error or more from κ = 1e3 up: holds only to κ = 3e4** (2.45 and 1.56). Above, it is 1.33 and
   1.21. The head's "within 1.3 times of C1" fails from 1e2 to 3e4.
4. **No divergence: holds.**

**Reading:**
- As for arm W (`step2_mix_and_width.md`), width was a limit on the mix.
- WM is still trained on the original mix, and stays behind WK (wide, κ-matched, interval input):
  - built set, from κ = 3e2 to 1e5: 1.3 to 3 times WK's error;
  - T94's matrices: 3.5e-3 against 4.6e-4 at κ = 1e3, and 1.9e-2 against 1.1e-2 at 1e4.
- The natural next arm is moments on WK's configuration (κ-matched and wide).

## Results: arm P, 16 November (both seeds)

- **Jobs:**
  - 1103619 (seed 8000);
  - 1105532 (seed 8100), a rerun from scratch after the shutdown cancelled 1103620.
- **Files:**
  - models in `job_summary/2026-11-12/s2n_P`;
  - tables in `job_summary/2026-11-12/step2n_eval_P2.md`, both seeds (`step2n_eval_P.md` is the head's seed-8000
    evaluation of 15 November).
- **Training:** both runs usable, with no collapse, and both took off. Held-out 2.05 and 1.73 (R: 1.19 and 1.29).
- **T94's matrices:**
  - no divergence (0 of 50);
  - median per-matrix ratios at κ ≤ 1e4: P / R 0.78 (9 of 15 below 1), P / B 1.41, P / s2int 2.18 (2 of 15 below 1);
  - at κ = 1e5 and 1e6: 0.74, 1.01 and 1.06.
- **Seed 8100 is worse on realistic matrices than seed 8000.** With seed 8000 alone, the ratios at κ ≤ 1e4 were P / R
  0.62, P / B 1.24 and P / s2int 1.26.
- **Built set:**
  - P / R is 0.42 to 0.71 from κ = 1e2 up, and 1.27 below 1e2;
  - P / s2int is 0.98 to 1.11 from κ = 1e3 up, and 1.4 to 1.9 below.

**Hypotheses:**
1. **Usable and took off: holds.** "Held-out within 0.3 digits of R" is refuted on the good side: P is 0.4 to 0.9
   digits better.
2. **No divergence at κ ≤ 1e5: holds.**
3. **P / R between 0.6 and 0.9 on T94 at κ ≤ 1e4: holds** (0.78).
4. **P does not beat s2int on T94: holds** (2.18 at κ ≤ 1e4, 1.06 at 1e5 and 1e6).
5. **Built set, P / R below 0.9 in every band from κ = 1e3 up: holds** (0.42 to 0.71).

**Reading:**
- The per-step refresh helps the narrow network on the old mix: P / R is 0.78 on realistic matrices and 0.42 to 0.71 on
  built spectra.
- But P stays behind method 1 on realistic matrices, and far behind WK (WK / s2int 0.33).
- On WK's configuration, the same input made things worse on realistic matrices: WKP / WK is 4.14 on T94 and 2.94
  held-out (`step2_wk_inputs.md`).
- So per-step Ritz values have not paid on realistic matrices in either configuration. The oracle check
  (`step2_oracle.md`) points to the precision of the coefficient map instead.
