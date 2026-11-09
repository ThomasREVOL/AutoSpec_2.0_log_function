# Step 1: the log input without the warm-up

Thomas asked what happens without the warm-up (7 November), after the stuck seed (`step1_stuck_seed.md`): every run passes
through a low stage at a held-out score of about 5 to 7 during the warm-up, half of the log-input runs spend 30 epochs
or more there, and one run in 20 never left it. This file holds the hypotheses, written before the launch, and the
results below them.

## The runs

- Log input alone: quadratic arm, `state_norm` exact, loss `log_ratio_exp`, `INPUT_TRANSFORM=log`, 1300 epochs, and
  **`WARMUP=0.001`**, seeds 8000 to 8900 (10 runs).
- Paired by seed with `q1300_inlog`: `job_summary/2026-11-06/q1300_inlog` for 8000 to 8300 and
  `job_summary/2026-11-07/q1300_inlog` for 8400 to 8900. Cluster training is deterministic (the bit-identical rerun of
  seed 8100), so a pair differs only by the warm-up.
- What `WARMUP=0.001` does: `int(1300 * 0.001) = 1` warm-up epoch. Epoch 0 has learning rate 0, as in the 0.1 runs, so
  the network and the epoch-0 evaluation are the same; from epoch 1 the learning rate is the peak, 5e-4 (the 0.1 runs
  have 3.8e-6 at epoch 1 and reach the peak at epoch 130). The cosine and its floor (a fraction 1e-5 of the peak) are
  unchanged, spread over 1299 epochs instead of 1170. Cool-down from epoch 1034 (1061 now), plateau 1167 to 1299 (1180 to
  1299), at learning rates 1.3e-5 down to about 6e-9 in both. `WARMUP=0.0` was not used: it switches the trainer to
  CosineAnnealingLR with an absolute floor of 1e-5, which would also change the end of training.
- The runs are judged with the take-off condition (applied 7 November): no collapse in the plateau, and the median model
  above Chebyshev 10 on the held-out half.

## Measures

From the stdout logs (`phase1_logm/tools/step1/takeoff_summary.py`), per run and paired:
- **take-off epoch:** the first epoch whose held-out score is above 12 (Chebyshev 10's level) and stays above it for the
  next 10 epochs;
- **low-stage epochs:** epochs before take-off with a held-out score from 0 to 12;
- **collapses before take-off:** epochs with a held-out score below 0, the possible cost of starting at the peak;
- usability, take-off, and the plateau median; then Part D (failures below the floored 1024-term series, by band) and
  the edge (Part F), with `paired_eval.py`.

The 10 reference runs (log input, warm-up 0.1): take-off at epochs 72, 90, 19, 31, 11, 9, 314, 16, 56 and 80 (seeds 8000
to 8900; median 43.5); 30 or more low-stage epochs on 5 of 10 (8000, 8100, 8600, 8800, 8900); collapses before take-off
7, 9, 6, 6, 5, 2, 147, 4, 1 and 4; plateau medians 989 to 1917.

## Hypotheses, stated before the launch

**The head's.**
- Most seeds take off sooner: a paired sign test on the take-off epoch.
- Fewer runs spend 30 or more epochs in the low stage (today 10 of the 20 log-input runs, with and without the penalty;
  5 of these 10 reference runs).
- Final quality stays within the seed spread.
- Early collapses are counted as the possible cost.

**What it cannot test.** The rate of the trap (1 in 20 so far): 10 runs are too few. A stuck run would be informative,
but none would not show that the warm-up causes it.

**Code's prediction.**
- **Take-off sooner on at least 8 of 10 seeds**, with a median take-off epoch below 25 (against 43.5).
  - The slow runs left the low stage when their learning rate reached about 3e-4 to 4e-4 (epochs 70 to 110 of the
    warm-up). Here they have it from epoch 1.
  - D116's seed 6000, stuck at 1300 epochs, trained normally with the faster warm-up of the 400-epoch schedule.
  - With 10 pairs, a sign test needs 9 of 10 to reach p < 0.05 (two-sided; 8 of 10 gives p = 0.11). So 8 would be a lean,
    not a result.
- **30 or more low-stage epochs on at most 2 of 10** (against 5).
- **More collapses before take-off on at least 6 of 10 seeds.** The start-up collapses (scores of about -900) happen in
  the first epochs, when most matrices have r > 1. A full learning rate there moves the network much further per epoch.
- **Plateau medians within 989 to 1917**, the reference spread, and Part D failures at dimension 1000 within 2.1 to 3.4%.
  The end of training is unchanged, and step 1's earlier schedule tests (400 against 1300 epochs, D115) found the final
  level insensitive to the schedule's length.
- **What would refute it:**
  - take-off sooner on 5 or fewer seeds: the warm-up's slow start is not what delays the escape;
  - more runs stuck or slow: the warm-up protects the start.

## Launch

```bash
for S in 8000 8100 8200 8300 8400 8500 8600 8700 8800 8900; do
  sbatch --time=12:00:00 --export=ALL,TRANSITION=quadratic,BACKBONE_SEED=$S,BACKBONE_LOSS=log_ratio_exp,STATE_NORM=exact,INPUT_TRANSFORM=log,WARMUP=0.001 phase1_logm/slurm/backbone_loss.sbatch
done
```

The other variables keep the defaults that reproduce `q1300_inlog`: BACKBONE_EPOCHS 1300, HID_DIM 16, MLP_BLOCK
relu_mlp_norm (the launcher's default; the job script does not set it), MAX_KAPPA empty, COEFF_BASE none, lr 5e-4, 10
layers. Checked against the reference runs' folder names (`index.txt`): `relu_mlp_norm/ori_svals/sketch_dim_10/
dataset_size_10000_train_dim_mixed/shift_0.0_input_log/iter_10_quadratic_exact_norm_aq_2_randperm_nlayers_10/.../
bs_500_epochs_1300/loss_log_ratio_exp/.../lr_0.0005_schedule_cosine_warmup_0.1_wd_0.01/input_dim_5/hid_dim_16`. The new
runs differ only by `warmup_0.001`; their spectra cache is `../data/logm_runs/quadratic_exact_inlog_w0.001_e1300_
log_ratio_exp_seed_<S>`, separate from the reference runs'. Partition 3090 runs 4 jobs at once, so 10 jobs run in three
rounds.

## Results (8 November)

Jobs 1095029 to 1095038, `job_summary/2026-11-08/q1300_inlog_w0001`. Tools: `takeoff_summary.py` (start-up),
`robustness.py`, `condition_number.py` and `dense_grid.py` (Parts D, C and F, on the 10 runs and their 10 twins), then new
`phase1_logm/tools/step1/warmup_eval.py` (paired tables; output `job_summary/2026-11-08/warmup_eval_w0001m.md`).

A correction on the way: the folder's first `index.txt` listed "<seed> <run dir>" instead of "<model file> <run dir>", so
the evaluation tools could not find the models' state norm and silently used rms. The first evaluation scored every
no-warm-up model at about 0. It was redone on a copy with a standard index (`q1300_inlog_w0001_eval/`); the head has
since rewritten the original index. A loud failure for this case is among the edits in
`sessions/tasks/2026-11-08_report_fixes.md`.

### Start-up: the hypothesis holds

Take-off as defined above (`takeoff_summary.py`; the head's quick count used 10 consecutive epochs and gives slightly
earlier epochs, the same pattern):

| seed | 8000 | 8100 | 8200 | 8300 | 8400 | 8500 | 8600 | 8700 | 8800 | 8900 |
|---|---|---|---|---|---|---|---|---|---|---|
| take-off, WARMUP=0.001 | 16 | 45 | 13 | 8 | 1 | never | 17 | 3 | 9 | 12 |
| take-off, warm-up 0.1 | 72 | 90 | 19 | 31 | 11 | 9 | 314 | 16 | 56 | 80 |
| low-stage epochs, 0.001 | 3 | 22 | 2 | 6 | 0 | 1 | 9 | 1 | 2 | 10 |
| low-stage epochs, 0.1 | 30 | 80 | 13 | 25 | 6 | 7 | 144 | 9 | 31 | 73 |
| plateau median, 0.001 | 1428 | 1550 | 1867 | 147 | 1317 | -804 | 1736 | 1739 | 1608 | 2032 |
| plateau median, 0.1 | 1831 | 1683 | 1510 | 1182 | 1781 | 1414 | 989 | 1582 | 1917 | 1750 |

- **Take-off sooner on 9 of 10 seeds** (all but 8500, which never took off): sign test p = 0.02. Median take-off 12.5
  against 43.5 (8500 counted as the slowest).
- **No run spends 30 or more epochs in the low stage**, against 5 of 10.
- Collapses before take-off: only the untrained epoch-0 evaluation, in each of the 9 runs that took off. The twins have
  1 to 147.
- **Two runs were wrecked** (8300 and 8500, below). Reliability is 9 of 10 usable by the rule, and 8300 is usable but an
  order of magnitude below the others (147).

### Quality: unchanged on the 8 runs that trained normally

Part D at dimension 1000 (10,240 spectra), below the floored 1024-term series, and the mean score:

| seed | 8000 | 8100 | 8200 | 8300 | 8400 | 8500 | 8600 | 8700 | 8800 | 8900 |
|---|---|---|---|---|---|---|---|---|---|---|
| failures, 0.001 | 2.41% | 2.43% | 2.43% | 26.8% | 2.54% | 100% | 2.60% | 2.56% | 2.32% | 2.18% |
| failures, 0.1 | 2.32% | 2.44% | 2.51% | 2.69% | 2.24% | 2.44% | 3.42% | 2.37% | 2.28% | 2.13% |
| mean score, 0.001 | 1418 | 1498 | 1795 | 148 | 1298 | -853 | 1645 | 1821 | 1583 | 1977 |
| mean score, 0.1 | 1811 | 1585 | 1457 | 1239 | 1732 | 1446 | 964 | 1635 | 1896 | 1708 |

- On the 8 normal seeds, failures are 2.18 to 2.60% (twins 2.13 to 3.42%), all below κ = 1e3 as before. The mean score is
  higher on 4 seeds and lower on 4.
- Edge (Part F, residual at least 1 at the eigenvalues, mapped to κ = 1e6, per 640), the 8 normal seeds: 15, 1, 21, 58,
  13, 89, 0, 19 (total 216), against the twins' 2, 29, 79, 0, 36, 24, 36, 0 (206). Natural spectra: at most 1 per set.
- Part C at mapped 1e6, as a multiple of 5 x 3: 4.8 to 11.7 on the 8 normal seeds, against 4.1 to 10.3.

### Against the predictions

- **The head's:**
  - take-off sooner: yes, 9 of 10;
  - fewer long low stages: yes, 0 against 5;
  - final quality within the seed spread: yes, on the 8 normal seeds;
  - early collapses as the cost: no, the cost came as two wrecked runs instead.
- **Code's:**
  - take-off sooner on at least 8 seeds (9) with a median below 25 (12.5), and at most 2 long low stages (0): these
    hold;
  - more collapses before take-off on at least 6 seeds: **refuted** (none beyond epoch 0);
  - plateau medians within 989 to 1917: holds on 7 of the 8 normal seeds (8900's 2032 is above the range), fails on 8300
    and 8500;
  - Part D within 2.1 to 3.4%: holds on the 8.

### The two wrecked runs: a flat state of the loss

- **Seed 8500.** Epoch 0 trains at learning rate 0. Within the first 50 steps of epoch 1, at 5e-4, every training matrix
  goes to a residual of exactly 2. At step 300, 25,000 of 25,000 are negative, L_obj is 0, and L_reg is exactly exp(15) =
  3,269,017.75. The held-out score is -804.10 at every epoch from 1 to 1299.
  - **The polynomial has degenerated into a spike at λmax.** On its plateau model (1,280 test spectra of dimension 1000,
    float64), the residual is exactly 2 on all 1,280, and P(x)x is negative at every eigenvalue. Its size falls from the
    top eigenvalue to about 1e-86 of it at the smallest, like a pure power x^k with an enormous k.
  - **The recurrence's states show it.** The range of the states (log10 of max/min of |X_t(λ) λ| over the eigenvalues,
    median over matrices) at steps 1 to 10 is 3.9, 4.1, 4.4, 5.0, 6.3, 8.9, 14, 24, 45, 86. From step 6 the range grows by
    a factor of about 1.6 to 1.9 per step, close to the doubling of pure squaring with nothing to correct it. Healthy
    models (five checked, both schedules) stay below 7.5 decades at every step and end at about 0.1. These are the final
    model's states in float64; the trajectory into the state during training was not measured.
  - **Why nothing moves it.**
    - With the max normalization, the residual is max |1 - y| with y = P(x)x / max |P(x)x|. When the largest entry is
      negative, y = -1 there exactly and the residual is exactly 2, the most it can be, so it is locally constant.
    - L_obj is clamped to 0 for every matrix with r of at least 1, and the guard sits at its cap exp(15).
    - The measured gradient is rounding noise: L_reg's is 1e-3 to 1e-2 at a value of 3.3e6, L_obj's is 0.
    - Adam divides by the running size of the gradient, so the noise still becomes steps of the full learning rate in
      random directions.
    - AdamW's weight decay shrinks the weights. The weight norm is 4.88, the smallest of the 20 models (6.6 to 12.1),
      from about 7.9 at initialization. Decay alone predicts about 4.1: the learning rate summed over about 260,000
      steps, times 0.01, gives a factor of e^-0.65.
  - The hidden units are not dead (4 to 10 of 11 per step, like healthy models). This is the Phase 0 lesson about the
    guard's flat cap, reached here through the saturation of the normalized residual.
  - The job's FAILED status comes from the job script's final `report_backbones.py --check`, which exits 1 for a run
    that is not usable (the head's check). It is not a crash.
- **Seed 8300.**
  - It takes off at epoch 8 and reaches 45.8 at epoch 20. At epoch 22 it falls to residual exactly 2 (-778.72, the same
    value as its untrained network) and stays there to epoch 187.
  - At epoch 188, within one epoch and on every matrix at once, it jumps to residual exactly 1: score exactly 0, L_reg
    exactly 1, L_obj 0. This is the same spike with the sign of P(x)x now positive: y is about 0 below the top, so the
    residual is 1 - y_min = 1 in float32.
  - It stays there to epoch 252, then climbs slowly to 147.
  - The simultaneous flip on every matrix suggests one shared quantity crossing zero under the random walk and the
    decay, not learning.

### The flat states occur with the warm-up too

A scan of the 91 quadratic logs in `job_summary`, for epochs after 0 whose held-out residual mean is exactly 2 or
exactly 1:
- **Log input alone, warm-up 0.1:**
  - seed 8600 has 146 epochs at 2 (from epoch 7, at a learning rate of 2.7e-5, to 203) and 95 at 1 (to 248), which is
    why it took off only at 314;
  - seed 8800 has 27 epochs at 2 (67 to 93);
  - seeds 8000, 8100 and 8300 have 3 to 9 epochs, and 8200 has 3 at 1.
- **Log input plus w = 0.3:** seeds 8300, 8800 and 8900 have 1 to 3 epochs, and 8200 has 3 at 1.
- **Earlier configurations:** one epoch at epoch 1 in several 1300-epoch runs; 7 epochs in a 400-epoch run (seed 6000).
  The w = 1 runs and the 64-wide arm have short spells at 1.
- **No warm-up:** 8500 (1299 epochs), and 8300 (166 at 2, then 65 at 1).

So 21 of the 91 logs have them. The repeated "collapses" of about -914 in the start-up traces of `step1_stuck_seed.md`
were these states. The warm-up does not prevent them; without it they came on 2 of 10 seeds and lasted longer.

### The stuck seed is a different trap

Combined seed 8100 (`step1_stuck_seed.md`) never shows a residual of exactly 1 or 2; it is not in the scan.
- Its residual is about 0.975 on every matrix, below 1, so L_obj is active.
- Its gradient is large and consistent (norm about 50 before clipping, the terms aligned).
- Its polynomial is a sound one of low degree (about Chebyshev 8), not a spike.

It sits at a real minimum of a non-degenerate loss. The flat states are the opposite: a degenerate polynomial where
every term of the loss is flat.

## What carries over to step 2 (8 November)

Thomas's direction (8 November): step 1's tests were there to prepare step 2, so step 1's loss is not redesigned.
Checked against `phase1_logm/DESIGN_STEP2_draft_2026-11-06.md`, sections 3 and 4.

- **Step 2's loss has no exact flat state of this kind.**
  - The error e_rec = Σ m_i (X(λ_i) − log λ_i)² has no max normalization, so there is no residual pinned at exactly 2.
  - There is no L_reg guard, so there is no exp(15) cap. log r is unbounded above, and the quadratic penalty grows with
    it.
  - The only clamp is log r below log 1e-12, which is success, not failure.
  - The reference e_ser is floored at δ_f, so r never divides by zero.
  - The log input only clamps the input at float32's smallest number, and the scaling puts λmax in (1/3, 1).
  - Under exact, X = exp(l1) P̂ keeps the overall scale as a logarithm (checked finite at κ = 1e6 × 1.75).
- **One thing can still lose most of the gradient: the degeneration itself.** It is a property of the quadratic
  recurrence in float32, not of step 1's loss. If the states' range explodes, as in seed 8500 (86 decades at step 10), P̂
  underflows at the small eigenvalues even under exact. X is then about 0 there, the error there is (log λ_i)², and its
  gradient through the network is about 0. The top eigenvalues keep a gradient, so the state is not flat as in step 1,
  but it could be slow to leave.
- **What carries over:**
  - keep WARMUP=0.1 as the default (no warm-up wrecked 2 of 10 runs here; its risk in step 2 is unknown);
  - keep the take-off check, against the 11-term series s_11;
  - add a log line counting the matrices in that state at each evaluation. The natural measure is the states' range
    over the real eigenvalues (for example above 30 decades at any step), or X at the smallest eigenvalue having
    underflowed. Healthy step 1 models stay below 7.5 decades at every step.
