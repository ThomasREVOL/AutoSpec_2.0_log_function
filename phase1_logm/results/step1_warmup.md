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

## Results

(To come.)
