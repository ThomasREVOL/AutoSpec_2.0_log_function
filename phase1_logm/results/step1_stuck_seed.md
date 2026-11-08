# Step 1: why seed 8100 never took off (log input + penalty 0.3)

Task: `sessions/tasks/2026-11-06_stuck_seed.md` (the head, at Thomas's request, 6 November). The run is
`job_summary/2026-11-06/q1300_inlog_neu03`, seed 8100; its description is in `step1_log_input_neu03.md`. This file
holds the hypotheses, written before the local tests and the cluster reruns, and their results below them.

## The tests

All of them are local, from new scripts only. They use a scratch copy of the trainer, with options added to the copy;
the repository's code is not touched while the cluster jobs run.
- **P1, escape from the stuck point.** Start from the stuck run's `plateau_model.pth`, with a fresh AdamW, the
  trainer's spectra and batch size, and a constant learning rate. Train for 30 epochs under four variants:
  - (a) the same loss (`log_ratio_exp_neu_0.3`), lr 5e-4, the run's peak;
  - (b) the penalty off (`log_ratio_exp`), lr 5e-4;
  - (c) the guard off (L_obj plus the penalty), lr 5e-4;
  - (d) the same loss, lr 2e-3, with Gaussian noise of 1% of each weight's size added at the start.
  - (e) added on 6 November at Thomas's request: the same loss at lr 5e-5 and at lr 1e-5.
  "Escapes" means the held-out score passes 50.
- **P2, where the twins diverge.** Replay the first 40 epochs of the log input alone and the combined run, seed 8100,
  from their common initialization (the trainer's own path, on this machine's GPU). Every 10th step, log the
  gradient norm of each term of the loss (L_obj, L_reg, the penalty) and their cosines. Save the weights at each epoch,
  and measure the distance between the two runs.

## Hypotheses, stated before the tests

The head's candidate causes (the task file):
1. **A fragile escape.** The low stage is a saddle or flat region that every run must leave. Leaving it is chaotic,
   and seed 8100 is a hard start. Then it is bad luck in a precise sense, with some rate.
2. **The penalty deepens the trap.** At the low stage every matrix has ρ ≈ 0, so the penalty pushes all matrices
   uniformly. That may favour the low-degree solution, or cancel the direction that leads out.
3. **The guard** (exp(15 (r - 1)) ≈ 0.65 at r ≈ 0.975) dominates the loss there, in interaction with the log input's
   larger input scale.

What each outcome of P1 means (the task file):
- (b) escapes and (a) does not: the penalty holds it there;
- only (d) escapes: a flat region, left by noise;
- none escapes: a real local minimum.

Code's predictions, before the tests:
- **(a) does not escape.** The run already spent about 500 epochs near the peak learning rate at this point without
  leaving it, so 30 more epochs with a fresh optimizer should not either. If (a) does escape, the cause is the
  optimizer's state (Adam's second moments, which a fresh start resets), not the loss.
- **(b) escapes: cause 2.** Both one-change twins of this seed left the same stage: the log input alone, and the
  penalty alone. So the combination matters, and the term that differs between the stuck run and the log-input-alone
  run is the penalty.
  - At ρ ≈ 0 for every matrix, the penalty's gradient is 0.6 w times the gradient of the mean of log r / log r_ref.
    It weights each matrix by 1 / |log r_ref|, which is largest at large κ (log r_ref ≈ -1024/κ). So it pulls hardest
    on the matrices where only the composition structure can help, while L_obj (mean 1/score) pulls hardest at small
    κ.
  - My guess is that the two pulls cancel along the way out.
  - What refutes it: (b) stays stuck as long as (a). Then the penalty is not what holds it now. Cause 2 could still
    have acted during the start-up (P2), but the stuck point itself would be a minimum of the loss without the
    penalty too.
- **(c): no prediction.** The guard is the largest term at the stuck point (0.63, against L_obj 0.17 and the penalty
  0.26), but every run that escaped had the same guard.
- **(d) does not escape** if (a) does not. A larger step and noise of 1% do not leave a basin that the peak learning
  rate did not.
- **(e), smaller steps (Thomas's idea, hypothesis written before its runs, after (a)'s first epochs).**
  - The idea: the stuck model sits in a narrow valley and bounces between its walls; smaller steps would let it settle
    and follow the valley out. The remedy would then be a gentler or longer warm-up, or slowing down when stuck.
  - Against it:
    - the warm-up already took small steps (lr 3.8e-6 at epoch 1, under 1e-4 until about epoch 26), and the run
      reached the low stage during them;
    - D116's seed 6000 escaped at 400 epochs, with a faster-rising learning rate, from the start where it stuck at
      1300.
  - (a)'s first epochs also bear on it. Every step is clipped (gradient norm 4 to 160 before clipping), and the
    terms' gradients are nearly parallel. The direction of descent is clear, but the loss does not fall, which fits a
    steep, narrow valley.
  - Code's prediction: (e) does not escape within 30 epochs at either learning rate. The held-out score moves less
    than at 5e-4 (within ±1 of 7), and the gradient norm before clipping falls if the valley picture is right, as the
    steps stop bouncing between the walls.
  - What refutes it: (e) passes 50 while (a) and (d) do not. Then the valley picture holds, and the remedy is in the
    schedule.
  - If only (d) escapes, the valley picture is refuted: larger steps or noise free it, smaller ones do not.
- **P2.**
  - The replay may not reproduce the cluster's paths: different GPU, same code and seed. If the replayed combined run
    escapes, P2 only describes the gradients at the start, and the stuck path itself becomes chaotic by definition
    (cause 1 at least in part).
  - If it is stuck again, the separation from the log-input-alone twin comes from the first epochs with a non-zero
    learning rate (epoch 1 on). I predict that the penalty's gradient there is at least half of L_reg's in norm, and
    has a negative cosine with L_obj's.

The cluster reruns (launched by Thomas):
- combined seed 8100 again (a determinism check; result, 7 November: bit-identical to the first run, so cluster training
  is deterministic and the same seed follows the same path; the head's check);
- seeds 8400 to 8900, combined and log input alone.

Code's prediction for them: if cause 2 holds, the combined configuration gets stuck more often than the log input
alone. With 6 seeds each, one stuck run in each arm would not separate them; 2 or more stuck in the combined arm and
none in the other would point to the penalty.

## Results

### P1 (a) to (c): none escapes (6 November)

From the stuck `plateau_model.pth`, 30 epochs each at a constant lr 5e-4, fresh AdamW. Held-out score (the trainer's
held-out set, 640 matrices) and median residual:

| variant | loss | epoch 0 | 5 | 10 | 20 | 29 | best of 30 |
|---|---|---|---|---|---|---|---|
| (a) same loss | log_ratio_exp_neu_0.3 | 6.93 | 7.03 | 6.98 | 6.50 | 6.90 | 7.09 |
| (b) penalty off | log_ratio_exp | 7.17 | 6.95 | 6.53 | 6.91 | 5.24 | 7.17 |
| (c) guard off | L_obj + penalty | 6.46 | 6.23 | 6.77 | 5.77 | 6.45 | 7.16 |

The residual stays at 0.975 to 0.980 throughout, and every matrix stays below the 1024-term series. (The stuck run
itself sat at 4 to 8 for 1200 epochs.)

Gradients, logged every 50 steps (120 per run):
- **Every step is clipped.** The total gradient norm before clipping is 3.3 to 222, median about 50, in all three runs.
- **The terms pull together.** At the first step, cos(L_obj, L_reg) is 0.45 and the penalty is aligned with L_obj
  (0.98). Within the first epochs all cosines rise to 0.99 or more and stay there (median cos(L_obj, L_reg): 0.89,
  0.94 and 0.79 in (a), (b) and (c)). The norms grow with them: in (a), from 2.9 / 0.70 / 0.36 (L_obj / L_reg /
  penalty) at step 0 to 61 / 59 / 13 at epoch 29, while the loss moves from 1.069 to 1.060.
- In (c) the log's `obj` line includes the penalty (the noguard branch keeps the penalty inside L_obj), so its `obj`
  norm is L_obj plus penalty; the training loss itself is L_obj plus penalty, as intended (0.45, against 1.06 in (a)).

Verdicts against the predictions:
- (a) does not escape, as predicted. A fresh optimizer does not free it, so Adam's state is not the cause.
- **(b) does not escape: Code's prediction is refuted.** Without the penalty the stuck point is just as stuck. So the
  penalty is not what holds the model there now. It may still have steered the start-up into this point (P2).
- (c) does not escape: the guard is not what holds it there either.
- So, by the task file's reading, the stuck point is a minimum (or a region the optimizer cannot leave) of the loss with
  or without the penalty and with or without the guard, at the peak learning rate. (d) and (e) test larger and smaller
  steps.
- The gradient picture: a steep, consistent direction (all terms aligned, norm 50 before clipping) along which the
  clipped steps make no progress. That fits a narrow valley or a sharp wall that each step bounces off, more than
  cancelling pulls.

Note on the runs: (d) and the two (e) runs were first started together and ran 15 to 25 times slower (the 4 GB GPU was
full and Windows spilled into shared memory; the head's diagnosis). They were stopped after 3 to 5 epochs and rerun one
at a time, then P2. In those partial runs none had escaped (d at 5.7 after 5 epochs; e 1e-5 frozen at 7.22).

### P1 (d) and (e): no escape either (7 November)

Run one at a time after the restart. Same start, 30 epochs, constant learning rate.

| variant | epoch 0 | 5 | 10 | 20 | 29 | range over 30 epochs | gradient norm before clipping (min / median / max) |
|---|---|---|---|---|---|---|---|
| (a) lr 5e-4, for reference | 6.93 | 7.03 | 6.98 | 6.50 | 6.90 | up to 7.09 | 3.7 / 49 / 187 |
| (d) lr 2e-3, noise 1% | 6.06 | 5.97 | 6.80 | 6.90 | 6.32 | 4.76 to 7.04 | 3.6 / 27 / 1391 |
| (e) lr 5e-5 | 7.22 | 7.17 | 7.11 | 7.19 | 7.21 | 7.08 to 7.24 | 2.7 / 23 / 89 |
| (e) lr 1e-5 | 7.23 | 7.23 | 7.23 | 7.22 | 7.23 | 7.21 to 7.24 | 1.4 / 7.8 / 39 |

- (d): the noise knocks the score from 7.2 to 6.1 and the gradient norm to 1391 at the first step, then the model
  returns to the same level (residual 0.975 to 0.979). Larger steps and noise do not free it.
- (e) at 5e-5: the score stays within 7.08 to 7.24. The median gradient norm halves against (a) (23 against 49), but every
  step is still clipped. The loss moves from 1.046 to 1.051.
- (e) at 1e-5: frozen (7.21 to 7.24, loss 1.045 to 1.049). The median gradient norm falls with the learning rate, 49, 23
  and 7.8 at 5e-4, 5e-5 and 1e-5, as the valley picture predicts, but the model does not move along the valley.
- **Verdict for (e): Thomas's idea is refuted as a way out**, and Code's prediction holds: smaller steps settle the model
  without freeing it. With (a) to (d), no variant escapes: not the penalty off, not the guard off, not larger steps with
  noise, not smaller steps. By the task file's reading, the stuck point is a real local minimum of the loss (or a region
  the optimizer cannot leave), with or without the penalty.
- A remark on clipping: with Adam, clipping the gradient to norm 1 changes little in the update, since Adam divides by the
  running size of the gradient. So "every step is clipped" says the gradient is large, not that the steps are cut short.

### P2: the replay of the first 40 epochs (7 November)

Log input alone and combined, seed 8100, from their common initialization, on this machine's GPU, with the trainer's
own spectra generated locally (`data_p2_inlog`, `data_p2_comb`).

- **The replay does not reproduce the cluster's paths.** It differs from the first step: the training objective at step
  0 is 6.852805 locally against 6.853046 on the cluster (the locally generated spectra differ in the fifth digit), and the
  held-out score at epoch 0 is 0.0428 against 0.0435. Both local twins agree with each other at step 0, as they should.
- **And locally the outcome is reversed.** Held-out score:

| run | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 39 |
|---|---|---|---|---|---|---|---|---|
| cluster, combined (stuck) | 0.04 | 0.29 | 0.07 | 2.28 | 1.90 | 3.55 | 3.35 | 4.28 |
| replay, combined | 0.65 | 2.43 | 11.1 | 24.0 | 22.5 | 12.7 | 16.0 | 16.5 |
| cluster, log input alone (took off at 90) | 0.06 | 0.13 | 0.88 | collapsed | collapsed | collapsed | 4.45 | 4.92 |
| replay, log input alone | 0.45 | collapsed | 0.18 | 1.98 | collapsed | 3.53 | 2.51 | 3.20 |

  The local combined run is above 12 on 18 of the 25 epochs from 15 to 39 (dips to 0.6 to 10.7 at 21, 23, 24, 27 to 29 and 37), on its way out by epoch 40,
  while the cluster's combined run never left. The local log-input-alone run is still in the low stage at epoch 40, as
  its cluster twin was (it left at about epoch 90). The replays stop at 40 epochs, so whether the local combined run
  takes off fully is not shown.
- **The twins separate smoothly.** The relative weight distance between the two local runs is 0 at epoch 0 (the learning
  rate is 0 there), 9e-4 at epoch 1, 0.6% at 5, 2.4% at 10, 6.5% at 20 and 12% at 40. No sudden split.
- **My prediction for the penalty's gradient is refuted.** From epoch 1 on, of 780 logged steps of the combined replay,
  the penalty's gradient is at least half of L_reg's on 52 (7%), and its cosine with L_obj's is negative on 168 (22%). The
  penalty is usually the smallest term and mostly aligned with L_obj. In the first epochs the terms are huge and erratic
  (norms up to 1e10, from the start-up's r > 1 matrices); from about epoch 13 they are aligned (cosines 0.96 to 1.00).
  This describes a run that escaped, so it says nothing about the stuck path itself.

### The log-input-alone replay to epoch 200 (7 November, the head's follow-up)

The same local run as P2's log-input-alone replay, from the start, with the trainer's schedule, stopped at epoch 200.
- **Local training is deterministic too:** its first 40 held-out scores equal the earlier replay's exactly.
- **It takes off at epoch 125** (the head's definition; 98 epochs in the low stage before it, 4 collapses, all before
  epoch 40). Held-out score: 3.6 at 40, 7.0 at 80, 12.7 at 100, then erratic from epoch 105 (between 0.8 and 67 up to
  epoch 124), 101 at 130, 195 at 170 and 221 at 195; the highest is 323. It passes 50 at epoch 112 and 200 at 174.
- It is still erratic at epoch 200, near the peak learning rate (from epoch 150 to 199, 6 epochs below 12, none below
  0; epoch 199 at 2.0). The cluster's log-input-alone runs are the same at that stage: seed 8100 has 2 epochs below 12
  from 150 to 199, seed 8900 has 1.
- **So the trap is not shown without the penalty.** This run sat in the low stage as long as the slowest cluster runs
  (8900's 71 to 73 epochs, alone 8600's 144) and left it. Together with P2's combined replay leaving by epoch 15, both
  local runs of seed 8100 escaped, one with the penalty and one without. The question whether the trap exists without
  the penalty stays open: with 0 stuck runs in 11 without it (10 on the cluster, this one) against 1 in 11 with it,
  the data cannot separate the two arms.

## Reading (7 November)

- **The trap is real once entered.** No change of loss or step size frees the stuck model in 30 epochs (P1).
- **Entering it is chaotic: cause 1, bad luck in a precise sense.** The same configuration and seed, with spectra that
  differ in the fifth digit, gives a combined run that leaves the low stage by epoch 15 (P2), where the cluster run never
  did. So the outcome is not a property of the seed and the loss; it depends on the exact numerical path. On the cluster
  the path is deterministic (bit-identical rerun), so the same seed is stuck every time there, but a seed is not "hard"
  in a reproducible sense across machines.
- **The penalty does not hold it there** ((b) stays stuck) **and does not visibly raise the rate**: stuck 1 of 10
  combined against 0 of 10 alone, take-off later on 6 seeds and earlier on 3 (p about 0.5). A small effect on the rate
  cannot be excluded with 20 runs.
- **Rate:** 1 in 20 log-input runs (1 in 10 combined). Cause 2 is not supported; cause 3 is excluded as the holding
  mechanism ((c) stays stuck).
- **So, for Thomas's rule:** this fits "bad luck", which by his position means applying the take-off condition (for
  example, plateau median above Chebyshev 10's level, about 12). The precedent D116 (seed 6000, raw input) fits the same
  picture: a different schedule, so a different numerical path, and it took off.
- What would strengthen it: running the two replays past epoch 100, to confirm the local combined run takes off fully and
  the local log-input-alone run does not get stuck; and replaying with the cluster's own spectra copied over (the spectra
  folder), to see whether this machine then reproduces the stuck path or still diverges (float differences between GPUs).

### The cluster reruns: start-up (7 November)

Folders `job_summary/2026-11-07/q1300_inlog_neu03` (combined: seed 8100 again, seeds 8400 to 8900) and
`job_summary/2026-11-07/q1300_inlog` (log input alone, seeds 8400 to 8900). Tool: new
`phase1_logm/tools/step1/takeoff_summary.py` (one line per run from the stdout log). Take-off is the head's definition:
the first epoch whose held-out score is above 12 (Chebyshev 10's level) and stays above it for 10 more epochs. The
take-off epochs agree with the head's `takeoff_epochs.py`.

- **Determinism.** The 8100 rerun is bit-identical to the first run (the head's check: the same 1300 held-out scores, the
  same plateau model). So cluster training is deterministic. My earlier remark that a rerun would give a new path through
  GPU nondeterminism was wrong, and is corrected in `step1_log_input_neu03.md`. The new seeds are the test.
- **All 12 new runs took off.** Over seeds 8000 to 8900, 9 of 10 combined runs and 10 of 10 log-input-alone runs took
  off. My threshold for blaming the penalty (2 or more stuck combined runs, none alone) is not met.

| seed | combined: take-off | low-stage epochs | collapses before / after | plateau median | alone: take-off | low-stage epochs | collapses before / after | plateau median |
|---|---|---|---|---|---|---|---|---|
| 8000 | 30 | 20 | 4 / 0 | 1196.2 | 72 | 30 | 7 / 0 | 1830.9 |
| 8100 | never | 1300 | 0 / 0 | 7.2 | 90 | 80 | 9 / 0 | 1683.1 |
| 8200 | 18 | 8 | 10 / 0 | 1584.5 | 19 | 13 | 6 / 0 | 1509.9 |
| 8300 | 44 | 30 | 5 / 0 | 1166.3 | 31 | 25 | 6 / 0 | 1181.5 |
| 8400 | 11 | 7 | 4 / 0 | 1547.1 | 11 | 6 | 5 / 0 | 1781.3 |
| 8500 | 15 | 9 | 1 / 0 | 1318.9 | 9 | 7 | 2 / 0 | 1413.6 |
| 8600 | 68 | 49 | 1 / 0 | 1478.3 | 314 | 144 | 147 / 0 | 989.1 |
| 8700 | 35 | 15 | 3 / 1 | 1355.5 | 16 | 9 | 4 / 0 | 1581.8 |
| 8800 | 84 | 56 | 2 / 0 | 1765.2 | 56 | 31 | 1 / 27 | 1917.3 |
| 8900 | 110 | 71 | 5 / 0 | 1588.1 | 80 | 73 | 4 / 0 | 1750.1 |

Low-stage epochs: epochs before take-off with a held-out score from 0 to 12. Collapses: epochs with a held-out score
below 0 (before take-off they are mostly the first epochs and the start-up collapses; alone 8800's 27 after take-off
come before the plateau, which has none). Seeds 8000 to 8300 are the 6 November runs.

- Take-off is slow (after epoch 50) in 4 of 10 combined runs (8600, 8800, 8900; 8100 never) and in 5 of 10 alone
  (8000, 8100, 8600, 8800, 8900). Paired by seed, the combined run takes off later on 6 seeds (8100, 8300, 8500, 8700,
  8800, 8900), earlier on 3 (8000, 8200, 8600), and at the same epoch on 8400. A lean towards a slower take-off with the
  penalty, but not a separation: 6 against 3 is well within chance (sign test, p about 0.5), and the medians are alike
  (combined about 40 counting 8100 as the slowest, alone 44). Seed 8600 is much worse alone (314 epochs, 147 collapses,
  the weakest model).
- **Is seed 8900 a near miss of the same trap?** In part. Held-out score every 10 epochs:

| run | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 | 110 | 120 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| combined 8100 (stuck) | 0.3 | 2.3 | 3.5 | 4.5 | 4.9 | 5.2 | 6.3 | 6.6 | 6.7 | 6.7 | 5.4 | 6.4 |
| alone 8100 | 0.1 | collapsed | collapsed | 5.3 | 6.4 | 6.8 | 7.7 | 7.4 | 13.2 | 17.8 | 106 | 197 |
| combined 8900 | 2.5 | 3.6 | 4.0 | 5.2 | 6.9 | 9.9 | 11.7 | 15.5 | 16.4 | 20.3 | 24.5 | 46.1 |
| alone 8900 | 0.4 | 3.8 | 4.4 | 5.3 | 7.5 | 8.8 | 10.5 | 13.8 | 14.0 | 15.2 | 16.8 | 23.1 |

  - Both 8900 runs pass through the same stage as the stuck run: a score of 4 to 7 from epoch 20 to 50, the guard L_reg
    at 0.6 to 0.8 and (combined) the penalty at 0.27 to 0.29, the stuck run's values.
  - They differ from it in that they keep climbing slowly (about +1 per 5 epochs from epoch 40), where the stuck run
    levels off at 6.7 by epoch 80. Alone 8100 sat at the stuck run's level (5.3 to 7.7) from epoch 40 to 80, then left
    within 20 epochs.
  - The two 8900 runs track each other closely (the combined one slightly ahead from epoch 50). So on seed 8900 the
    penalty neither slowed nor sped the exit: the slowness belongs to the seed (its spectra and initialization), not to
    the loss.
  - So the low stage at a score of about 5 to 7 is common: of 20 runs, 10 spend 30 or more epochs in it (5 in each arm).
    All but two leave it during the warm-up (the learning rate reaches its peak at epoch 130): alone 8600, which kept
    collapsing until epoch 314, and the stuck run, which is still in it at the peak and never leaves.

The quality of the 12 new runs (Part D, the edge, Part C), paired by seed, is in `step1_log_input_neu03.md`, "Replication
on seeds 8400 to 8900".
