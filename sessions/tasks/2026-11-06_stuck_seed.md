# Task for Code, 6 November: why seed 8100 never took off (log input + penalty 0.3)

**From:** the head (`autospec-2-0-log-function-dc`), at Thomas's request. Thomas is offline for 24 hours from
6 November. He wants the cause, not only a rate: "leave no possibility of it not being bad luck".

Read first: `phase1_logm/results/step1_log_input_neu03.md` (yours) and CONTEXT.md under decision D141.

## What is known

- **The run.** Combined seed 8100 (`job_summary/2026-11-06/q1300_inlog_neu03`) scores 4 to 8 from about
  epoch 100 to the end, with a residual of about 0.975 on every matrix.
- **The low stage.** Every run of that seed passes through this stage: L_obj about 0.2 to 0.4, L_reg about
  0.65, penalty about 0.27. Combined 8000 leaves it by epoch 20; log input alone 8100 and w = 0.3 alone 8100
  leave it by about epoch 100. Combined 8100 never does.
- **The twins.** Log input alone 8100 and combined 8100 share the same initialization and the same spectra;
  only the loss differs. So the two trajectories start identical and diverge because of the penalty term,
  directly or through chaos.
- **Ruled out by the head (`dead_units.py`, scratch).** The stuck network is not dead and not
  input-independent.
  - It has 1 to 8 dead hidden units of 11 per step, fewer than the healthy runs (4 to 10).
  - Its coefficients vary across matrices as much as the healthy log-input models' (median relative spread
    0.11 to 0.44 per step, against 0.08 to 0.59).
  - It is stuck at a bad polynomial: its score of about 7 is that of a Chebyshev polynomial of degree about
    8, so it never learned to compose.
- **A precedent.** Seed 6000 at 1300 epochs (D116, raw input, cond penalty) sat at a median of 9.67. With
  the same spectra and starting network it trained normally at 400 epochs, whose warm-up is shorter. So
  escaping the low stage can depend on details of the training dynamics.

## Candidate causes

1. **A fragile escape.** The low stage is a saddle or flat region every run must leave by finding the
   composition structure. Leaving it is chaotic, and seed 8100 is a hard start (its exact run had 5
   collapses, and the log input alone collapsed fully at epochs 20 to 30 before escaping). That is "bad
   luck" in a precise sense, with some rate.
2. **The penalty deepens the trap.** At the low stage every matrix has ρ ≈ 0, so the penalty pushes all
   matrices uniformly. That may favour the low-degree, linear-like solution over the composition, or cancel
   the gradient direction that leads out.
3. **The guard L_reg** (exp(15 (r - 1)) ≈ 0.65 at r ≈ 0.975) dominates the loss there, in interaction with
   the log input's larger input scale.

## What to do (local only, no cluster: Thomas is offline)

Write the hypotheses into a new results file, `phase1_logm/results/step1_stuck_seed.md`, before running.
Use new scripts only: no edit to the trainer or other existing files. Thomas applies edits, and 13 cluster
jobs will be using the code.

- **P1, the escape test from the stuck point.** From combined 8100's `plateau_model.pth` (fresh AdamW,
  the trainer's batch size and spectra), continue training for 20 to 40 epochs under four variants:
  - (a) the same loss, at the peak learning rate 5e-4;
  - (b) the penalty off (log_ratio_exp);
  - (c) the guard off (L_obj, plus the penalty);
  - (d) the same loss with a larger learning rate, or small weight noise.
  Which of them leaves the low stage (held-out score past about 50)? Then:
  - (b) escapes and (a) does not: the penalty holds it there;
  - only (d) escapes: a flat region, left by noise;
  - none escapes: a real local minimum.
- **P2, the divergence of the twins.** Replay the first 30 to 40 epochs of log input alone 8100 and combined
  8100 from their common initialization, with per-term gradient norms logged: L_obj, L_reg, the penalty, and
  their cosine similarities.
  - Where do the trajectories separate?
  - Does the penalty's gradient point away from the direction the log-input-alone run takes out of the low
    stage?
  CPU numerics differ from the cluster's GPU, so say whether your replay reproduces the stuck and escaping
  behaviour at all. If it does not, P2 can only describe the gradients at the start.
- Pace these as background runs over the 24 hours. Report the headline to the head as each part finishes.

## On the cluster meanwhile (launched by Thomas before he leaves)

- The combined configuration on seed 8100 again. It is a determinism check: does it get stuck again on the
  same seed? Note that it overwrites the cluster's copy of the stuck run, which is safe locally.
- Seeds 8400 to 8900, in both the combined configuration and the log input alone. Is the stuck rate higher
  with the penalty?

When those come back, evaluate them as before: usability, take-off, Part D, the edge. Pair each combined run
with its log-input-alone twin, and run startup_trace on every run.
