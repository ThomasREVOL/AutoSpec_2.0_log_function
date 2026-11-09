# Design of step 2: the logarithm objective (T60, T61), revised draft of 6 November

Written by the head on 6 November. It replaces `phase1_logm/DESIGN_STEP2.md` (draft of 2 November) once Thomas
approves it: `Move-Item -Force phase1_logm/DESIGN_STEP2_draft_2026-11-06.md phase1_logm/DESIGN_STEP2.md`.

## 0. What changed since the draft of 2 November, and why

Step 1 taught six things that the first draft predates (CONTEXT.md, "Meeting of 3 November" and after):

| Point | Draft of 2 November | Now | Why |
|---|---|---|---|
| Reference series | degree m = N + 1 = 11 | **2^N = 1024 terms**, floored at a measured float32 limit; the 11-term series is kept as the cost-matched line | Oleg (Slack, 3 November): "everywhere in the loss"; Thomas: the floor (Oleg: "good") |
| State rescaling | `rms` after every step except the last (`norm_last`) | **`state_norm = exact`**, with the true scale restored | under `rms` the polynomial depended on the interior of the spectrum; `exact` keeps the scale apart and returns it, so `norm_last` is not needed (`step1_exact_checks.md`) |
| Network input | raw eigenvalues | **log eigenvalues** (`INPUT_TRANSFORM=log`) | D141 (Thomas, 6 November): +19 to +120% on step 1, hedging mostly gone. Its limitation is at the edge (`step1_composition_start.md`) |
| Structural terms | none planned | none, and no cond(P)-type term | step 1's cond(P) penalty capped accuracy (`step1_loss_balance.md`) |
| Per-matrix penalty | μ = 1, form to confirm | weight **to confirm (0.3 favoured)**, from the start | Decision 4 asks for a penalty wherever the recurrence is worse than the reference. Step 1 (log input, 9 seeds that learned, 7 November): w = 0.3 gives slightly fewer failures (about 2.2 against 2.4%), about 10% less at large κ, and fewer edge failures without removing them. The one run that never took off was chance, not the penalty (`step1_stuck_seed.md`) |
| Schedule | quadratic 400 epochs | **1300 epochs, both arms** | meeting of 3 November, point 5; step 2 may go back to fewer later (Thomas) |

Everything else in the first draft stands: the scaling of section 2, the per-matrix errors with the mask, the
evaluation on 640 held-out spectra, the logs, the new trainer file.

## 1. What changes and what stays

| | Step 1 (standard configuration, D141) | Step 2 |
|---|---|---|
| Target on each eigenvalue λ | 1/λ (P ≈ A⁻¹) | log λ (X ≈ log A) |
| Scaling of A | `aq_norm` times a random factor in [1/1.75, 1.75] | divided by twice a simulated norm estimate: ‖A‖ in [1/3, 1] (section 2) |
| Loss | `log_ratio_exp` on the residual 1 − λP(λ) (L_obj + L_reg) | per matrix, the squared error against log λ relative to the series', plus the per-matrix penalty (section 3) |
| State | `exact` | `exact`, the true scale restored (section 4) |
| Network input | log of the 5 largest and 5 smallest eigenvalues | unchanged |
| Coefficient network | `relu_mlp_norm` (11 wide; 64 wide did not help) | unchanged |
| Held-out measure, collapse | score; a collapse is a value below 0 | digits gained over the series, by κ band; collapse line to confirm (section 5) |
| Training spectra | `generate_linsolve`, sizes 100 to 2000, padded with a mask | unchanged (harder spectra are step 4) |
| Schedule | 1300 epochs | 1300 epochs |

## 2. Scaling (T60), unchanged from the first draft

Training simulates the norm estimate: est = λ_max · u, u uniform in [1 − ε, 1 + ε], ε = 0.5, and A' = A / (2 est),
so the largest eigenvalue lands in [1/3, 1]. u is drawn once per spectrum and copy, where step 1 drew its random
factor. The test set uses the same simulation with a fixed generator (seed 12345). At inference,
log A = X + log(2 est) I.

After scaling, log λ runs from 0 down to about −15. The squared error is dominated by the smallest eigenvalues:
expect it in the results.

## 3. The objective (T61)

**The two series.** On each eigenvalue, with b = 1 − λ:

```
s_m(λ) = −( b + b²/2 + … + b^m/m )
```

- **s_1024, the reference in the loss** (Oleg's 2^N, N = 10). It is a line to beat, not a method: for the
  logarithm no 10-product recurrence produces it. On the inverse, 10 Newton-Schulz steps do (section 9, item 2).
- **s_11, the cost-matched series** (decision 4's m = N + 1): about 10 products. It is kept for the collapse
  line and for reading results.

**The floor.** Where s_1024 is more accurate than float32 can show, which is at small κ, its error is replaced
by a measured float32 limit: per eigenvalue δ_f, so e_ser ≥ Σ m_i δ_f². Code measures δ_f as it measured
NEU_FLOOR for step 1: the trainer's float32 error of a high-degree Chebyshev interpolant of log on easy spectra.
Without the floor the loss would push where no method can win.

**Per-matrix errors**, over the real eigenvalues only (mask m_i), as in the first draft:

```
e_rec = Σ_i m_i ( X(λ_i) − log λ_i )²
e_ser = max( Σ_i m_i ( s_1024(λ_i) − log λ_i )²,  Σ_i m_i δ_f² )
r     = e_rec / e_ser            below 1: the recurrence beats the reference on this matrix
```

**The loss:**

```
loss = mean over the batch of [ log r + w · max(0, log r)² ]
```

- log r makes easy and hard matrices count alike. It is clamped below (for example at log 1e-12).
- The penalty is quadratic in the excess, with no exponential guard (decision of 31 October; Phase 0's lesson).
- No other term: no cond-type structural penalty, and no L_reg guard. Step 1's guard exp(15 (r − 1)) existed
  because the inverse's residual must stay below 1; the logarithm's error has no such wall.
- **The weight w, to confirm.** Decision 4 requires the penalty, so the question is its weight. Step 1, over 9
  log-input seeds that learned (7 November): w = 0.3 gives slightly fewer failures against the series (about 2.2
  against 2.4% at dimension 1000; from κ = 1e2 to 3e2, 52 to 62% against 53 to 100%) and more alike seeds. It costs
  about 10% from κ = 3e4 to 1e5, and it reduces the edge failures (96 against 319 matrices over the 9 pairs, at
  mapped κ = 1e6) without removing them. So 0.3 stays favoured, as a modest gain, not as a fix for the edge.
- **No delayed start.** `step1_stuck_seed.md` found that the penalty neither holds a run in the start-up trap nor
  visibly raises the rate (1 in 20 log-input runs, entered by chance). So `penalty_start` is dropped.
- **A take-off check in the trainer.** About 1 run in 20 never leaves the low start-up stage, and the outcome is
  fixed by the seed (cluster training is deterministic). The trainer logs, at each evaluation, whether the
  held-out score has passed the take-off line (for the logarithm: the 11-term series), and flags a run that has
  not by a set epoch (about 150), so it is never mistaken for a trained model.
- The alternative form without logarithms (r + w max(0, r − 1)²) stays a variant; Code measures the spread of r
  on the training spectra first.

**Kept as variants:** the per-eigenvalue penalty, and a raw-input arm if the supervisors prefer to see both
inputs.

## 4. The model: exact, with the true scale

Under `state_norm = exact` the recurrence keeps every block's log scale apart (`run_exact`), and its output is
P / exp(l1) with l1 returned. Step 1's loss ignored the scale; the logarithm's cannot, since the size of X is
the answer. So the step 2 trainer uses X = exp(l1) · P̂ on the eigenvalues, and the dense applier the same
(`apply_quadratic_dense` already returns X / exp(l1)).
- No `norm_last` argument is needed. The first draft's edits to `run_recurrence`, `QuadraticBackbone` and
  `apply_quadratic_dense` are dropped. If the model's forward does not expose l1 yet, a small edit returns
  it, with step 1 unchanged.
- The linear arm also uses `exact` here, since it too must produce the true scale.
- float32 overflow is not a risk: the scale is a logarithm, and exact was checked finite at κ = 1e6 × 1.75.

## 5. Evaluation, the usability rule and the logs

**Test set** as in step 1: 1280 spectra of dimension 1000, halves of 640 for selection and held-out, scaled as in
section 2. **Part D's** sets (10,240 at dimension 1000; 2,048 per training size) for robustness, after training.

**Measures, per evaluation:**
- the objective: mean −log₁₀ r against s_1024 (digits gained over the reference), and the same against s_11;
- the share of matrices worse than s_1024, and worse than s_11;
- after training, everything **by κ band** and as a fraction of a reference at matched cost (Oleg: a plain
  mean is "not fully correct").

**References, printed once:** s_11 and s_1024; Chebyshev interpolation of log on the exact interval at degree
11 (one degree per product) and by Paterson-Stockmeyer at degree 36 (the same 10 products), both with the exact
extremes the network sees. Inverse scaling and squaring with Newton-Schulz square roots is T62's.

**The usability rule:** D114 (plateau = second half of the cool-down; median model on the selection half kept)
with a step 2 collapse line, **to confirm (section 9, item 3)**. The 31 October line was "more than 1% of
held-out matrices worse than the series" with the 11-term series. Against s_1024 it would flag every step 1
model as collapsed: the best of them are worse than the 1024-term series on 2 to 3% of matrices at dimension
1000. Proposed: keep the 1% line against s_11, the cost-matched series. s_1024 enters only the loss and the
robustness target. The take-off condition is decided (Thomas, 7 November; worklist D145; in step 1's `plateau.py`
since commit 7e3e09f): a run is usable only if its median model also beats the take-off line, which for step 2 is
s_11.

**Warm-up:** step 1's 130-epoch warm-up (WARMUP=0.1) is kept. Without it, step 1's take-off came much sooner, but 2 of
10 runs were wrecked in a flat state (residual exactly 2 under the max normalization, the guard at exp(15); worklist
T87 and F35). Step 2's loss has neither the max normalization nor the guard, so the error itself cannot be pinned
there. But the risk of the full learning rate from the start is untested on the logarithm.

**The recurrence can still degenerate (Code, 8 November, `step1_warmup.md`).** In the wrecked run (seed 8500) the
polynomial became a spike at λmax.
- The range of the states across the eigenvalues grew by a factor of about 1.6 to 1.9 per step from step 6 (8.9, 14,
  24, 45 and 86 decades at steps 6 to 10), close to the doubling of pure squaring.
- Everything below the top then underflows in float32. (An earlier "healthy models stay below 7.5" was a median over
  matrices of a different measure; its maximum reaches 15.9. See the definition used below.)
- These ranges are the final model's states (in float64). The path into the state during training was not measured.
- This is a property of the recurrence, not of the loss, so step 2 can reach it. There, X would be about 0 at all
  but the few largest eigenvalues, which keep a gradient.
- The step 2 trainer therefore logs, at each evaluation, the largest range of the states per step and the number of
  matrices above τ = 12 decades.
- It also has, as an option that is **off by default**, Code's hinge on that range: w_R · Σ_t max(0, R_t − τ)². With
  τ = 12, it would act at steps 7 and 8 in that run. From step 9 the range is past float32's (about 38 decades), so
  it is clamped and flat there.
- Whether the hinge catches the path early enough is what the first logged runs will show.
- The hinge is switched on only if the first runs show the degeneration (section 9, item 7).
- **The range's definition** (Code's margin check, 9 November, 45 healthy step 1 models, 1,152 spectra; tool
  `phase1_logm/tools/step2/range_margin.py`): R_t is measured with the 10% quantile of |q_t|, not its minimum.
  - With the minimum, a healthy model reaches 10.6, because a root of a state polynomial near one eigenvalue drives
    it up. That leaves τ = 12 a margin of only 1.4 decades.
  - With the 10% quantile, healthy models reach at most 5.9, a margin of 6 decades, and wrecked seed 8500 is at 254.
  - The trainer counts and hinges with the quantile (`--range_quantile 0.1`) and also logs the minimum-based range.

**Log lines** as in the first draft: step 1's shapes, with "worse than the series: k/640" marking step 2's
lines.

**The edge.** Check the edge from the first runs: spectra of dimension 1000 mapped to κ = 3e5 and 1e6, where the
log input broke down without the penalty.

## 6. Code

**New files** (Code writes them directly):

| File | What |
|---|---|
| `src/utils/logm_loss.py` | `series_log(λ, m)`, `scale_spectra(S, eps, generator)`, the floor δ_f, `compute_logm_loss(X, S, mask, w)` returning the loss, r per matrix against s_1024 and s_11, and the shares worse than each; the Chebyshev references |
| `src/train_logm_step2.py` | the step 2 trainer, from `train_logm_backbone.py` with sections 2 to 5; options `INPUT_TRANSFORM`, `STATE_NORM=exact`, the penalty weight; the take-off check (line and epoch) |
| `src/scripts/train_logm_step2.sh` | its launcher; checkpoints under `checkpoints/randnla/logm_step2/` |
| `phase1_logm/slurm/step2.sbatch` | its job script, with every option in DATA_DIR, ending with the report's check |
| `src/test/test_logm_loss.py` | the tests of section 7 |

**Edits to existing files** (before/after for Thomas, one batch; step 1 unchanged with the defaults):

| File | Edit |
|---|---|
| `src/model/logm_model.py` | only if needed: expose l1 from the forward |
| `src/utils/plateau.py` | `judge(..., collapsed=None)` |
| `phase1_logm/tools/report_backbones.py` | read step 2's lines and use its collapse line |

## 7. Tests

1. `series_log` equals −Σ_{k≤m} (1 − λ)^k / k for m = 11 and 1024, and tends to log λ.
2. The loss on a toy spectrum equals the formulas of section 3; the penalty is zero when r < 1.
3. The floor: on a well-conditioned spectrum e_ser equals Σ m_i δ_f².
4. The mask: the same r padded or not.
5. The true scale: on the eigenvalues X = exp(l1) P̂ matches the `none` recurrence where that is finite, and the
   dense applier agrees to about 1e-12 in double.
6. The scaling: every scaled spectrum has its largest eigenvalue in [1/3, 1].
7. A smoke run on the cluster before the experiment.

## 8. The experiment

- **Arms:** quadratic and linear, T = 10, 1300 epochs, `exact`, log input, penalty weight as confirmed.
- **Seeds:**
  - quadratic 8000 to 8300, paired with step 1's runs of the standard configuration on the same spectra and
    starting network (`q1300_inlog`, or `q1300_inlog_neu03` if the penalty is adopted);
  - linear 6000 and 7000, paired with `l1300_inlog`.
  - Two waves under the four-job limit.
- **Hypotheses, stated before the runs:**
  1. both arms train: usable under the step 2 rule, and every run takes off;
  2. both beat s_11 on the held-out set, and the linear arm comes near Chebyshev of degree 11;
  3. the quadratic arm beats the linear arm clearly, most at large κ, as in step 1;
  4. failures against s_1024 concentrate at small κ, as in step 1, since the small-κ difficulty is a property
     of the step's parameterization (F31), not of the target.
  The runs can test all four, with the usual limit of a few seeds.
- **After the runs:** the dense grid between and beyond the eigenvalues, the edge, and Part D's failures by band.

## 9. Confirmed (Thomas, 9 November; item 2 by Oleg)

1. **The penalty weight:** 0.3, from the start. `penalty_start` is dropped, and a take-off check is added to the
   trainer.
2. **s_1024 as the loss reference for the logarithm**, settled by Oleg (Slack, 9 November).
   - Later, more steps (for example 20) with a longer series (for example 2048 terms) may be needed.
   - He also approved the starting point (log input, exact, penalty 0.3), on the condition that every scaling used
     in training can also be done at inference, from the state matrices alone (section 2).
   - The first runs keep step 1's training spectra. High κ at every size comes next if they go well (Thomas's
     reply to Oleg, 9 November).
3. **The collapse line:** an evaluation in which more than 1% of the held-out matrices are worse than s_11 is a
   collapse, judged at each plateau epoch (section 5).
4. **The loss form:** log r + w max(0, log r)². Code reports the spread of r; if that argues for the form without
   logarithms, Thomas decides.
5. **A new trainer file.**
6. **The seeds** of section 8: quadratic 8000 to 8300 and linear 6000 and 7000. The linear arm is a check of the
   new pipeline: its optimum on the log is known (Chebyshev of degree 11). It is also the cost-matched comparison
   for the quadratic arm.
7. **The range hinge:** the range is logged from the start; the hinge is off by default, and switched on only if
   the first runs show the degeneration.

## 10. Not settled here

- The structured step (each step a composition step with a few learned numbers), proposed after F31; for the
  meeting of 10 November with Oleg's coefficient question (T77).
- Harder spectra (step 4), which may also fix the edge.
- The embedding stage and the probe (DESIGN_T57 §8).
- The baselines (T62) and the dense harness (T63), in parallel with the runs.
- Accuracy targets (decision 6), later.
