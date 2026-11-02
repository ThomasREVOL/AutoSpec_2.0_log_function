# Design of step 2: the logarithm objective (T60, T61)

Draft of 2 November 2026 (head session), from Thomas's decisions of 31 October and 2 November
(`CONTEXT.md`, "Decisions since"). Step 2 of the Phase 1 plan changes the objective from step 1's
linear solve to the logarithm and changes nothing else that it does not have to: the same model
(DESIGN_T57), the same training spectra, the same schedules, the same usability rule with a new
collapse line. Section 9 lists what Thomas still has to confirm; everything else is decided.

## 1. What changes and what stays

| | Step 1 | Step 2 |
|---|---|---|
| Target on each eigenvalue λ | 1/λ (P ≈ A⁻¹) | log λ (X ≈ log A) |
| Scaling of A | the sketched norm estimate (`aq_norm`) times a random factor in [1/1.75, 1.75]: ‖A‖ up to 1.75 | divided by twice a simulated norm estimate: ‖A‖ in (1/3, 1] (section 2) |
| Loss | `log_ratio_exp_cond_8` on the residual 1 − λP(λ), λP scaled to a maximum of 1 | per matrix, the squared error against log λ divided by the series' (section 3) |
| State rescaling (`rms`) | after every step | after every step except the last (section 4) |
| Held-out measure, collapse | log ratio to Neumann; a collapse is a value below 0 | digits gained over the series; a collapse is more than 1% of held-out matrices worse than the series (section 5) |
| Model, coefficients, network input | DESIGN_T57 | unchanged |
| Training spectra | `generate_linsolve`, dimensions 100 to 2000, padded to 2000 with a mask | unchanged |
| Schedules | quadratic 400 epochs, linear 1300 | unchanged |

## 2. Scaling (T60)

Decision 3 of 27 October: at inference, A is divided by twice a randomized estimate of its norm, which
is within a factor 1 ± ε of ‖A‖ with ε < 1/2; then ‖A‖ < 1 for sure.

**In training** (diagonal matrices, so ‖A‖ = λ_max is known), the estimate is simulated:

```
est = λ_max · u,   u uniform in [1 − ε, 1 + ε],   ε = 0.5
A'  = A / (2 · est)          so the largest eigenvalue of A' is 1 / (2u), anywhere in [1/3, 1]
```

u is drawn once per spectrum and per copy when the training set is built (where step 1 drew its random
factor, `train_logm_backbone.py` lines 337 to 344), so it is fixed through training, as step 1's
factor was. This replaces both `aq_norm` and the random factor (`norm=aq_2_randperm`). ε = 0.5 is the
worst case decision 3 allows, so the network meets every scale it can meet at inference.

**On the test set**, the same simulation with a fixed generator (the trainer's `_eval_gen`, seed 12345),
so that the held-out matrices cover the whole range of scales. Step 1 scaled its test set by `aq_norm`
alone, with no random factor.

**At inference:** est from a randomized estimator, A' = A / (2·est), X = the recurrence on A', and
log A = X + log(2·est)·I, since log(cA) = log A + (log c)·I. The error is the same before and after the
shift, so training compares X with log of the scaled eigenvalues directly. Whether a given estimator
(power iterations, or AutoSpec's `aq_norm`) stays within 1 ± 0.5 is checked by the harness (T63).

**What the scaling does to the targets.** After scaling, the smallest eigenvalue is λ_max/κ divided by
up to 2. The training spectra have condition numbers up to about 1.4e4 (dimension 100) to 1.2e6
(dimension 2000), medians 600 to 65 000, so log λ runs from 0 down to about −15. The squared error is
dominated by the smallest eigenvalues, whose logarithms are largest: that is the problem, not a defect
of the loss, but expect it in the results.

## 3. The objective (T61)

**The series.** For a recurrence of N = 10 matrix products, the baseline is the truncated series of
degree m = N + 1 = 11 (decision 4, T55), on each eigenvalue:

```
s(λ) = −( b + b²/2 + … + b¹¹/11 ),   b = 1 − λ
```

It converges on (0, 1] since 0 ≤ b < 1, and it ignores the spectrum: the same polynomial for every
matrix. On a dense matrix it costs about 10 products.

**Per-matrix errors,** over the real eigenvalues only (mask m_i: 1 on real eigenvalues, 0 on padding):

```
e_rec = Σ_i m_i ( X(λ_i) − log λ_i )²      the recurrence's ‖log A' − X‖²_F
e_ser = Σ_i m_i ( s(λ_i) − log λ_i )²      the series'
r     = e_rec / e_ser                        below 1: the recurrence beats the series on this matrix
```

The mask is new and necessary: step 1's loss took a maximum, which copies of an eigenvalue do not
change, but padding copies would count in a sum.

**The loss** (the per-matrix penalty decided on 31 October; the exact form is to confirm, section 9):

```
loss = mean over the batch of [ log r + μ · max(0, log r)² ],   μ = 1
```

- log r is the per-matrix normalised squared error of decision 4 on a log scale, as step 1's objective
  was a log ratio. It makes an easy matrix and a hard one count alike, so a few matrices where the
  series is already nearly exact cannot dominate the mean.
- The penalty is zero wherever the recurrence beats the series and grows with the square of the excess
  where it does not. No exponential guard (CONTEXT, lessons from Phase 0).
- log r is clamped below (for example at log 1e-12) so that a matrix solved to rounding does not
  dominate the gradient.
- The alternative without logarithms is r + μ · max(0, r − 1)². It weighs the hardest matrices more.
  Code measures the spread of r on the training spectra (for the series against Chebyshev of degree 11,
  a stand-in for a trained linear arm) before the choice: if r spans more than about two orders of
  magnitude, the logarithm is the safer form.

**Kept as variants:** the per-eigenvalue penalty (stricter; it keeps every X(λ_i) negative, as log λ_i
is), and `state_norm none`.

## 4. The model's last step

In step 1 the state is rescaled after every step, which fixes the size of P. Step 1's loss ignored that
size; the logarithm cannot, since the size is the answer (DESIGN_T57 §8). So the rescaling is kept after
steps 1 to 9 and skipped after step 10: the last step's coefficients (γ, η, α, the product, and |c₄|) set
the size of X. One new argument, `norm_last` (default True, which is step 1), in `run_recurrence`,
`QuadraticBackbone` and `apply_quadratic_dense`. With it False, the eigenvalue forward and the dense
applier must still agree (test 4).

## 5. Evaluation, the usability rule and the logs

**Test set** as in step 1: 1280 spectra of dimension 1000, the first half for selection, the second
half held out (640 each), scaled as in section 2.

**Measures, per evaluation and per half:**
- the objective: the mean over matrices of −log₁₀ r, read as "digits gained over the series" (0: as
  good as the series; 1: ten times smaller squared error); higher is better, like step 1's log ratio;
- the share of matrices worse than the series (r > 1), printed as "worse than the series: k/640".

**References, printed once:** the series (r = 1 by definition) and Chebyshev interpolation of log of
degree 11 on the exact interval [λ_min, λ_max], which costs the same 10 products as the recurrence and
uses the spectral information the network gets (the exact extreme eigenvalues). Their objectives give
the scale: a trained linear arm should come near Chebyshev's. The stronger baselines (inverse scaling
and squaring with Newton–Schulz square roots, Chebyshev on the probe's interval with Paterson–Stockmeyer)
are T62's.

**The usability rule:** D114 unchanged (plateau = second half of the cool-down; the median model on
the selection half is kept as `plateau_model.pth`), with step 2's collapse line (31 October): an
evaluation is a collapse when more than 1% of the held-out matrices are worse than the series, that is
7 or more of 640. `plateau.judge` gets an optional list of collapse flags (default: held-out value below
0, so step 1 is judged as before).

**Log lines.** Keep the shape of step 1's lines ("Evaluation: Epoch …", "Held-out Evaluation: Epoch …",
"Training Step … | LR: …") so that `report_backbones.py`, `plot_step1.py` and `plot_collapses.py` need
only their patterns extended, and mark step 2's lines unambiguously (for example "worse than the
series: k/640" in place of "Failure cases") so the tools can tell the two objectives apart.

## 6. Code

**New files** (Code writes them; nothing for Thomas to apply):

| File | What |
|---|---|
| `src/utils/logm_loss.py` | the series `series_log(λ, m)`, the simulated scaling `scale_spectra(S, eps, generator)`, `compute_logm_loss(X, S, mask, m, mu)` returning the loss, r per matrix and the share worse than the series; Chebyshev of degree 11 on the exact interval for the reference |
| `src/train_logm_step2.py` | the step 2 trainer, from `train_logm_backbone.py` with sections 2 to 5 (see section 9, item 3) |
| `src/scripts/train_logm_step2.sh` | its launcher; checkpoints under `checkpoints/randnla/logm_step2/` |
| `phase1_logm/slurm/step2.sbatch` | the job script, as `backbone.sbatch`, ending with the report's check |
| `src/test/test_logm_loss.py` | the tests of section 7 |

**One batch of edits** to existing files (Code gives the before/after; Thomas applies them together;
step 1 stays identical with the defaults):

| File | Edit |
|---|---|
| `src/model/logm_model.py` | `norm_last` in `run_recurrence` and `QuadraticBackbone` |
| `src/utils/logm_utils.py` | `norm_last` in `apply_quadratic_dense` |
| `src/utils/plateau.py` | `judge(..., collapsed=None)` |
| `phase1_logm/tools/report_backbones.py` | read step 2's lines and use its collapse line |

No cluster job may run while these are pulled (CONTEXT, working rules); none is queued now.

## 7. Tests

1. The series: `series_log` equals −Σ_{k≤11} (1 − λ)^k / k, and tends to log λ as m grows.
2. The loss: on a toy spectrum, r and the loss equal the formulas of section 3 computed by hand; the
   penalty is zero when r < 1.
3. The mask: a spectrum gives the same r padded or not.
4. `norm_last=False`: the eigenvalue forward and the dense applier agree to about 1e-12 in double; with
   the default, every existing test of `test_logm_model.py` still passes and step 1's forward is
   unchanged bit for bit.
5. The scaling: every scaled spectrum has its largest eigenvalue in [1/3, 1].
6. A smoke run of a few hundred steps on the cluster before the experiment, as for step 1.

## 8. The experiment

- Arms: quadratic at 400 epochs, linear at 1300, both at T = 10 (10 matrix products), `rms` except the
  last step.
- Seeds: quadratic 8000, 8100, 8200, 8300 (T68's, so each run pairs with its step 1 run on the same
  spectra and starting network); linear 6000 and 7000 (step 1's). Two waves under the four-job limit.
- Hypothesis, stated before the runs:
  1. both arms train: usable under the step 2 rule;
  2. both beat the series (objective above 0), and the linear arm comes near Chebyshev of degree 11;
  3. the quadratic arm beats the linear arm clearly, as in step 1, since it reaches a far higher degree
     with the same products.
  The runs can test all three, with the usual limit of a few seeds per arm for reliability.
- Q15: if step 1's collapses came from its positivity constraint (P turning negative), they should not
  come back. Step 2's collapse is a different event, so the comparison with step 1 is qualitative:
  count step 2's collapses and the bursts of matrices worse than the series, by phase of training.
- The 400-epoch schedule was chosen on step 1. Check that the quadratic arm reaches its level well
  before the cool-down here too; if not, rerun it at 1300.
- After the runs: check the learned function on a dense grid between and beyond the eigenvalues
  (CONTEXT, lessons). With the mask this is cheap: add grid points as padding with mask 0, so they do
  not change the rescaling, and read the recurrence's values there.

## 9. To confirm (Thomas)

1. **The loss form:** log r + μ·max(0, log r)² (recommended), or r + μ·max(0, r − 1)². To be settled
   with Code's measurement of the spread of r (section 3).
2. **μ = 1** to start.
3. **A new trainer file** (`train_logm_step2.py`, recommended) rather than a flag in
   `train_logm_backbone.py`. The step 2 changes touch the data scaling, the loss, the training log,
   the evaluation and the references: a flag would mean branches in about ten places of a 700-line
   file, applied by hand. A new file is written directly, keeps step 1's trainer as it ran, and can
   share code with it later.
4. **The test set scaled by the same simulation** with a fixed generator (recommended), rather than by a
   real estimator.
5. **The seeds of section 8.**

## 10. Not settled here

- The per-eigenvalue penalty and `state_norm none` (variants, after the first runs).
- Harder spectra (step 4), on the logarithm objective.
- The probe and the embedding: the backbone sees exact extreme eigenvalues; the embedding stage, with
  its mask question (DESIGN_T57 §8), comes after.
- The baselines (T62) and the harness on dense matrices (T63), in parallel with the runs.
- Accuracy targets (decision 6): several models at different targets, later.
