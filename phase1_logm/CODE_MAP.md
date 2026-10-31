# Code map for the logarithm (T56)

What the matrix-logarithm task can reuse from the linear-solve task, where each piece lives,
and what has to change. Read on 27 October 2026 at commit `b18fe24`; line numbers refer to that
commit. 

## 1. The linear-solve task, end to end

1. **Training spectra** (`generate_linsolve`): generate descending eigenvalue vectors with λ₁ = 1, one per
   diagonal matrix. Diagonal matrices make every polynomial in A an elementwise operation, so
   training never forms a matrix.
2. **Scale**: each spectrum is divided by a randomized estimate of ‖A‖₂ (`aq_norm`), then by a
   random factor, so the network learns to tolerate a wrong scale.
3. **Backbone** (`LinsolveBackbone`): one small network per step turns the spectral input (the 5
   largest and 5 smallest eigenvalues, plus a constant) into the coefficients of that step; the
   recurrence then builds the polynomial P on all the eigenvalues. Trained against
   `compute_linsolve_loss` with exact eigenvalues as input.
4. **Embedding** (`LinsolveEmbedding`): the backbone is frozen and a combinator learns to turn a
   spectral probe (20 Ritz values and residuals at each end) into the 10 values the backbone
   expects.
5. **Inference**: a Lanczos probe on the real matrix, the coefficients computed once, then the
   recurrence applied to vectors inside CG, one matrix-vector product per step (plus one to start).

## 2. Where each piece lives

### The recurrence (the transition): `src/model/model.py`

| Piece | Lines | What it does |
|---|---|---|
| `LinsolveBackbone.__init__` | [54-78](../src/model/model.py#L54-L78) | one coefficient network per step; input size 2·`input_dim` + 1 (+ previous coefficients if `input_coeffs`) |
| Spectral input | [100-111](../src/model/model.py#L100-L111) | first and last `input_dim` entries of `model_input`, or of A itself when the backbone trains alone |
| Coefficients | [113-117](../src/model/model.py#L113-L117) | computed from the spectral input only, **before** the recurrence runs; the networks never see the state |
| Initial state | [121-124](../src/model/model.py#L121-L124) | three blocks: p₁ = λ, p₂ = 1, p₃ = 1 |
| Coefficient scaling | [128-133](../src/model/model.py#L128-L133) | γ, η, α, β divided by \|c₄\|; ρ = c₅ when `num_coeffs` > 4 |
| **The transition** | [135-146](../src/model/model.py#L135-L146) | p₁ ← γp₃ + ηp₂ + αp₁ + βλp₁; p₂ ← p₁; p₃ ← p₃ + ρp₁ (a running sum) |
| State normalisation | [147-150](../src/model/model.py#L147-L150) | the whole state divided by its 2-norm at every step |
| Output | [152-157](../src/model/model.py#L152-L157) | P = p₁ after the last step, the coefficients, every intermediate p₁ |
| `aq_norm` | [23-51](../src/model/model.py#L23-L51) | randomized ‖A‖₂ estimate from a sketch AΩ and a subspace embedding Θ; written for diagonal A |
| `LinsolveEmbedding` | [159-212](../src/model/model.py#L159-L212) | combinator output, sorted (194-197), or the probe's raw extremes (198-206); then `base_model(...)` (208) |
| `EigsBackbone` | [214-329](../src/model/model.py#L214-L329) | same transition for the eigenvalue task; calls `aq_norm` inside `forward` (249-261) |

The launchers use `num_coeffs=5` and `mlp_block=relu_mlp_norm`, so each step outputs six numbers
(γ, η, α, β, the scale c₄, ρ), and `num_layers = T`.

### The coefficient networks: `src/model/modules.py`

`LinearwithNorm` ([99-121](../src/model/modules.py#L99-L121)) and `TwoLayerReluMLPwithNorm`
([124-148](../src/model/modules.py#L124-L148)) output `num_coeffs + 1` values; the ReLU block's
hidden width is the input width, whatever `hid_dim` says. `LinsolveEmbeddingLayer`
([7-71](../src/model/modules.py#L7-L71)) is the combinator: two GELU networks without bias, one
per end of the probe, each mapping 40 inputs to `input_dim` outputs.

### The probe

- Training: `compute_spectral_probe_input` ([train_utils.py:398-426](../src/utils/train_utils.py#L398-L426))
  runs block subspace iteration on the diagonal (`subspace_iteration_diag`,
  [subspace_iter.py:54](../src/utils/subspace_iter.py#L54)); the small end comes from the shift
  1 − λ/1.1. Layout: 20 large values, 20 relative residuals, 20 small values, 20 absolute residuals.
- Inference: Lanczos, `lanczos_extremal_ritz`
  ([compute_spectral_probe.py:96](../src/evaluation/evaluation_python/autospec/compute_spectral_probe.py#L96)),
  called by `compute_spectral_probe` ([inference.py:592](../src/evaluation/evaluation_python/autospec/inference.py#L592))
  with 200 steps by default. It accepts a dense tensor as it is.
- `get_input_eigs` ([train_utils.py:465](../src/utils/train_utils.py#L465)), named in T56's text,
  belongs to the eigenvalue task (`train_eigs_embedding.py`); the linear-solve trainers do not use it.

### Training data and scale: `src/utils/generate_eigenspectrum.py`, the trainers

- `generate_linsolve` ([206-259](../src/utils/generate_eigenspectrum.py#L206-L259)): Sobol draws of
  scale, κ, shape and jitter (`make_spectrum`, 70-89), λ₁ = 1 (252), λ₂ kept in [0.95, 0.999999]
  (254); optional spikes or clusters (109-198).
- Backbone data ([train_linsolve_backbone.py:241-353](../src/train_linsolve_backbone.py#L241-L353)):
  dimensions 100, 200, 500, 1000, 2000; 20 sketches per spectrum; `aq_norm` then a random factor
  in [1/1.75, 1.75] (327-332); **padding** of every spectrum to 2000 entries by repeating its middle
  eigenvalue (334-341); the norm stored as an extra last column (343).
- Embedding data ([train_linsolve_embedding.py:320-450](../src/train_linsolve_embedding.py#L320-L450)):
  dimensions 50 to 2000, several probe lengths per dimension, factor in [1/2, 2] (417-422), same
  padding (438-444), probe values rescaled with the matrix (426-433).

### The loss: `compute_linsolve_loss` ([train_utils.py:45-242](../src/utils/train_utils.py#L45-L242))

- Neumann reference ([63-64](../src/utils/train_utils.py#L63-L64)): T·log(1 − λ_min/λ_max), the log
  of the degree-T Neumann residual.
- AutoSpec's error ([66-72](../src/utils/train_utils.py#L66-L72)): λP(λ) divided by its largest
  value, e = max|1 − λP(λ)| over the eigenvalues.
- L_obj ([106](../src/utils/train_utils.py#L106)): the ratio of the two log errors, clamped at 0;
  L_reg ([108-113](../src/utils/train_utils.py#L108-L113)): exp(15(e − 1)), the guard that froze
  embeddings in Phase 0; L_struct variants (126-182) and ω (189-216) are added by loss name.

### The trainers: `src/train_linsolve_backbone.py`, `src/train_linsolve_embedding.py`

| Piece | Backbone | Embedding |
|---|---|---|
| Checkpoint directory (encodes the configuration) | [129](../src/train_linsolve_backbone.py#L129) | [228-238](../src/train_linsolve_embedding.py#L228-L238) |
| `provenance.json` (generator hash, commit) | [139-160](../src/train_linsolve_backbone.py#L139-L160) | [247-268](../src/train_linsolve_embedding.py#L247-L268) |
| Optimizer, cosine schedule with warm-up | [205-234](../src/train_linsolve_backbone.py#L205-L234) | [296-318](../src/train_linsolve_embedding.py#L296-L318) |
| Forward and loss | [457-463](../src/train_linsolve_backbone.py#L457-L463) | [699-701](../src/train_linsolve_embedding.py#L699-L701) |
| 20-epoch warm-up (log-space MSE to the probe's extremes) | none | [711-718](../src/train_linsolve_embedding.py#L711-L718), off unless `HEAD_WARMUP_EPOCHS=20` |
| Per-term diagnostic (T21, `AUTOSPEC_DIAG_STEPS`) | none | [736-750](../src/train_linsolve_embedding.py#L736-L750) |
| Evaluation: selection half, then held-out half | [568-613](../src/train_linsolve_backbone.py#L568-L613) | [829-862](../src/train_linsolve_embedding.py#L829-L862) |
| Best checkpoint | `curr_best_model.pth` ([616-619](../src/train_linsolve_backbone.py#L616-L619)) | `model.pth` ([865-869](../src/train_linsolve_embedding.py#L865-L869)) |
| Guard on the saved checkpoint | none | "selector fired at most once" ([904-907](../src/train_linsolve_embedding.py#L904-L907)) |
| Test set | 1280 spectra of size 1000 ([355-364](../src/train_linsolve_backbone.py#L355-L364)) | 2560 of size 500, 50-step probe ([490-548](../src/train_linsolve_embedding.py#L490-L548)) |

Both train in float32 by default (`--dtype`, `--head_dtype` accept `double`).

### Inference on a real matrix: `src/evaluation/evaluation_python/`

- `infer_coefficients_from_model_input` ([inference.py:701](../src/evaluation/evaluation_python/autospec/inference.py#L701)):
  scale = margin × the probe's largest Ritz value (711-712), not `aq_norm`; `obtain_coefficients`
  (531) and `_infer_linsolve_architecture` (65) are tied to the (γ, η, α, β, c₄, ρ) layout.
- `AutoSpec.apply` ([precond/autospec.py:56-89](../src/evaluation/evaluation_python/precond/autospec.py#L56-L89)):
  the same recurrence on a vector, one product with A to start (p₁ = Ar) and one per step,
  **without** the state normalisation (`normalize_recurrence=False`, 21). On a dense matrix the
  start is free (p₁ = A), so T steps cost T matrix products.
- A is divided by the scale before the preconditioner is built
  ([run_suitesparse_evaluation.py:1440-1449](../src/evaluation/evaluation_python/run_suitesparse_evaluation.py#L1440-L1449)).

### Helpers for baselines and checks

- `chebyshev_iteration` ([cheb_utils.py:4-65](../src/utils/cheb_utils.py#L4-L65)): the Chebyshev
  preconditioner on the eigenvalues, used by both trainers as the reference line in the logs.
- `chebyshev_inverse_sqrt` ([cheb_utils.py:67](../src/utils/cheb_utils.py#L67)): the Chebyshev
  interpolant of λ^(−1/2) on each spectrum's interval (NumPy `Chebyshev.interpolate`, Clenshaw
  evaluation). Called nowhere; the closest thing to a matrix-function baseline in the code.
- `per_instance_polynomial_fitting/fitting.py`: fitting nodes from the probe plus a dense validation
  grid (`build_spectral_support`, [143](../src/per_instance_polynomial_fitting/fitting.py#L143)),
  least-squares and minimax (LP) fits, but the target λP(λ) = 1 is built into the design
  (`_direct_design`, [295-308](../src/per_instance_polynomial_fitting/fitting.py#L295-L308));
  `direct_power_to_recurrence` ([399-424](../src/per_instance_polynomial_fitting/fitting.py#L399-L424))
  and `evaluate_recurrence` ([427-460](../src/per_instance_polynomial_fitting/fitting.py#L427-L460)),
  a NumPy copy of the transition.
- `tools/screen_models.py` ([96-102](../tools/screen_models.py#L96-L102)): the usability rule reads
  `Held-out Evaluation: Epoch N ... Log Improvement...: x ... Failure cases|samples: a/b` and
  `New best log ratio|objective: x` from `stdout.log`; the 0.5 gap is in units of that log ratio.

## 3. What this means for the logarithm

1. **A new transition changes one block of code.** The coefficients depend only on the spectral
   input, so the coefficient networks, the blocks in `modules.py`, the embedding and its warm-up
   are reusable unchanged. `LinsolveEmbedding` takes the backbone as an argument and calls only
   `forward(A, model_input, coeff_only, actual_iters, normalize)`; a backbone with that signature
   plugs in. The transition is lines 121-152 of `model.py`.
2. **The state normalisation is harmless only for a linear transition.** Dividing the state by a
   number at each step rescales P by a constant, which CG ignores; that is why inference can skip it.
   For the logarithm the scale is the answer, so the loss must see an unnormalised output. For a
   quadratic transition the normalisation is not even a rescaling: squared terms scale by c² and
   linear ones by c, so it changes the polynomial itself. T57 has to drop it, or keep it and
   reproduce it at inference. On a diagonal matrix the 2-norm of the eigenvalue vector is the
   Frobenius norm of the state matrix, which costs no matrix product, but the padding (item 5)
   breaks that equality.
3. **The linear transition already reaches every polynomial; what it lacks is degree per product.**
   After T steps P has degree T + 1, for T products with A. `direct_power_to_recurrence` writes
   any polynomial of that degree as T Horner rows. So the quadratic transition is to be judged by
   the degree, and the accuracy, it reaches per matrix product. The Neumann reference in the
   current loss is tied to T steps of degree one each; with steps that double the degree, step 1's
   comparison with the linear model has to be made at equal matrix products, not equal steps.
4. **Training already scales by a randomized norm estimate, but on purpose not below 1.**
   `aq_norm` is followed by a random factor in [1/1.75, 1.75] (backbone) or [1/2, 2] (embedding),
   so about half the training matrices have ‖A‖ > 1. The 27 October rule (divide the estimate by a
   further 2) replaces that factor. `aq_norm` exists only for diagonal A; at inference it needs a
   dense form (AΩ with a thin Ω, far cheaper than one product), and inference currently scales by
   the probe's largest Ritz value instead. T60 should use one scale in both places.
5. **The padding biases a Frobenius loss.** The sup-norm loss ignores repeated eigenvalues; a mean
   squared error over eigenvalues does not: a 100 × 100 training matrix would count its middle
   eigenvalue 1901 times out of 2000. The logarithm's trainer needs a mask, or batches of one
   dimension each.
6. **Nothing matrix-function-specific exists yet.** No code implements eq. (10). The new pieces:
   the loss (T61), the Neumann-type reference (T55), a dense `aq_norm`, an applier that runs the
   recurrence on a dense matrix and counts products, the inverse-scaling-and-squaring baseline, a
   Chebyshev-of-log baseline (from `chebyshev_inverse_sqrt` with the function swapped; counting
   products with Paterson-Stockmeyer is new), the test harness (T63), and the coefficient export
   (the current one assumes the linear layout).
7. **Checkpoint rule.** The backbone trainer has no guard on its saved checkpoint; the embedding's
   guard counts saves. T58 should judge the saved checkpoint by when its last best save happened
   (A25's leftover), in both stages, and print held-out lines in the format `screen_models.py`
   reads. The 0.5 gap has then to be re-justified for the new metric.
8. **Precision.** float32 bounds the reachable relative accuracy near 10⁻⁷, so the accuracy-target
   study (T64) needs `--dtype double` for its tighter targets.
9. **Probes differ between training and inference** (subspace iteration against Lanczos). On a
   dense SPD matrix Lanczos is cheap, but the two still need to agree before the embedding is
   trusted on real matrices.
