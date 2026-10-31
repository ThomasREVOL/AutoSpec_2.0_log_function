# Design of the quadratic transition (T57)

Decided 27 October 2026 (Thomas). This is step 1 of the Phase 1 plan: add the quadratic transition
of the AutoSpec paper (Appendix A.1, eq. 10) and change nothing else. The code comes in T58;
where each existing piece lives is in [CODE_MAP.md](CODE_MAP.md), whose line numbers this note
uses. Three choices were made for now, with the alternatives kept for later (section 7, T67):
the rank-one form of the product, the `rms` state normalisation, training from scratch.

## 1. The step

The state keeps the linear model's three blocks. Each is a polynomial in A: on a dense matrix an
n × n matrix, on the eigenvalues of a diagonal training matrix the vector of that polynomial's
values at each λ.

| Block | Meaning | Start | Today's code |
|---|---|---|---|
| p₁ | the current iterate; the output P after the last step | A | `v[:, :dim]`, set to `tmp` ([model.py:122](../src/model/model.py#L122)) |
| p₂ | the previous iterate, p₁ one step behind | I | `v[:, dim:2*dim]` ([model.py:123](../src/model/model.py#L123), [140](../src/model/model.py#L140)) |
| p₃ | the running sum I + Σₖ ρₖ p₁⁽ᵏ⁾ of the past iterates | I | `v[:, 2*dim:]` ([model.py:124](../src/model/model.py#L124), [142](../src/model/model.py#L142)) |

A is the training matrix after scaling (`tmp` in `forward`, the scaled eigenvalues); I is the
identity (a vector of ones on eigenvalues). One step, in which every right-hand side uses the old
blocks:

```
L  = β·A + a₀·I + a₁·p₁ + a₂·p₂ + a₃·p₃
R  = p₁ + b₀·I + b₂·p₂ + b₃·p₃
p₁ ← (γ·p₃ + η·p₂ + α·p₁ + L·R) / |c₄|
p₂ ← p₁
p₃ ← p₃ + ρ·p₁
```

followed by the state normalisation (section 3). On eigenvalues, in the style of
[model.py:139-142](../src/model/model.py#L139-L142):

```python
L = beta * tmp + a0 + a1 * v_p1 + a2 * v_p2 + a3 * v_p3
R = v_p1 + b0 + b2 * v_p2 + b3 * v_p3
new_v_p1 = (gamma * v_p3 + eta * v_p2 + alpha * v_p1 + L * R) / (abs(c4) + 1e-8)
new_v_p2 = v_p1
new_v_p3 = v_p3 + rho * v_p1
```

**Cost.** L and R are sums of blocks with scalar weights: O(n²) on a dense matrix, no matrix
product. L·R is the step's only matrix product (O(n³)); on eigenvalues it is the entrywise product.

**Reading of eq. (10).** M_k(V_k, X) = I_k(X) V_k J_k(X) V_kᵀ K_k(X) with the state
V_k = (I, p₁, p₂, p₃) as a block column: I_k is a block row (the weights of L, its identity block
carrying the degree-one polynomial βA + a₀I), J_k = I, and K_k is a block column (the weights of
R), so that I_k V_k = L and V_kᵀ K_k = R. Eq. (10) alone gives a product and no sums, so the step
adds it to the linear step of the current model.

**Properties.**

1. One matrix product per step, as in the linear model (its A·p₁). T steps cost T products for
   both, so step 1 compares the two at equal T, and the Neumann reference of
   `compute_linsolve_loss`, T·log(1 − λ_min/λ_max)
   ([train_utils.py:63-64](../src/utils/train_utils.py#L63-L64)), counts the same cost for both.
2. With a = b = 0: L = βA, R = p₁, L·R = βA·p₁, and the step is exactly today's
   ([model.py:139](../src/model/model.py#L139)).
3. With a₁ ≠ 0 the degree doubles per step: 2^T after T steps, against T + 1 for the linear model.
   Both reach degree 2 after the first step.
4. It contains the classical quadratic iterations for step 1's objective (1/λ): squaring,
   p₁ ← p₁² (a₁ = 1, |c₄| = 1, the rest 0), and the Newton–Schulz inverse iteration p ← 2p − pAp
   over two steps (first p₁ ← A·p₁, which leaves p₂ = p; then η = 2, a₂ = −1, R = p₁). The second
   is exact only without normalisation, since the normalising scalars are computed at run time and
   not by the network.
5. At a = b = 0 the gradients with respect to the new coefficients are not zero
   (∂(L·R)/∂a₁ = p₁·R = p₁², ∂(L·R)/∂b₂ = L·p₂ = βA·p₂), because L and R start at βA and p₁, not
   at zero. A rank-one product of two factors that both start at zero would sit at a saddle.

**What L·R contains.**

| Term | From | Role |
|---|---|---|
| β·A·p₁ | βA × p₁ | today's term |
| a₁·p₁² | a₁p₁ × p₁ | squaring: the degree doubles |
| a₂·p₂·p₁ | a₂p₂ × p₁ | previous times current iterate (the Newton–Schulz inverse iteration) |
| a₃·p₃·p₁, a₁b₂·p₁p₂, a₁b₃·p₁p₃, … | the other pairs | products between the blocks |
| β·b₂·A·p₂, β·b₃·A·p₃ | βA × b₂p₂, b₃p₃ | A times the previous iterate or the running sum |
| β·b₀·A | βA × b₀I | a multiple of A on its own, which today's step cannot add |
| a₀·p₁, a₀b₂·p₂, a₀b₃·p₃, a₀b₀·I | a₀I × R | copies of α, η, γ, and a constant |

**Redundancies, accepted.** a₀ mostly repeats α, η and γ; its only new contribution is the
constant a₀b₀·I. R has no weight on p₁ (it is fixed at 1): L·R does not change when L is multiplied
by a number and R divided by it, so one weight of the pair can be fixed, and fixing this one makes
a = b = 0 give today's step. The only products lost are those whose right factor has no p₁.

## 2. Coefficients

Each step's network outputs 13 numbers (`num_coeffs = 12`; the blocks output `num_coeffs + 1`):

| Index | Coefficient | Role |
|---|---|---|
| 0 | γ | weight of p₃ in the new p₁ |
| 1 | η | weight of p₂ |
| 2 | α | weight of p₁ |
| 3 | β | weight of A in L (today: of A·p₁) |
| 4 | c₄ | the new p₁ is divided by \|c₄\|, as γ, η, α, β are today ([model.py:129-130](../src/model/model.py#L129-L130)) |
| 5 | ρ | weight of p₁ in the running sum |
| 6–9 | a₀, a₁, a₂, a₃ | L's weights on I, p₁, p₂, p₃ |
| 10–12 | b₀, b₂, b₃ | R's weights on I, p₂, p₃ |

Indices 0 to 5 keep today's meaning. Dividing the whole new p₁ by |c₄| divides γ, η, α and L
(β and the a's) by |c₄|; the b's are not divided, since R's scale is fixed by its p₁ term.

The coefficient networks are the existing blocks, one per step, through `mlp_block_dict`
([model.py:16-21](../src/model/model.py#L16-L21)); the launchers' `relu_mlp_norm` is
`TwoLayerReluMLPwithNorm` ([modules.py:124-148](../src/model/modules.py#L124-L148)). Their input is
unchanged: the 5 largest and 5 smallest eigenvalues and a constant
([model.py:100-111](../src/model/model.py#L100-L111)).

**Start: from scratch.** The networks are initialised as today, except rows 6 to 12 of each
network's last layer (weights and biases), which start at zero. The model therefore starts as a
linear model with random coefficients and has to find the quadratic terms.

## 3. State normalisation: `rms`

After each step the whole state (p₁, p₂, p₃) is divided by one number,

```
s = sqrt( Σ_b Σ_i p_b(λ_i)² / (3n) )        b = 1, 2, 3;  i over the n real eigenvalues
```

with a small floor against division by zero. The sum runs over the matrix's real eigenvalues only:
a mask excludes the padding. On a dense matrix,
s = sqrt( (‖p₁‖²_F + ‖p₂‖²_F + ‖p₃‖²_F) / (3n) ), since ‖p(A)‖_F² = Σᵢ p(λᵢ)² for a symmetric A:
exact, O(n²), no matrix product.

Why not today's normalisation ([model.py:147-150](../src/model/model.py#L147-L150)), the 2-norm of
the whole padded state:

- For a quadratic step it is not a rescaling: squared terms scale by s², linear ones by s, so it
  changes the polynomial.
- It runs over 3 × 2000 padded entries, so each entry is about 1/77, and a squared term comes out
  about 77 times smaller than a linear one, by a factor that depends on the padding.
- With padding it cannot be reproduced at inference, where the matrix has its real size.

With `rms` the entries are of order one whatever the dimension, and inference computes the same
number. For a linear model `rms`, `l2` and `none` give the same P up to a constant factor, and
step 1's loss divides λP by its maximum
([train_utils.py:66-68](../src/utils/train_utils.py#L66-L68), `normalize=max` in the launchers), so
the linear arm's results do not depend on the choice.

**Padding.** Today's padding ([train_linsolve_backbone.py:334-341](../src/train_linsolve_backbone.py#L334-L341))
inserts copies of the middle eigenvalue and does not keep the real dimension. The new trainer keeps
a mask (1 on real eigenvalues, 0 on padding) next to each padded spectrum.

## 4. Output and cost

P = p₁ after the last step, as today. T steps cost T matrix products, plus O(n²) work per step for
the sums and the normalisation.

**Dense applier.** Start from (A, I, I); at each step form L and R, Q = L @ R, symmetrise
Q ← (Q + Qᵀ)/2 (L and R commute in exact arithmetic, so the product is symmetric up to rounding),
update the blocks, divide by the dense `rms`. It returns X and the number of products, which is T.
The baselines (T62) and the harness (T63) count products the same way.

## 5. Code (T58)

All new files; no existing file changes.

| File | What |
|---|---|
| `src/model/logm_model.py` | `QuadraticBackbone`: `__init__` (the coefficient networks with 13 outputs, rows 6 to 12 at zero), `unpack(coeffs)` (the layout of section 2, in one place), `forward` (sections 1 and 3) |
| `src/utils/logm_utils.py` | padding that returns the mask, the masked `rms`, the dense applier of section 4 |
| `src/test/test_logm_model.py` | the tests of section 6 (unittest, like `src/test/test_autospec_inference.py`) |
| `src/train_logm_backbone.py` and a launcher in `src/scripts/` | the trainer (T58), modelled on `train_linsolve_backbone.py` |

`forward(A, model_input=None, coeff_only=False, actual_iters=None, normalize=True, mask=None)`
keeps the argument names `LinsolveEmbedding` passes ([model.py:208](../src/model/model.py#L208)) and
adds `mask`. `normalize` switches the normalisation on or off as today; its kind is a constructor
argument, `state_norm` (`'rms'`, `'none'`, `'l2'`).

**Step 1's linear arm.** The same class with the seven new coefficients fixed at zero
(`transition='linear'`), so the two arms share all other code: data, mask, normalisation, loss,
logging. One run of the existing trainer checks that this arm matches it.

**Reused as they are:** `mlp_block_dict` and `LinsolveBackbone` (for test 1) from `model.py`; the
blocks in `modules.py`; `compute_linsolve_loss` for step 1 (its T counts products, as here);
`tools/screen_models.py`, if the trainer prints the same held-out lines.

## 6. Tests

1. With a = b = 0 and the same γ to ρ, P equals `LinsolveBackbone`'s output (normalisation off).
2. On QΛQᵀ with Q orthogonal, the eigenvalue forward and the dense applier agree to about 1e-12 in
   double, for each `state_norm`.
3. With a₁ ≠ 0, P has degree 2^T.
4. The dense applier counts T products.
5. A spectrum gives the same P on its real eigenvalues whether it is padded or not (`rms` with the
   mask).
6. Without normalisation, the Newton–Schulz inverse coefficients of section 1 reproduce 2p − pAp
   over two steps.

## 7. Kept for later (T67)

To try once step 1 (T59) has run; which ones depends on its results.

1. **Warm start from a trained linear backbone.** Thomas expects this to be the most interesting
   change. Load a usable linear backbone's `curr_best_model.pth` with the same T, `input_dim` and
   `mlp_block`; copy each coefficient network, its last layer into rows 0 to 5; rows 6 to 12 at
   zero. Since `rms` and `l2` give the same loss for a linear model, the quadratic model starts with
   exactly that model's loss and only has to find the quadratic terms. Hypothesis to state before
   running it: the quadratic terms improve a recurrence that already trains. It separates "can the
   quadratic transition help" from "can it be trained from scratch". This is not the 20-epoch
   warm-up of the embedding stage, which is a different thing.
2. **The minimal form.** L = βA + a₁p₁, R = p₁: one new coefficient instead of seven. The fallback
   if the rank-one form trains worse. In between: drop a₀ (six new coefficients), which mostly
   repeats α, η and γ.
3. **The other normalisations.** `none`: the candidate for step 2, once ‖A‖ < 1 keeps the values
   bounded; unusable in step 1, where the random scale factor takes ‖A‖ to about 1.75 and repeated
   squaring overflows. `l2`: today's, only to compare the linear arm with the existing trainer.

## 8. Not settled here

- **Step 2's normalisation (T60, T61).** The normalisation after the last step fixes the RMS of P.
  That is harmless for step 1's loss, which ignores scale, and impossible for the logarithm, whose
  scale is the answer: step 2 drops the normalisation, at least after the last step.
- **The mask in the embedding stage.** `LinsolveEmbedding` does not pass a mask; to settle when the
  logarithm's embedding is trained.
- **The coefficient export for inference (T63).** `obtain_coefficients` and
  `_infer_linsolve_architecture` (`inference.py`, lines 531 and 65) assume six coefficients per
  step.
