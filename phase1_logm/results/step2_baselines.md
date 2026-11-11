# Step 2 baselines: inverse scaling and squaring with Newton-Schulz roots (T62), and timing against logm

Code, 10 November, at the head's request (approved by Thomas). The learned models are step 2's first quadratic runs
(`job_summary/2026-11-10/s2_first`, `step2_first_runs.md`).

## A. Inverse scaling and squaring (ISS-NS), decision 5's baseline

### The method and its cost in matrix products

A is scaled as in training (divided by 2 est), so its eigenvalues lie in (0, 1).
1. **k square roots** by coupled Newton-Schulz: T = 3I − Z_j Y_j, Y_{j+1} = ½ Y_j T, Z_{j+1} = ½ T Z_j, from Y_0 = (the
   previous root, or A), Z_0 = I. The number of iterations j may differ from root to root.
   - Cost of one root of j iterations: 1 product if j = 1, since Z_0 Y_0 = Y_0 is free and the last Z is not needed; and
     3j − 3 if j ≥ 2 (1 for the first iteration, 3 for each middle one, 2 for the last).
   - Along the iteration, Y/Z = A is invariant and x_j = Z_j Y_j satisfies x_{j+1} = x_j (3 − x_j)² / 4. So x grows by about
     9/4 per iteration while it is small, and Y_j = √(A x_j) ≤ √A from below.
2. **The series** log A^{1/2^k} ≈ −Σ_{i≤m} B^i / i, with B = I − A^{1/2^k}, then log A ≈ 2^k times that.
   - Cost: min(m − 1 by Horner, PS(m) by Paterson-Stockmeyer), where PS(m) = min over s of s + ⌊m/s⌋ − 1 − [s divides m].
   - Examples: s_11 costs 5 products (s = 3), Chebyshev 36's PS count is 10 (F23), and **s_1024 costs 62** (s = 32). So
     the loss's reference is itself a member of this family (k = 0, m = 1024) at 62 products (31 for the powers, 31 for
     the Horner steps).
3. Everything is a polynomial in A, so it is evaluated at the eigenvalues, and the dense route is checked on a few
   matrices.

### The search and the two variants

- **The grid:** every non-increasing sequence of iterations per root, j_1 ≥ j_2 ≥ ... ≥ j_k, with j ≤ 20, k ≤ 12 and the
  roots costing at most 80 products (54,616 sequences). Later roots start closer to 1 and need fewer iterations.
  - For the budgets above 80, the full family has 2.9 million sequences. These budgets use the same family plus sequences
    with a long first root (j_1 ≤ 30) and short later roots (j ≤ 6, k ≤ 12), with the roots costing at most 160.
  - For a given budget of products, the longest affordable series is always best in exact arithmetic: B ≥ 0, so the
    partial sums only improve. So each sequence of roots gives one candidate per budget, with m capped at 1024.
- **Selection:** a separate set of spectra (dimension 1000, and the training sizes), scored as the models are: the mean of
  the digits over s_1024. The test sets are those of `kappa_bands.py`, the same matrices as the models' results.
- **Variant (i), spectrum-agnostic:** one configuration per budget, the best on the selection set.
- **Variant (ii), with the network's information:** the configuration is chosen per matrix from (λmin, λmax), through
  cells of 0.25 decades of λmin and two bands of λmax, with the best configuration of each cell on the selection set.
  Cells with fewer than 8 selection spectra use (i).
- **Budgets:** 10, 15, 20, 30, 40, 60 and 80 products, extended to 100, 120 and 160 to find where ISS matches the models.
- **Reported by κ band:**
  - the digits over s_1024 and the shares worse than s_1024 and s_11, in float64 and float32;
  - per band, the budget at which ISS reaches the learned models' median.

### Hypotheses (written before the run)

- **The head's:** at 10 products, ISS is below the learned models in every band, and probably below Chebyshev 11 at large κ.
- **Code's, at 10 products:**
  - (i) and (ii) are below the learned models in every band. Below κ = 1e2 that is a large margin, since a single crude
    root plus a short series has errors of about 1e-2.
  - From κ = 1e3 up they are also below Chebyshev 11 (-0.6 to -0.2 digits over s_1024). Newton-Schulz has not converged
    there: the first root alone needs about 12 iterations (33 products) at λmin = 1e-4.
- **Code's, the products ISS needs to match the models' median** (the model's band median from `kappa_bands.py`):
  - below κ = 1e2 (models -4.6 to -4.1 digits, an error of about 2e-4 per eigenvalue): 20 to 30 products for (ii) and 30
    to 40 for (i). One converged root (about 9 products), then a series of degree about 60 (14 products by PS).
  - from 1e2 to 1e3: 40 to 60 products.
  - from 1e3 to 1e4: 60 to 80 products for (ii), beyond 80 for (i).
  - above 1e4: beyond 80 for both. The first root alone needs 30 to 45 products before the series starts to help, so
    perhaps 100 to 160.
- **(ii) against (i):** (ii) needs about 20 to 30% fewer products, mostly by stopping the first root's iterations where
  λmin allows.
- **float32:** float32 costs ISS little up to 1e3. Above that, the 2^k amplification of the roots' rounding (k of 4 to 8)
  adds an error of about 2^k × 1e-7, which stays below the truncation error at these budgets.

### Results (10 November)

Tool: `phase1_logm/tools/step2/iss_ns.py`, with full tables in `job_summary/2026-11-10/step2_iss_ns.md` and the chosen
configurations in `step2_iss_ns_configs.pt`.
- **The search.** 288,937 root sequences; selection on 6,656 separate spectra; 16 budgets from 10 to 160.
- **Checks:**
  - every product count equals the formula on a dense matrix, for 6 configurations;
  - the selection's histogram score agrees with the exact one to 1e-4 digits at most;
  - the dense route (3 matrices of size 300) equals the eigenvalue route to 3e-9 digits.

**Configurations chosen for (i).** One long first root, then the longest affordable series:

| products | roots, iterations each | series terms | selection mean digits |
|---|---|---|---|
| 10 | 3 | 9 | -1.44 |
| 20 | 5 | 25 | -0.91 |
| 30 | 8 | 30 | 0.20 |
| 40 | 10 | 56 | 0.82 |
| 50 | 11 | 121 | 2.60 |
| 60 | 12 | 210 | 3.58 |
| 80 | 15, 9 | 64 | 6.97 |
| 100 | 18, 10 | 144 | 9.99 |

From 100 products on, it sits at the float32 floor nearly everywhere.

**Dimension 1000** (10,240 spectra). Median digits over s_1024, ISS (i) / (ii), in float64:

| κ band | models | Chebyshev 11 | Chebyshev 36 | ISS 10 | ISS 20 | ISS 30 | ISS 40 | ISS 45 | ISS 50 | ISS 60 |
|---|---|---|---|---|---|---|---|---|---|---|
| below 1e2 | -4.79 | -6.20 | 0.00 | -10.8 / -9.7 | -9.4 / -7.1 | -5.4 / -4.7 | -2.4 / 0.00 | 0.00 | 0.00 | 0.00 |
| 1e2 to 3e2 | 0.69 | -2.88 | 1.23 | -4.7 / -4.7 | -4.6 / -3.0 | -1.4 / -1.4 | -0.62 / -0.20 | 2.29 | 3.21 / 3.25 | 6.32 |
| 3e2 to 1e3 | 2.53 | -1.25 | 1.38 | -2.2 / -2.2 | -2.0 / -1.5 | 0.91 / 0.91 | 0.60 / 0.60 | 1.86 | 3.07 | 5.76 |
| 1e3 to 1e4 | 2.29 | -0.52 | 1.03 | -1.0 / -0.97 | -0.34 / -0.34 | 0.40 / 0.44 | 1.22 / 1.23 | 1.28 / 1.33 | 2.60 | 3.53 |
| 1e4 to 3e4 | 1.85 | -0.31 | 0.71 | -0.64 / -0.54 | -0.04 / -0.04 | 0.22 / 0.54 | 0.89 / 1.23 | 1.73 | 2.57 | 2.31 / 2.37 |
| 3e4 to 1e5 | 1.61 | -0.26 | 0.55 | -0.52 / -0.36 | 0.00 / 0.05 | 0.17 / 0.52 | 0.69 / 1.12 | 1.49 | 1.89 | 2.44 |
| all | 2.10 | -0.44 | 0.84 | -0.85 / -0.81 | -0.18 / -0.18 | 0.30 / 0.51 | 1.04 / 1.20 | 1.46 | 2.58 | 2.76 |

A single number means (i) and (ii) agree to 0.05. The models' column is the median of the four seeds' band medians.

**Matrices worse than s_1024**, ISS (i) / (ii):

| products | dimension 1000 | training sizes |
|---|---|---|
| 10 | 100% / 100% | 100% / 100% |
| 20 | 94% / 88% | 87% / 84% |
| 30 | 3.2% / 3.2% | 13% / 13% |
| 40 | 3.1% / 2.6% | 12% / 11% |
| 45 and more | 0 / 0 | 0 / 0 |

Worse than s_11: at most 1.3% at 10 products, and 0 from 15 on.

**Products ISS needs to reach the models' band median.** The same on both sets, in float64 and float32:

| κ band | below 1e2 | 1e2 to 3e2 | 3e2 to 1e5 (four bands) | above 1e5 | all |
|---|---|---|---|---|---|
| (i) | 35 | 45 | 50 | 55 | 50 |
| (ii) | 30 | 45 | 50 | 50 to 55 | 50 |

### Reading

- **The learned 10-product recurrence is worth about 50 products of ISS-NS**, a factor of 5. That holds in every band
  from κ = 1e2 up, and down to 3 times fewer (30 to 35) below κ = 1e2, where the models are weak.
- **But ISS-NS is the more robust method beyond 45 products.** From 45 products on, no matrix in 20,480 is worse than
  s_1024. That meets Oleg's 0.1% target (the one-sided 95% bound for 0 of 10,240 is 2.9e-4), which the models miss at
  1.7 to 1.9%. ISS reaches the float32 floor below κ = 1e2 from 40 to 45 products, where the models stay 4 to 5 digits
  short.
- **The selection is by the mean, so a band can go backwards.** Variant (i) at 25 products (7 iterations, 20 terms) is
  worse than s_1024 on 100% of the matrices, against 94% at 20 products, and from 1e4 to 3e4 the 55-product configuration
  beats the 60-product one. Per-band numbers are therefore not monotone in the budget.
- **What (ii) buys.** (ii) uses (λmin, λmax), the network's information, but only to choose the number of iterations and
  terms. It helps by up to 0.4 digits at 25 to 40 products and large κ, and saves 5 products below κ = 1e2; otherwise it
  equals (i). A stronger use of that information would be Newton-Schulz with per-step coefficients set from λmin (the
  Polar Express idea of step 1). This search does not include it, so the 50-product figure is for the classical method,
  not the best method given the spectrum.
- **float32 changes nothing** at 2 decimals, at any budget: the floor δ_f binds before the roots' rounding (2^k × 6e-8
  with k ≤ 2 in the chosen configurations) does.

### The hypotheses

- **The head's holds.** At 10 products ISS is below the learned models in every band (by 1.5 to 6 digits), and below
  Chebyshev 11 in every band, not only at large κ.
- **Code's, at 10 products: holds.**
- **Code's products to match:**
  - below κ = 1e2: predicted 20 to 30 for (ii) and 30 to 40 for (i); measured 30 and 35. Holds at the edges.
  - from 1e2 to 1e3: predicted 40 to 60; measured 45 to 50. Holds.
  - from 1e3 to 1e4: predicted 60 to 80 for (ii) and beyond 80 for (i); measured 50 for both. **Refuted**: fewer.
  - above 1e4: predicted beyond 80; measured 50 to 55. **Refuted.** I overestimated what convergence of the first root
    costs. The chosen configuration stops the root unconverged at small eigenvalues (11 iterations at 50 products). Since
    s_1024 is itself poor there, the digits over s_1024 are earned on the rest of the spectrum.
- **(ii) needing 20 to 30% fewer products: refuted.** It is the same, except 5 fewer below κ = 1e2.
- **float32 costs little: holds.** It costs nothing at 2 decimals.

## B. Timing against logm (10 November)

Tool: `phase1_logm/tools/step2/time_logm.py`; table `job_summary/2026-11-10/step2_timing.md`.
- **Machine:** i7-12700H (14 threads) and an RTX 3050 Ti Laptop GPU (4 GB, weak in float64), torch 2.5.
- **Protocol:** the median of 7 runs after a warm-up, the methods in turn within each run (3 runs for a method whose single
  run exceeds 20 s).
- **Matrices:** one dense SPD matrix per size, with random eigenvectors. κ is 5.7e3, 1.1e3 and 5.2e3 at n = 500, 1000 and
  2000. **At n = 4000 none of 64 draws fell in the 1e3 to 1e4 band**, so its matrix has κ = 1.9e5, and its errors are
  those of large κ.
- **Learned:** model q 8200, true extremes as input (Q22), the network's forward and the scaling included.
- **ISS-NS:** (i) at 50 products, its overall match (one root of 11 iterations, 121 series terms).
- **Error:** ‖L − logm(A)‖_F / ‖logm(A)‖_F, with logm in float64.

Times in seconds, relative errors in brackets:

| n | device, dtype | learned (10 products) | ISS-NS (50 products) | eigh | logm (scipy, CPU, float64) |
|---|---|---|---|---|---|
| 500 | CPU, float64 | 0.149 (1.0e-2) | 0.214 (7.2e-3) | 0.246 (6e-14) | 0.893 |
| 500 | GPU, float32 | 0.026 (1.0e-2) | 0.0086 (7.2e-3) | 0.029 (2.3e-4) | |
| 1000 | CPU, float64 | 0.364 (1.5e-3) | 0.890 (7.6e-4) | 1.04 (3e-14) | 3.39 |
| 1000 | CPU, float32 | 0.232 (1.5e-3) | 0.518 (7.6e-4) | 1.00 (4.3e-7) | |
| 1000 | GPU, float32 | 0.042 (1.5e-3) | 0.048 (7.6e-4) | 0.041 (1.8e-5) | |
| 2000 | CPU, float64 | 1.80 (8.1e-3) | 5.79 (7.1e-3) | 3.30 (4e-14) | 12.9 |
| 2000 | CPU, float32 | 0.955 (8.1e-3) | 2.83 (7.1e-3) | 3.25 (6.6e-7) | |
| 2000 | GPU, float32 | 0.137 (8.1e-3) | 0.313 (7.1e-3) | 0.427 (1.1e-4) | |
| 4000 (κ = 1.9e5) | CPU, float64 | 9.66 (6.5e-2) | 30.1 (8.1e-2) | 7.31 (1.4e-12) | 57.9 |
| 4000 (κ = 1.9e5) | CPU, float32 | 5.76 (6.5e-2) | 27.0 (8.1e-2) | 7.92 (1.1e-5) | |
| 4000 (κ = 1.9e5) | GPU, float32 | 0.656 (6.5e-2) | 2.14 (8.1e-2) | 1.06 (2.4e-3) | |

Where it applies:
- eigh is numpy on the CPU and torch on the GPU.
- On the GPU in float64 (not in the table), the 3050 Ti is slow: ISS takes 0.18 to 61 s, learned 0.16 to 11.8 s, and eigh
  0.10 to 5.1 s.
- logm itself is the reference, so it has no error column.

### Reading

- **Against ISS-NS at about the same accuracy** (ISS is 1 to 2 times more accurate), the learned recurrence is faster
  wherever the products dominate:
  - on the CPU from n = 1000: 2.2 to 4.7 times;
  - on the GPU in float32 from n = 2000: 2.3 to 3.3 times.
  That is less than the 5 times in products, because a learned step costs more than a plain product: the exact
  rescaling's elementwise work and the 13 coefficients.
- **At small sizes the gap closes or reverses.** At n = 1000 on the GPU in float32 they are about equal (42 against 48 ms).
  At n = 500 on the GPU, ISS is 3 times faster (8.6 against 26 ms), because the learned step's small operations and the
  network's forward dominate over the products.
- **Against the eigendecomposition, on the GPU in float32 the learned recurrence wins on time only from n = 2000, by 3.1
  and 1.6 times.** There it is 74 and 27 times less accurate (8.1e-3 against 1.1e-4, and 6.5e-2 against 2.4e-3).
  - On the CPU it is 1.7 to 4.3 times faster than eigh up to n = 2000. At n = 4000 it is slower in float64 (9.7 against
    7.3 s) and 1.4 times faster in float32.
  - On the CPU eigh is exact to 1e-12 in float64 and to 1e-5 or better in float32.
- **logm is 6 to 9 times slower than the learned recurrence on the CPU** (float64), and 34 to 94 times slower than its GPU
  float32 version. But logm is the reference, at full accuracy; decision 5 does not count it as a competitor.
- **Accuracy.** The learned recurrence's relative error is 1.5e-3 to 1e-2 at κ = 1e3 to 6e3, and 6.5e-2 at κ = 1.9e5. That
  is the regime where a ten-product method is competitive: a percent-level logarithm on a GPU. Matching eigh's float32
  accuracy would need many more products.
