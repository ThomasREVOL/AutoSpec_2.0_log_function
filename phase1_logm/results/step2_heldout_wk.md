# Step 2: WK on fresh held-out families, and the products classical methods need to match it

Code (autospec-2-0-log-function-3d), 13 November, at the head's request. Evaluation only, local. Hypotheses written
before the families were built.

## Why

WK (64-wide coefficient network, realistic mix with the generator's κ distribution, interval input;
`step2_mix_and_width.md`) is 3.2 times more accurate than method 1 (s2int) on T94's 25 realistic matrices at κ ≤ 1e4.
But every mix arm was scored on those same 25 matrices. WK came from hypotheses, not from picking the best score, but a
family that no arm was ever scored on is the clean check before WK goes near a talk.

**WK still reads only λmin and λmax**, like method 1. Its gain over method 1 comes from training (the κ-matched
realistic mix, width 64), not from extra spectral information.

## Held-out families (none used before, built from data already local)

- **cifar_rbf:** an RBF kernel on 2,000 CIFAR-10 images (σ the median pairwise distance), n = 2000. T94 had a kernel on
  MNIST and the CIFAR-10 covariance, not a kernel on CIFAR-10.
- **cnn_shampoo_L and cnn_shampoo_R:** Shampoo factors (Σ G Gᵀ and Σ Gᵀ G) of the fully connected layer 512 → 1000 of a
  small CNN on MNIST: conv 5×5 to 16 channels, pooling, conv 5×5 to 32, pooling, then 512 → 1000 → 10. 300 Adam steps of
  batch 128. n = 1000 and 512. T94's Shampoo factors came from an MLP's first layer.
- As in T94: A = C + ridge·I with the ridge set for κ = 1e2, 1e3, 1e4, 1e5, 1e6 (when reachable), divided by λmax; u
  seeded by the matrix's name; the reference is Q diag(log λ) Qᵀ in float64.
- **Models:** s2_first (as trained and as s2int), B, K, W, WK; seeds 8000 and 8100.

## Hypotheses (before the run)

1. **No divergence** for WK, K, W, B and s2int at κ ≤ 1e5. s2_first as trained diverges on some matrices.
2. **WK beats s2int on most matrices up to κ = 1e4:** on at least 2/3 of them, with a median per-matrix WK / s2int of 0.6
   or less. On T94 it was 0.31, on all 15; some loss in transfer is allowed for.
3. **At κ = 1e5 and 1e6, WK / s2int is 1 or less** (median), as on T94 (0.90).
4. **Products to match WK's error,** with Chebyshev on the true extremes evaluated by Paterson-Stockmeyer:
   - at κ = 1e3 and 1e4, Chebyshev needs 2 or more products more for WK's error than for s2int's;
   - ISS-NS needs about 50 or more.
   On T94 and on the new families, WK's 10 products then match 1.4 times or more of Chebyshev's from κ = 1e3 up.

## Tool

`phase1_logm/tools/step2/heldout_dense.py` (stages build, eval). Work folder `job_summary/2026-11-13/heldout_dense`.

## Results, 13 November

- **Bases:** `job_summary/2026-11-13/heldout_dense/bases.json`.
  - cifar_rbf: σ = 18.57;
  - cnn_shampoo: CNN loss 2.30 to 0.08.
- **13 matrices:** cifar_rbf reaches κ = 1e2 to 1e5, cnn_shampoo_L 1e2 to 1e6, cnn_shampoo_R 1e2 to 1e5. The bases'
  own κ caps the rest.
- **Shapes:** λ5/λmax is 0.02 to 0.03 (cifar_rbf, cnn_shampoo_R) and 0.49 (cnn_shampoo_L), so the tops are isolated as in
  T94.
- **Tables:** `job_summary/2026-11-13/heldout_dense.md`. Its section 2 is titled "T94's" by the shared report code, but
  holds these matrices.

### Divergences (error above 1), model-matrix pairs

| s2 (as trained) | s2int | B | K | W | WK |
|---|---|---|---|---|---|
| 10 of 26 | 0 | 0 | 0 | 0 | 0 |

### The number for a slide: products each classical method needs to match the learned error

Medians over the matrices of each κ, with each arm's error the median over its 2 seeds. Chebyshev runs on the true
λmin and λmax, evaluated by Paterson-Stockmeyer; ISS-NS is inverse scaling and squaring with Newton-Schulz square roots.
The learned methods cost 10 products.

| κ | held-out: s2int error | Chebyshev / ISS-NS | held-out: WK error | Chebyshev / ISS-NS | WK / s2int (WK better on) | T94: s2int error | Chebyshev / ISS-NS | T94: WK error | Chebyshev / ISS-NS | WK / s2int (WK better on) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1e2 | 1.6e-4 | 10 / 45 | 6.5e-5 | 10 / 45 | 0.36 (3 of 3) | 2.0e-4 | 9 / 45 | 6.2e-5 | 10 / 45 | 0.24 (5 of 5) |
| 1e3 | 1.7e-3 | 14 / 50 | 4.7e-4 | **16 / 60** | 0.33 (3 of 3) | 2.6e-3 | 14 / 50 | 4.6e-4 | **16 / 60** | 0.29 (5 of 5) |
| 1e4 | 2.5e-2 | 16 / 45 | 9.5e-3 | **20 / 50** | 0.36 (3 of 3) | 1.9e-2 | 16 / 50 | 1.1e-2 | **20 / 50** | 0.35 (5 of 5) |
| 1e5 | 5.0e-2 | 21 / 60 | 4.6e-2 | 21 / 60 | 0.91 (2 of 3) | 6.2e-2 | 21 / 50 | 3.8e-2 | 25 / 60 | 0.54 (3 of 5) |
| 1e6 | 0.13 | 24 / 70 | 0.12 | 25 / 70 | 0.98 (1 of 1) | 0.12 | 22 / 55 | 0.11 | 26 / 70 | 0.92 (3 of 5) |

### Hypotheses

1. **No divergence: holds.** WK, K, W, B and s2int: 0 of 26 pairs. s2_first as trained diverges on 10 of 24 at
   κ ≤ 1e5.
2. **WK beats s2int on most matrices up to κ = 1e4 (median 0.6 or less): holds.**
   - WK is more accurate on all 9 such matrices, with a median ratio of 0.33 to 0.36 by κ.
   - That is as on T94 (0.24 to 0.35): no loss in transfer.
3. **At κ = 1e5 and 1e6, WK / s2int is 1 or less: holds, narrowly** (0.91 and 0.98). At κ = 1e5 on cifar_rbf, WK is
   worse (5.6e-2 against 4.0e-2).
4. **Products: holds.**
   - Chebyshev needs 2 more products for WK's error than for s2int's at κ = 1e3 (16 against 14), and 4 more at 1e4
     (20 against 16). ISS-NS needs 50 to 60.
   - WK's 10 products match 1.6 to 2.5 times Chebyshev's from κ = 1e3 up, on both test sets.

### Reading

- **WK's lead over method 1 transfers to families no arm was scored on.** Up to κ = 1e4 it is about 3 times more
  accurate, on every matrix of both test sets. From κ = 1e5 up the two are close.
- **WK reads only λmin and λmax**, as method 1 and Chebyshev do. Its gain comes from training (the κ-matched realistic
  mix, width 64), not from extra spectral information.
- **For a slide:** on realistic dense matrices, 10 learned products match 16 Chebyshev products (true extremes) and 60
  ISS-NS products at κ = 1e3, and 20 and 50 at κ = 1e4. Method 1 matches 14 to 16 and 45 to 50.
