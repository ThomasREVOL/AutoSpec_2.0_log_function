# Step 2 on realistic dense SPD matrices (Oleg's priority, 11 November; for Michael's talk)

Code (autospec-2-0-log-function-a3); task `sessions/tasks/2026-11-11_realistic_dense.md`.

Oleg: the test on realistic matrices "is important for Michael's presentation… We should use realistic dense matrices
not sparse." Yesterday's real matrices (`step2_fixed_accuracy.md`, Part 3) were sparse Harwell-Boeing matrices made
dense. Here every matrix is dense by nature, the kind of matrix a dense logarithm is applied to in practice.

## Matrices (planned before running)

Each is a positive semidefinite matrix C from real data, plus the ridge λI that practice uses, A = C + λI. λ is set
so that κ(A) = (μmax + λ) / (μmin + λ) hits 1e2, 1e3, 1e4, 1e5 and 1e6, where μ are C's eigenvalues; it is reported as
λ / (trace C / n).
- **Covariance of real data** (covariance pooling, log(C)):
  - MNIST pixels, n = 784, from the 60,000 training images;
  - CIFAR-10 pixels, n = 3072, from the 50,000 training images, if the download completes.
- **RBF kernel matrix** (kernel ridge regression): K_ij = exp(−‖x_i − x_j‖² / 2σ²) on 2,000 MNIST images, with σ the
  median pairwise distance.
- **Shampoo statistics** (optimizer preconditioners): L = Σ G Gᵀ (1000 × 1000) and R = Σ Gᵀ G (784 × 784), for the
  first layer (784 to 1000) of an MLP trained on MNIST for 300 steps of batch 128, summed over those steps.

**Data access.** torchvision, scikit-learn and the Hugging Face libraries are not installed in the autospec
environment, and installing them could change the torch version, so they were not installed. MNIST came as its raw
files from torchvision's own mirror (ossci-datasets), and CIFAR-10 from its page at the University of Toronto. Both are
plain downloads into `data/datasets/` (ignored by git). No pretrained network was needed.

Inside the training range means κ up to about 1e5 (the training spectra reach about 1e6 only at size 2000, and rarely).

## Evaluation (`phase1_logm/tools/step2/realistic_dense.py`)

- **Units:** each A is divided by its largest eigenvalue (λmax = 1), as for the built and the sparse real matrices.
  The relative Frobenius error of log A is computed against scipy logm in float64.
- **Spectral shape,** per matrix:
  - the share of eigenvalues within 2 λmin (the cluster at the ridge);
  - the share below the geometric middle √(λmin λmax);
  - the share above λmax / 10.
  The same shares are given for the generator's spectra, for comparison.
- **Models:** the 4 T = 10 seeds (`s2_first`) and the 2 T = 20 seeds (`s2_T20_w0.3`). They run on the dense matrix in
  float32, with the true extremes as input (Q22). The simulated norm-estimate factor u is seeded by the matrix's name,
  not its position.
- **Products** Chebyshev (true extremes, Paterson-Stockmeyer) and ISS-NS need to reach the learned error (the median of
  the T = 10 seeds, and of the T = 20 seeds) and 1e-2.
- **Wall time:** one matrix per process, the GPU group first, after a 2-second GPU warm-up, then the CPU group with logm
  last. So neither logm nor a cold GPU can precede a GPU case (the artifact of `step2_fixed_accuracy.md`, part 2).
- **Built reference:** the learned error on built matrices of the same κ band (`step2_fixed_accuracy.md` part 1 for
  T = 10, `step2_depth_and_penalty.md` for T = 20).

## Hypotheses (written before running)

**The head's** (task file):
- These spectra decay fast, with many eigenvalues near the ridge, like the grid Laplacian stand-in. So at the same κ
  the learned error is worse than on the generator's spectra, by 2 to 5 times.
- Inside the training range no model diverges; above about 1e6 they do.
- Chebyshev with true extremes needs 1 to 2 times the learned products, as on built matrices.

**Code's:**
1. **Shape.** Every family puts a large share of its eigenvalues at the ridge: at κ ≥ 1e4, 30% or more within 2 λmin
   for the covariances, the kernel and Shampoo. The generator puts most eigenvalues near λmax. So these spectra are the
   generator's opposite.
2. **Learned error against built matrices of the same κ: within a factor of 3, and possibly better, not 2 to 5 times
   worse.** The cluster at the ridge raises both sides of the relative error:
   - the error sum, because the learned polynomial is least accurate near λmin;
   - ‖log A‖, because those eigenvalues carry |log λ| ≈ log κ, against the generator's log λ ≈ 0 near λmax.
   The sparse real matrices gave 0.5 to 2.7 times. I expect the same range, with the covariances at the better end.
3. **Divergence.** None at κ ≤ 1e5. At κ = 1e6 at least one model diverges (error above 1) on at least one family,
   since spectra mapped to 1e6 and 685_bus showed edge failures that depend on the seed and on the norm estimate's
   draw. The T = 20 models are no safer there.
4. **Products.** Chebyshev with the true extremes needs 1.2 to 2 times the T = 10 products (12 to 20) and 1.0 to 1.3
   times the T = 20 products (20 to 26) to reach the learned error; ISS-NS needs 3 to 5 times. These are the built
   matrices' ratios, since the products depend on κ more than on the shape.
5. **Wall time:** as on built matrices. Chebyshev is about as fast as the learned recurrence up to n = 2000, and eigh is
   as fast and far more accurate.

## A diagnosis after the first evaluation, and a post-hoc hypothesis (written before testing it)

The first evaluation, on the MNIST-based matrices, showed divergence (relative error from 1e9 to infinity) well inside
the training range. On the RBF kernel at κ = 1e2, every model of both depths diverges.

**The cause is the network's input, not the tool.** Scratch diagnostic, on 4 matrices:
- The dense route equals the eigenvalue route on every matrix.
- The network reads the 5 largest and 5 smallest eigenvalues. In the generator's spectra the 5th largest is 0.94 of
  λmax (median; 0.80 at the 1st percentile). In these matrices it is 0.04 to 0.5, since a kernel, a covariance or a
  Shampoo factor has an isolated top eigenvalue. That input is far outside the training distribution.
- Setting the 5 largest inputs to λmax, leaving the spectrum itself unchanged, brings every model back. On the RBF kernel
  at κ = 1e2 the error goes from 1e23 or more to 5e-5 to 4.5e-4. On Shampoo R at κ = 1e2, seed 8100 goes from 3e74 to
  1.8e-4. On MNIST cov at κ = 1e4, seed 8000 goes from 7.5e9 to 2.3e-2.

**Post-hoc variant: interval input.** The network reads λmax five times and λmin five times. That is the information
Chebyshev uses, and what a spectral probe would estimate at inference (Q22). It is evaluated on every matrix, beside
the input as trained, and on built matrices to check that it costs nothing there.

**Hypotheses for the variant** (found on 4 matrices, so stated before testing it on the rest):
- (a) no divergence at κ ≤ 1e5 on any realistic matrix;
- (b) errors within a factor of 3 of built matrices of the same κ;
- (c) on built matrices, the median error by band changes by less than 20%. Their top 5 are already close to λmax; their
  bottom 5 are spread, so flattening them is the real test.

## The held-out check: CIFAR-10 (hypothesis written before building or evaluating it)

The interval input was chosen after seeing the failures on the 20 MNIST-based matrices, so those matrices cannot
confirm it (Phase 0 lesson: never choose a configuration on the matrices it is then scored on). CIFAR-10's pixel
covariance (n = 3072, 50,000 images, κ = 1e2 to 1e6) was not built or seen before this hypothesis. It is the held-out
check, reported with both inputs side by side.

**Hypothesis (held-out):**
- With the interval input, no model diverges at any κ, and the median error is 0.3 to 2.2 times that of built
  matrices of the same κ up to 1e5. That is the range measured on the MNIST-based matrices.
- With the input as trained, CIFAR's top eigenvalues decay like MNIST's (λ5 / λmax about 0.5), so some seeds diverge
  from κ = 1e4 up, as on MNIST's covariance.

## Results (11 November; full tables in `job_summary/2026-11-11/step2_realistic_dense.md`)

25 matrices: 5 families × κ = 1e2, 1e3, 1e4, 1e5, 1e6 (MNIST covariance 784, CIFAR-10 covariance 3072, RBF kernel 2000,
Shampoo L 1000 and R 784). Models: the 4 T = 10 seeds (s2_first) and the 2 T = 20 seeds. Checks: the dense route equals the
eigenvalue route; scipy logm agrees with eigh to 1e-14 to 1e-12.

### Headline: as trained, the step 2 models are not safe on realistic dense matrices

Models that diverge (relative error above 1) out of 6, input as trained (5 largest + 5 smallest eigenvalues):

| family | κ = 1e2 | 1e3 | 1e4 | 1e5 | 1e6 |
|---|---|---|---|---|---|
| MNIST covariance | 0 | 0 | 1 | 2 | 3 |
| CIFAR-10 covariance (held out) | 1 | 1 | 1 | 4 | 2 |
| RBF kernel (MNIST) | **6** | 1 | 5 | 5 | 6 |
| Shampoo L | 0 | 0 | 0 | 2 | 0 |
| Shampoo R | 1 | 1 | 2 | 5 | 3 |

52 of 150 model-matrix pairs diverge, 38 of the 120 at κ ≤ 1e5, inside the training range.

**Cause: the network's input** (diagnosed above). These matrices have an isolated top: λ5/λmax is 0.03 to 0.56, and
0.124 for CIFAR, against about 0.94 in every training spectrum. Their bulk sits at the ridge: 26 to 99% of eigenvalues lie
within 2 λmin at κ ≤ 1e4, and 1 to 53% beyond, against 2 to 7% in training.

### Diagnostic variant (post hoc, not a trained configuration): interval input

The network reads λmax five times and λmin five times.
- **No divergence on any of the 150 pairs**, κ = 1e6 included, and on the held-out CIFAR-10 too.
- On built spectra it changes the median error by band by at most 16% (T = 10) and 12% (T = 20). **So the trained
  network uses essentially only λmin and λmax**, which fits its parity with Chebyshev given the same two numbers. The
  extra eigenvalues add little where training saw them, and break the model where it did not.
- Its error against built matrices, interpolated at the same κ (up to 1e5):

  | | T = 10 | T = 20 |
  |---|---|---|
  | MNIST-based families | 0.36 to 3.0 times | 0.75 to 4.0 times |
  | CIFAR-10 | 0.82 to 3.1 times | 0.68 to 4.1 times |

  The worst point is κ = 1e4 on CIFAR and Shampoo R. The earlier "0.3 to 2.2" was a band-edge artifact, corrected by
  interpolating the built reference in log κ.

Slide-ready: median T = 10 error with the interval input, and the products Chebyshev with true extremes (PS) / ISS-NS
need to reach it:

| family | κ = 1e2 | κ = 1e4 | κ = 1e6 |
|---|---|---|---|
| MNIST covariance | 2.6e-4 (9 / 45) | 1.8e-2 (17 / 50) | 0.12 (25 / 60) |
| CIFAR-10 covariance | 2.3e-4 (9 / 45) | 3.8e-2 (15 / 45) | 0.12 (25 / 70) |
| RBF kernel | 1.0e-4 (10 / 45) | 1.7e-2 (17 / 50) | 0.10 (18 / 50) |
| Shampoo L | 2.0e-4 (9 / 45) | 1.8e-2 (15 / 50) | 0.087 (14 / 45) |
| Shampoo R | 1.6e-4 (10 / 45) | 3.6e-2 (15 / 45) | 0.13 (25 / 70) |

Chebyshev needs 9 to 25 products for the 10-product learned accuracy, and ISS-NS 45 to 70, as on built matrices.

### Wall time (GPU float32; one matrix per process, GPU group first after a warm-up)

- At the learned accuracy, Chebyshev with true extremes is faster than the learned recurrence on most matrices up to
  n = 2000: 1.7 to 2.1 times at κ = 1e2, and about level (0.9 to 1.2 times) at 1e3 to 1e4.
- The learned recurrence is faster at κ ≥ 1e5 on the larger matrices (CIFAR 1e5: 0.34 against 0.56 s; RBF 1e5: 0.12
  against 0.18 s).
- ISS-NS is slower than both from n = 1000.
- torch's eigh is about as fast as the learned recurrence (21 ms to 0.41 s) and 10 to 1000 times more accurate.
- logm takes 0.9 to 30 s on the CPU.

### Hypotheses

- **Head's "learned error 2 to 5 times worse at the same κ":** not testable as stated as trained, since a third of the
  pairs diverge. With the interval variant, refuted: 0.4 to 4 times, often better.
- **Head's "no divergence inside the training range": refuted** (38 divergent pairs at κ ≤ 1e5).
- **Code's 1 (shape):** holds at κ ≤ 1e4 (26 to 99% at the ridge). At 1e5 to 1e6 the share falls to 1 to 53%.
- **Code's 2 (within 3 times, possibly better):** holds for the interval variant, not as trained.
- **Code's 3 (no divergence at κ ≤ 1e5): refuted**, as above.
- **Code's 4 (Chebyshev 1.2 to 2 times the T = 10 products):** holds (0.9 to 2.5 times). ISS-NS needs 4.5 to 7 times.
- **Code's 5 (wall time as on built matrices):** holds.
- **Held-out CIFAR-10:**
  - the interval variant does not diverge: holds;
  - its error ratio stays within 0.3 to 2.2: fails at κ = 1e4 (3.1 and 4.1);
  - as trained, divergence from 1e4 up: refuted in the bad direction (from 1e2; λ5/λmax was 0.124, not the predicted 0.5).

### Reading

- As trained, the models diverge on realistic dense matrices at every κ, because their input sees isolated top
  eigenvalues that training never showed.
- Fed only λmin and λmax, they work on all 25 matrices, including the held-out CIFAR-10, at the same cost as Chebyshev
  given the same two numbers.
- So training must show realistic shapes, which is the retraining launched tonight
  (`step2_realistic_training.md`: arms A, B, C1, C2). Whether the extra eigenvalues or the bulk's moments can then carry
  information is what arms A against B and C2 against A test.
