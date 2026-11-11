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

## Results

(To come.)
