# Code, 11 November: train on realistic spectrum shapes (arms A, B, optional C), launch tonight

Approved by Thomas (11 November, 1 pm California). Slides go to Oleg on Thursday evening, so the runs must launch
tonight and be evaluated by Thursday midday.

**Why.** T94 showed the as-trained models diverge on realistic dense matrices because the training spectra never show
an isolated top (the 5th largest eigenvalue is about 0.94 λmax in training, 0.03 to 0.56 in covariance, kernel and
Shampoo matrices) or a bulk bunched near λmin (26 to 99% of eigenvalues within 2 λmin, against 2 to 7%).

**Arms** (step 2 configuration otherwise unchanged: T = 10, exact, log input, w = 0.3, 1300 epochs; seeds 8000 and
8100; paired with `job_summary/2026-11-10/s2_first`):
- **A:** training spectra = the current generator's plus a new family with realistic shapes (a few dominant eigenvalues
  and decay; many eigenvalues near λmin; ridge-like floors), about half and half; the usual 5 largest + 5 smallest input.
- **B:** the same spectra, interval input (λmax ×5, λmin ×5). The control: if A beats B, the extra eigenvalues carry
  information once training shows them shapes worth using.
- **Update (Thomas, 11 November): C becomes C1 and C2, spectral moments** (tr(Aᵏ)/n, k = 1 to 4 or 6, estimable at
  inference by Hutchinson) added to the 5+5 input: C1 on the usual spectra, C2 on the realistic mix. If not ready tonight,
  launch A and B tonight and C1/C2 tomorrow morning. Quantiles and Ritz values later. Original note on C: A plus a few numbers describing the bulk, for example
  log-spectrum quantiles (or spectral moments). Thomas wants inputs beyond λmin and λmax; the least-squares optimum
  depends on the whole spectrum (it beats Chebyshev 36 by 0.35 to 0.55 digits). If it needs edits to `logm_model.py`,
  say so and keep it for after A and B.

**Constraints.** The new spectrum family in a new file. Any change to existing files (trainer option, job script) as
before/after edits for Thomas, in one batch, with the launch commands. Test spectra for evaluation must not be the
realistic matrices themselves (T94's 25 matrices and CIFAR-10 stay held out). Hypotheses written before launch.

**Evaluation after the runs:** T94's tool on all 25 realistic matrices (as-trained input for A and C, interval for B),
plus `kappa_bands.py` on the built set; Chebyshev-PS products to reach the learned error. A slide-ready table by
Thursday midday.

**Also, after T94's final table:** step 1's fixed-accuracy check against Chebyshev-PS with the true extremes (products to
reach the step 1 models' residual, by κ band), so that Michael's step 1 slide uses the same fair baseline as step 2.
