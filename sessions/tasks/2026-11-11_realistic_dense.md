# Code, 11 November: step 2 on realistic dense SPD matrices (Oleg's priority, for Michael's talk)

From the head. Oleg's reply to the meeting recap (11 November): the test on realistic matrices "is important for
Michael's presentation, let's prioritize it. We should use realistic dense matrices not sparse." And: "Let's see the
results on realistic matrices, and see what can be improved." The fixed-accuracy comparison is "good, but not the main
priority for now".

Yesterday's real matrices (`job_summary/2026-11-10/step2_real_matrices.md`, F36) were sparse Harwell-Boeing matrices made
dense. Oleg wants matrices that are dense by nature, the kind a dense matrix logarithm is used on.

Deadline: results by Thursday 12 November in the evening, so that Records can put them in Michael's results slides
(due Friday noon). A small, clear table matters more than completeness.

## Matrices (dense SPD, n ≤ 4000; state n and κ for each)

Pick at least two families, more if cheap. For each, the "+ λI" ridge is what practice uses; choose λ (relative to
the trace / n) so that κ spans about 1e2 to 1e6, and say which values are inside the training range (κ up to about
1e5).
1. **Sample covariance of real data + ridge.** This is the covariance-pooling use of log(C) (PRISM deck, slide 3).
   Options: MNIST pixels (784), CIFAR-10 images (3072), or features of a pretrained network (512 or 2048).
2. **Kernel (Gram) matrices + ridge.** An RBF kernel on real data points (n = 1000 to 2000), as in kernel ridge
   regression.
3. **Optimizer statistics.** A Shampoo or K-FAC factor, Σ G Gᵀ + εI, from the gradients of a real network: a small
   CNN trained briefly on MNIST or CIFAR, or GPT-2 small if it downloads.
4. Optional: an empirical Fisher or Gauss-Newton matrix of a small network.

Data access: check what downloads from this machine (torchvision MNIST and CIFAR, Hugging Face). If something is
blocked, say so and list the files for Thomas to fetch. Do not try to get around a block.

## Evaluation

As in `phase1_logm/tools/step2/real_matrices.py`, but in a **new tool** (for example `realistic_dense.py`). Two edits
to `real_matrices.py` already wait behind the pending docstring edit, so do not add a third. In the new tool:
- seed the simulated norm-estimate factor u by the matrix's name;
- time one matrix per process (or the GPU group first), so the logm artifact cannot recur.

Methods and models:
- the step 2 models: `job_summary/2026-11-10/s2_first` (4 seeds, T = 10), plus the T = 20 models
  (`job_summary/2026-11-11/s2_T20_w0.3`);
- Chebyshev with the true extremes (Paterson-Stockmeyer), ISS-NS, eigh;
- error against logm in float64.

Report, per matrix:
- n, κ, and a one-line description of the spectrum's shape: the share of eigenvalues near λmin, and the decay;
- the learned error (each seed and the median);
- the products Chebyshev and ISS-NS need to reach it and to reach 1e-2;
- the wall time (GPU float32 and CPU float64);
- whether the model diverges.

## Hypotheses (write yours before running)

The head's:
- covariance, kernel and Shampoo spectra decay fast, with many eigenvalues near the ridge, like the grid Laplacian
  stand-in. So at the same κ the learned error is worse than on the generator's spectra, by 2 to 5 times;
- inside the training range no model diverges; above about 1e6 they do, as on the sparse matrices;
- Chebyshev with true extremes stays at 1 to 2 times the learned products, as on built matrices.

## Deliver

- A new results file `phase1_logm/results/step2_realistic_dense.md`: hypotheses before running, then the table and a
  reading of five lines at most.
- A message to the head with a slide-ready table.
- A HANDOFF entry.

This comes before anything else, except the quick `t_curve.py` rerun when the last 3 cluster runs are copied.
