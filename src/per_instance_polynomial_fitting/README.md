# Per-instance polynomial-fitting experiments

This directory contains the standalone baselines requested in reviewer TAvC's
second weakness. The experiment fits a polynomial using only a SuiteSparse
matrix's approximate extremal Ritz values (and optional residual envelopes).
It records least-squares/minimax objectives and exports coefficients, but does
not run PCG.

The matrix setup matches `evaluation/evaluation_python`:

- SuiteSparse matrices are loaded with the existing `load_suitesparse`.
- Symmetric diagonal scaling and explicit iChol preprocessing use the same
  definitions as `run_suitesparse_evaluation.py`.
- The first-level `autospec_B` choices reuse the existing Jacobi, ILU, iChol,
  block-Jacobi, and AMG implementations.
- The same generalized Lanczos implementation probes the spectrum of `A B`.
- The fitting operator is normalized by `1.5 * estimated_lambda_max` by
  default, matching live AutoSpec inference.

## Four settings

| Script | Unknowns | Objective |
|---|---|---|
| `scripts/run_direct_least_squares.sh` | `d+1` shifted-Chebyshev or canonical coefficients | `sum_i (lambda_i P(lambda_i)-1)^2` |
| `scripts/run_direct_minimax.sh` | `d+1` shifted-Chebyshev or canonical coefficients | `max_i abs(lambda_i P(lambda_i)-1)` |
| `scripts/run_recurrence_least_squares.sh` | AutoSpec effective recurrence coefficients | nonlinear least squares |
| `scripts/run_recurrence_minimax.sh` | AutoSpec effective recurrence coefficients | SLSQP epigraph minimax |

The direct minimax problem is a linear program. The direct least-squares
problem is solved by an SVD-based linear least-squares solve. Recurrence fits
are initialized by converting the corresponding direct polynomial into the
AutoSpec recurrence exactly; the direct initialization and nonlinear optimizer
times are reported separately.

Direct fits default to `DIRECT_BASIS=shifted_chebyshev`. Setting
`DIRECT_BASIS=canonical` instead uses
`P(lambda) = sum_j c_j lambda^j`, where `lambda` is the normalized
eigenvalue of `(A B) / scaling_factor`. This intentionally exposes the
conditioning and cancellation problems of a monomial Vandermonde basis.
Recurrence fits always retain shifted-Chebyshev direct initialization, so this
switch changes only the two direct baselines.

`DEGREE=d` always means the mathematical degree of `P_d`. Direct fits export
`d+1` coefficients. Recurrence fits export `d-1` rows because the deployed
AutoSpec state starts at `C_0(lambda)=lambda`; thus degree 11 exports ten
recurrence rows, matching `autospec_model_degree=10` in the current evaluator.

## Running

Each script accepts the SuiteSparse `group/name` and polynomial degree as its
first two optional arguments:

```bash
bash src/per_instance_polynomial_fitting/scripts/run_direct_minimax.sh \
    AMD/G3_circuit 11
```

Experiment details are controlled through environment variables:

```bash
AUTOSPEC_B=jacobi \
DIRECT_BASIS=canonical \
PROBE_ITERS=50 \
PROBE_K=20 \
VALUES_PER_END=20 \
INTERPOLATION_POINTS=64 \
RESIDUAL_MODE=ignore \
SEED=0 \
bash src/per_instance_polynomial_fitting/scripts/run_direct_least_squares.sh \
    Oberwolfach/gyro_m 11
```

Useful controls include:

- `SUITESPARSE_LOCATION`, `OUT_PATH`, `PYTHON_BIN`
- `DEGREE`, `PROBLEM`, `SEED`, `DEVICE`
- `DIRECT_BASIS=shifted_chebyshev|canonical` (direct scripts only)
- `DIAGONAL_SCALING`, `ICHOL_PREPROCESSING`, `AUTOSPEC_B`
- `PROBE_ITERS`, `PROBE_K`, `VALUES_PER_END`
- `INTERPOLATION_POINTS`
- `INTERPOLATION_STRATEGY=linear|log|chebyshev_lobatto`
- `RESIDUAL_MODE=ignore|envelope`
- `DENSE_GRID_POINTS`, `SCALING_MULTIPLIER`
- `MINIMAX_POSITIVITY_MARGIN`, `MINIMAX_EXCHANGE_ITERATIONS`
- `RECURRENCE_NUM_COEFFS=4|5`
- `RECURRENCE_LS_MAX_NFEV`, `RECURRENCE_MINIMAX_MAXITER`
- `OVERWRITE=True`

Additional command-line arguments may be placed after the degree.

The launcher expects the dependencies in the repository `requirements.txt`,
including `mat73`, `ssgetpy`, and `pyamg`. Set `PYTHON_BIN` if the AutoSpec
environment is not the active shell environment.

## Outputs and migration

Each run writes:

- `summary.json`: configuration, timing, probe information, support and
  dense-grid LS/minimax metrics, positivity diagnostics, optimizer status, and
  fitting-operator SVD diagnostics.
- `optimization_trace.json`: LP exchange iterations or nonlinear optimizer
  progress.
- `spectral_support.npz`: Ritz values/residuals, constructed fitting nodes,
  normalized validation grid, and Lanczos tridiagonal data.
- `coefficients.npy`: a dictionary following the repository's current
  coefficient-artifact convention.
- `coefficients.npz`: the same numerical coefficient data in a non-pickled
  archive.

For recurrence fits, `coefficients.npy` contains:

```python
{
    "coeffs": recurrence_coefficients,
    "scaling_factor": scaling_factor,
    "coefficient_format": "autospec_effective_recurrence",
    ...
}
```

The `coeffs` array has the existing deployment layout
`[gamma, eta, alpha, beta, (rho)]`, so it can be passed to the current AutoSpec
preconditioner after the matrix is divided by `scaling_factor`.

For direct fits, the export records `direct_basis`, the coefficients in their
fitted basis, the basis interval, all design singular values, rank, smallest
and largest singular values, and `design_condition`. Shifted-Chebyshev fits
also export converted power coefficients. Canonical fits store their
coefficients directly as `power_coefficients_normalized`. The Python
evaluation pipeline deploys shifted-Chebyshev coefficients with a
three-vector recurrence and canonical coefficients with matrix Horner
evaluation.

The same four settings are available in PCG through
`instance_direct_ls`, `instance_direct_minimax`, `instance_recurrence_ls`,
and `instance_recurrence_minimax`; see
`src/evaluation/evaluation_python/README.md`.
