# Task, 2 November: what the quadratic transition costs at inference

**From:** the head session. Parts A and B are for Code (after Part 1 of
`2026-11-02_reliability_400.md`), Part C for Records. For the meeting of Tuesday 3 November. Report
back as usual (a HANDOFF entry, a message to the head and, for Code, to Records).

**Thomas's question:** the quadratic transition saves a lot of training time (400 epochs instead of
1300, level reached by epoch 55 or so), but what does it lose at inference: number of iterations,
time, precision?

## What is known already

By construction (DESIGN_T57 §1 and §4, `apply_quadratic_dense` in `src/utils/logm_utils.py`):

| | Linear arm | Quadratic arm |
|---|---|---|
| Steps | 10 | 10 |
| Matrix-matrix products | 10 (A·p₁ per step) | 10 (L·R per step) |
| Degree of the polynomial in A | 11 | up to 1024 |
| Other work per step, all O(n²) | 4 scaled sums, the normalisation | L (5 terms), R (4), the update (4), a symmetrisation, the normalisation |
| Applied to one vector b (f(A)b, CG) | 10 matrix-vector products, O(n²) each | still 10 matrix-matrix products, O(n³) each: L·R needs both factors as matrices |

Note: today's code runs the linear arm through the quadratic step with its seven new coefficients
at zero, so in this code both arms do the same work; a dedicated linear step is cheaper per step.

From the logs (held-out spectra, the eigenvalue level, step 1's objective). The trainer's "Residual
Error Mean" is the worst-direction residual max|1 − λP(λ)| (λP scaled to a maximum of 1), averaged
over the held-out spectra, at each run's median model:

| | Residual |
|---|---|
| Quadratic arm, 400 epochs, 26 seeds | 0.759 (0.745 to 0.778) |
| Linear arm, 1300 epochs, seeds 6000 and 7000 | 0.944, 0.952 |
| Chebyshev, same 10 products | 0.946 (0.941 to 0.952) |

So the gain is real but not in digits: on step 1's ill-conditioned spectra, 10 products bring the
worst-direction residual from about 0.95 to about 0.76. Sources: `job_summary/2026-10-30/step1_logs/`,
`job_summary/2026-11-02/t70_rate/`.

**Not measured yet:** time on dense matrices, and precision on dense matrices in finite precision.
The training evaluates the polynomial eigenvalue by eigenvalue, so it never sees the rounding of the
matrix products; repeated squaring up to degree 1024 may amplify it. This is the one place the
quadratic arm could lose precision, and nothing has looked at it.

## Part A, for Code: time (local, no trained model needed)

A new tool, e.g. `phase1_logm/tools/inference/time_recurrence.py`. Timing does not depend on the
coefficients' values, so random coefficients of a plausible size will do (with the normalisation on,
so nothing overflows). Measure, on the local CPU, for n = 256, 512, 1024, 2048 (4096 if quick), in
float64 and float32, the median of at least 5 repeats:
1. the quadratic recurrence, 10 steps (`apply_quadratic_dense`);
2. a minimal linear step, 10 steps: p₁ ← (γp₃ + ηp₂ + αp₁ + βA·p₁)/|c₄| and the same p₂, p₃ updates
   and normalisation, i.e. what a dedicated linear implementation would cost;
3. 10 bare matrix products (`A @ B`), the floor;
4. the linear recurrence applied to one vector (10 matrix-vector products), the shortcut the
   quadratic arm cannot take.
Report the times and the ratios (1)/(3), (2)/(3), (1)/(2), (2)/(4), with the machine (CPU, threads,
torch version). If GPU timings are wanted later, the same script runs on the cluster.

## Part B, for Code: precision on dense matrices (needs trained models)

Hypothesis, stated before measuring: in float64 the dense result agrees with the eigenvalue result to
about 1e-10 or better for both arms; in float32 the quadratic arm loses more than the linear arm,
because repeated squaring amplifies rounding.

1. Give Thomas one command to copy a few checkpoints from the cluster: the plateau models
   (`plateau_model.pth`) of 400-epoch quadratic seeds 8000, 8300 (the lowest median model) and 9900
   (the most collapse-prone of the failure-rate sample), and the models of the 1300-epoch runs
   (quadratic seed 7000, linear seeds 6000 and 7000; these ran before `plateau_model.pth` existed, so
   take the model file they have and say which). Ask him, then stop until the files are there.
2. A new tool, e.g. `phase1_logm/tools/inference/dense_precision.py`: test spectra from the trainer's
   generator (held-out style, about 20 per model, at the training sizes), A = QΛQᵀ with Q a random
   orthogonal matrix, built in float64. For each: the model's coefficients for that spectrum; P_eig =
   Q·diag(p(λ))·Qᵀ from the eigenvalue forward in float64; P from `apply_quadratic_dense` in float64
   and in float32. Report, per model and precision, the median and worst over matrices of
   ‖P − P_eig‖_F / ‖P_eig‖_F, and of the step 1 residual computed from the dense P (the eigenvalues of
   AP, scaled as the trainer does) against the eigenvalue-domain residual.
3. Report the result against the hypothesis.

If Part B is not done in time for the meeting, say so; the slide then says "not measured yet".

## Part C, for Records: one slide after "Reliability at 400 epochs"

Title: "What the quadratic transition costs at inference". Headline, provisional until Code reports:
"Same 10 matrix products as the linear arm, a far higher degree and a lower residual; it gives up the
matrix-vector shortcut, and its precision on dense matrices is still to measure."
- Content: the table above (steps, products, degree, apply to a vector), the residual row (0.76 against
  0.95 and Chebyshev's 0.946), and the time and dense-precision rows from Parts A and B when they
  arrive (otherwise "not measured yet").
- Notes:
  - the cost unit agreed on 27 October is the matrix-matrix product, so for the matrix logarithm,
    where the output is a matrix, the two arms cost the same; the vector shortcut matters only for
    f(A)b or a CG preconditioner (Phase 0's use);
  - the residual gain is real but not in digits (0.95 to 0.76 in the worst direction);
  - fewer steps for the same accuracy: not measured, it would take runs with fewer than 10 steps;
  - a caveat on step 1's comparison: Chebyshev solving a linear system uses matrix-vector products;
    the matrix-product method to compare with on step 1's objective would be the Newton–Schulz
    inverse iteration. For the logarithm, the baselines of T62 are matrix-product methods (inverse
    scaling and squaring with Newton–Schulz square roots).
- Worklist: add T71, "Inference cost of the quadratic transition" (to-do while Parts A and B run;
  close it with the numbers when Code reports). Next free afterwards: T72, Q16, F23, D118, A29.
