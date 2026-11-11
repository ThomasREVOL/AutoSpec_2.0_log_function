# Step 2 at fixed accuracy: products and time needed to reach a target (Oleg, meeting of 10 November)

Code (autospec-2-0-log-function-ab), 10 November; task `sessions/tasks/2026-11-10_fixed_accuracy.md`. Earlier comparisons
fixed the number of matrix products (10) and compared accuracy. Here the accuracy is fixed, and we count what each
method needs to reach it.

## Setup

- **Accuracy:** the relative Frobenius error ‖X − log A‖_F / ‖log A‖_F of the logarithm of the original matrix, after
  adding log(2 est) I back. It is evaluated at the eigenvalues: every method is a polynomial in A, and the dense route
  equals it (`step2_first_runs.md`, dense check).
- **Matrices:** the 10,240 spectra of dimension 1000 of `kappa_bands.py` (seed 20261110), by its κ bands, and the
  training-sizes set as a second table.
  - The generator normalises every spectrum to λmax = 1, so log A has eigenvalues in [log λmin, 0], with
    ‖log A‖_F / √n about 3.4 (median).
  - This error depends on that choice of unit: log(cA) = log A + (log c) I. It is the unit of the speed slide's
    matrices.
- **Targets:** 1e-1, 1e-2, 1e-3, 1e-4 and 1e-5.
- **Criterion per band:** at least half of the band's matrices reach the target (the median matrix). Over the whole set,
  also "all but 0.1%" (at least 99.9% reach it; Oleg, 3 November).
- **Products,** counted as in `step2_baselines.md` part A. A polynomial of degree d costs min(d − 1 by Horner,
  Paterson-Stockmeyer) products. With p products, the largest affordable degree is max over s of s (p − s + 2): 36 at
  10, 1024 at 62.
- **Methods:**
  - **ISS-NS:** the configurations selected in part A (variant (i), one per budget, 10 to 160 products, selection on the
    separate set). Here, the smallest budget that meets the target.
  - **The truncated series s_m,** where the products needed are those of the smallest m. Computed as its exact
    truncation error, the tail Σ_{i>m} b^i / i by Gauss-Laguerre quadrature, checked against direct sums.
  - **Chebyshev interpolation of log on the exact interval** (it uses the true λmin and λmax), with the products of the
    smallest degree.
  - **The least-squares polynomial at the true eigenvalues:** an **oracle**, since it needs the whole spectrum. It is
    computed on a subsample per band.
  - **The learned quadratic models** (`job_summary/2026-11-10/s2_first`, 4 seeds). Only one budget exists (10
    products), so per band we report their own error (the median) and whether it meets each target. Points at other
    budgets would need models with other step counts (decision 6); none are invented here.
  - **eigh:** the reference that meets every target. It is not a product method.
- **Arithmetic:**
  - the classical methods in float64, so their counts are those of the method, not of float32 rounding;
  - the learned models in float32, their training precision (float64 gives the same, dense check).
  - The products are searched on a ladder of budgets, so a count means "reached at this budget, not at the one before".

## Hypotheses (written before running)

**The head's** (task file):
- At the models' own accuracy (about 1e-4 below κ = 1e3, 1e-3 to 1e-2 above), ISS-NS needs about 50 products, as in part A.
- The series needs far more above κ = 1e3 (hundreds to thousands of terms).
- Chebyshev and least squares need fewer than ISS, but use the true extremes or the whole spectrum.
- Below κ = 1e2, targets of 1e-5 and beyond are reached by the classical methods at modest cost, and not by the models.

**Code's:**
1. **Learned models (10 products), by band median:**
   - 1e-1 is met in every band;
   - 1e-2 up to κ = 1e4, not above 3e4 (the dense check gave 1.4 to 5.4% there);
   - 1e-3 below κ = 1e3 only;
   - 1e-4 at best below κ = 1e2, borderline (the dense check gave 8e-5 to 4e-4 at κ 35 to 176);
   - 1e-5 nowhere;
   - all but 0.1%: only 1e-1.
2. **ISS-NS:** at the learned models' accuracy in each band, 45 to 55 products, as in part A. To 1e-5, 60 to 100 products
   in every band, since part A reached the float32 floor at 100.
3. **The series** grows with κ, roughly as 2√m with m about ln(1/target)/λmin:
   - about 10 to 30 products below κ = 1e2;
   - 100 to 300 from 1e3 to 1e4;
   - 300 to more than 1,000 above 3e4;
   - so above κ = 1e3 it is the most expensive by far.
4. **Chebyshev on the exact interval,** degree about (√κ / 2) ln(C / target):
   - 10 to 20 products below κ = 1e2;
   - 30 to 50 from 1e3 to 1e4;
   - 60 to 90 above 3e4 for the tight targets.
   So it needs fewer than ISS below 1e3 and about as many above, with the true extremes as its extra information.
5. **The least-squares oracle** needs 10 to 30% fewer products than Chebyshev, by exploiting where the eigenvalues
   cluster (most near λmax).
6. **Against the learned models at their own accuracy:** ISS about 5 times their products. Chebyshev about 2 to 5 times,
   least most at large κ.

## Results, part 1: products needed (10 November)

Tool: `phase1_logm/tools/step2/fixed_accuracy.py`; full tables in `job_summary/2026-11-10/step2_fixed_accuracy.md` (both
sets).
- **Checks:** the series quadrature agrees with direct sums to 1.2e-3 (relative, on the tail); the Chebyshev coefficients
  by FFT agree with the direct sum to 4e-14.
- **Ladder:** products 2 to 10 in steps of 1, then 12, 14, 16, 18, 20, 23, 26, 30, 35, 40, 45, 50, 55, 60, 70, 80, ...
  ISS-NS uses its budgets of part A (10, 15, 20, ...).
- **Least squares** is an oracle on 32 matrices per band.

**Table 1. Products each method needs to reach the learned models' own accuracy** (dimension 1000, 10,240 matrices;
the target is the learned models' median error in the band, the median over the 4 seeds; median matrix of the band):

| κ band | learned error at 10 products | ISS-NS | Chebyshev, true λmin and λmax | least squares (oracle) | series s_m |
|---|---|---|---|---|---|
| below 1e2 | 2.4e-4 | 35 | 7 | 8 | 40 |
| 1e2 to 3e2 | 3.3e-4 | 45 | 10 | 10 | 70 |
| 3e2 to 1e3 | 7.6e-4 | 50 | 14 | 12 | 120 |
| 1e3 to 1e4 | 5.4e-3 | 50 | 16 | 14 | 200 |
| 1e4 to 3e4 | 1.8e-2 | 50 | 16 | 14 | 250 |
| 3e4 to 1e5 | 3.2e-2 | 50 | 18 | 14 | 300 |
| above 1e5 (6 matrices) | 4.4e-2 | 50 | 18 | 14 | 400 |

The training-sizes set gives the same within one ladder step. The exceptions are above κ = 1e5 (759 matrices there,
learned error 5.9e-2: ISS-NS 55, Chebyshev 20, least squares 16) and the series at 1e2 to 3e2 and 3e4 to 1e5 (80 and 400).

**Table 2. Products needed for fixed targets** (dimension 1000, median matrix of the band; "> 160" means not reached by
ISS-NS's largest budget). Each cell gives ISS-NS / Chebyshev (true extremes) / series. The last column is whether the
learned models (10 products) meet the target, as their band median.

| κ band | 1e-2 | 1e-3 | 1e-4 | 1e-5 | learned at 10 products meets |
|---|---|---|---|---|---|
| below 1e2 | 25 / 4 / 20 | 35 / 6 / 30 | 40 / 8 / 40 | 45 / 9 / 50 | 1e-2, 1e-3 |
| 1e2 to 3e2 | 25 / 6 / 40 | 45 / 9 / 60 | 45 / 12 / 80 | 55 / 14 / 100 | 1e-2, 1e-3 |
| 3e2 to 1e3 | 30 / 8 / 70 | 50 / 12 / 120 | 60 / 16 / 140 | 70 / 18 / 200 | 1e-2, 1e-3 |
| 1e3 to 1e4 | 50 / 14 / 160 | 70 / 20 / 250 | 70 / 26 / 400 | 80 / 30 / 400 | 1e-2 |
| 1e4 to 3e4 | 50 / 18 / 400 | 80 / 30 / 600 | 80 / 35 / 800 | 100 / 45 / 1000 | none of these (1e-1 only) |
| 3e4 to 1e5 | 80 / 23 / 500 | 100 / 35 / 800 | 100 / 45 / 1250 | 100 / 55 / 1500 | none of these (1e-1 only) |
| all but 0.1% | 100 / 30 / 800 | 100 / 45 / 1500 | 100 / 55 / 2000 | > 160 / 70 / 2500 | 1e-1 only |

Every method reaches 1e-1 in every band: ISS-NS with 20 to 45 products, Chebyshev with 2 to 14, the series with 10 to 200,
and the learned models with 10. Least squares (the oracle) needs about the same as Chebyshev up to κ = 1e3. Above, it
needs 0 to 40% fewer products, mostly about 10%.

**The learned models' own errors** (relative Frobenius, median per band, the 4 seeds):

| κ band | relative error |
|---|---|
| below 1e2 | 2.0e-4 to 3.9e-4 |
| 1e2 to 3e2 | 2.7e-4 to 4.3e-4 |
| 3e2 to 1e3 | 5.1e-4 to 8.3e-4 |
| 1e3 to 1e4 | 4.1e-3 to 5.8e-3 |
| 1e4 to 3e4 | 1.6e-2 to 2.0e-2 |
| 3e4 to 1e5 | 2.6e-2 to 3.4e-2 |

The 99.9th percentile over all matrices is 3.9e-2 to 5.0e-2 at dimension 1000, and 8.8e-2 to 1.4e-1 on the training sizes
(their larger κ).

### Reading

- **At their own accuracy, the learned 10 products are worth 35 to 55 products of ISS-NS and 40 to 400 of the series.**
  Those methods are spectrum-agnostic.
- **Chebyshev, given the same information as the network** (the true λmin and λmax), needs 7 to 20 products for the same
  accuracy. So against it the learned recurrence is 1.2 to 2 times cheaper from κ = 3e2 up, level from 1e2 to 3e2, and
  more expensive below 1e2 (Chebyshev: 7).
- **The learned models meet 1e-3 only below κ = 1e3, 1e-2 up to 1e4, and 1e-1 above.** They meet no target of 1e-4 or
  tighter in any band. "All but 0.1%" holds only at 1e-1, and on the training sizes not even there. The classical methods
  reach 1e-5 at a cost: ISS-NS 45 to 100 products, Chebyshev 9 to 55.
- **Caveats:**
  - Chebyshev and the series are evaluated in float64, and their products count a Paterson-Stockmeyer evaluation. For
    Chebyshev, float32 was then measured on dense matrices: it needs the same products at the learned accuracy (section
    "Chebyshev by Paterson-Stockmeyer in float32" below). The series was not checked in float32.
  - The relative error is measured with λmax = 1, the generator's unit.

### The hypotheses

- **The head's: holds.**
  - ISS-NS at the models' accuracy: 35 to 55 products.
  - The series: 200 to 400 above κ = 1e3 at the models' accuracy, and up to 2,500 for 1e-5.
  - Chebyshev and least squares need fewer than ISS-NS.
  - Below κ = 1e2, 1e-5 is reached by Chebyshev with 9 products, ISS-NS with 45 and the series with 50, and not by the
    models.
- **Code's:**
  1. Learned targets: holds, except that 1e-4 is not met below κ = 1e2 either (2.0e-4 to 3.9e-4). "All but 0.1%" at 1e-1
     holds at dimension 1000 but fails on the training sizes.
  2. ISS-NS: holds. 35 to 55 products at the models' accuracy, and 45 to 100 for 1e-5 up to κ = 1e5; beyond 160 above
     1e5 on the training sizes.
  3. The series: holds roughly. 10 to 50 products below κ = 1e2, 55 to 400 from 1e3 to 1e4, and 140 to 1,500 from 3e4
     to 1e5.
  4. Chebyshev: **refuted, it needs fewer than predicted.**
     - Below κ = 1e2: 2 to 9 products, against a predicted 10 to 20.
     - From 1e3 to 1e4: 6 to 30, against a predicted 30 to 50.
     - It needs fewer than ISS-NS in every band, not only below 1e3.
  5. Least squares 10 to 30% below Chebyshev: holds only roughly above κ = 1e3 (0 to 40%, mostly about 10%); about equal
     below.
  6. **Refuted for Chebyshev:** it needs 0.7 to 2 times the learned products, not 2 to 5. ISS-NS needs 3.5 to 5.5 times,
     as predicted.

## Results, part 2: time to reach the learned model's accuracy

Tool: `phase1_logm/tools/step2/time_fixed_accuracy.py`. Tables: `job_summary/2026-11-10/step2_time_fixed_accuracy.md`
(CPU and GPU) and `step2_time_fixed_accuracy_gpu.md` (GPU rerun).

**Setup.**
- **Matrices:** those of `time_logm.py`, A = Q diag(λ) Q^T built from our generator, κ 1e3 to 1e4; at n = 4000 none of 64
  draws fell in that band, so that matrix has κ = 1.9e5.
- **Target:** the learned model's own relative error on that matrix (model q 8200).
- **Methods,** each at the smallest cost reaching the target on that matrix:
  - ISS-NS, with part A's configurations;
  - Chebyshev of log on the exact interval, with the true λmin and λmax (the network's information). It is evaluated by
    Paterson-Stockmeyer in the Chebyshev basis (`cheb_ps.py`), with its coefficients (FFT) and their decomposition inside
    the timing.
- **Protocol:** the median of 7 runs after a warm-up, with the methods in turn.

**GPU rows: a timing artifact, found and removed.** The first run interleaved the CPU and GPU cases. In each repeat the
learned GPU case came right after scipy's logm, and any GPU case timed right after logm is 4 to 13 times slower: at
n = 1000, the learned recurrence went from 36 to 258 ms and Chebyshev from 38 to 491 ms (scratch test). After a plain CPU
product there was no such effect. Two causes fit: MKL threads spinning after logm, and the GPU clocking down while logm
runs alone. The GPU rows below come from a rerun with the GPU cases only, and they reproduce `time_logm.py`'s learned
times of this morning (25, 34, 136 and 719 ms, against 26, 42, 137 and 656).

Time to reach the learned model's own error on the matrix. "Error" is the relative error against logm, in float64:

| n | κ | device, dtype | learned (10 products) | Chebyshev, true extremes | ISS-NS | eigh | logm |
|---|---|---|---|---|---|---|---|
| 500 | 5.7e3 | GPU, float32 | 25 ms (error 1.0e-2) | 16 ms, 15 products (7.4e-3) | 9.4 ms, 50 products (7.2e-3) | 29 ms (2.3e-4) | |
| 1000 | 1.1e3 | GPU, float32 | 34 ms (1.5e-3) | 27 ms, 13 products (1.4e-3) | 48 ms, 50 products (7.6e-4) | 36 ms (1.8e-5) | |
| 2000 | 5.2e3 | GPU, float32 | 136 ms (8.1e-3) | 129 ms, 15 products (5.9e-3) | 319 ms, 50 products (7.1e-3) | 157 ms (1.1e-4) | |
| 4000 | 1.9e5 | GPU, float32 | 0.72 s (6.5e-2) | 0.99 s, 18 products (6.3e-2) | 2.93 s, 60 products (3.7e-2) | 0.94 s (2.4e-3) | |
| 500 | 5.7e3 | CPU, float64 | 68 ms (1.0e-2) | 50 ms, 15 products (7.4e-3) | 104 ms, 50 products (7.2e-3) | 135 ms (6e-14) | 0.51 s |
| 1000 | 1.1e3 | CPU, float64 | 0.20 s (1.5e-3) | 0.18 s, 13 products (1.4e-3) | 0.59 s, 50 products (7.6e-4) | 0.51 s (3e-14) | 1.69 s |
| 2000 | 5.2e3 | CPU, float64 | 1.71 s (8.1e-3) | 1.78 s, 15 products (5.9e-3) | 5.51 s, 50 products (7.1e-3) | 2.49 s (4e-14) | 9.35 s |
| 4000 | 1.9e5 | CPU, float64 | 10.8 s (6.5e-2) | 19.6 s, 18 products (6.3e-2) | 46 s, 60 products (3.7e-2) | 11.2 s (1e-12) | 49.5 s |

**A target of 1e-3, which the learned model does not reach on any of these four matrices** (its errors are 1.0e-2,
1.5e-3, 8.1e-3 and 6.5e-2):

| n | learned | Chebyshev (GPU float32 / CPU float64) | ISS-NS (GPU float32 / CPU float64) |
|---|---|---|---|
| 500 | not reached | 21 products, 28 ms / 87 ms | 80 products, 9.5 ms / 157 ms |
| 1000 | not reached | 14 products, 33 ms / 0.21 s | 50 products, 49 ms / 0.61 s |
| 2000 | not reached | 21 products, 0.20 s / 2.15 s | 70 products, 0.53 s / 6.36 s |
| 4000 | not reached | 50 products, 3.7 s / 51.7 s | 100 products, 4.6 s / 109 s |

The CPU rows of the first run are not affected by the ordering. Across the two days the whole machine ran 1.5 to 2
times faster in this run than in `time_logm.py`'s (logm at n = 1000: 1.69 against 3.39 s), and the ratios within a run
agree.

### Reading (part 2)

- **ISS-NS takes 1.4 to 4.3 times the learned recurrence's time** at its accuracy, except at n = 500 on the GPU, where it
  is 2.7 times faster: the learned step's small operations dominate there.
- **Chebyshev with the true extremes is about as fast as the learned recurrence** at the same accuracy from n = 500 to
  2000. It is faster by 1.6, 1.25 and 1.05 times on the GPU and by 1.4, 1.1 and 0.96 times on the CPU, while needing 13
  to 15 products to their 10: a learned step costs more than a plain product. At n = 4000 (κ = 1.9e5, 18 products against
  10) the learned recurrence is faster, by 1.4 times on the GPU and 1.8 times on the CPU.
- **eigh is about as fast as the learned recurrence** on the GPU at every size (1.05 to 1.3 times slower), with an error of
  1.8e-5 to 2.4e-3 in float32, against the learned 1.5e-3 to 6.5e-2. On the CPU it is 1.04 to 2.5 times slower and exact.
- **For 1e-3, which the learned model does not reach,** Chebyshev needs 14 to 50 products and ISS-NS 50 to 100.

## Chebyshev by Paterson-Stockmeyer in float32 (head's item 2, 10 November)

Part 1's Chebyshev counts were computed in float64. Whether "1.2 to 2 times fewer products than Chebyshev" stands depends
on float32, the precision of the learned models and of the GPU timing.

**The evaluation** (`phase1_logm/tools/step2/cheb_ps.py`): Paterson-Stockmeyer in the Chebyshev basis.
- p = Σ_j a_j(x) T_j(T_s(x)) with deg a_j < s, from T_{js+l} = 2 T_l T_j(T_s) − T_{js−l};
- T_2..T_s(X) by the three-term recurrence (s − 1 products);
- Clenshaw in y = T_s with matrix coefficients (⌊d/s⌋ products, one fewer when s divides d);
- X = (2A − (λmin + λmax) I) / (λmax − λmin).
- It costs exactly the Paterson-Stockmeyer count. Checked on 5 degrees from 9 to 961: the products counted equal the
  formula, and it agrees with Clenshaw to 1e-14.
- Both recurrences run on [−1, 1], where |T_k| ≤ 1, so no coefficient grows geometrically as in a monomial
  Paterson-Stockmeyer.

**Hypothesis (Code, before the run).**
- A float32 product of 1000 × 1000 matrices of norm at most 1 has a relative error of about √n × 6e-8 ≈ 2e-6. With
  coefficient sums of about 10 and 15 to 30 products at the relevant degrees, the float32 floor of the relative error of
  log A should be about 1e-6 to 1e-5.
- The learned targets are 2e-4 or looser, so float32 should need the same products as float64 to reach them (within one
  product), and "1.2 to 2 times" stands.
- 1e-5 may be out of reach in float32 at large κ.

**The test:** dense_check's 14 matrices (n = 1000, 2 per κ band, random eigenvectors), every product count from 4 to 60,
dense in float32 and float64 against scipy logm; per matrix, the products needed for the learned model's own error on
that matrix (q 8200), and for 1e-3, 1e-4 and 1e-5.

**Result (table `job_summary/2026-11-10/step2_cheb_ps_float32.md`): the hypothesis holds; float32 costs nothing at the
learned accuracy, and "1.2 to 2 times" stands.**

Products to reach each target, two matrices per row. A single number means float32 and float64 need the same.

| κ of the two matrices | learned model's error on each | products to reach it | products for 1e-3 | for 1e-4 | for 1e-5 | best float32 error |
|---|---|---|---|---|---|---|
| 35, 61 | 2.8e-4, 4.0e-4 | 6, 7 | 6, 7 | 7, 8 | 8, 10 | 2.6e-7 to 2.8e-7 |
| 101, 176 | 3.4e-4, 4.6e-4 | 8, 10 | 7, 9 | 9, 11 | 11, 13 | 3.6e-7 to 7.2e-7 |
| 452, 757 | 4.1e-4, 3.6e-4 | 12, 14 | 11, 13 | 14, 16 | 17, 19 | 9.1e-7 to 1.4e-6 |
| 1.95e3, 5.76e3 | 1.1e-3, 5.1e-3 | 16, 17 | 16, 21 | 20, 27 | 24, 32 | 1.3e-6 to 3.9e-6 |
| 1.56e4, 1.95e4 | 1.6e-2, 1.5e-2 | 17, 17 | 27, 29 | 35, 36 | 43 / 41, 45 / 43 | 8.9e-6 to 9.0e-6 |
| 3.28e4, 8.61e4 | 2.8e-2, 4.1e-2 | 17, 18 | 33, 41 | 42 / 41, 53 / 52 | > 60 in float32 (float64: 49, > 60) | 3.2e-5 to 5.8e-5 |
| 1.02e5, 1.13e5 | 4.6e-2, 5.4e-2 | 18, 17 | 42, 44 / 43 | 55, 57 / 56 | > 60 in both | 6.4e-5 to 6.7e-5 |

(Where float32 and float64 differ, both are given as float32 / float64.)

- At the learned model's error and at 1e-3, float32 needs exactly the products float64 needs, on all 14 matrices. At 1e-4
  it needs at most 1 more.
- The float32 floor is 2.6e-7 to 6.7e-5. It rises with κ, faster than predicted at the top (predicted 1e-6 to 1e-5), so
  1e-5 is out of reach in float32 above κ = 3e4 within 60 products.
- These dense counts agree with part 1's eigenvalue counts: 7, 10, 14, 16, 16, 18 by band at the learned accuracy.

## Part 3: real matrices (Code, autospec-2-0-log-function-1f, 10 November; written before any run)

Oleg asked whether the speed comparison used real matrices. It did not: every matrix so far was built as A = Q diag(λ) Q^T
from our generator's spectra.

### Status: the matrices must be fetched by Thomas

The SuiteSparse file server refused downloads on 10 November (HTTP 403), from this machine and from Thomas's browser.
The alternative is NIST's Matrix Market (math.nist.gov/MatrixMarket), which has every matrix below except nasa2146, as
`.mtx.gz`. The tool reads `.mtx` or `.mtx.gz` from `job_summary/real_matrices/` (checked on a symmetric file storing
its lower triangle, in both forms), and simply runs on whichever matrices are there.

**The matrices to fetch.** All are symmetric positive definite, with n ≤ 4000, from SuiteSparse in Matrix Market format.
Download each from https://sparse.tamu.edu/<group>/<name> ("Matrix Market" button), and extract each `<name>.mtx` into
`job_summary/real_matrices/` (git ignores it). Their condition numbers are measured by the tool, not taken from the
site.

| group / name | n | kind |
|---|---|---|
| HB / gr_30_30 | 900 | 2D grid operator (a stencil on a 30 x 30 grid) |
| HB / nos5 | 468 | structural |
| HB / nos3 | 960 | structural (finite elements) |
| HB / bcsstk09 | 1083 | structural (stiffness) |
| HB / bcsstk10 | 1086 | structural (stiffness) |
| HB / bcsstk27 | 1224 | structural (stiffness) |
| HB / 685_bus | 685 | power network |
| HB / 1138_bus | 1138 | power network |
| Nasa / nasa2146 | 2146 | structural |
| HB / bcsstk21 | 3600 | structural (stiffness) |
| HB / bcsstk15 | 3948 | structural (stiffness) |

These cover the structural and network kinds of AutoSpec's real-world tests. I found no thermal or circuit matrix
that I know to be SPD and of size 4000 or less. If Thomas knows one, the tool takes any SPD `.mtx` file.

### Method (`phase1_logm/tools/step2/real_matrices.py`)

- **Units:** each matrix is divided by its largest eigenvalue (the generator's unit, λmax = 1), so the relative error is
  defined as for the built matrices.
- **The spectrum:** from eigh in float64. A = Q diag(λ) Q^T exactly, so every polynomial method's error is computed at
  the eigenvalues, as in part 1.
- **The learned models (4 seeds):** run on the dense matrix in float32, with A scaled by a simulated norm estimate and the
  true extremes as input (Q22). Their error is against scipy logm.
- **Products** each method needs to reach the learned models' error (median of the 4 seeds), and 1e-2, 1e-3 and 1e-4:
  ISS-NS (part A's configurations), Chebyshev on the exact interval, and the series.
- **Wall time**, at the learned accuracy: the learned model (q 8200), Chebyshev, ISS-NS, eigh and logm. This time the GPU
  cases are timed as their own group, and logm last in the CPU group, so the artifact of part 2 cannot recur.

### Hypotheses (before the run)

1. **Where κ is within the training range** (below about 1e5), the learned models' relative error is within a factor of
   3 of that of a built matrix of the same κ: the polynomial depends only on the 10 extreme eigenvalues.
   - It may come out better or worse, because real interiors are distributed differently from the generator's, which
     puts most eigenvalues near λmax, and the error is a sum over all of them.
2. **Many real matrices have κ far above the training range** (1e6 and beyond: the stiffness matrices, the power
   networks). There the models extrapolate:
   - the error is large (several percent to above 10%);
   - some seeds diverge, as seed 8000 did on spectra mapped to κ = 1e6;
   - these matrices are reported as they are, not filtered out.
3. **The classical counts follow κ, as in part 1.** At the learned error, Chebyshev with the true extremes needs 7 to 20
   products wherever κ ≤ 1e5. Beyond 1e5 it needs more, still well under ISS-NS, which needs 50 to 100 or more.
4. **Wall time:** as in part 2. Chebyshev is about as fast as the learned recurrence up to n = 2000, and eigh stays
   competitive at these sizes.

### Smoke test (stand-ins, NOT real matrices)

Two 5-point Laplacians, on 30 x 30 and 60 x 60 grids, built locally only to check the tool
(`job_summary/2026-11-10/step2_real_matrices_standin.md`). The tool runs end to end. The dense route equals the eigenvalue
route for the learned models, and logm agrees with eigh to 5e-14.

| stand-in | n | κ | learned error (4 seeds) | products to reach it: ISS-NS / Chebyshev / series | GPU float32: learned / Chebyshev / ISS-NS / eigh | CPU float64: learned / Chebyshev / ISS-NS / eigh / logm |
|---|---|---|---|---|---|---|
| Laplacian 30 x 30 | 900 | 389 | 1.9e-3 to 2.9e-3 | 30 / 9 / 80 | 37 / 14 / 18 / 30 ms | 0.28 / 0.15 / 0.37 / 0.78 / 3.3 s |
| Laplacian 60 x 60 | 3600 | 1.5e3 | 3.0e-3 to 4.1e-3 | 50 / 11 / 120 | 0.53 / 0.37 / 1.69 / 0.69 s | 8.8 / 8.0 / 33 / 10.6 / 51 s |

A first hint for hypothesis 1, not a test of it: at κ = 389 the learned error is 2.5 to 5 times that of built matrices of
the same band (median 5.1e-4 to 8.3e-4). A grid Laplacian has many more eigenvalues near λmin than the generator's
spectra, and the error is a sum over all of them. The real matrices will tell whether this holds beyond grids.

### Results (run by Thomas, finished 10 November 23:40; written by Code, autospec-2-0-log-function-5d, 11 November)

Table: `job_summary/2026-11-10/step2_real_matrices.md`.

**Matrices.** 8 of the 11 were fetched, from NIST's Matrix Market. gr_30_30, bcsstk27 and nasa2146 were not. κ is
measured by the tool:

| matrix | n | kind | κ |
|---|---|---|---|
| nos5 | 468 | structural | 1.1e4 |
| 685_bus | 685 | power network | 4.2e5 |
| nos3 | 960 | structural | 3.8e4 |
| bcsstk09 | 1083 | stiffness | 9.5e3 |
| bcsstk10 | 1086 | stiffness | 5.2e5 |
| 1138_bus | 1138 | power network | 8.6e6 |
| bcsstk21 | 3600 | stiffness | 1.8e7 |
| bcsstk15 | 3948 | stiffness | 6.5e9 |

Three of the 8 lie above κ = 1e6. scipy's logm agrees with eigh to 2e-14 to 2e-12 on every matrix except bcsstk15
(8e-10). The learned models' dense route equals their eigenvalue route on every matrix, so the inference path works on
real matrices.

**The learned models' relative error** (seeds 8000, 8100, 8200, 8300), against built matrices of about the same κ.
"Built" is the band median from part 1, or the training-sizes set above 1e5.

| matrix | κ | learned, 4 seeds | built, same κ | ratio |
|---|---|---|---|---|
| bcsstk09 | 9.5e3 | 1.3e-2, 1.1e-2, 6.3e-3, 1.6e-2 | 5.4e-3 (1e3 to 1e4), 1.8e-2 (1e4 to 3e4) | about 1 to 2 |
| nos5 | 1.1e4 | 1.2e-2, 9.9e-3, 1.0e-2, 1.3e-2 | 1.6e-2 to 2.0e-2 (1e4 to 3e4) | 0.5 to 0.8 |
| nos3 | 3.8e4 | 3.7e-2, 3.8e-2, 4.7e-2, 7.1e-2 | 2.6e-2 to 3.4e-2 (3e4 to 1e5) | 1.1 to 2.7 |
| bcsstk10 | 5.2e5 | 6.2e-2, 5.7e-2, 5.5e-2, 6.6e-2 | 4.9e-2 to 6.1e-2 (above 1e5) | about 1 |
| 685_bus | 4.2e5 | 9.1e-2, 8.4e-2, 5.6e-2, **3.7** | 4.9e-2 to 6.1e-2 (above 1e5) | 1 to 1.5, one seed diverged |
| 1138_bus | 8.6e6 | 0.54, 0.18, 0.28, **2.8** | (beyond training) | |
| bcsstk21 | 1.8e7 | **2.1, 320, 2.2, 160** | (beyond training) | |
| bcsstk15 | 6.5e9 | **8e38, 5e53, 1e8, 9e16** | (beyond training) | |

A relative error above 1 is worse than returning zero.

**685_bus sits on an edge.** Rerun on its own (scratch), its simulated norm-estimate factor u changed, because the tool
draws u from a generator seeded by the matrix's position in the folder. Seed 8100 then diverged too (49, against
8.4e-2), and 8300 stayed diverged (4.1); 8000 and 8200 gave 8.0e-2 and 6.5e-2. At κ = 4e5 and n = 685, a size and κ
pair that training rarely shows, whether a model diverges depends on the norm estimate's random factor.

**Products to reach a target** (ISS-NS / Chebyshev with the true extremes / series):

| matrix | κ | at the learned error (median of seeds) | 1e-2 | 1e-3 | 1e-4 |
|---|---|---|---|---|---|
| bcsstk09 | 9.5e3 | 1.2e-2: 35 / 12 / 120 | 40 / 13 / 120 | 55 / 21 / 300 | 80 / 28 / 400 |
| nos5 | 1.1e4 | 1.1e-2: 50 / 16 / 200 | 50 / 16 / 200 | 80 / 24 / 400 | 80 / 31 / 500 |
| nos3 | 3.8e4 | 4.2e-2: 35 / 11 / 120 | 50 / 20 / 400 | 80 / 32 / 800 | 100 / 42 / 1000 |
| 685_bus | 4.2e5 | 8.8e-2: 35 / 9 / 90 | 70 / 28 / 800 | > 160 / 52 / 2500 | > 160 / 71 / 4000 |
| bcsstk10 | 5.2e5 | 6.0e-2: 45 / 17 / 250 | 100 / 37 / 1000 | > 160 / 59 / 2500 | > 160 / 79 / 3000 |
| 1138_bus | 8.6e6 | 0.41: 15 / 3 / 20 | > 160 / 48 / 2500 | > 160 / 103 / 1e4 | > 160 / 145 / > 1e4 |
| bcsstk21 | 1.8e7 | 79: 10 / 2 / 2 | > 160 / 53 / 2500 | > 160 / 115 / 1e4 | > 160 / 167 / > 1e4 |
| bcsstk15 | 6.5e9 | 4e38: 10 / 2 / 2 | > 160 / 300 / > 1e4 | all > 160 / > 300 / > 1e4 | |

**Wall time** (GPU float32, the timed model q 8200, at the seeds' median error):

| matrix | n | learned | Chebyshev | ISS-NS | eigh (torch) |
|---|---|---|---|---|---|
| nos5 | 468 | 24.4 ms (1.0e-2) | 14.6 ms (9.2e-3) | 8.6 ms (3.9e-3) | 20.9 ms (1.3e-4) |
| nos3 | 960 | 29.5 ms (4.7e-2) | 17.3 ms (3.8e-2) | 21.9 ms (4.0e-2) | 31.5 ms (2.6e-5) |
| bcsstk09 | 1083 | 45.2 ms (6.3e-3) | 34.1 ms (1.1e-2) | 31.4 ms (1.1e-2) | 46 ms (5.9e-6) |
| bcsstk10 | 1086 | 39.2 ms (5.5e-2) | 42.8 ms (5.8e-2) | 46.3 ms (5.5e-2) | 41.8 ms (3.4e-3) |

The relative error against logm is in brackets. The CPU float64 rows are in the table file and keep the same order
within each matrix.

### Reading and hypotheses (part 3)

1. **Hypothesis 1 holds** (within a factor of 3 of built matrices where κ is within the training range).
   - The ratios are 0.5 to 2.7. nos5 is better than built matrices of its band, nos3 up to 2.7 times worse. bcsstk10
     (5.2e5) matches the training-sizes set above 1e5.
   - So on these structural spectra the models generalise as far as κ goes. The grid stand-in's 2.5 to 5 times was not
     reproduced by real matrices.
2. **Hypothesis 2 holds, more sharply than predicted.**
   - Above κ ≈ 1e6 every model fails: 18% or more on 1138_bus, and divergence (error above 1) on bcsstk21 and bcsstk15.
   - At 4 to 5e5 the models are on an edge. bcsstk10 is fine. On 685_bus one seed diverges, two with another draw of the
     norm estimate.
   - Even 2 products of Chebyshev (error 0.49 to 0.52) do better on bcsstk21 and bcsstk15.
3. **Hypothesis 3 holds.**
   - At the learned error where κ ≤ 1e5, Chebyshev with the true extremes needs 11 to 16 products, ISS-NS 35 to 50 and
     the series 120 to 200.
   - For 1e-2, Chebyshev needs 13 to 53 up to κ = 2e7 and 300 at 6.5e9. ISS-NS needs 40 to 100, and more than 160 from
     κ = 1e6.
4. **Hypothesis 4 holds where measured.**
   - On the GPU Chebyshev is faster than the learned recurrence on nos5, nos3 and bcsstk09 (1.3 to 1.7 times), and
     about level on bcsstk10 (the learned 1.1 times faster).
   - eigh is as fast as the learned recurrence on these sizes (21 to 46 ms) and 16 to 1800 times more accurate.

**Caveats.**
- **Target and timed model differ.** The target is the median of the 4 seeds, and the timed model is 8200. On bcsstk09,
  8200 (6.3e-3) is more accurate than the target (1.2e-2), so the Chebyshev and ISS-NS rows there are at a looser
  accuracy than 8200's.
- **685_bus's timing rows are not used.** Rerun on their own, the learned recurrence takes 18 ms on the GPU and 93 ms on
  the CPU, against 64 ms and 306 ms in the full run. In this tool each matrix's GPU group follows the previous matrix's
  CPU group, which ends with logm. The warm-up absorbs that for most matrices, but apparently not for this one. The
  other rows agree with nos3's rerun within 15% on the GPU.
- **torch's float32 eigh returns NaN on bcsstk15** (κ 6.5e9). numpy's float64 eigh is fine (8.7e-10).
- **The tool's norm-estimate draw depends on the matrix's position** in the folder. Seeding it by the matrix's name, and
  running one matrix per process for the timing, would remove both issues. These are edits to an existing file, to be
  given to Thomas after the pending one is applied.

**Reading.**
- On real structural and network matrices the learned models generalise within their κ range, and fail beyond about
  κ = 1e6, which 3 of these 8 matrices exceed.
- Chebyshev with the same spectral information is as fast or faster, and never diverges.
- So training on high κ at every size (decision 1's step 4; Thomas's reply to Oleg, 9 November) is a prerequisite for
  real use.
