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
  - Chebyshev and the series are evaluated in float64. Their products count a Paterson-Stockmeyer evaluation, and a
    float32 Paterson-Stockmeyer of degree 100 or more may lose accuracy (not measured).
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

(Running.)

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

(Running after part 2.)
