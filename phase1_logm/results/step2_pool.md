# Step 2: a pool of recurrences and a classifier over it (Oleg's approach)

Task: `sessions/tasks/2026-11-24_pool_classifier.md` (head, 24 November, Thomas's go after the 24 November meeting).
Terminology (Michael): the MNIST and CIFAR-10 covariance, kernel and Shampoo matrices (T94, held-out, validation family)
are **dataset matrices**; "realistic-shape" names only the generator's shapes.

## Step 1: granularity (how many recurrences the pool needs)

**Design (written before any run; `pool_granularity.py`).**
- Pools: rows of the chosen table (123 rows, 20 per decade) and, separately, the selector table's realistic-shape rows
  (refit from κ = 1e2 up). For an interval width w (one decade, a third, a tenth, a twentieth) over log10 κ in [0.1,
  6.2], each interval is served by the table's row nearest to its centre (a fitted row, not an interpolated one).
- Each matrix uses its interval's row, **no interpolation**. Reference: the full table with interpolation (the same
  table). Also: the same pool with linear interpolation in log κ between its rows (as `table_knots.py`).
- Matrices: fresh spectra of the training mix's two parts, separately (2,048 generator spectra and 2,048 realistic-shape
  spectra, κ log-uniform in [10^0.1, 10^6.2], λmax 0.5; float32 recurrence at the eigenvalues); the validation family
  (12, dense float32); T94 and held-out for the record. κ below 1e2 reported, not a priority.
- Report: median per-matrix error / full table, per κ band and width; the worst band.

**Head's hypotheses:** without interpolation, one row per decade loses at least 3 times; a tenth of a decade stays
within 1.3 times; a twentieth within 1.1 times. With interpolation, as found before (64 knots within 1.12 from κ = 1e2).

**Code's hypotheses:**
- P1. Without interpolation, from κ = 1e2 up: a decade 3 to 30 times the full table (median), a third 1.5 to 4, a tenth
  1.1 to 1.5, a twentieth 1.0 to 1.15 (a twentieth is the table's own rows: the loss is only nearest-row against
  interpolation, at most 1/40 decade away).
- P2. With interpolation: a decade 2 to 10, a third 1.2 to 2, a tenth 1.0 to 1.15, a twentieth 1.00.
- P3. The dataset matrices lose about as much as the training spectra (the loss is a property of how fast the optimal
  coefficients move with κ, not of the shape); the selector's realistic-shape rows follow the same pattern.

**Change before reading any result:** the intervals are centred on table rows (centres 0.1 + w i), so a twentieth is
exactly the table's rows and a tenth every other row. A first run centred them between rows, where ties sent two
intervals to one row and dropped others (an interpolated twentieth then differed from the full table, which is
impossible); that run is discarded.

### Results (24 November; `job_summary/2026-11-24/pool_granularity.md`)

Median error / full table (with interpolation), worst κ band from 1e2 up; "one row" = no interpolation:

| matrices | rows | a decade | a third | a tenth | a twentieth |
|---|---|---|---|---|---|
| generator spectra (2,048) | table | 2.26 | 1.08 | 0.99 | 1.00 |
| realistic-shape spectra (2,048) | table | 3.70 | 1.21 | 0.96 | 0.96 |
| generator spectra | realistic-shape rows | 1.96 | 1.07 | 1.00 | 1.02 |
| realistic-shape spectra | realistic-shape rows | 3.47 | 1.05 | 0.89 | 0.90 |
| validation family (12) | table / realistic-shape rows | 2.32 / 2.06 | 2.32 / 2.06 | 1.00 | 1.00 |
| T94 (25), held-out (13), record | table | 1.94, 1.94 | 1.94, 1.94 | 1.00 | 1.00 |

With interpolation between the pool's rows (worst band from 1e2): a decade 35 to 46,000; a third 2.7 to 32; a tenth
1.05 to 1.37; a twentieth 1.00 (the full table itself).

- **One row per tenth of a decade loses nothing on the training spectra** (0.89 to 1.00 of the full table in the worst
  band); on realistic-shape spectra the nearest row even beats the table's interpolation (0.44 to 0.89 per band from
  1e2, so interpolating coefficients between rows costs up to 2 times there). A third loses up to 1.21, a decade 2 to
  3.7.
- **Interpolating between sparse rows is far worse than taking one row** (a decade: 35 to 46,000 times): coefficient
  sets a third or a decade apart must not be averaged, as found before.
- **The dataset matrices are exactly at table rows** (κ = 1e2, 1e3, …, as built), so a tenth and a twentieth hold their
  own row (1.00) and do not test anything; the decade and third pools both serve them with a row 0.1 decade away, which
  costs 1.07 to 2.32 (validation family), 1.2 to 1.9 (T94, held-out). They are more sensitive to a κ mismatch than the
  training spectra (a row up to 0.17 decade away costs at most 1.21 there). Relevant to Q22.
- **Recommendation for the pool's spacing: one row per tenth of a decade, no interpolation** (62 rows over κ = 1.26 to
  1.6e6 per table; 124 with the selector's two tables). A twentieth gains nothing measurable over it.

**Hypotheses.** Head's: a decade loses at least 3 times: holds for realistic-shape spectra (3.47 to 3.70), fails for
generator spectra (1.96 to 2.26) and the dataset matrices (1.9 to 2.3); a tenth within 1.3: holds (0.89 to 1.00); a
twentieth within 1.1: holds; with interpolation as before: a tenth 1.05 to 1.37 (the 64 knots gave 1.12), the sparser
pools far worse. Code's P1 (a decade 3 to 30, a third 1.5 to 4, a tenth 1.1 to 1.5, a twentieth 1.0 to 1.15): the losses
are smaller than predicted at every width (refuted low), a twentieth holds. P2 (interpolated: a decade 2 to 10, a third
1.2 to 2): refuted, far worse; a tenth 1.0 to 1.15 holds for the generator spectra only (1.37 for realistic-shape). P3
(dataset matrices lose as much as the training spectra): refuted, they lose more for the same κ offset.

## Off-grid check on the dataset matrices (head's request after step 1; `offgrid_check.py`; written before any run)

Every table and selector result on the dataset matrices so far was at κ = 1e2, 1e3, …, which are table rows: the row at
its own κ, never interpolation. **Design:** the same dataset matrices (T94, held-out, validation family bases, same ridge
shift) rebuilt at κ = 10^(k + 0.22) and 10^(k + 0.48), k = 2 to 5, and at the on-grid 10^k for reference. The head
suggested +0.25 and +0.5, but those are table rows too (rows every 0.05 in log10 κ); +0.22 and +0.48 sit 0.02 from the
nearest row and 0.03 from the other. Methods, dense float32: the table with interpolation (as now) and with the nearest
row; the selector table likewise; a row fitted at that κ (128 mix spectra from the interpolated coefficients, the table
rows' fitting: Adam 600, batched L-BFGS 250), which isolates the cost of interpolation; Chebyshev-PS at 10 products;
float32 eigh.

**Head's hypotheses:** off-grid, the interpolated table is 1.2 to 2 times worse than on-grid; the nearest row is better
than interpolation; both still beat Chebyshev-PS by a wide margin.

**Code's:** O1. Off-grid, interpolated table / row fitted at that κ 1.1 to 1.5; nearest row / interpolated 0.8 to 1.2
(the nearest row is only 0.02 decade away). O2. Both beat Chebyshev-PS at 10 products by at least 10 times from κ = 1e3.
O3. Against float32 eigh, the same pattern as on-grid (ours better at 1e2 to 1e3, eigh better from 1e4).

### Results (24 November; `job_summary/2026-11-24/offgrid.md`)

Medians on T94 + held-out (8 matrices per κ; the validation family agrees). Off-grid κ = 10^(k + 0.22) and 10^(k + 0.48):

| κ | table, interpolated | table, nearest row | row fitted at that κ | selector, interpolated | selector, nearest rows | Chebyshev-PS (10) | float32 eigh |
|---|---|---|---|---|---|---|---|
| 1e2 (row) | 3.9e-6 | 3.9e-6 | | 3.9e-6 | 3.9e-6 | 5.2e-5 | 1.3e-5 |
| 166 | 1.1e-5 | 1.3e-5 | 3.7e-6 | 1.5e-5 | 7.2e-6 | 3.1e-4 | 1.9e-5 |
| 302 | 1.4e-5 | 9.6e-6 | 5.6e-6 | 2.6e-5 | 7.3e-6 | 1.6e-3 | 3.1e-5 |
| 1e3 (row) | 5.2e-5 | 5.2e-5 | | 4.1e-5 | 4.1e-5 | 1.4e-2 | 7.9e-5 |
| 1.66e3 | 1.1e-3 | 2.0e-4 | 2.5e-4 | 8.3e-4 | 1.2e-4 | 2.7e-2 | 1.2e-4 |
| 3.02e3 | 3.9e-4 | 3.8e-4 | 5.3e-4 | 2.7e-4 | 2.6e-4 | 4.9e-2 | 1.9e-4 |
| 1.66e4 to 3.02e5 | 3.7e-3 to 3.3e-2 | 3.9e-3 to 3.4e-2 | 3.0e-3 to 2.8e-2 | 3.2e-3 to 3.1e-2 | 2.5e-3 to 3.0e-2 | 0.13 to 0.24 | 6.3e-4 to 2.9e-3 |

Ratios over the off-grid matrices (median of per-matrix ratios; T94 + held-out / validation family):
- interpolated table / row fitted at that κ: 1.48 / 1.43 (2.8 and 2.7 in the 1e2 decade, 2.4 and 2.2 at 1e3, 1.2 to
  1.5 above); worst matrix 6.1 / 8.7. **The interpolation costs about 1.5 times at the median, 2 to 3 times at κ = 1e2
  to 1e4**, not the 13% measured on the κ grid of training spectra.
- table, nearest row / interpolated: 0.99 / 0.89; **selector, nearest rows / interpolated: 0.75 / 0.42** (0.3 to 0.7
  from 1e2 to 1e4). The selector's rows were refit one by one, so neighbouring rows are less alike and interpolating
  between them costs more; its nearest-row version is the best variant here.
- Chebyshev-PS at 10 products / interpolated table: 26 / 29 (45 in the 1e2 decade, 8 to 12 at 1e5).
- **Float32 eigh / interpolated table: 0.16 / 0.16.** Off-grid our methods beat float32 eigh only in the 1e2 to 3e2
  range (eigh 1.9 / 3.3 times worse there); from about 1.5e3 eigh is better (0.23 in the 1e3 decade, 0.06 to 0.12
  above). The on-grid statement "ours beats float32 eigh at κ = 1e2 and 1e3" holds at 1e3 only because those matrices
  sit on table rows; the selector with nearest rows is level with eigh at 1.66e3 (1.2e-4 both).
- Hypotheses: head's "interpolated 1.2 to 2 times worse off-grid" holds against a fitted row (1.4 to 1.5 median, 2.2 to
  2.8 at κ ≤ 1e4); "nearest row better than interpolation" holds for the selector (0.42 to 0.75), barely for the table
  (0.89 to 0.99); "both beat Chebyshev-PS widely" holds (26 to 29). Code's O1 (1.1 to 1.5; nearest / interpolated 0.8
  to 1.2) holds at the median, not below 1e4; O2 (at least 10 times better than Chebyshev-PS from 1e3) fails at 1e5
  (8.1); O3 (eigh pattern as on-grid) **refuted**: off-grid eigh is better from about 1.5e3.

**Head's decision (24 November):** the selector table with nearest rows (no interpolation) becomes the default variant.
The choice rests on training-side evidence (step 1: on realistic-shape training spectra the nearest row beat
interpolation, 0.44 to 0.89 per band from κ = 1e2) and is confirmed on the validation family (0.42); it is not a choice
made on T94 or held-out. Every comparison on dataset matrices now includes off-grid κ.

## Step 2, case 1: a classifier over a pool, one shape family (`pool_classifier.py`; written before any run)

**Design.**
- Shape family: the realistic-shape generator (`realistic_spectrum`), κ log-uniform in [1e2, 1e6], dimension 1000,
  λmax 0.5. Why: its spectra look like the dataset matrices (item 2's figure), so the case bears on the test matrices;
  case 2 adds the generator family.
- Pool (labelled): 43 group fits (the selector's realistic-shape rows at a tenth of a decade, log10 κ 2.0 to 6.2, the
  step 1 spacing); 128 per-matrix fits (the oracle from the table on 128 training spectra, the stage 3 pool's settings:
  Adam 500, batched L-BFGS 500); Chebyshev-PS at 10 products (degree 36 on the true interval).
- Spectra: training 4,096, validation 1,024 (for stopping), test 1,024, fresh seeds; losses L_ij of every candidate on
  every spectrum precomputed (float32 at the eigenvalues): log r + 0.3 max(0, log r)², r = squared error over s_1024's,
  both floored at the float32 floor n δ_f².
- Inputs (cheap, exact for now): log κ, φ1 (trace), φ2 (Frobenius norm), log λ_i / λ1 for i = 2 to 5, log λ_{n−1} /
  λ_n and log λ_{n−4} / λ_n. Network 9 → 128 → 128 → 172 (ReLU), last layer zero (uniform start).
- Objective: the expected regret Σ_j p_j min(L_ij − min_k L_ik, 10), the same minimizer per spectrum as Σ p_j L_ij but on
  one scale across κ (no temperature; argmax at inference). Adam, lr 1e-3, batches of 512, 300 epochs, the epoch with
  the lowest validation regret of the argmax kept. Collapse is watched as the number of distinct candidates chosen.
- Evaluation: test spectra; validation family, T94 and held-out on-grid and off-grid (κ = 10^(k + 0.22), 10^(k + 0.48));
  references: the table (interpolated), the selector's realistic-shape rows interpolated and nearest-row, nearest-row
  selection from the pool's group fits, Chebyshev-PS, the series, the per-matrix oracle (128 test spectra), and the
  pool's ceiling (best candidate per spectrum). Error of log A per κ band; reliability (worse than s_1024).

**Head's hypotheses (brief):** the classifier matches nearest-row selection from the same pool within 1.1 times and the
table within step 1's loss; per-matrix fits chosen for under 20% of held-out matrices, improving held-out error by under
10%; the pool's ceiling at least 2 times better than the classifier.

**Code's:** K1. Classifier / nearest-row selection 0.9 to 1.1 on test spectra; per-matrix fits chosen on 5 to 20% and
Chebyshev-PS on under 2%. K2. Pool ceiling / classifier 0.3 to 0.6 (a per-matrix fit from another spectrum sometimes
fits by chance, which a selector cannot know). K3. On the dataset matrices the classifier is within 1.2 times of the
selector's nearest rows, on-grid and off-grid.

### The classifier's inputs (exact list; cases 1 and 2 use the same, `pool_classifier.features`)

Nine numbers per matrix, computed from the eigenvalues λ1 ≥ … ≥ λn (exact for now; on a dense matrix the first three
need only λmax, λmin, the trace and the Frobenius norm, no product):
1. log10 κ, κ = λ1 / λn.
2. φ1 = −ln(mean_i λi / λ1) / max(ln κ, ln 1.2): the bulk's position (from the trace, tr(A) / (n λmax)).
3. φ2 = −ln(mean_i (λi / λ1)²) / (2 max(ln κ, ln 1.2)): the scale-free second moment (from ‖A‖_F² / (n λmax²)).
4. to 7. ln(λ2 / λ1), ln(λ3 / λ1), ln(λ4 / λ1), ln(λ5 / λ1): how isolated the top is.
8., 9. ln(λ_{n−1} / λn) and ln(λ_{n−4} / λn): the second and fifth smallest over the smallest.

Each input is standardized with the training spectra's mean and standard deviation (the same constants at evaluation).
Network: 9 → 128 → 128 → (pool size + 1) with ReLU, softmax over the candidates (Chebyshev-PS last), last layer
initialized to zero (uniform probabilities at the start); argmax at inference.

### First training: the classifier collapsed (recorded before the fix)

With the expected capped regret alone (uniform start, Adam 1e-3), validation argmax regret plateaued at 2.2 from epoch
25: the network chose among 6 per-matrix fits for every test spectrum and was 1.3 to 2.5 times worse than the nearest
group row (test spectra; the dataset matrices 1.4 to 3.6 times worse than the selector's nearest rows). The nearest-row
rule, a function of log κ alone that the network can represent, has validation regret 1.25. Why: on 70% of validation
spectra the single best candidate is some per-matrix fit, but which one is not predictable from cheap features, so the
regret pulls the probability mass onto a few per-matrix fits that are acceptable on average.

**Change (chosen on validation spectra only):** three training variants, the one with the lowest validation argmax
regret kept: the expected regret as before; with an entropy bonus τ H(p), τ from 1 to 0 over the first two thirds of
training; and cross-entropy to each spectrum's best candidate for the first third, then the expected regret.

### Case 1 results (24 November; `job_summary/2026-11-24/pool_case1/results.md`)

Validation argmax regret (chooses the variant; validation spectra only): expected regret 2.21, **entropy bonus 0.47
(kept)**, cross-entropy start 0.51; the nearest-row rule 1.25. On the 1,024 test spectra the classifier chose group fits
for 35%, per-matrix fits for 65%, Chebyshev-PS never; 62 distinct candidates.

Test spectra (realistic-shape generator), median relative error of log A:

| | 1e2 to 1e3 | 1e3 to 1e4 | 1e4 to 1e5 | 1e5 to 1e6 |
|---|---|---|---|---|
| classifier | 1.0e-5 | 2.5e-4 | 2.8e-3 | 1.4e-2 |
| nearest group row (same pool) | 1.8e-5 | 3.2e-4 | 4.6e-3 | 1.6e-2 |
| selector rows, nearest | 1.6e-5 | 3.3e-4 | 4.4e-3 | 1.6e-2 |
| table, interpolated | 3.4e-5 | 4.6e-4 | 6.7e-3 | 2.4e-2 |
| pool ceiling (best candidate per spectrum) | 8.4e-6 | 1.9e-4 | 2.2e-3 | 1.1e-2 |
| per-matrix oracle (128 test spectra) | 2.9e-6 | 5.4e-5 | 1.0e-3 | 5.8e-3 |
| Chebyshev-PS (10) | 1.6e-3 | 4.2e-2 | 0.17 | 0.31 |
| series (1024 terms) | 9.9e-3 | 0.14 | 0.29 | 0.42 |

- Classifier / nearest group row (median per-spectrum ratio): 0.61, 0.80, 0.73, 0.88; / selector rows nearest 0.73 to
  0.88; **pool ceiling / classifier 0.88 to 1.00**: the classifier nearly reaches the best candidate per spectrum, so the
  pool, not the selection, limits. Where it chose a per-matrix fit: 0.62 of the nearest group row.
- Reliability (worse than s_1024, floored): classifier 0%, nearest group row 0.10%, table 0.10%.
- **Dataset matrices** (dense float32; median of per-matrix ratios to the selector's nearest rows): T94 + held-out 0.62
  on-grid, 1.00 off-grid; validation family 1.02 on-grid, 1.15 off-grid. Per-matrix fits chosen on 86 of 126.
  Per κ (the head asked; pooled medians over κ say little), classifier / selector's nearest rows: T94 + held-out 0.60,
  0.36, 0.97 at κ = 1e2, 166, 302; 1.00, **2.34, 1.97** at 1e3, 1.66e3, 3.02e3; 0.34, 1.00, 0.94 at 1e4 to 3.02e4;
  0.53, 0.64, 0.73 at 1e5 to 3.02e5. Validation family 0.94, 0.34, 1.16; 1.04, 1.77, 1.14; **2.75, 2.07, 2.18**; 1.58,
  1.40, 1.46. So on the dataset matrices the classifier gains in some κ ranges and loses 1.4 to 2.8 times in others.
- **Reading:** within one shape family, a classifier on cheap features selects among fitted coefficient sets well:
  per-matrix fits of training spectra serve test spectra that resemble them, which the regression of the transfer
  diagnostic could not do (it averaged coefficient sets; here none are averaged). The gain is in distribution (test
  spectra 12 to 39% better than the best group-row rule) and does not clearly carry to the dataset matrices (0.62 to
  1.15), as before.
- Hypotheses: head's "matches nearest-row within 1.1" refuted (better, 0.61 to 0.88); "per-matrix fits chosen under 20%,
  improving held-out error under 10%" refuted (65%; 38% better where chosen); "pool ceiling at least 2 times better"
  refuted (0.88 to 1.00). Code's K1 refuted except Chebyshev-PS under 2% (0%); K2 refuted; K3 (within 1.2 of the
  selector's nearest rows on dataset matrices) holds (0.62 to 1.15).

## Step 2, case 2: two shape families against the hand-set selector (`pool_classifier2.py`; written before any run)

**Design:** as case 1, with spectra half from the generator and half from the realistic-shape generator (training 4,096,
validation 1,024, test 1,024; fresh seeds); pool: the selector's realistic-shape rows and generator rows at a tenth of a
decade (43 + 43 group fits), 64 + 64 per-matrix fits (oracle on training spectra of each family, from the selector's
rows), Chebyshev-PS at 10 products; the same inputs, network and three training variants, the variant chosen on
validation spectra. The reference is the hand-set selector (φ1 against the threshold θ(κ) fixed on training spectra),
with nearest rows (the default) and interpolated. Evaluation per family on test spectra; dataset matrices per κ, on-grid
and off-grid.

**Head's hypotheses:** the learned classifier is within 0.9 to 1.1 times of the hand-set selector on the validation
family; the pool's ceiling at least 2 times better than the classifier.

**Code's:** L1. On test spectra classifier / hand-set selector (nearest rows) 0.7 to 0.9 in each family, as in case 1;
the classifier never picks a candidate of the wrong family (φ1 separates them). L2. On the dataset matrices 0.9 to 1.3
per κ at the median, with κ ranges where it loses as in case 1. L3. Pool ceiling / classifier 0.85 to 1.0.

### Case 2 results (24 November; `job_summary/2026-11-24/pool_case2/results.md`)

Validation argmax regret: expected regret 1.94, entropy bonus 0.38, **cross-entropy start 0.35 (kept)**. 58 distinct
candidates on the test spectra; no Chebyshev-PS.

| test spectra, median error | generator 1e2 to 1e3 | 1e3 to 1e4 | 1e4 to 1e5 | 1e5 to 1e6 | realistic-shape 1e2 to 1e3 | 1e3 to 1e4 | 1e4 to 1e5 | 1e5 to 1e6 |
|---|---|---|---|---|---|---|---|---|
| classifier | 1.5e-5 | 3.1e-4 | 3.2e-3 | 2.4e-2 | 9.3e-6 | 2.7e-4 | 2.3e-3 | 1.4e-2 |
| hand-set selector, nearest rows | 2.6e-5 | 4.4e-4 | 4.6e-3 | 2.5e-2 | 1.5e-5 | 3.1e-4 | 3.7e-3 | 1.5e-2 |
| table, interpolated | 9.1e-5 | 7.8e-4 | 8.4e-3 | 4.0e-2 | 3.0e-5 | 5.4e-4 | 5.9e-3 | 2.5e-2 |
| pool ceiling | 1.4e-5 | 2.9e-4 | 3.2e-3 | 1.9e-2 | 5.2e-6 | 1.9e-4 | 1.9e-3 | 1.1e-2 |
| classifier / hand-set selector (per spectrum) | 0.60 | 0.74 | 0.74 | 0.84 | 0.66 | 0.86 | 0.66 | 1.00 |
| pool ceiling / classifier | 1.00 | 1.00 | 1.00 | 0.98 | 0.84 | 0.86 | 0.91 | 0.80 |

- Choices: generator spectra get per-matrix generator fits (96.5%); realistic-shape spectra get realistic-shape rows
  (33.6%), per-matrix realistic-shape fits (18.9%) and **per-matrix generator fits (47.3%)**: a fit made on a generator
  spectrum often serves a realistic-shape spectrum best.
- Reliability: classifier 0% worse than s_1024; hand-set selector 0.10%; table 0.20%.
- **Dataset matrices**, classifier / hand-set selector (median per-matrix ratio): T94 + held-out 0.65 on-grid, **0.73
  off-grid** (per κ 0.15 to 0.91 except 1.62 at 302, 1.06 at 1e3, 1.03 at 3.02e3); validation family 0.91 on-grid, 1.09
  off-grid (per κ 0.12 to 2.50, 2 or 3 matrices each). Choices there: per-matrix fits for 108 of 126 (64 generator, 44
  realistic-shape).
- **Reading:** with both families the learned classifier beats the hand-set selector on test spectra of both (0.60 to
  1.00) and nearly reaches its pool's ceiling (0.80 to 1.00), without being told the threshold; it uses fits across
  families. Unlike case 1, it also gains on T94 and held-out off-grid (0.73); the validation family is level (0.91,
  1.09). Two families in the pool give more useful candidates than one.
- Hypotheses: head's "within 0.9 to 1.1 of the hand-set selector on the validation family" holds in aggregate (0.91,
  1.09) but not per κ (0.12 to 2.50); "pool ceiling at least 2 times better" refuted (0.80 to 1.00). Code's L1 (0.7 to
  0.9 per family) roughly holds (0.60 to 1.00), "never the wrong family" refuted (47%); L2 (0.9 to 1.3 per κ on the
  dataset matrices) holds for the validation family, T94 + held-out better (0.65, 0.73); L3 (ceiling / classifier 0.85
  to 1.0) holds for generator spectra, realistic-shape at the edge (0.80 to 0.91).

## Main-plot data on 12 κ for the dataset matrices (head's request; `offgrid_mainplot.py`)

Terminology from here on (head, for the slides): **isolated-top spectra** (the former "realistic-shape generator"),
**original-generator spectra**, **dataset matrices** (T94, held-out, validation family).

All methods in one run on the dataset matrices at the 12 κ values (on-grid 1e2 to 1e5, which are table rows, and
off-grid 10^(k + 0.22), 10^(k + 0.48)), dense float32; per matrix `job_summary/2026-11-24/mainplot_12k.csv`, medians
`mainplot_12k.md`. WK and ISS use the norm-estimate scale seeded by the matrix's name, with the evaluations' own names
on-grid, so the on-grid values equal the earlier main plot's. Medians, T94 + held-out (8 matrices per κ):

| κ | grid | selector table, nearest rows | table, interpolated | WK | series (1024) | Chebyshev-PS (10) | ISS (10) | float32 eigh |
|---|---|---|---|---|---|---|---|---|
| 1e2 | on | 3.9e-6 | 3.9e-6 | 6.4e-5 | 2.0e-4 | 5.2e-5 | 5.8e-2 | 1.3e-5 |
| 166 | off | 7.2e-6 | 1.1e-5 | 9.9e-5 | 2.1e-3 | 3.1e-4 | 6.5e-2 | 1.9e-5 |
| 302 | off | 7.3e-6 | 1.4e-5 | 1.2e-4 | 1.2e-2 | 1.6e-3 | 0.15 | 3.1e-5 |
| 1e3 | on | 4.1e-5 | 5.2e-5 | 4.7e-4 | 7.2e-2 | 1.4e-2 | 0.31 | 7.9e-5 |
| 1.66e3 | off | 1.2e-4 | 1.1e-3 | 9.3e-4 | 0.11 | 2.7e-2 | 0.29 | 1.2e-4 |
| 3.02e3 | off | 2.6e-4 | 3.9e-4 | 2.9e-3 | 0.15 | 4.9e-2 | 0.39 | 1.9e-4 |
| 1e4 | on | 2.2e-3 | 2.5e-3 | 9.6e-3 | 0.23 | 0.11 | 0.42 | 4.4e-4 |
| 1.66e4 | off | 2.5e-3 | 3.7e-3 | 1.4e-2 | 0.26 | 0.13 | 0.46 | 6.3e-4 |
| 3.02e4 | off | 6.3e-3 | 7.4e-3 | 2.0e-2 | 0.29 | 0.16 | 0.47 | 9.3e-4 |
| 1e5 | on | 1.5e-2 | 1.7e-2 | 3.8e-2 | 0.33 | 0.21 | 0.47 | 1.7e-3 |
| 1.66e5 | off | 2.2e-2 | 2.4e-2 | 5.6e-2 | 0.34 | 0.22 | 0.48 | 2.2e-3 |
| 3.02e5 | off | 3.0e-2 | 3.3e-2 | 7.2e-2 | 0.35 | 0.24 | 0.51 | 2.9e-3 |

Reading: the selector table with nearest rows
beats float32 eigh from κ = 1e2 to 302 (on- and off-grid) and at 1e3 (a table row), is level at 1.66e3 and worse from
3.02e3 (1.4 to 10 times); it beats Chebyshev-PS at 10 products by 8 to 350 times at every κ; off-grid points continue the
on-grid trends.

## Error against coefficient precision (head's request, Michael's question; `coeff_precision.py`; written before any run)

**Design.** Coefficients: the selector table with nearest rows (the default) and the plain table at its nearest row (no
interpolation in either). Perturbation c → c (1 + ε z), z standard normal per coefficient, ε = 1e-5, 3e-5, 1e-4, 3e-4,
1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 20 draws per ε; error / unperturbed error, median and 90th percentile over spectra and
draws. Second panel: one step perturbed at a time (steps 1 to 10) at ε = 1e-3. Matrices: isolated-top and
original-generator test spectra (512 each, κ log-uniform in [1e2, 1e6], dimension 1000) per κ band, and the dataset
matrices at the 12 κ (on- and off-grid). All errors at the eigenvalues in float32: the sensitivity to coefficients is
the same as dense, and dense would need about 45,000 dense evaluations.

**Hypotheses (Code):** E1. Ratio about 1 up to ε = 3e-5; median 2 to 5 at ε = 1e-3 (the oracle check: 0.1% off costs 2
to 5 times); 10 to 100 at 1e-2; beyond, the recurrence starts to diverge (above 100). E2. At a fixed ε, low κ is more
sensitive (its error is smaller, so any perturbation dominates). E3. Early steps matter more: a perturbation at step 1
costs 3 to 10 times more than one at step 10 (errors grow through the following steps).

### Results (25 November; figure `job_summary/2026-11-24/coeff_precision.png`, tables `coeff_precision.md`)

Median (90th percentile) of error / unperturbed error, every coefficient perturbed, selector table with nearest rows:

| matrices | ε = 1e-5 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 |
|---|---|---|---|---|---|---|---|
| isolated-top spectra | 1.00 (1.6) | 1.2 (12) | 2.5 (38) | 9.8 (300) | 50 (2e6) | 480 | 7,700 |
| original-generator spectra | 1.00 (1.2) | 1.04 (6.3) | 1.3 (18) | 3.3 (65) | 14 (370) | 270 | 1.2e5 |
| dataset matrices, on table rows | 1.02 (4.9) | 1.7 (47) | 3.8 (130) | 18 (640) | 96 (5,200) | 770 | 5,500 |
| dataset matrices, between rows | 1.01 (2.7) | 1.3 (23) | 2.6 (80) | 11 (360) | 63 (2e5) | 470 | 6,600 |

The plain table behaves alike (ε = 1e-3: 2.9 to 15 at the median). Per κ band at ε = 1e-3 (selector table, median):
1e2 to 1e3: 52 to 372; 1e3 to 1e4: 5 to 41; 1e4 to 1e6: 1.6 to 5.6.

One step perturbed at a time (ε = 1e-3), median: step 1 1.00 to 1.03; **step 2 2.6 to 10.9**; steps 3 to 8 1.0 to 2.3;
steps 9 and 10 1.05 to 4.4, with the heaviest tails (90th percentile 36 to 317).

- **Reading:** to stay within 2 times of the table's error at the median, coefficients must be accurate to about 1e-4 to
  3e-4 (relative); at 1e-3 the error grows 3 to 18 times, at 1e-2 several hundred times, and from 3e-2 the recurrence
  diverges. The tails are heavier: at 1e-4 one matrix in ten already loses 6 to 47 times. Low κ is far more sensitive
  (its error is tiny, so any perturbation dominates): at 1e-3 the 1e2 to 1e3 band loses 52 to 372 times. This is why
  trained networks (whose coefficients are off by 0.1 to 1%) stay well above the table.
- Hypotheses: E1 "about 1 up to 3e-5" holds at the median (1.00 to 1.08), not in the tails (up to 15); "2 to 5 at 1e-3"
  holds for original-generator spectra only (3.3), isolated-top and dataset matrices lose more (10 to 18); "10 to 100 at
  1e-2" refuted (270 to 770); divergence beyond holds. E2 (low κ more sensitive) holds. E3 (early steps matter more,
  step 1 most) **refuted**: step 1 barely matters, step 2 is the most sensitive, and the last two steps have the
  heaviest tails.
