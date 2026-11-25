# Step 2: a random-matrix training suite (Michael's and Shenghao's requests)

Task: `sessions/tasks/2026-11-24_rmt_suite.md` (head, 24 November evening, Thomas's go). Terminology: dataset matrices
(T94, held-out, validation family), isolated-top spectra, original-generator spectra.

## Item 1: the suite and its plots (`rmt_suite.py`; written before any run)

**Families** (n = 1000; eigenvalues of actual matrices where the family is defined by a matrix, otherwise built at the
eigenvalue level; parameters drawn per spectrum and recorded):
- **Marchenko-Pastur bulk:** W = XᵀX / m, X an m × n Gaussian matrix, aspect ratio γ = n / m uniform in [0.3, 0.999]
  (γ near 1 pushes λmin to the hard edge at 0). Actual eigenvalues.
- **Spiked:** a Marchenko-Pastur bulk (γ in [0.3, 0.95]) with its top k eigenvalues replaced by spikes, k log-uniform
  in [1, 10], each spike at the bulk edge times (1 + s), s log-uniform in [1, 100] (above the BBP threshold). Eigenvalue
  level.
- **Heavy-tailed (HTMP):** W = XᵀX / m with X's entries Student-t with ν degrees of freedom, the tail index ν uniform in
  [2.1, 10] (ν small = heavy tails), γ uniform in [0.3, 0.95]. Actual eigenvalues.
- **Low rank plus small noise:** r eigenvalues (r log-uniform in [5, 50]) log-uniform in [1e-2, 1] of the top, plus a
  Marchenko-Pastur noise bulk (γ in [0.3, 0.95]) scaled to η of the top, η log-uniform in [1e-6, 1e-3] (below the
  signal). Eigenvalue level.
- **Clustered:** c clusters (c in 2 to 6), centres log-uniform over 4 decades, relative widths log-uniform in [1e-3,
  5e-2], sizes from a flat Dirichlet. Eigenvalue level.
- **Polynomial decay:** λ_i = i^(−p), p uniform in [0.5, 3]. Eigenvalue level.

**κ** log-uniform in [1e2, 1e6] (a few in [10, 1e2] for the record), then λmax = 0.5. A ridge shift (λ + r) when the
spectrum's own κ exceeds the target, as for the dataset matrices; otherwise (a ridge can only lower κ) a power of the
normalized spectrum, (λ / λmax)^q, which keeps the shape on a log scale. Which way was used is recorded.

**Plots:** sorted λ / λmax, median and 10 to 90% band, one panel per family, at κ = 1e3 and 1e5, with the dataset
matrices (at the same κ) and the two current generators overlaid; the nine classifier inputs per family against the
dataset matrices; a coverage check (for each dataset matrix, its nearest neighbour in the standardized nine inputs
within each family, against that family's own nearest-neighbour distances).

**Head's hypothesis 1:** the dataset matrices fall inside the suite's coverage (likely spiked or low rank plus noise,
after the ridge).

**Code's:** S1. Marchenko-Pastur, clustered and light-tailed HTMP spectra do not cover the dataset matrices (no isolated
top); spiked and low rank plus noise do; polynomial decay covers the slowly decaying ones (Shampoo factors) partly.
S2. In the nine inputs, the isolated top (λ2..λ5 / λ1 from 0.004 to 0.6) is covered by spiked and low rank plus
noise, and a bulk at λmin (φ1 near 1) only by low rank plus noise.

## Item 1: results (24 November; `job_summary/2026-11-25/rmt_suite/`)

Files: `spectra.png` (each family at κ = 1e3 and 1e5, median and 10 to 90% band, with the dataset matrices and both
generators), `inputs.png` (nine inputs, 150 spectra per family, κ log-uniform in [1e2, 1e6], against the dataset
matrices), `coverage.md` / `.json`, `features.npz`. Dataset matrices: the 11 bases at the off-grid check's 12 κ values
(on and between rows), wherever a ridge applies.

| family | dataset matrices covered | median distance (threshold) | ridge share at κ = 1e3 | nearest built by ridge | key parameter: nearest (all) |
|---|---|---|---|---|---|
| Marchenko-Pastur bulk | 0% | 4.27 (0.87) | 21% | 0% | γ 0.333 (0.645) |
| spiked | 98% | 0.93 (1.47) | 76% | 61% | spikes 5.5 (3) |
| heavy-tailed (HTMP) | 60% | 1.10 (1.16) | 13% | 40% | tail index ν 2.56 (6) |
| low rank plus noise | 44% | 0.90 (0.75) | 100% | 95% | rank 7 (15.5) |
| clustered | 0% | 3.92 (0.51) | 31% | 44% | clusters 4 (4) |
| polynomial decay | 1% | 1.20 (0.36) | 81% | 66% | power 2.34 (1.73) |
| original-generator spectra | 0% | 4.31 (0.55) | | | |
| isolated-top spectra | 98% | 0.68 (1.49) | | | |

Distances are measured in the nine inputs, standardized over all groups. "Covered" uses each family's own 95th-percentile
nearest-neighbour spacing, so it favours spread-out families (spiked's threshold is 1.47, polynomial decay's 0.36). The
median distance is the column to compare. For reference, the isolated-top spectra, which were built to resemble the
dataset matrices, sit at 0.68.

1. **Close and far.** Close: low rank plus noise (0.90), spiked (0.93), HTMP (1.10), polynomial decay (1.20). Far:
   Marchenko-Pastur (4.27) and clustered (3.92), as far as the original-generator spectra (4.31). The nearest family is
   about 1.3 times farther from the dataset matrices than the isolated-top spectra are.
2. **What brings a family close is an isolated top above a bulk pressed against λmin.** The HTMP spectra nearest the
   dataset matrices have tail index ν = 2.56 (family median 6): only the heaviest tails detach eigenvalues from the bulk.
   The nearest spiked spectra carry 5.5 spikes (median 3); the nearest low rank plus noise spectra have rank 7
   (median 15.5).
3. **Spectra.** At κ = 1e3 the dataset matrices fall to λmin within the first 5% of the spectrum, as low rank plus noise
   does, while spiked keeps its Marchenko-Pastur bulk well above λmin. At κ = 1e5 the dataset matrices decay slowly over
   the whole spectrum: polynomial decay follows their median most closely, and low rank plus noise falls too fast.
4. **Inputs.** The dataset matrices' φ1 runs from 0.35 to 0.99; the 95th percentiles of spiked, low rank plus noise and
   polynomial decay reach 0.89 to 0.97. ln λ2/λ1 goes down to −4.2 in the dataset matrices, and only spiked reaches it
   (5th percentiles: low rank plus noise −1.1, polynomial decay −2.1). The bottom gaps (ln λ(n−1)/λn, ln λ(n−4)/λn) are
   near 0 in the dataset matrices, as in low rank plus noise and polynomial decay. The Marchenko-Pastur families keep their
   soft edge (0.03 to 0.3).
5. **Covered by no family:** cifar_rbf at κ = 3.02e5, cmlp_shampoo_R at κ = 1e3 and 3.02e5.
6. **κ method.** At κ = 1e3 the ridge suffices for every low rank plus noise spectrum and for 76 to 81% of spiked and
   polynomial decay, but only for 13 to 31% of Marchenko-Pastur, HTMP and clustered, whose own κ is lower; those get
   the power map. Among the nearest neighbours, 40% (HTMP) to 95% (low rank plus noise) were built by the ridge.

**Hypotheses.**
- **Head's 1 holds:** 98% of the dataset matrices lie within some family's coverage (spiked alone covers 98%). By
  distance, though, the suite is 1.3 times farther from them than the isolated-top spectra.
- **S1 holds for Marchenko-Pastur and clustered** (0%) and for light-tailed HTMP (only ν near 2.5 comes close). It holds
  for spiked (98%). It holds partly for low rank plus noise (44%, though as close as spiked by distance).
- **Polynomial decay is unresolved:** 1% by the relative criterion, but 1.20 by distance, and the closest median curve at
  κ = 1e5. Not checked per matrix against the Shampoo factors.
- **S2 is half wrong.** Deep isolated tops (λ2/λ1 below e^−1.1) are covered by spiked only, not by low rank plus noise.
  φ1 near 1 is reached by polynomial decay (0.97) more than by low rank plus noise (0.93); the top of the dataset range
  (0.97 to 0.99) is reached by no family.

**For item 2 (proposed, not run):**
- Split out of distribution on the tail index: train on ν ≥ 4 and test on ν < 4, then the reverse. Prediction: training
  on light tails transfers worse to the dataset matrices, since only ν near 2.5 comes close to them.
- The fitting cost is still to be estimated, before any fit.

**Note on item 1:** its coverage check used all the dataset matrices, including T94 and held-out. From here on (head,
24 November evening), only the validation family is used to judge coverage, and the parameter ranges are set by the
inputs' natural range.

## Item 2: design (written before any fit; head's adjustments of 24 November evening)

**Suite, version 2** (`rmt_suite.py`: `raw2`, `draw2`; check with `--v2`, output in `job_summary/2026-11-25/rmt_suite_v2/`):
- **κ through each family's own parameter; the ridge only lowers κ.**
  - Marchenko-Pastur: aspect ratio γ in [max(0.3, γ_κ), 1), where γ_κ = ((√κ − 1)/(√κ + 1))² is the γ whose limiting κ
    equals the target.
  - Spiked: the bulk's γ the same way, for κ / (1 + the strongest spike).
  - HTMP: the same γ rule (heavy tails only raise κ).
  - Clustered: the bottom cluster at 1/κ_own, with κ_own log-uniform in [κ, 100κ].
  - Low rank plus noise: the noise floor η is lowered when needed.
  - Polynomial decay: p is raised to ln κ / ln n when needed.
  - A draw whose own κ falls short is redrawn, up to 8 times (closer to square for the Marchenko-Pastur bulks). After
    that, the power map is applied, labelled; the counts are reported.
- **Ranges set to the inputs' natural range:**
  - spiked: k in [1, 20] spikes, strengths 0.1 to 1000 times the edge;
  - low rank plus noise: rank in [1, 100], signal values in [1e-4, 1], η in [1e-8, 1e-2];
  - clustered: 2 to 8 clusters, widths in [1e-3, 0.1];
  - polynomial decay: p in [0.5, 4];
  - HTMP: tail index ν log-uniform in [1.5, 10], covering very heavy (below 2), moderately heavy (2 to 4) and weakly
    heavy (above 4) tails, as in Martin and Mahoney. It is split at ν = 4 into two subfamilies, each with its own rows.
- **n is drawn from {500, 1000, 2000, 3000} for the classifier's spectra**, because φ1's ceiling depends on n. With one top
  eigenvalue, φ1 ≤ 1 − ln(1 + κ/n) / ln κ: at κ = 1e2 that is 0.96, 0.98, 0.989 and 0.993. The validation family
  reaches 0.993, at n = 3072. Rows and single-matrix fits stay at n = 1000, like the existing rows.
- **Sampling.** Marchenko-Pastur eigenvalues (the Marchenko-Pastur family, the spiked bulk, the noise bulk) are sampled
  exactly with Dumitriu and Edelman's bidiagonal model. It was checked against dense draws: the medians of λmax, the
  middle eigenvalue and λmin agree within 0.1 to 4% at n = 200 and 1000; it takes 0.19 s at n = 3000. HTMP uses dense
  matrices (3.9 s at n = 3000).
- **Coverage is judged on the validation family only.**

**Version 2 check** (`job_summary/2026-11-25/rmt_suite_v2/`: `spectra.png`, `inputs.png`, `coverage.md`; 240 spectra
per subfamily, κ log-uniform in [1e2, 1e6], n in {500, 1000, 2000, 3000}; distances measured on the validation family
only):

| group | power fallback | validation family: median distance | φ1 (1 to 99%) | ln λ2/λ1, 1st percentile |
|---|---|---|---|---|
| Marchenko-Pastur | 0 of 240 | 4.58 | 0.10 to 0.27 | −0.04 |
| spiked | 0 of 240 | 0.61 | 0.19 to 0.97 | −6.4 |
| HTMP, ν < 4 | 0 of 240 | 0.60 | 0.12 to 0.91 | −3.1 |
| HTMP, ν ≥ 4 | 0 of 240 | 4.44 | 0.10 to 0.27 | −0.22 |
| low rank plus noise | 1 of 240* | 0.66 | 0.36 to 0.98 | −9.6 |
| clustered | 0 of 240 | 3.44 | 0.02 to 0.52 | −0.07 |
| polynomial decay | 14 of 240* | 1.24 | 0.43 to 0.99 | −2.7 |
| original-generator spectra | | 4.59 | 0.07 to 0.26 | −0.08 |
| isolated-top spectra | | 0.55 | 0.24 to 0.95 | −6.1 |

\* The 15 starred cases are rounding artifacts, not real fallbacks. When the family's own parameter sets κ exactly, λmin
times κ comes out slightly above 1, and the power map then applies an exponent within rounding of 1. A tolerance was
added after this check.

- **Every family reaches κ = 1e2 to 1e6 through its own parameter.** The power map is never needed.
- **Three suite families now come about as close to the validation family as the isolated-top spectra** (0.55): spiked
  (0.61), HTMP ν < 4 (0.60) and low rank plus noise (0.66). In version 1, measured on all dataset matrices, the nearest
  family was 1.3 times farther than the isolated-top spectra.
- **The tail index now decides HTMP's distance:** ν < 4 is close to the validation family, ν ≥ 4 is as far as
  Marchenko-Pastur. In version 1 most HTMP spectra went through the power map, so their tops were partly the map's.
- **Deep isolated tops now appear in four families:** spiked, low rank plus noise, HTMP ν < 4 and polynomial decay.
- **φ1 reaches 0.98 to 0.99** in low rank plus noise and polynomial decay. The validation family's 0.993 sits at the n =
  3000 ceiling.

**Pool (one flat pool, `rmt_pool.py`), 901 candidates:**
- 7 subfamilies × 43 rows (log10 κ 2.0 to 6.2 by 0.1) = 301 rows. Each row is fitted on 128 spectra of its subfamily at
  that κ (n = 1000), on the mean log squared relative error in float64 (Adam, then batched L-BFGS, as for the table rows).
  It starts from whichever existing row (table, isolated-top, original-generator) is best on those spectra.
- 64 single-matrix fits per family (HTMP: 32 per side), 384 in all. Each starts from its family's nearest row: Adam 500,
  then L-BFGS 500, as in cases 1 and 2.
- The existing isolated-top and original-generator rows (86) and case 2's 128 single-matrix fits (head's adjustment 3).
- Chebyshev-PS at 10 products.

**Classifier spectra:**
- Per family (Marchenko-Pastur, spiked, HTMP half per side, low rank plus noise, clustered, polynomial decay,
  isolated-top, original-generator): 1024 training, 256 validation and 512 test spectra.
- κ log-uniform in [1e2, 1e6].
- The per-matrix oracle is fitted on 16 test spectra per family.

**Arms.** Every arm uses case 2's network and its three variants; each arm's variant is chosen on its own validation
spectra.
- **Everything:** the whole pool, training spectra from all 8 families.
- **Tail index:**
  - ν ≥ 4 only and ν < 4 only: the HTMP rows and fits of that side plus Chebyshev, trained on that side, tested on
    both sides;
  - everything but ν < 4, and everything but ν ≥ 4.
- **Mismatch:** one arm per family: its own rows and fits plus Chebyshev, trained on that family, tested on every
  family (an 8 × 8 table) and on the dataset matrices.
- **Dataset matrices** (dense float32, 12 κ, on and between rows), for the "everything" arm and the one-family arms.
  - References from `mainplot_12k.csv`: the selector table with nearest rows, the table, Chebyshev-PS at 10 products,
    the series, float32 eigh. Also case 2's classifier, and the pool's ceiling at the eigenvalues.
  - T94 and held-out are reported, never used for a choice.

**Cost (estimated 24 November, before any fit).**
- **Smoke run.** The pipeline ran end to end (`rmt_pool_smoke/`: 3 rows per subfamily, small sets, 5 steps) in 22 min.
- **Rows:** 301 rows at about 28 s each, the cost of the original-generator refit with the same fitter on 128 spectra,
  so about 2.3 h of GPU. On top of that, the HTMP spectra take 0.6 s each at n = 1000, about 55 min of CPU per side.
  That is about 4.5 h serially, so the rows go to the cluster as 4 jobs: HTMP ν < 4; HTMP ν ≥ 4; Marchenko-Pastur,
  spiked and low rank plus noise; clustered and polynomial decay. That is about 1 to 1.5 h of wall time.
- **Classifier spectra:** about 45 min of CPU, drawn locally while the rows run.
- **The rest, locally:** single-matrix fits, losses, 13 arms × 3 variants, evaluation: about 2 h once the rows are back.

**Hypotheses (before any fit).**
- **The head's 2 to 5,** as in the task file:
  - (2) in distribution, 0.6 to 0.9 of the own family's nearest row;
  - (3) the validation family between rows at most 0.9 of the hand-set selector;
  - (4) out of distribution on ν, 1.5 to 3 times worse in both directions;
  - (5) mismatch: at least 3 times worse on a very different family, within 1.3 times on a similar one.
- **R1.** On their own family's spectra, the suite rows beat the existing rows (table, isolated-top, original-generator)
  by at least 2 times at the median at κ ≥ 1e3 for Marchenko-Pastur, HTMP ν ≥ 4 and clustered (far from both
  generators), and by less than 1.3 times for spiked and low rank plus noise.
- **R2 (direction of the tail-index asymmetry).** Trained on ν ≥ 4 and tested on ν < 4 loses at least 1.5 times against
  in-distribution. Trained on ν < 4 and tested on ν ≥ 4 loses at most 1.3 times. Reason: the heavy side's bulk near
  ν = 4 already looks like the light side, but the light side never shows the heavy side's isolated tops.
- **R3.** In the "everything" arm, the validation family between rows is at most 1.0 of the hand-set selector, but not
  0.9. Reason: the suite adds no family closer to the dataset matrices than the isolated-top spectra (item 1:
  1.3 times farther).
