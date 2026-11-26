# Step 2: the learned selector on estimated inputs, then its timing

Task: `sessions/tasks/2026-11-25_estimated_inputs_timing.md` (head, 25 November, Thomas's go). Starting point: the
"everything" arm of `step2_rmt.md`, item 2 (900 candidates plus Chebyshev-PS, nine exact inputs, 128-128 network,
variants regret, entropy and cross-entropy start chosen on training-side validation). Tool
`phase1_logm/tools/step2/estimated_inputs.py` (new; imports `rmt_pool.py` and `pool_classifier.py` without changing
them). Outputs `job_summary/2026-11-25/estimated/`. Order: step 1, step 3, step 2, step 4.

Statistic: unless marked "ratio of medians", ratios are medians over matrices of per-matrix ratios.

## Design (written before any run)

**Step 1: which inputs matter** (exact inputs; `rmt_pool/data.pt`, no new losses).
- Inputs, numbered as in `PC.features`: 0 log10 κ; 1 φ1; 2 φ2; 3 to 6 ln λk/λ1, k = 2 to 5 (top ratios); 7 and 8
  ln λ(n−1)/λn and ln λ(n−4)/λn (smallest-eigenvalue ratios).
- Subsets: A all nine; B without 7, 8; C without 3 to 6; D 0, 1, 2 only. Plus A with a second seed, to show how much two
  trainings of the same arm differ (the noise against which 1.05 is judged).
- Each subset: the "everything" arm retrained (same pool, network, epochs, three variants, the variant and the epoch
  chosen on training-side validation regret).
- Measure on training-side validation spectra (`val`, 2048 spectra, 9 subfamilies): per subfamily the median relative
  error of log A of the chosen candidate, as a ratio of medians to A.
- **Rule (stated now):** keep the smallest subset whose geometric mean over the 9 subfamilies of that ratio is at most
  1.05. Fewer inputs win a tie.
- Also reported, not used for the choice: the validation family (dense float32, on and between rows), median ratio to A.

**Step 3: a safety rule for the pool** (training spectra only, `train`, 8192 spectra).
- **Rule:** a candidate is unsafe if its relative error of log A exceeds 1 on any training spectrum, or if it is worse
  than the 1024-term series on more than 1% of the training spectra of any subfamily. Chebyshev-PS is judged by the
  same rule.
- Report: removed candidates by group (family × row or single fit); the "everything" arm retrained on the safe pool with
  step 1's subset; its cost in distribution (test spectra per subfamily, ratio of medians to the unsafe pool with the
  same subset) and on the validation family (on and between rows). From here on the pool is the safe pool.

**Step 3, rule 2 (written after rule 1 failed, before running rule 2).** Rule 1 removed 816 of 900 candidates and cost
15 to 93 times in distribution: it judged each candidate on training spectra at every κ, where a row fitted for one κ
is far from the series. Rule 2 judges each candidate only where the selector can pick it.
- **Own κ:** rows their row κ; single fits the κ of the training spectrum they were fitted on (case 2's from its seeded
  κ draw); Chebyshev-PS everywhere.
- **Window W:** the 99th percentile of |log10 κ of the spectrum − log10 own κ of the picked candidate| for the full-pool
  arm (step 1's subset) on training-side validation spectra, rounded up to 0.1.
- **Unsafe** if, on the training spectra within W decades of its own κ: the relative error exceeds 1 on any of them, or
  it is worse than the series on more than 1% of a subfamily's (subfamilies with at least 20 spectra in the window).
- Retraining and report as for rule 1.

**Step 2: estimated inputs, two arms at the same probe budget.**
- **Lanczos (one function for training and inference):** k steps, float32, full reorthogonalization (two passes, as in
  `deck_timing_real.lanczos_extremes`), Gaussian start vector, Ritz values and weights (squared first components of the
  Ritz vectors) from the float64 eigendecomposition of the k × k tridiagonal matrix. Diagonal spectra: matvec λ ⊙ q.
  Dense matrices: A q.
- **Start vectors:** training spectra 4 fresh start vectors each (4 × 8192 rows, losses repeated); validation and test
  spectra one, from fixed seeds; dense matrices one, fixed seed.
- **Arm E (engineered):** step 1's inputs from the Ritz values: κ = θ1/θk, φ1 = −ln(tr A / (n θ1)) / ln κ,
  φ2 = −ln(‖A‖F² / (n θ1²)) / (2 ln κ) (trace and Frobenius norm exact), top ratios ln θ(i+1)/θ1, bottom ratios
  ln θ(k−1)/θk and ln θ(k−4)/θk.
- **Arm L (learned embedding):** the network reads ln θi/θ1 (i = 2 to k), the k weights, φ1 and φ2 (with the estimated
  κ): 2k + 1 inputs. Same network, losses and variants.
- k = 8, 16, 30, 50. Reference: exact inputs, step 3's arm.
- **Losses** are not recomputed for training (they depend on the coefficients and the true spectrum). At evaluation
  the input to the recurrence is rescaled by the estimated λmax (θ1), so the error of the chosen candidate is computed
  on λ · 0.5/θ1 (spectra) or with the matrix scaled by 0.5/θ1 (dense).
- **Evaluation:**
  - test spectra per subfamily;
  - the dataset matrices (dense float32, Lanczos on the matrix), on and between rows, median error per κ;
  - reliability (worse than the series);
  - the estimate's accuracy per κ (λmin estimate over λmin, λmax estimate over λmax);
  - lines: the main plot's (from `mainplot_12k.csv`) plus the exact-input classifier.
- **Rule for step 4 (head's):** the arm and the smallest k with a median error within 1.2 times of exact inputs at every
  κ of the validation family (ratio of medians per κ). If no k gets there, the best one, said so.

**Head's adjustments (25 November, after steps 1 and 3; before step 2's results).**
1. The reference for the 1.2 rule is all nine exact inputs, retrained on the safe pool (as item 2's arm); D with exact
   inputs is reported as a second line. Ties at the smallest passing k: the lower geometric mean over κ of the ratio.
2. The window under estimated inputs: for the chosen arm and k, the pick distance against the true κ on training-side
   validation spectra. If its 99th percentile exceeds 0.5, rule 2 is rerun with that W, the chosen arm retrained, and
   the changes reported, before step 4. Worst error and count worse than the series on the dataset matrices for every
   arm and k.

**Step 4: timing** (written after step 2): a new script modelled on `deck_timing_real.py`, a new sbatch, commands for
Thomas.

## Hypotheses (before any run)

**The head's:**
1. Step 1: dropping the two smallest-eigenvalue ratios costs under 10%; dropping the top ratios costs more, mostly on
   spiked and isolated-top spectra.
2. Step 3: the rule removes most polynomial-decay single fits and costs under 5% in distribution and on the validation
   family.
3. Step 2, arm E at 30 steps: within 1.5 times of exact inputs up to κ = 1e3, 1.5 to 3 times worse from 1e4.
4. Step 2, arm L: at or below arm E at every k, the gap largest at small k; arm L at 16 steps matches arm E at 30.
5. Step 4: network and lookup under 1 ms; the learned selector within 10% of the selector table's time with the same
   Lanczos; at the chosen k faster than float32 eigh from n = 2000 (by less than 1.35 times if k > 30).

**Mine:**
- **E1 (step 1).** B (no smallest-eigenvalue ratios) meets the 1.05 rule and is kept. C and D do not (above 1.1, worst
  on spiked, isolated-top and low rank plus noise). The two seeds of A differ by under 3% (geometric mean).
- **E2 (step 3).** The rule removes 150 to 350 of the 900 candidates: most polynomial-decay and clustered candidates,
  and part of the Marchenko-Pastur single fits. It costs under 5% in distribution. On the validation family it changes
  the median by under 10% either way, with no matrix worse than the series.
- **E3 (step 2, accuracy of the estimate).** λmax is estimated within 1e-3 relative at k ≥ 16 on every matrix, so the
  rescaling adds no error. λmin is overestimated more as κ grows and as the bottom of the spectrum gets denser.
- **E4 (step 2, arms).** In distribution arm L is at or below arm E at every k (5 to 30% better, most at k = 8): both
  are trained on estimated inputs, but only L sees the weights. On the validation family the two differ by under 15%,
  not consistently in L's favour: the correction it learns for the Ritz bias is tuned to the suite's spectra.
- **E5 (step 2, the choice).** No k up to 50 meets the 1.2 rule at every κ of the validation family (κ ≥ 1e5 fails);
  the choice falls on k = 50, or on the best k, said so.

## Step 1: results (`job_summary/2026-11-25/estimated/step1.json`)

Median relative error of log A on training-side validation spectra, ratio of medians to A (all nine), per subfamily.
Validation family (dense, reported only): median per-matrix ratio to A.

| subset | geometric mean | MP | spiked | HTMP ν<4 | HTMP ν≥4 | low rank | clustered | poly. decay | isolated-top | original-gen. | validation family, on / between rows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A: all nine | 1.000 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 |
| A, second seed | 0.979 | 1.00 | 1.10 | 0.96 | 1.00 | 0.83 | 1.00 | 1.02 | 0.91 | 1.02 | 1.00 / 1.00 |
| B: without the smallest-eigenvalue ratios | 1.085 | 1.07 | 1.26 | 1.37 | 1.00 | 0.90 | 0.96 | 1.43 | 1.00 | 0.91 | 1.00 / 1.00 |
| C: without the top ratios | 1.037 | 1.04 | 1.06 | 1.09 | 1.00 | 0.83 | 1.05 | 1.11 | 1.17 | 1.02 | 1.10 / 1.00 |
| D: log κ, φ1, φ2 only | 1.036 | 1.04 | 1.18 | 1.09 | 1.00 | 0.83 | 1.08 | 1.07 | 1.17 | 0.91 | 1.13 / 1.08 |

- **Kept by the rule: D** (log κ, φ1, φ2), the smallest subset at or under 1.05.
- **Training noise is as large as the differences:** two seeds of A differ by 2% overall and by 0.83 to 1.10 per
  subfamily, and B (a superset of D) does worse than D. The subsets are hardly distinguishable on this data; the rule
  picks the smallest, which also keeps step 2 simple (κ from the Ritz values, trace, Frobenius norm).
- On the validation family (not used for the choice) D costs 13% on rows and 8% between rows.

**Hypotheses.**
- **Head's 1:** half right. Dropping the smallest-eigenvalue ratios costs 8.5% overall (under 10%) but up to 1.43 per
  subfamily (polynomial decay; HTMP ν < 4 1.37, spiked 1.26). Dropping the top ratios costs less (3.7%), not more;
  isolated-top 1.17 as predicted, spiked only 1.06.
- **E1:** wrong. B is not kept, D is; the two seeds of A differ by 2% (under 3%, as predicted).

## Step 3: results (`step3.json` rule 1, `step3_rule2.json` rule 2)

**Rule 1 (as written before the run): unusable.** It removes 816 of 900 candidates, every group but Chebyshev-PS. Cost:
15 to 93 times in distribution (ratio of medians per subfamily), 17 times on the validation family between rows. Judged
at every κ, every row and single fit is worse than the series somewhere.

**Rule 2.** Pick distance of the full-pool arm on validation spectra: median 0.09 decade, 99th percentile 0.45, so
W = 0.5. Removes **443 of 900**:

| group | removed / candidates | error above 1 | worse than the series |
|---|---|---|---|
| polynomial decay, single fit | 64 / 64 | 47 | 64 |
| spiked, single fit | 61 / 64 | 38 | 61 |
| isolated-top spectra, single fit | 55 / 64 | 43 | 55 |
| clustered, single fit | 55 / 64 | 35 | 55 |
| low rank plus noise, single fit | 54 / 64 | 29 | 54 |
| polynomial decay, row | 36 / 43 | 27 | 36 |
| HTMP ν < 4, single fit | 22 / 32 | 13 | 22 |
| original-generator spectra, single fit | 18 / 64 | 17 | 18 |
| isolated-top spectra, row | 17 / 43 | 8 | 16 |
| spiked, row | 16 / 43 | 5 | 16 |
| clustered, row | 13 / 43 | 0 | 13 |
| low rank plus noise, row | 12 / 43 | 5 | 12 |
| HTMP ν < 4, row | 8 / 43 | 4 | 8 |
| Marchenko-Pastur, single fit | 5 / 64 | 5 | 5 |
| HTMP ν ≥ 4, single fit | 4 / 32 | 3 | 4 |
| original-generator spectra, row | 3 / 43 | 0 | 3 |
| MP rows, HTMP ν ≥ 4 rows, Chebyshev-PS | 0 | 0 | 0 |

- **Cost (subset D, safe pool against full pool):** in distribution 0.81 to 1.00 (ratio of medians per subfamily;
  MP 0.81, HTMP ν < 4 0.86, polynomial decay 0.87, others 0.94 to 1.00), so no cost; part of the gain may be training
  noise. Validation family 1.00 on and between rows. No test spectrum worse than the series in either; largest test
  error 0.085 against 0.074.
- From here on the pool is rule 2's safe pool (457 candidates, Chebyshev-PS included).

**Hypotheses.**
- **Head's 2:** holds with rule 2: every polynomial-decay single fit is removed (and 36 of 43 polynomial-decay rows), at
  no cost. Rule 1 would have failed it.
- **E2:** wrong on the count (443, predicted 150 to 350) and on Marchenko-Pastur (5 of its 64 fits removed, not a large
  part); right on the cost.

## Step 2: results (`step2.json` θ1 scaling, `step2_exact9.json`, `step2_scalings.json`, tables `step2_report.md`)

Reference: all nine exact inputs on the safe pool (head's adjustment 1). Ratios are ratios of medians.

**The λmax rescaling (found during the run; not in the design).** The recurrence diverges as soon as the rescaled top
eigenvalue passes 0.5, and the top Ritz value θ1 underestimates λmax on bulk-topped spectra. Training-side validation
spectra (2048):

| k | θ1 below λmax | θ1 + β_k \|u_k1\| (residual) below λmax | θ1 + β_k: overestimate, median |
|---|---|---|---|
| 8 | 52% | 8.2% | 8.0% |
| 16 | 43% | 2.0% | 4.2% |
| 30 | 21% | 0.6% | 2.8% |
| 50 | 3.3% | 0% | 1.8% |

- With the exact-input pick and only the scaling changed (scratch check, validation spectra): θ1 makes the 99th
  percentile of the error 3e49 times the exact-scale error at k = 8 and 1.8e4 at 16; Marchenko-Pastur's median error goes
  from 1.2e-3 to 1e4 at k = 8 (θ1 3% low). θ1 + β_k is never below λmax but costs about 7 times at the 99th percentile.
- On the dataset matrices (isolated tops) θ1 is within 2e-4 of λmax at k = 8 and 1e-7 from k = 16: the scaling barely
  matters there.
- Hence every arm is evaluated under three scalings: true λmax (the inputs alone), θ1 + residual, θ1 + β_k.

**In distribution** (test spectra; geometric mean over the 9 subfamilies of the ratio to all nine exact, worst
subfamily in brackets; true λmax / residual / θ1 + β_k):

| arm | true λmax | residual | θ1 + β_k |
|---|---|---|---|
| E8 | 2.02 (3.62) | 2.10, 20 spectra with error above 1 | 2.23 |
| L8 | 1.86 (4.04) | 1.99, 23 above 1 | 2.11 |
| E16 | 1.54 (2.67) | 1.56, 3 above 1 | 1.74 |
| L16 | 1.49 (2.49) | 1.55, 6 above 1 | 1.70 |
| E30 | 1.24 (2.04) | 1.24 | 1.49 |
| L30 | 1.16 (1.56) | 1.18 | 1.56 |
| E50 | 1.14 (1.53) | 1.14 | 1.29 |
| L50 | 1.17 (1.50) | 1.17 | 1.40 |

With θ1 as briefed, k = 8 diverges (Marchenko-Pastur median 3e8 times exact, HTMP ν ≥ 4 1e6) and k = 16 costs 3 to 4
times on the bulk families. Training-side validation spectra (the choice side), true / residual / θ1 + β_k: E30 1.25,
1.26, 1.44; L30 1.30, 1.30, 1.44; E50 1.21, 1.21, 1.39; L50 1.31, 1.31, 1.45.

**Dataset matrices** (dense float32, Lanczos on the matrix; residual scaling, θ1 within 0.01 of it; validation family:
max and geometric mean over the 12 κ of the ratio to all nine exact; T94 + held-out geometric mean, reported only; all
126 matrices: worst error, count worse than the series):

| arm | validation max | validation gmean | T94 + held-out gmean | worst error | worse than the series |
|---|---|---|---|---|---|
| E8 | 12.85 | 2.83 | 1.48 | 0.19 | 0 |
| L8 | 12.85 | 2.78 | 1.48 | 0.20 | 0 |
| E16 | 3.55 | 1.46 | 1.22 | 0.11 | 0 |
| L16 | 2.49 | 1.23 | 1.17 | 0.069 | 0 |
| E30 | 1.36 | 0.92 | 1.01 | 0.073 | 0 |
| L30 | 2.12 | 1.10 | 1.10 | 0.062 | 0 |
| E50 | 1.80 | 0.91 | 0.95 | 0.049 | 0 |
| L50 | 2.12 | 1.11 | 1.07 | 0.037 | 0 |
| D exact | 1.30 | 1.02 | | 0.028 | 0 |
| all nine exact (reference) | 1.00 | 1.00 | 1.00 | 0.047 | 0 |

- **λmin estimate** (median over the dataset matrices of the estimate over the true λmin): k = 30: 1.00 up to κ = 1e3,
  1.09 at 1e4, 1.88 at 1e5, 3.65 at 3e5 (max 22); k = 50: 1.03, 1.27, 1.81 (max 5.7); k = 8: 35 at 3e5 (max 366).
- **The 1.2 rule:** no arm and k meets it. Lowest maximum: E30 (1.36), then E50 (1.80). The per-κ ratios swing from
  0.5 to 2.5 with 2 to 3 matrices per κ: D exact itself spans 0.55 to 1.30 of all nine exact, and E50's maximum is at
  κ = 302, where its λmin estimate is exact (1.00). The maximum measures differences between trained models more than
  the estimate.
- **Pick distance against the true κ** (validation spectra, head's adjustment 2): 99th percentile 1.19 (E30), 1.12
  (L30), 1.07 (E50), 0.90 (L50), above 0.5 for all, so rule 2 is rerun with the larger window for the chosen arm.

**Scaling rule** (proposed to the head during step 2, before the three-scaling evaluation ran; approved): at each k,
the tightest bound that falls below λmax on none of the 2048 validation spectra, otherwise θ1 + β_k. Result: θ1 + β_k
at k ≤ 30 (the residual bound misses 0.6% at k = 30), the residual bound at k = 50.

**The 1.2 rule with each k's safe scaling** (head's decision: rule and fallback unchanged). Validation family, max and
geometric mean over κ: E8 15.37, 2.95; L8 15.37, 2.78; E16 3.82, 1.53; L16 2.52, 1.27; **E30 1.49, 0.94**; L30 2.12,
1.10 (θ1 + β_k); E50 1.80, 0.91; L50 2.12, 1.11 (residual). No arm meets 1.2; the fallback (lowest maximum) chooses
**E30 with θ1 + β_k**. Step 4 times it and E50 with the residual bound (the probe-budget trade-off).

**Lesson for future rules:** a maximum over κ of medians over 2 to 3 matrices measures differences between trained
models more than the effect under test (D exact against all nine exact already spans 0.55 to 1.30). Future rules
should use a pooled statistic (geometric mean over κ, or the median over matrices of per-matrix ratios) or more
matrices per κ.

**Hypotheses.**
- **Head's 3:** first half holds (E30 within 1.5 of exact up to κ = 1e3 on the validation family: 0.51 to 1.10); second
  half wrong on the validation family (0.74 to 1.36 from 1e4, no 1.5 to 3 times loss); on T94 + held-out (reported
  only) E30 reaches 1.57 at 1e5.
- **Head's 4:** mostly wrong. In distribution L is at or below E at k ≤ 30 (by 3 to 8%, true λmax), not at 50; L16
  (1.49) does not match E30 (1.24). On the validation family L is worse than E at 30 and 50 (1.10 against 0.92; 1.11
  against 0.91).
- **E3:** wrong where it matters: λmax is within 1e-7 on the dataset matrices from k = 16, but θ1 is below λmax on 43% of
  the suite's spectra at k = 16, and that small underestimate makes the recurrence diverge. The most consequential
  finding of step 2.
- **E4:** partly. L at or below E in distribution at k ≤ 30, by 3 to 8% (less than predicted), not at 50. On the
  validation family the gap is up to 20%, in E's favour at 30 and 50, in L's at 16.
- **E5:** holds (no k meets 1.2), but the fallback (lowest maximum) gives E30, not k = 50.

## The window under estimated inputs (head's adjustment 2; `window_E30_beta.json`, `window_E50_residual.json`)

| | E30, θ1 + β_k | E50, residual |
|---|---|---|
| pick distance against the true κ, validation spectra: median, 99th percentile, max | 0.12, 1.19, 2.25 | 0.11, 1.07, 1.73 |
| new W; candidates kept of 900 | 1.2; 310 | 1.1; 337 |
| in distribution, new over old pool (geometric mean over subfamilies) | 1.00 (1.485 against 1.489 of all nine exact) | 0.96 (1.089 against 1.137) |
| validation family, new pool: max and geometric mean over κ against all nine exact on the same pool | 1.16, 0.98 | 1.03, 0.87 |
| dataset matrices: worst error; worse than the series | 0.059; 0 | 0.052; 0 |

- **Cost where it matters.** The larger window removes candidates that the selector uses on the dataset matrices around
  κ = 1e3 to 3e3. E30 against its W = 0.5 version, ratio of medians per κ: 2.1 to 3.8 times worse at κ = 1e3 to 3e3 on
  the validation family, 1.2 to 4.7 on T94 + held-out (reported only); about 1.24 overall (geometric mean, validation
  family). E50: 1.25 to 1.85 times at κ = 1e3 to 3e3 on the validation family, up to 2.4 on T94 + held-out.
- **Why:** a uniform window is set by the high-κ picks (the λmin estimate is off by 1.9 to 3.7 times at κ ≥ 1e5 for
  k = 30), but at κ ≤ 3e3 the estimate is within 3% and the picks stay close to their own κ. A window that depends on
  κ (the pick distance per κ band) would keep those candidates where they are safe. Not done: it is a new rule, for
  the head.
- Step 4 times the W-rerun models, as decided (E30 and E50); L30 is step 2's model (W = 0.5).

## Step 4: design and hypotheses (written before the run)

**Script** `phase1_logm/tools/step2/timing_estimated.py`, sbatch `phase1_logm/slurm/timing_estimated.sbatch` (3090, 4 CPUs).
Same protocol as 24 November: the 50 real test matrices at their native sizes (24 November's bundle), λmax = 1,
float32 on the GPU, median of 7 runs after a warm-up, synchronized; errors from the same runs against the float64
eigendecomposition.
- **Learned selectors** (final models: after the W reruns for E30 and E50; L30 from step 2):
  - E30 with θ1 + β_k (the rule's pick, the headline);
  - L30 with θ1 + β_k (the other arm at the same k);
  - E50 with the residual bound (the probe-budget trade-off).
- **Inside the timer:** Lanczos (k steps, float32, full reorthogonalization, fixed start vector; the k × k
  eigendecomposition in float64 on the GPU), trace and squared Frobenius norm, inputs, network, argmax and coefficient
  lookup on the GPU (no transfer to the CPU), the recurrence with per-matrix coefficients. Parts timed separately as
  well: Lanczos, inputs + network + lookup, recurrence. Lanczos per step = Lanczos time / k.
- **References** with the same Lanczos and scaling (k = 30 with θ1 + β_k, and k = 50 with the residual bound): the
  selector table with nearest rows (chosen on the CPU, as on 24 November), Chebyshev-PS at 10 products. float32 eigh on
  the GPU. CPU baselines: 24 November's.
- **Also:**
  - one synthetic dense matrix (isolated tops, polynomial bulk, κ = 1e4) at n = 4096 and 8192;
  - batches of 16 and 64 synthetic matrices (κ 1e2 to 1e5) at n = 512 and 1024, with batched Lanczos and per-matrix
    coefficients;
  - optional, reported apart: the Lanczos loop captured in a CUDA graph. It is kept only where every replay matches
    eager mode; in the local smoke test it was flaky.

**Hypotheses.**
- **Head's 5:** network and lookup under 1 ms; the learned selector within 10% of the selector table's time with the
  same Lanczos; at the chosen k faster than float32 eigh from n = 2000 (by less than 1.35 times if k > 30).
- **T1.** Lanczos is launch-bound: about 0.25 ms per step whatever n up to 3000 (30 steps 7 to 8 ms, 50 steps 12 to
  14 ms). Inputs, network and lookup 0.3 to 0.6 ms (the 30 × 30 eigendecomposition included).
- **T2.** E30 is faster than float32 eigh from n ≈ 2000 and E50 from n ≈ 3000. At n = 8192 both are at least 2 times
  faster than eigh.
- **T3.** Batching amortizes the launches: per matrix, the batch of 64 at n = 512 takes at most a fifth of the
  single-matrix time.
- **T4.** Where the CUDA graph works, it cuts the Lanczos time by at least 3 times.
