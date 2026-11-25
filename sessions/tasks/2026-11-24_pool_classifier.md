# Task (Code): pool granularity, then a classifier over a pool of recurrences

Head, 24 November. Thomas's go; agreed with Oleg and Shenghao at the 24 November meeting (analysis:
`sessions/tasks/2026-11-24_meeting_analysis.md`; Slack sent by Thomas). Results in a new file
`phase1_logm/results/step2_pool.md`. New files only. Local first; cluster jobs go to Thomas with commands (4 CPUs per
GPU on the 3090 partition). Hypotheses (the head's below, then yours) in the results file before any run.

Terminology from now on (Michael): the MNIST and CIFAR-10 covariance, kernel and Shampoo matrices (T94, held-out,
validation family) are **dataset matrices** (toy, close to low rank), not "realistic". Keep "realistic-shape generator"
only for the generator's shapes, or say what the shapes are. Every plot gets descriptive labels (no worklist names).

## Step 1: how many recurrences the pool needs (granularity)

Oleg's question: does one recurrence serve every matrix whose κ lies in a small interval (λmax normalized)?

- Candidates: rows of the chosen table (and, separately, the selector table's realistic-shape rows), taken at interval
  centres. Interval widths: one decade, a third, a tenth, a twentieth (the table's own spacing).
- Each matrix uses the single row of its interval, **no interpolation**. Reference: the full table with interpolation.
  Also report the same pools with interpolation between their rows (the earlier `table_knots.py` result, for
  comparison).
- Matrices: fresh training-side spectra (generator and realistic-shape parts separately, κ from 1e2 to 1e6, κ below
  1e2 reported but not a priority), and the validation family. Dataset test matrices (T94, held-out) for the record.
- Report: median error / full table per κ band and width; the worst band.
- Head's hypothesis: without interpolation, one row per decade loses at least 3 times; a tenth of a decade stays within
  1.3 times; a twentieth within 1.1 times. With interpolation, as found before (64 knots within 1.12 from κ = 1e2 up).

## Step 2: a classifier over a pool, simplest case first

Oleg's plan (Slack after the 20 November meeting, and the 24 November meeting):
1. **Pool:** recurrences fitted directly on training matrices. Include both kinds, labelled:
   - group fits: table rows at the granularity step 1 recommends (fitted on 128 spectra each, as now);
   - per-matrix fits: the oracle from the table on a sample of training matrices (Oleg's "a recurrence per matrix");
   - Chebyshev-PS at 10 products as one candidate (an algorithm of equal cost), so the method is never worse than it.
2. **Fresh training set** (new seed). Precompute the loss of every candidate on every matrix (the step 2 loss, float32
   recurrence at the eigenvalues). Candidates that clearly fail on a matrix may be stopped early and given a large,
   capped loss.
3. **Network:** input = cheap spectral information only: log κ from λmin and λmax, φ1 from the trace, the scale-free
   second moment from the Frobenius norm (no product), a few extreme eigenvalues (exact for now; approximate inputs are
   a later step, Q22). Output = softmax over the pool. Loss = probability-weighted average of the candidates' losses
   (Σ_j p_j L_ij, differentiable through p). Argmax at inference. Say what you do about temperature or collapse.
4. **Case 1, one spectral shape:** one shape family with varying κ (choose it and say why; κ from 1e2 to 1e6).
   **Case 2, two shapes:** generator and realistic-shape spectra, where the hand-set selector beat the table; the
   learned classifier should do at least as well as that rule without being told the threshold.
5. **Evaluation:** held-out spectra of the training shapes; the validation family; dataset test matrices (T94,
   held-out). Compare with the table, the selector table, Chebyshev-PS, the 1024-term series, the per-matrix oracle,
   and the **pool's own ceiling** (the best candidate per matrix, min_j L_ij: tells whether the pool or the selection
   limits). Main measure: relative error of log A per κ; reliability (share worse than the series). Report which
   candidates are chosen and how often, and how per-matrix fits do against group fits on held-out matrices.
6. **Head's hypotheses:**
   - Case 1: the classifier matches nearest-row selection from the same pool within 1.1 times, and the table within
     step 1's loss at that granularity. Per-matrix fits are chosen for under 20% of held-out matrices and improve
     held-out error by under 10% (they transfer badly, as in the transfer diagnostic).
   - Case 2: the learned classifier is within 0.9 to 1.1 times of the hand-set selector on the validation family.
   - The pool ceiling is at least 2 times better than the classifier (the selection, not the pool, limits).

## Report

Tell the head after step 1 (it sets the pool's spacing) and after each case of step 2. HANDOFF entry as usual.
