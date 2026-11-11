# Code, 10 November: the comparison at fixed accuracy (Oleg, meeting of 10 November), due today

From the head, approved by Thomas (meeting recap, `../autospec_dev/Docs/Meeting transcript - 2026-11-10.md`, 04:03 and
06:32). Rules as usual: new tools and a new results file are written directly; no edit to an existing file without a
before/after for Thomas; no running cluster job is affected (none is running).

## What Oleg asked

So far every comparison fixes the number of matrix products (10) and compares accuracy. Oleg asks for the converse:
**fix the accuracy, and count how many matrix products (and how much time) each method needs to reach it.** Thomas wants
to send him a first version today, so a small, clear table matters more than completeness.

He also misread the speed table of slide 24 (deck v126): he took the "(1e-2)" under each time for an error on the time.
So the second deliverable is the speed table with accuracy as the target, and the error in its own, labelled column.

## Part 1: products needed to reach a given accuracy

- **Accuracy measure:** the plain relative Frobenius error ||X − log A||_F / ||log A||_F of the logarithm of the
  original matrix (after adding log(2 est) I back), as in `dense_check.py` and the speed slide. Evaluated at the
  eigenvalues (every method is a polynomial in A; the dense route equals it, as checked). Not digits over s_1024: Oleg
  wants a number he can read directly.
- **Matrices:** the 10,240 dimension-1000 spectra of `kappa_bands.py` (seed 20261110), by its κ bands; the training-sizes
  set as a second table if cheap.
- **Targets:** relative error 1e-1, 1e-2, 1e-3, 1e-4 and 1e-5 (drop any that float32 cannot reach; say which).
- **Criterion per band:** the median matrix of the band reaches the target. Also, once over all bands, "all but 0.1% of
  the matrices reach it" (Oleg's robustness target, 3 November).
- **Methods, products counted as in `step2_baselines.md` part A:**
  - ISS-NS (`iss_ns.py`): the smallest budget whose selected configuration meets the target (selection unchanged, on
    the separate set);
  - the truncated series s_m by Paterson-Stockmeyer (smallest m, then PS(m));
  - Chebyshev interpolation on the exact interval by PS (smallest degree);
  - the least-squares polynomial at the true eigenvalues by PS (an oracle: it needs the whole spectrum; label it so);
  - the learned quadratic models (`job_summary/2026-11-10/s2_first`, 4 seeds): only one budget exists (10 products), so
    report, per band, whether they meet each target at 10, and their own error (median per band). Do not invent a
    learned point at other budgets; say that models at other step counts would be needed (decision 6).
  - eigh as the reference that always meets every target (no product count; it is not a product method).
- **The table to send** (one per set), rows κ bands, columns targets, cells "products needed" per method, with "10 ✓" or
  "—" for the learned models. Plus one line per method for "all but 0.1%".
- **Hypothesis, written before running:** state your own. The head's: at the models' own accuracy (about 1e-4 below
  κ = 1e3, 1e-3 to 1e-2 above), ISS-NS needs about 50 products, as in part A; the series needs far more above κ = 1e3
  (hundreds to thousands of terms); Chebyshev and least squares need fewer than ISS but use the true extremes or the
  whole spectrum; below κ = 1e2 the targets 1e-5 and beyond are reached by the classical methods at modest cost and not
  by the models.

## Part 2: the speed table with accuracy as the target

- From `phase1_logm/tools/step2/time_logm.py` (copy to a new tool if it needs changes): for each n in 500, 1000, 2000,
  4000, the time each method takes **to reach the learned model's accuracy on that matrix** (ISS-NS at the smallest
  budget that does), and separately to reach a fixed 1e-3 if the learned model cannot (then the learned cell is "not
  reached").
- Columns: n; device and dtype; method; products; time; relative error against logm, in its own column, labelled
  "relative error vs logm".
- GPU float32 and CPU float64, as before. Keep the n = 4000 caveat (κ = 1.9e5).

## Part 3, after parts 1 and 2 (not due today): real matrices

Oleg also asked whether the speed comparison used real matrices or ones we built. It used built ones:
A = Q diag(λ) Q^T with λ from our generator (`condition_number.draw`, κ between 1e3 and 1e4) and Q a random orthogonal
matrix (`time_logm.py`, lines 6 to 8 and 146). So, once parts 1 and 2 are sent:
- pick a few real SPD matrices small enough for a dense logarithm (n ≤ 4000), for example from the SuiteSparse
  collection, in the spirit of AutoSpec's real-world tests (structural, thermal, circuit); say which, with n and κ;
- run the dense check, the fixed-accuracy count and the timing on them, as for the built matrices;
- state the hypothesis first. Many real matrices have κ far above the training range (1e6 and beyond), where the
  models extrapolate; say so in the reading rather than filtering the matrices to suit the models.
If downloading is not possible from this machine, say so and list the matrices for Thomas to fetch.

## Deliver

- A new file `phase1_logm/results/step2_fixed_accuracy.md`: hypotheses (before running), the tables, a reading of five
  lines at most.
- A message to the head (see `sessions/ACTIVE.md`), or to Thomas if no head session is open, with the two tables
  ready to paste into Slack: plain text or a simple markdown table, no dashes in prose.
- A HANDOFF entry.
