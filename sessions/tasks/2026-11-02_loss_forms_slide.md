# Task for Records, 2 November: a slide on the forms of the loss

**From:** the head session. For the meeting of Tuesday 3 November. Report back as usual (a HANDOFF
entry and a message to the head with the deck version).

**Thomas's question (2 November):** "Is the loss formula something we fixed? If it isn't, add a slide
after slide 2 about the different forms the loss could take."

**Answer:** only partly. The ingredients are fixed; the scale on which matrices are averaged, and μ, are
not (`phase1_logm/DESIGN_STEP2.md` §3 and §9, items 1 and 2, still to confirm by Thomas). Slide 2 showed
the proposed log form as if it were settled; Thomas has since asked for the formulas to move to the new
slide (see "Other changes this needs").

## What is fixed and what is open

Fixed (sources: `CONTEXT.md`, decision 4 and the entry of 31 October):
- each matrix's error is its squared Frobenius error, e_rec = ‖log A − X‖F² (decision 4, 27 October);
- it is divided by the truncated series' error at the same cost: r = e_rec / e_ser, the series of
  degree 11 = N + 1 for N = 10 products (T55, D110);
- the penalty is per matrix, only where r is above 1, growing with the square of the excess, with no
  exponential (31 October);
- the per-eigenvalue penalty is the first variant to try (31 October).

Open (DESIGN_STEP2 §9):
- the log form, mean[log r + μ·max(0, log r)²] (proposed), or the plain form, mean[r + μ·max(0, r − 1)²];
- μ = 1 to start;
- a detail of the log form: log r clamped below, at about log 10⁻¹².

How it will be chosen: before the runs, Code measures the spread of r over the training spectra (the
series against Chebyshev of degree 11, a stand-in for a trained linear arm). If r spans more than about
two orders of magnitude, the log form. Not measured yet.

## The slide

Id `loss`, placed after `plan` (it becomes slide 3). Deck style as usual (`weekly-deck-style`): almost
no text on the slide, everything else in the notes. Layout like slide 3: the alternatives side by side.

- **Title:** "The loss".
- **Top line, "Fixed":** r = ‖log A − X‖F² / ‖log A − series‖F², per matrix; r below 1: better than the
  series.
- **Three cards side by side:**
  1. "Log form", with a chip "proposed": mean[ log r + μ · max(0, log r)² ]. One line: "every matrix
     counts by its relative gain".
  2. "Plain form": mean[ r + μ · max(0, r − 1)² ]. One line: "matrices near the series weigh most".
  3. "Per eigenvalue", with a chip "variant": "a penalty on each eigenvalue where X is worse than the
     series". One line: "stricter: keeps X(λ) ≤ 0".
- **Bottom line:** "To choose: the spread of r, measured before the runs. μ = 1 to start."
- **Footer:** Worklist T61, D110.

**Speaker notes** (sections, the bullets for the slide first, then "If asked:"):

THE LOSS: WHAT IS FIXED
- Fixed on 27 October (decision 4): each matrix's squared Frobenius error, divided by the truncated
  series' error at the same cost: r = e_rec / e_ser
- r below 1 = the recurrence beats the series on that matrix
- Fixed on 31 October: a penalty per matrix, only where r is above 1, growing with the square of the
  excess; no exponential

If asked:
- The series: s(λ) = −(b + b²/2 + … + b¹¹/11), b = 1 − λ; degree 11 = N + 1 for N = 10 products (D110);
  the same polynomial for every matrix
- Errors summed over the real eigenvalues only (the padding is masked out)
- Not chosen: no normalisation (the plain sum of errors). After scaling, log λ runs from 0 to about −15,
  so the matrices with the smallest eigenvalues would dominate the mean
- Not chosen: an exponential penalty like AutoSpec's exp(15(e − 1)). Flat at its cap and nearly
  vertical just below it, it stopped the embeddings from training in Phase 0

WHAT IS OPEN: THE SCALE OF r
- Two forms: average log r (proposed), or r itself
- Log form: halving r gains the same on every matrix
- Plain form: the matrices with r near 1 weigh most; those already far below 1 barely count
- Chosen on a measurement, before any run: the spread of r over the training spectra; over about two
  orders of magnitude → the log form

If asked:
- Example: two matrices at r = 0.5 and r = 0.01. Halving both gains log 2 on each in the log form;
  0.25 and 0.005 in the plain form
- Gradient: the log form divides each matrix's gradient by its own error, the plain form by the
  series' error
- Far above 1 (possible at the start, while the coefficients are random), the plain penalty grows as
  r², the log one as (log r)²: at r = 10⁶, about 10¹² against about 200
- In the log form, log r is clamped below (about log 10⁻¹²), so a matrix solved to rounding cannot
  dominate the gradient
- μ, the penalty's weight: 1 to start; Thomas to confirm it with the form
- The measurement: the series against Chebyshev of degree 11 (a stand-in for a trained linear arm);
  not done yet, Code runs it first when writing step 2's code

VARIANT: PER EIGENVALUE
- Kept for after the first runs (31 October)

If asked:
- Compares the errors eigenvalue by eigenvalue: a penalty on each eigenvalue where |X(λ) − log λ| is
  larger than |s(λ) − log λ|
- Stricter: the series always lies between log λ and 0, so staying within its error keeps every X(λ)
  at most s(λ), hence not positive, as log λ is not

## Other changes this needs

- `project/deck.json`: `loss` in `order` after `plan`. Section s2 may name the loss as well.
- Page numbers: the slides after it move up by one (3 to 10 become 4 to 11). Check the notes and
  footers for any "slide N" that the shift makes wrong.
- Slide 2 (Thomas, 2 November, after this brief was first sent): the formulas move to the new slide.
  - On the slide, remove three lines: "Series: −(B + B²/2 + … + B¹¹/11), B = I − A",
    "r = ‖log A − X‖F² / ‖log A − series‖F²" and "loss = log r + μ · max(0, log r)², μ = 1". Keep
    "Loss: Frobenius, relative to the truncated series".
  - In the notes, the section "LOSS AND ITS SERIES" is replaced by one bullet: "See next slide".
  - On the new slide, the "Fixed" line also gives the series: s = −(B + B²/2 + … + B¹¹/11), B = I − A,
    above r.
  - Slide 2's old loss notes held four points that are not in the new slide's notes above. Add them to
    the "If asked" part of THE LOSS: WHAT IS FIXED:
    - Target: X ≈ log A, so log λ on each eigenvalue (step 1 targeted 1/λ)
    - The series ignores the spectrum: the same polynomial for every matrix (replaces the bullet's
      wording above)
    - Expect: after scaling log λ runs from 0 to about −15, so the smallest eigenvalues dominate the
      error
    - Held-out measure: digits gained over the series (mean of −log₁₀ r); a collapse = more than 1% of
      held-out matrices with r above 1 (7 of 640)
  - And in WHAT IS OPEN, the bullet on the log form reads: "Log form: a log scale, as step 1's log
    ratio; halving r gains the same on every matrix".
- No long dashes on the slide or in the notes. No worklist labels needed.
