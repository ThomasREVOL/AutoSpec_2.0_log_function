# Task for Records, 2 November: a note on Paterson–Stockmeyer in the deck

**From:** the head session. For the meeting of Tuesday 3 November. Report back as usual (a HANDOFF
entry and a message to the head with the deck and worklist versions and the label used).

## Why

The deck compares the trained arms with Chebyshev "at the same 10 matrix products" (12.8 times on slide
5, 12.5 times on slides 8 and 10, residual 0.946 on slide 9). The trainer's Chebyshev reference is built
one degree per matrix product (the three-term recurrence), so 10 products give degree 10. When the
output is a matrix, Paterson–Stockmeyer builds a polynomial with far fewer products: 10 products reach
degree 36. The note added to slide 5 on 2 November ("about degree 25 with 10") was wrong; degree 25 takes
8 products.

**Thomas's decision (2 November):** keep the existing form of Chebyshev (the degree-10 reference, and the
ratios as they are), but add a note on Paterson–Stockmeyer that is visible on the slides, with enough
detail in the speaker notes for him to explain it.

## The numbers

Source: `phase1_logm/tools/step1/chebyshev_ps.py`, results in `phase1_logm/results/step1_chebyshev_ps.md`
(written 2 November). A fresh draw of 1280 test spectra from the trainer's generator (the cached test
file is on the cluster only), in float64; the degree-10 row matches the logs.

| Chebyshev | Matrix products | Objective, held-out | Mean residual, held-out |
|---|---|---|---|
| degree 10, one degree per product (the trainer's reference) | 10 | 12.0 | 0.948 |
| degree 25, Paterson–Stockmeyer | 8 | 64.7 | 0.815 |
| degree 36, Paterson–Stockmeyer | 10 | 127.1 | 0.715 |

A first draw gave 127.3 and 0.726 at degree 36, so say "127" and "about 0.72".

Against degree 36: the quadratic arm's 149.8 (26 seeds at 400 epochs, 140.6 to 158.1) is 1.18 times
(1.11 to 1.24); seed 7000 at 1300 epochs (153.3) is 1.21 times. On the mean residual, degree 36 is
slightly better than the quadratic arm (0.72 against 0.759).

## The slides

1. **Slide 5 (result), visible note.** A line under "The rule of D114 was decided after these runs…",
   in the same style: "Chebyshev here gains one degree per matrix product. Built with
   Paterson–Stockmeyer, the same 10 products reach degree 36, which scores 127."
2. **Slide 9 (cost), visible note.** In the small print under the table, "(Chebyshev, same 10 products:
   0.946)" becomes "(Chebyshev, same 10 products: 0.946; at degree 36 with Paterson–Stockmeyer, about
   0.72, slide 5)".
3. **Footers of slides 5 and 9:** add the new finding's label (below).
4. Nothing else changes on the slides: the ratios, headlines and question 4 stay as they are.

## Speaker notes

**Slide 5.** Replace the section THE CHEBYSHEV COMPARISON with these two sections:

THE CHEBYSHEV COMPARISON
- Chebyshev here = the trainer's reference, built one degree per matrix product (the three-term
  recurrence): 10 products give degree 10
- Applied to one vector (f(A)b, or a CG preconditioner), that is its natural form: Chebyshev and the
  linear arm need only 10 matrix-vector products, O(n²) each, while the quadratic arm still needs 10
  matrix-matrix products, O(n³) each (L·R needs both factors as matrices)

If asked:
- For a linear solve, the matrix-product method to compare with is the Newton-Schulz inverse iteration
  (question 4)
- Time and precision of each arm: slide 9

PATERSON–STOCKMEYER (the note on the slide)
- When the output is a matrix, a polynomial can be built with far fewer matrix products than one per
  degree: the Paterson–Stockmeyer method
- With the same 10 matrix products it reaches degree 36 instead of 10
- Chebyshev of degree 36 scores 127 on step 1's objective. The quadratic arm is about 1.2 times that
  (seed 7000 here: 153; the 26 seeds at 400 epochs: 149.8, 1.1 to 1.24 times), against 12.5 times the
  degree-10 reference
- The slides keep the degree-10 reference, as the trainer reports it

If asked:
- How it works: compute A², …, A^s once (s − 1 products); write the polynomial as blocks of s terms,
  each a combination of I, A, …, A^(s−1) (sums and scalings only, O(n²)); join the blocks by
  multiplying by A^s, as in Horner's rule
- Example, degree 9 for 4 products instead of 8: A² and A³ (2 products); p(A) = B₀ + B₁·A³ + B₂·A⁶ +
  c₉A⁹, each B a combination of I, A and A²; then ((c₉A³ + B₂)·A³ + B₁)·A³ + B₀ (2 more products)
- Products → highest degree: 4 → 9, 6 → 16, 8 → 25, 10 → 36 (degree s² for 2s − 2 products); checked
  against the direct sum
- Only for a matrix output: on one vector, p(A)b by matrix-vector products costs one product per degree
  anyway, O(n²) each; that is why Phase 0 (CG) never needed it
- Measured on 2 November, on a fresh draw of 1280 test spectra from the trainer's generator (the
  degree-10 row matches the logs: objective 12.0, residual 0.948): degree 25 (8 products) 64.7 and
  0.815; degree 36 (10 products) 127 and about 0.72 (held-out half)
- On the mean worst-direction residual, Chebyshev of degree 36 is slightly better than the quadratic
  arm (0.72 against 0.76, slide 9). The objective weighs the most ill-conditioned spectra most, the mean
  residual weighs every spectrum alike; not checked spectrum by spectrum
- Caveat: measured at the eigenvalue level. On a dense matrix in floating point, a degree-36 polynomial
  built this way may lose accuracy; not checked (the quadratic arm's dense precision is measured,
  slide 9)
- Step 2: the same holds for the series (degree 11 = N + 1, decision 4) and for its degree-11 Chebyshev
  reference; with Paterson–Stockmeyer both could be degree 36 for the same 10 products; not changed for
  now
- Source: phase1_logm/tools/step1/chebyshev_ps.py (results in phase1_logm/results/step1_chebyshev_ps.md)

**Slide 9.** In WHAT IT COSTS, under "If asked:", add after the residual bullet: "Chebyshev built with
Paterson–Stockmeyer reaches degree 36 with the same 10 matrix products: residual about 0.72, slightly
below the quadratic arm's 0.76 (slide 5's notes)".

**Every other slide whose notes give a ratio to Chebyshev** (for example why 400, reliability, next):
one "If asked" bullet: "Chebyshev here is built one degree per product; against Chebyshev built with
Paterson–Stockmeyer (degree 36, the same 10 products), the quadratic arm is about 1.2 times (slide 5)".

## Worklist

- A new finding, the next free F label (F23 when this was written): "Chebyshev with
  Paterson–Stockmeyer". Body: the table above, the 1.18 times (1.11 to 1.24) and the residual
  comparison, the caveat (eigenvalue level only), the step 2 remark, Thomas's decision to keep the
  degree-10 reference, the source files.
- T62 says Paterson–Stockmeyer takes "about 2√m products for degree m". Make it exact: degree s² for
  2s − 2 products, so degree 36 for 10, and link the new finding.
- No long dashes anywhere.
