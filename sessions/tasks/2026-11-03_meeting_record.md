# Task for Records, 3 November: the meeting's record and next week's slides

**From:** the head session. Thomas has reviewed this. Sources: the transcript
`Meeting transcript - 2026-11-03.md` (repository root), `CONTEXT.md` ("Meeting of 3 November"), and
Code's task `sessions/tasks/2026-11-03_step1_baselines.md`. Report back as usual (a HANDOFF entry and a
message to the head with the deck and worklist versions and the labels used).

## 1. Worklist

Next free labels: T72, Q16, F24, D119, A29. Suggested use (yours to adjust):

**Meeting notes, A29 (3 November; Oleg, Shenghao, Michael until 57 minutes).** The points below, the
answers to this week's four questions, and Michael's directions in full (section 3).

Answers to this week's questions slide:
- Q1 (per-matrix penalty) and Q2 (scaling, rescaling, spectra): no objection. The supervisors leave
  implementation choices to Thomas; a change to an earlier decision is announced with its reason.
- Q3 (training stability, the rule, the schedule): Oleg: new experiments at 1300 epochs; do not optimise
  the training now, first get a good loss and baseline.
- Q4 (Newton-Schulz for step 1): yes, "we absolutely have to".

**New to-do items:**
- T72, quadratic runs at 1300 epochs, seeds 8000 to 8300 (Code, Part 0).
- T73, step 1 against matrix-product methods: Newton-Schulz, the Neumann series of degree 1024, a Polar
  Express-style composition, Chebyshev (three-term and Paterson-Stockmeyer), at matched cost and
  matched degree (Code, Part A; Oleg 1:02 to 1:03, Shenghao 1:25 to 1:31).
- T74, theory note for Oleg: what Newton's iteration (degree 2^d) guarantees against the best polynomial
  of degree 2^d, and how the speedup should depend on the condition number (head; Oleg 1:20, 1:50).
- T75, the speedup by condition number, on harder matrices (κ about 1e4 to 1e6), and whether the
  training should weight matrices by κ (Code, Part C; Oleg 1:46 to 1:47, 1:50).
- T76, robustness: fewer than 0.1% of matrices worse than the series, on a test set of about 10,000
  (Code, Part D; Oleg 41:48).
- T77, the quadratic transition in block-matrix form and its coefficients, for the next meeting (Records
  with Code's Part E; Oleg 43:56).

**Decisions:**
- D119: step 1 is not closed until compared with matrix-product methods (Oleg).
- D120: the step 1 comparisons, the condition-number study and the robustness test use 1300-epoch
  models; step 2 then starts and may go back to fewer epochs depending on how it trains (Oleg, Thomas).
- D121: robustness target, fewer than 0.1% of matrices worse than the truncated series (Oleg).
- D122: the reference in a loss must be spectrum-agnostic, so not Chebyshev (Oleg); Shenghao suggests it
  be of the same kind as the learned method (a Newton-Schulz-type recurrence, or a series of comparable
  degree). For step 1 this changes only the reported ratio; for step 2 it is decided after T73.

**Open questions (to the next meeting's slides, section 2):** Q16 to Q19 as listed there.

**Correction to F23 (my mistake, the head's):** the sentence saying the objective "weighs the most
ill-conditioned spectra most, the mean residual weighs every spectrum alike" is wrong. Replace it with:
"Chebyshev's score is about the same in every range of condition number (12.0 to 12.1); the mean residual
is pulled down by the well-conditioned matrices, where Chebyshev of degree 36 is already very accurate
(residual 0.15 below κ = 1000)." Also add: "Chebyshev's score grows about with the square of its degree
on these spectra (12, 43, 91, 154 at degrees 10, 20, 30, 40), so Chebyshev matches the quadratic arm at
about degree 40." The same correction applies to the sentence in slide 5's notes.

**Later, after the logarithm:** Michael's directions (section 3), as to-do items marked "after the
logarithm", or one item that lists them; your choice.

## 2. Next week's slides

**In the same deck,** after this week's last slide (questions, slide 11). Do not create a new artifact.
A new section, "Weekly meeting, 10 November", starting with a cover slide in this week's style.

Apply the pointers from this meeting (also in the memory `weekly-deck-style.md`):
- Open with a two-sentence highlight for Michael: what works and the headline number (Shenghao 1:49).
  Draft: "AutoSpec trains out of the box with a quadratic recurrence" and the result of T73 once known.
  Repeat the best result each week.
- Results before Michael leaves (he left at 57 minutes).
- Never show a planned item as if it were in use; label plans "planned" and put the objective actually
  used next to every result (step 2's loss shown before step 1's results confused everyone).
- Every loss shows where the learned parameters enter (Shenghao 42:18).
- Explain ratios in numerical linear algebra terms (iterations to an accuracy, condition numbers), and
  say what a ratio means.
- Compare at matched cost and at matched degree or search space, and say which.
- Representative figures with readable axes.

Slides to add now (the rest waits for Code's results and for Monday morning):
1. Cover.
2. The quadratic transition in block-matrix form (T77), beside the linear one (formula below; check the
   notation against the paper's Appendix A.1, eq. 10, in `../autospec_dev/Docs/`, and tell the head of
   any difference). The coefficient table from Code's Part E when it arrives.
3. Placeholders, titles only, for T73 (step 1 against matrix-product methods), T75 (by condition
   number) and T76 (robustness).
4. A draft questions slide, finalised on Monday morning:
   - Q16: "scaling the samples" (Oleg 1:43): weighting each matrix's loss by its condition number, not
     rescaling A (decision 3 excludes rescaling A by κ)?
   - Q17: the 0.1% target: for the final model on a large test set, or also as the collapse line during
     training (now 1%)?
   - Q18, an announcement rather than a question, after T73: the reference in step 2's loss, and why.
   - Q19, optional: which paper has the "section 3.1 on formalization" that Oleg mentioned (31:35)?
   Shenghao's Polar Express question goes by message this week, not on the slides.

**The block-matrix form** (from `quadratic_step` in `src/model/logm_model.py`):

State x_t = (p₁, p₂, p₃, I), starting from (A, I, I, I); every block is a polynomial in A, so they commute;
c = |c₄|.

Linear (AutoSpec): x_{t+1} = M_t x_t with

```
M_t = [ (αI + βA)/c   ηI/c   γI/c   0 ]
      [ I             0      0      0 ]
      [ ρI            0      I      0 ]
      [ 0             0      0      I ]
```

Quadratic: x_{t+1} = M′_t x_t + (1/c) e₁ (uᵀ x_t)(vᵀ x_t), where
- M′_t is M_t with β = 0 (the βA term moves into u);
- u = (a₁I, a₂I, a₃I, a₀I + βA), so uᵀx = L = βA + a₀I + a₁p₁ + a₂p₂ + a₃p₃;
- v = (I, b₂I, b₃I, b₀I), so vᵀx = R = p₁ + b₀I + b₂p₂ + b₃p₃;
- e₁ = (I, 0, 0, 0): the product enters p₁ only.

The quadratic part is the bilinear form xᵀ(u vᵀ)x, of rank one (D111's "rank-one form"); a general
quadratic transition would have a full matrix there. With a = b = 0, (uᵀx)(vᵀx) = βA·p₁: the linear step.
13 coefficients per step: the linear arm's 6 (α, β, γ, η, ρ, c₄) and 7 new (a₀, a₁, a₂, a₃, b₀, b₂, b₃).

Notes for the slide: Oleg asked for this form to compare with the paper's transition operators, and to see
which coefficients could be removed (possibly over-parameterised, easier to train, better
generalisation).

## 3. Michael's directions, to record for later (A29 and the "after the logarithm" items)

Writing and framing the paper:
- Get one result out of the door first; formalization can be a section near the end ("within this other
  framework we formalized it and got bounds"). Michael has a separate formalization project (notes
  coming: principles for numerical analysis, forward compatible with randomization, low precision and new
  objectives), with this work as an initial test case (0:48 to 1:31).
- Shenghao: the 2023 paper "Symbolic Discovery of Optimization Algorithms" (Lion) is remembered for the
  optimizer it found, not for the discovery method. So the logarithm algorithm must be good first; with
  extra time (about two weeks), wrap it in a framework people find exciting (1:35 to 4:30).
- Michael: the matrix logarithm alone is not "shiny" (many papers claim it); change the rules instead
  (4:31).
- Describe the method not as an algorithm for the logarithm but as one for dense linear algebra with
  iterative, complicated steps, where machine precision is out of reach (low precision) or not worth its
  cost; the logarithm is the illustration, chosen because it is hard (13:31 to 14:32).
- A "Figure 1" or table: the usual way (iterate with exact primitives to build the polynomial) against
  ours (approximate primitives, iterate differently, too complicated by hand, so automated) (13:53).
- Fit it in the AutoSpec or PRISM framework, or a new one (14:19).
- Stay backward compatible with numerical linear algebra readers: the BLAS-level statement, matrix-matrix
  against matrix-vector products (46:28).
- Solving one or two of these directions and wrapping them up already allows a much broader claim than
  "a better logarithm algorithm on an easy dataset" (38:35 to 39:19).

Experiments after the logarithm:
- Replace exact black boxes (inverse, inverse square root, left inverse or projection, orthogonalization)
  with approximate, low-precision ones (PRISM; sketching or Johnson-Lindenstrauss for orthogonalization),
  and learn how to iterate differently. Are these four primitives enough, or are others needed (inverse
  cube roots)? (14:46 to 18:54)
- Shenghao's "neural corrector": from an approximate oracle (an inverse square root to low accuracy),
  learn to compute the logarithm to a desired accuracy, as neural correctors do for PDEs on coarse grids
  (18:54 to 20:25).
- Oleg's backup (our step 3): keep the classical wrapper with approximate square roots from PRISM and
  learn a correction, possibly of PRISM's input; backpropagate through a fixed PRISM (each iteration a
  degree-5 polynomial; stable since the eigenvalues stay in [0, 1] and only square roots are needed)
  (20:32 to 28:57).
- Michael: do this primitive-based version even if end-to-end training works, show both, and claim it
  (29:06 to 30:05).
- Control and certification: end to end against certified primitives; attribute a failure to the step
  responsible (the verification and validation pipeline of scientific computing); an after-the-fact
  certificate from each box (for example a duality gap); a strict interface between the network box and
  the wrapper (31:10 to 38:00).
- Oleg: interpret what the network learned (38:00); formal verification (Lean) is unlikely for an
  algorithm containing a network, so find another way to characterise robustness (31:56, 35:44).
- Oleg: other matrix functions; AutoSpec "really auto": prescribe the function and get the algorithm
  (21:51).
- Michael: beyond linear algebra, iterative optimization (an inverse square root of a Hessian fed to
  conjugate gradient, log-barrier methods) and dynamical systems (30:13 to 31:35).
