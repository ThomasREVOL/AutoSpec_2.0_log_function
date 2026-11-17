# Records, 16 November (evening): slides for 17 November, Plan B and what is missing

From the head, asked by Thomas. Wanted tonight, California time (the meeting is Tuesday 17 November).

**Thomas is reviewing the deck at the same time and may edit it.** Read each slide right before you change it, keep
any edit of his, and if a publish is refused because someone saved, merge onto their version; never force.

## 1. Slide 28, the highlight: add the comparison with the classical methods (Thomas)

Thomas wants the first slide to show the comparison with the traditional methods, not only WK against method 1.

- Add a graph: matrix products a classical method needs to match each learned method's error, by κ, on T94's 25
  realistic matrices. Source: `job_summary/2026-11-15/oracle/oracle.md`, Part 1, T94 table, columns "Chebyshev / ISS-NS
  for oracle | for WK | for method 1".

  | κ | 1e2 | 1e3 | 1e4 | 1e5 | 1e6 |
  |---|---|---|---|---|---|
  | Chebyshev-PS to match method 1 | 9 | 14 | 16 | 21 | 22 |
  | Chebyshev-PS to match WK | 10 | 16 | 20 | 25 | 26 |
  | Chebyshev-PS to match the oracle (diagnostic) | 13 | 19 | 27 | 36 | 38 |
  | ISS-NS to match method 1 | 45 | 50 | 50 | 50 | 55 |
  | ISS-NS to match WK | 45 | 60 | 50 | 60 | 70 |
  | ISS-NS to match the oracle (diagnostic) | 50 | 70 | 80 | 100 | 100 |

  - Lines for method 1 and WK, a reference line at 10 (what both use), and the oracle as a dashed line labelled
    "ceiling: coefficients fitted per matrix, diagnostic". Chebyshev is the main panel (same spectral information as the
    network: the fair comparison); ISS-NS as a second panel or the existing table.
  - Keep WK against method 1 visible too (smaller graph, or the numbers). You choose the layout; both must be on the
    slide.
- Notes: replace "A function of λmin and λmax alone ... is already 2.5 times better than WK" with the final Part 3:
  about 5 times better on the 38 realistic matrices up to κ = 1e4 (2.5 times is the grid's lower bound on training
  spectra). Add one line: a 3 times accuracy gain is worth only 2 to 4 Chebyshev products, because Chebyshev converges
  geometrically; that is why the product counts move less than the error ratios.

## 2. Slide 45, the oracle check: the classical comparison

- One line on the slide: Chebyshev-PS needs 13, 19, 27, 36 and 38 products to match the oracle at κ = 1e2 to 1e6 (WK:
  10, 16, 20, 25, 26). Same source as above.

## 3. New slide after 45: Oleg's target, band by band

- Title: "Oleg's target, band by band" (or similar). Target (D150): fewer than 0.1% of matrices worse than the
  1024-term series in every κ band.
- Table from `oracle.md`, built sample (60 spectra per band, 6 above 1e5), column "worse than s_1024":

  | κ band | WK worse than the series | oracle worse (float32 and float64) |
  |---|---|---|
  | below 1e2 | 100% | 93% |
  | 1e2 to 3e2 | 28% | 12% |
  | 3e2 to 1e3 | 2% | 0% |
  | 1e3 and up | 0% | 0% |

- Headline: met from κ = 1e3 up; out of reach below 1e2 with 10 steps whatever the input; the gap between 1e2 and 1e3
  is partly precision (the oracle fails less than WK there).
- Notes, "If asked": 60 spectra per band cannot certify 0.1%; the larger built set (10,240) gives WK 1.7 to 1.8%
  failures overall, all below κ = 1e2 (`step2_wk_seeds_depth.md` and earlier). Code's side check (oracle at 15 and 20
  steps below 1e2) will say whether more steps can reach it.

## 4. Slide 47, Plans: replace the draft with Plan B (Thomas chose it on 16 November)

Remove "draft". Source: `sessions/tasks/2026-11-16_plan_b.md` (Code's task).

- Title: "Next steps: Plan B". Headline: first make the network set its coefficients precisely, then add the spectrum's
  shape.
- Three stages (cards or rows), each with what it is, the expected result and its status:
  1. **Coefficient table on log κ** (the yardstick and the precise base). Fitted on training spectra only, from λmin and
     λmax. Expected: 4 to 5 times more accurate than WK up to κ = 1e4 (measured ceiling 5.1 times). Status: Code,
     started 16 November, local.
  2. **Train the same network precisely:** fine-tune WK (lower learning rate, larger batches). Expected: up to 5 times
     better than WK; how close it gets is the question. Status: cluster run after this meeting.
  3. **The AutoSpec network:** the precise base plus a small correction read from the spectrum's shape (moments,
     quantiles). Expected: up to 1.7 to 3.7 times better than stage 2, so up to about 10 times WK (the oracle's
     level). Status: after stage 2 works.
- One line under the stages: each is compared with Chebyshev at the same products, given the same spectral
  information. Side check: the oracle with 15 and 20 steps below κ = 1e2.
- Notes: why Plan B (the oracle check: about 5 times lost to precision, 1.7 to 3.7 times worth of shape; every shape
  input so far went through WK's imprecise map). "If asked: alternatives considered": train better only (no shape), the
  table alone (no network), or stop step 2 and move to harder spectra; Plan B was chosen because it is the one that keeps
  AutoSpec's point (reading more than λmin and λmax), and each stage gives a usable result.
- Footer: the new worklist to-dos (below).

## 5. New last slide: questions for Oleg and Shenghao

The previous meetings ended with a questions slide; this one has none.

1. Below κ = 1e2, even coefficients fitted per matrix cannot beat the 1024-term series with 10 steps (93% of built
   spectra). Which do you prefer: a classical method below 1e2, more steps there, or a target relative to float32
   precision in that band?
2. Plan B's precise base: is a precomputed coefficient table (from λmin and λmax) acceptable as part of the method,
   with the network learning only the shape's correction, or should the base also be a network (stage 2)?
3. Michael's results slide 3 uses method 1. Switch it to WK (3 times more accurate, confirmed on held-out matrices and
   4 seeds)? (Thomas may drop this question; ask him if unsure.)

## 6. Notes and numbering

- Cover notes: update the order (new slides), remove "the oracle's interval-only fit ... is still running" and "a
  draft: proposals, not yet confirmed".
- Renumber page numbers and slide references after the new slides.

## 7. Worklist

- Add to-dos from T96 for Plan B: stage 1 (table), stage 2 (fine-tuning WK), stage 3 (shape network), and the side
  check (oracle at 15 and 20 steps below κ = 1e2). Link `sessions/tasks/2026-11-16_plan_b.md`. Report the labels.

## Report

A HANDOFF entry and a message to the head with the deck version and the slides changed. If a number here disagrees with
its source file, report it rather than choosing.
