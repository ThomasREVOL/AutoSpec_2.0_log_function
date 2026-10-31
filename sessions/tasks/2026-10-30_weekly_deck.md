# Task for Records, 30 October: the first weekly deck

**From:** the head session. **For:** the Records session. **Report back:** an entry in
`sessions/HANDOFF.md` and a message to the head with the deck's link.

## What and for whom

A slide deck for Thomas to present at the next weekly meeting with Oleg Balabanov, Shenghao Yang
and Michael Mahoney (probably Tuesday 3 November; ask Thomas if the date matters for the title).
It covers everything since Phase 1 opened on 27 October. Make it with the claude.ai slide-deck
artifact type (Artifact tool, `quickstart` with intent `slides`); it downloads as .pptx or PDF.
One deck per meeting, titled by its date; later weeks follow the same structure: decisions since
the last meeting, results with their figures, open questions and next steps.

Audience rules (from the memory files, which you share): short and big-picture, the result first
on each slide, plain language with only the numbers that carry the argument, every claim traceable
to the worklist. Michael reads the objective first, in plain language. No long dashes in text that
Thomas will say or send to the supervisors.

## Sources (all facts come from these; do not infer numbers)

- The Phase 1 worklist (link in `CONTEXT.md`), version 8 or later: T10 (the plan and the decisions
  of 27 October), D110 (the loss baseline), D111 (the design), D112 (the code and tests), D113
  (step 1, with its table and figure), D114 (the usability rule), F20, F21, Q15, T68.
- `CONTEXT.md` (the decisions of 27 October, in short form).
- `phase1_logm/DESIGN_T57.md` (the quadratic transition, section 1).
- The figure `phase1_logm/results/step1_convergence.png` (upload it to the deck; it is the step 1
  figure, with collapses per 50 epochs in its second row).

## Proposed outline (about 10 slides; adjust if a slide does not earn its place)

1. Title: AutoSpec 2.0, learning the matrix logarithm: the first week.
2. Summary: the plan agreed on 27 October; the quadratic transition designed, coded and tested;
   step 1 done (it trains, to about 13 times Chebyshev at equal cost, one seed of two unstable);
   a new usability rule; what comes next.
3. The plan of 27 October: the four steps (quadratic transition first, then the logarithm
   objective, knowledge only if needed, harder spectra), SPD only, ||A|| < 1, the loss and its
   Neumann-type baseline (D110: the truncated series with m = N + 1), cost in matrix products, the
   baselines.
4. The quadratic transition (D111): the step in one line, one matrix product per step, the
   linear step as the special case a = b = 0, degree 2^T after T steps against T + 1.
5. Code and tests (D112): what was built, the six tests in one line each.
6. Step 1, the experiment (D113): two arms at 10 matrix products, two seeds each, the hypothesis
   fixed beforehand.
7. Step 1, the result: the figure, with the table of the four runs.
8. What the figure says: the linear arm unsettled for 870 to 1070 epochs; the quadratic arm above
   100 within about 50 epochs; seed 7000 at 153 (12.8 times Chebyshev), seed 6000's 14 recovered
   collapses and its last one at epoch 1015.
9. The linear backbone trains the same way since Phase 0 (F21), and the new usability rule (D114):
   no collapse in the second half of the cool-down, the median model kept.
10. Open question (Q15): every collapse is P turning negative; specific to step 1's objective, or
    to the size of the quadratic coefficients?
11. Next: the 400-epoch test running (T68; its result is pending: leave a placeholder, the head
    will send the numbers), then the choice between moving to step 2 (T60, T61) and stabilising
    step 1 (T67). Questions for the supervisors: step 2 now or stabilise first; in T61, the penalty
    eigenvalue by eigenvalue or on the whole error.

When the deck is up, show Thomas the link and ask for his changes before calling it final.
