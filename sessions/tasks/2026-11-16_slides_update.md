# Records, 16 November: finish the slides for the meeting of 17 November

From the head, to be handed over by Thomas. Wanted before the meeting of Tuesday 17 November.

## Start

- Run `ListAgents`, write your name on the records line of `sessions/ACTIVE.md`.
- Read the weekly deck (https://claude.ai/artifact/2TH14b979vfXoqkomUngnL, v141 when this was written; read it, do not
  rebuild from memory) and the 15 November records entry in `sessions/HANDOFF.md` (slide layout 27 to 43, graph style).
- Your previous scripts still exist:
  `C:\Users\thoma\AppData\Local\Temp\claude\10a6cec9d336448a\98e7ba38-5a52-4eda-a3d6-77f89fcdcce2\scratchpad\w17\`
  (`figs.py`, `build.py`, `prev.py`). Copy them into your own scratchpad before changing them.
- Graph data: `job_summary/2026-11-15/methods_by_kappa.csv`. It now has rows for P (both seeds), WKM, WKP, WK20 and
  "oracle" (T94, heldout, built). WK is still its 2-seed median.
- Write-ups (check every number you put on a slide against them):
  - `phase1_logm/results/step2_wk_inputs.md`, "Results" (WKM, WKP);
  - `phase1_logm/results/step2_next_inputs.md`, "Results: arm P";
  - `phase1_logm/results/step2_wk_seeds_depth.md`, "Results" (WK's 4 seeds, WK20);
  - `phase1_logm/results/step2_oracle.md` (oracle check; grid data in `job_summary/2026-11-15/oracle/interval_grid.json`).

## Changes, in deck order

1. **Slide 28, highlight.** Keep WK as the headline. Add this week's two findings:
   - WK holds on 4 seeds: none diverges on a realistic matrix, every seed beats method 1 on all 15 T94 matrices up to
     κ = 1e4, and the 4-seed median is 0.33 of method 1's error (0.37 held-out).
   - The oracle check: with the same 10 products, coefficients fitted to each matrix are about 10 times more accurate
     than WK on realistic matrices at κ = 1e3 to 1e4. Most of the gap is how precisely the network sets its
     coefficients from λmin and λmax, not missing spectral information.
2. **Slide 40, P.** Redraw from the csv (now both seeds). Headline: the per-step Ritz values help against R (P / R 0.78
   at κ ≤ 1e4) but P stays behind method 1 on realistic matrices (2.18 at κ ≤ 1e4). Verdict: did not help. Notes: seed
   8000 alone gave 1.26; seed 8100 is worse; held-out 2.05 and 1.73.
3. **Slides 41 and 42, WKM and WKP.** Replace the placeholders, same layout as the other method slides, against WK as
   the control.
   - WKM (moments on WK): WKM / WK 1.31 (T94) and 1.12 (held-out) at κ ≤ 1e4; still better than method 1 (0.45, 0.41).
     Verdict: did not help.
   - WKP (per-step Ritz values on WK): WKP / WK 4.14 and 2.94 on realistic matrices, worse than method 1 (1.69); on
     built spectra above κ = 1e4, 0.66 to 0.88 of WK. Verdict: helped only in distribution.
   - Hypotheses and their outcomes are in `step2_wk_inputs.md`.
4. **New slide: WK's reliability, 4 seeds.** Table from `step2_wk_seeds_depth.md`, "WK's 4 seeds" (ratio to method 1
   per seed, T94, held-out, built). Headline: 4 of 4 usable, none diverges, quality varies 2 to 3.5 times between seeds.
   Notes, "If asked": we do not pick the best seed (no model is selected on test results); the spread fits the oracle
   finding (precision of the coefficients).
5. **New slide: WK20 (20 steps).** Graph from the csv, WK20 against method 1, with WK for reference. Headline: 20 steps
   cut the error about 2 times, but Chebyshev-PS keeps pace. Add the row "Chebyshev-PS products per learned product"
   for WK (1.0, 1.6, 2.0, 2.5, 2.7) and WK20 (0.50, 0.85, 1.10, 1.45, 1.60) at κ = 1e2 to 1e6. Verdict: more accurate,
   not cheaper per product.
6. **New slide: the oracle check.** Label it on the slide as a diagnostic: "fitted on the test matrix itself, an upper
   bound, not a method".
   - Graph, by κ, error over WK's: the interval-only fit (built: κ grid, 0.30, 0.34, 0.40 per decade; realistic: Part 3
     on all 38, see below) and the per-matrix oracle (csv rows "oracle": 0.28 to 0.44 per band on built spectra, 0.08 to 0.10 on
     realistic matrices at κ = 1e3 to 1e4).
   - Headline: the 10-step recurrence can do about 10 times better than WK on realistic matrices; a function of λmin
     and λmax alone already does about 2.5 times better; WK's coefficients are within 0.1 to 6% of that function.
   - Second point, visible on the slide, not only in the notes: below κ = 1e2 even the oracle is worse than s_1024 on
     56 of 60 built spectra (WK 60 of 60). So beating s_1024 in every κ band (Oleg's target) is out of reach below 1e2
     with 10 steps, whatever the input. From κ = 3e2 up the oracle never fails.
   - Part 3 on all 38 realistic matrices is still running at Code (final `step2_oracle.md` expected this afternoon).
     Until then, use a labelled placeholder for the realistic interval-only points; do not use the 5-matrix numbers.
7. **Table slide (was 43).** Add rows WKM, WKP, WK20 (mark "20 products") and the oracle (greyed, footnote
   "diagnostic, fitted per matrix"). Keep the other rows as they are.
8. **Next-steps slide, labelled "Plans".** Proposed by the head, Thomas confirms before the deck is final:
   - make the coefficient map precise: a coefficient table on log κ fitted on training spectra only, then fine-tuning
     WK at a low learning rate; both compared with Chebyshev-PS at the same products;
   - below κ = 1e2, where 10 steps cannot reach s_1024: a classical method there, or more steps;
   - richer inputs on hold until the map is precise.

## Rules

- You write the deck; Code owns the results files and the csv. If a number disagrees with a write-up, say so in
  your report rather than choosing.
- Page numbers continue from slide 26; renumber the slides after the new ones.
- Report: a short HANDOFF entry (deck version, slides changed) and a message to the head
  (`sessions/ACTIVE.md`, head line). Then the worklist: results of WKM, WKP, P, WK's seeds, WK20 and the oracle check,
  with new labels from D154 (next free labels are in `CONTEXT.md`, "Records"); report the labels you used.
