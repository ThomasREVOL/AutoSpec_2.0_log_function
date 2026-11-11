# Records, 10 November: the meeting record, and Michael's talk deck (due Friday 13 November, noon)

From the head. Sources:
- the meeting recap (the recording was lost): `../autospec_dev/Docs/Meeting transcript - 2026-11-10.md`, with Michael's
  instructions for the deck at its end;
- the two source decks: `C:\Users\thoma\Downloads\AutoSpec Slides 15min.pdf` (21 pages) and
  `C:\Users\thoma\Downloads\main_20mins_version.pdf` (PRISM, 29 pages);
- CONTEXT.md (step 2 entries from "Step 2 built"), the weekly deck v128, the Phase 1 worklist, the Phase 0 record.

## 1. The worklist: the meeting of 10 November

Check the next free labels in the worklist first (CONTEXT lists T88, Q23, F36, D150, A32, but step 2 may have used
some). Add, under the meeting notes and the right status sections:
- **Decision (Oleg):** the objective for the log objective is uniformity over condition numbers: beat the 1024-term
  series on every κ band, with fewer than 0.1% of matrices worse than it. A method strong only at large κ is not enough.
  Runs that fail to train matter less than this uniformity. Small κ (below about 500) is worth studying, because it
  shows what the method lacks.
- **To do:** the comparison at fixed accuracy (products and time needed to reach a given accuracy), due today, with
  Code (`sessions/tasks/2026-11-10_fixed_accuracy.md`); the speed table with accuracy as the target (Oleg misread the
  error under each time as an error on the time); check the step 2 results before building on them (Oleg's concern);
  then the loss work for uniformity (the penalty), training on other spectra and without the true spectrum.
- **To do:** Michael's talk deck, due Friday noon (item 2 below).
- **Admin:** the recap goes to Oleg (Thomas, with the head's summary) and to Shenghao (every meeting record goes to him).
- The questions slide was not reached; nothing changes on it.

## 2. Michael's talk deck (new deck, not the weekly one)

Michael (10 November, 13:36): "about 12 pages: ca. 3 pages motivation from the AutoSpec Deck; ca. 3 pages of Framework in
the Autospec Deck; ca. 3 pages of how PRISM might fit in; ca. 3 pages of empirical results. Remember, this is high-level,
not a detailed technical seminar, so we don't need every detailed figure. By Fri noon if possible." He asked for ppt,
Google Slides or Keynote: use the Slides artifact type, which downloads as .pptx.

Audience: Michael presents it at a conference next week, introducing AutoSpec, PRISM and the initiative. So it is his
talk, in his voice: high level, few figures, one idea per slide, speaker notes in bullets that he can use. Thomas's own
work enters through the results section.

Proposed outline (head's; Thomas may change it before you start, so show him the outline first):
1. **Title.** Leave the title and author list for Michael to set (a placeholder naming both projects).
2. **Motivation (3), from the AutoSpec deck:**
   - fundamental primitives: convolution, attention, iterative matrix functions (AutoSpec p. 4);
   - why iterative matrix functions matter in NLA and ML, merged into one slide (AutoSpec pp. 5 and 6, with the PRISM
     deck's table of matrix functions in deep learning, PRISM p. 3, as the ML examples);
   - limits of classical polynomial filters, hence automated discovery (AutoSpec p. 7).
3. **Framework (3), from the AutoSpec deck:**
   - the learned algorithm: spectral probe, neural engine, recurrence (AutoSpec pp. 10 and 11, one figure);
   - the engine and the transition operators (pp. 12 and 13, shortened);
   - self-supervised training: the objective against a baseline, synthetic training matrices (p. 14).
4. **How PRISM fits in (3):**
   - PRISM in one slide: refit one coefficient of a classical iteration to the current spectrum, cheaply, by a
     randomized sketch (PRISM pp. 7, 8 and 12);
   - why adaptivity matters: one figure (PRISM p. 13, the speedup against σmin);
   - how the two fit together, as a proposal for Michael to check: AutoSpec learns the whole coefficient sequence
     offline from a coarse probe; PRISM adapts online, inside the iteration, without spectral bounds. Points of contact
     already in the project: AutoSpec's quadratic transitions express Newton-Schulz and Polar Express type iterations
     (AutoSpec p. 21); a learned correction around approximate square roots in PRISM's style is the planned backup for
     step 3 (meeting of 3 November, point 7); and the framing as a template for dense linear algebra with approximate
     primitives (same point). Mark this slide clearly as the part Michael should review.
5. **Empirical results (3):**
   - AutoSpec's results in one slide (pp. 16 and 17, one figure each at most), with one line on Phase 0: the
     preconditioners' results held up under the robustness checks across seeds and spectra (take the wording and
     numbers from the Phase 0 record, high level);
   - quadratic transitions for the inverse (step 1): the learned 10-product recurrence against the best classical
     composition at the same cost, by condition number (from the weekly deck's highlight, slide 13, simplified);
   - the matrix logarithm (step 2), labelled **first results**: "10 learned matrix products match about 50 of the
     classical product-only method (inverse scaling and squaring)", 2 to 3 times faster on GPU from n = 2000; the open
     point in one line (small condition numbers). Oleg asked to check these results first, so this slide stays in only
     if Thomas confirms it before Friday; prepare it, flagged.
6. Optionally a closing slide: next steps (uniformity over condition numbers, inference from the probe, other matrix
   functions), one line each.

Constraints:
- About 12 slides plus the title; no slide with more than one table or figure.
- Figures from the two PDFs: render the pages (the pdf skill) and crop the figure; no screenshots of whole slides with
  their old headers. Credit PRISM and AutoSpec figures to their papers in small print.
- Numbers only from the result files and the weekly deck, rounded for a talk.
- No em or en dashes in titles and notes (Michael and Oleg will read it).

Deliver: the outline to Thomas first; then the deck; a HANDOFF entry; the link to the head.

## 3. After Code's fixed-accuracy result

Update the weekly deck's slide 24 (speed) with the second table (accuracy as the target), the error in its own labelled
column, so the misreading cannot recur. Code's file: `phase1_logm/results/step2_fixed_accuracy.md`.
