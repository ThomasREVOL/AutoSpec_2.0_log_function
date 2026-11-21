# Tuesday 24 November deck: detailed structure (Records, 20 November)

Written by Records (autospec-2-0-log-function-c8) from the head's brief, `sessions/tasks/2026-11-20_meeting_analysis.md`
(sections cited as "analysis, section N"), `Doc/Meeting transcript - 2026-11-20.md` (read entirely) and `CONTEXT.md`.
Numbers come from `phase1_logm/results/step2_plan_b.md`, `job_summary/2026-11-18/realistic_table/realistic_table.md`,
`phase1_logm/results/step2_oracle.md`, `step2_first_runs.md`, `step2_fixed_accuracy.md`, `step2_baselines.md` and
`job_summary/2026-11-15/methods_by_kappa.csv`. Every plot and number below is marked **existing** (file given) or
**Code** (to be produced; the exact data are in section 6, "For Code"). Nothing is edited in the deck yet.

Audience and use: Michael (leaves early, no technical detail), Oleg, Shenghao. So: main part 16 slides, efficient,
results against the traditional baselines, then next steps; end slides (14) are for Oleg and Shenghao and backup for Michael.
Deck style as usual: title, headline, results only, notes as bullets (If asked last), plans labelled.

**Updated 20 November after Thomas's review** (via the head): context first, no highlight slide this week (an "In brief" slide
after the methods carries its content); cover good; WK with method 1 as a line, good; **no timelines** (steps and goals, no dates);
the GPU slide stays whatever the timing shows; continue in the same weekly deck; **slides 33 to 54 are not rewritten and not
reintroduced** (slide 33 is not an end slide); Oleg's pool wording confirmed (S12).

## 0. Thomas's decisions (20 November) and how they are applied

1. **Context before everything; no highlight slide.** Order: cover, context (4 slides), the three methods, the GPU slide, then **"In brief"**
   as the conclusion after the methods (Thomas's preferred option), then the next steps and the questions. Everything that was to go on the
   highlight is carried by (a) the cost and reliability numbers under every method plot (S6 to S8) and (b) the "In brief" slide (S10): headline,
   one final plot with the three methods and the baselines, the two numbers, the open band, one sentence per method, what comes next.
2. **Cover: "Weekly meeting, 24 November".**
3. **The WK slide shows method 1 as a line** (absolute error, not a ratio).
4. **No timelines.** The next steps are shown as steps and goals (S11 to S15), in the agreed order, without dates; the "what is cut if time runs
   short" note and the "2 to 3 weeks" estimate are removed.
5. **The GPU slide stays (S9)**, presenting the timing honestly, whatever it shows (including "level with the eigendecomposition" or "slower").
6. **Same weekly deck.** Slides 28 to 54 (the 17 and 20 November material, including Thomas's restructure of 29 to 33) are not rewritten and not
   moved. Tuesday's section is appended after slide 54 (it replaces the v179 drafts 55 to 60) with its own cover. The context slides S2 to S5 are new
   slides that use the information of slides 30 to 32 with the fixes of Records' review; they do not reintroduce slides 33 to 54.

## 1. What of the current deck is used (v179 and Thomas's restructure)

| Existing | Verdict |
|---|---|
| Slides 28 to 32 (20 November context: cover, quadratic transition, first results, objectives and reference, oracle) | Stay as they are (the 20 November session). S2 to S5 below are new slides using their information with the fixes of Records' review (headline and Chebyshev row, page numbers, the "s2" labels, the plot standard); the old slides are not moved or reintroduced. |
| Slides 33 to 54 (methods tried, one slide per method, comparison, oracle, plans, questions, backup) | Not rewritten, not reintroduced (Thomas). Their information may feed notes and end-slide numbers. Slide 33 is not an end slide. |
| v179 slides 55 to 60 (Records' draft of 24 November) | Replaced by the new section. 55 highlight: dropped (it plots ratios to the table; no highlight this week). 56 networks against the table: end slide E10 (numbers valid). 57 stage 3: end slide E11 (valid). 58 information: end slide E12 (valid). 59 selector: its A/B/C box is the skeleton of S8. 60 questions: replaced by S16. |

## 2. Plot standard (every plot of the deck's new section)

- **One plot per comparison.** x: condition number, 5 points, 1e2 to 1e6. y: relative Frobenius error of log A,
  ‖X − log A‖_F / ‖log A‖_F, log scale, median over the matrices at that κ (float32 dense recurrence; reference
  log A from the float64 eigendecomposition). No ratios, no ratio to method 1, no table: the numbers are written on the
  points (small font, placed above or below the line to avoid collisions; fallback: only the focus line and the
  Chebyshev-PS line carry numbers if the figure is unreadable, and Code provides all values in a CSV).
- **Data sets.** Solid markers: T94 and held-out pooled (38 matrices; 8, 8, 8, 8, 6 at κ = 1e2 to 1e6). Hollow markers
  (same colour): the validation family (12 matrices; 3, 3, 2, 2, 2 per κ). T94 and held-out separately only in the end
  slides. Footnote on every plot: matrices, counts per κ, "median per κ".
- **Lines (colour = role, fixed across the deck).** Focus method: thick blue. Previous best: grey (WK when presenting the
  table; the table when presenting the selector table; method 1 when presenting WK). Traditional baselines, same
  information as ours: Chebyshev-PS at 10 products (green), product-only ISS at 10 products (brown; setup in a
  footnote), the 1024-term series (black dotted; 62 products, no spectral information), float32 eigendecomposition
  (dark, dash-dot; the most used method and the accuracy reference). Ceilings (thin, dashed, labelled "ceiling, not
  methods"): per-matrix oracle (orange) and interval-only fit (purple). Say once on the slide that the table realizes
  the interval-only fit (table / interval optimum 0.96 and 1.02, `step2_oracle.md`).
- **Two numbers under every method plot.** Cost: mean over κ = 1e2 to 1e6 of the products Chebyshev-PS needs to match
  our 10 (existing, T94: WK 19.4, table 24.4, selector 24.8, from per-κ 10, 16, 20, 25, 26 / 12, 19, 24, 30, 37 / 12, 20,
  24, 30, 38; Code recomputes on T94 and held-out pooled). Reliability: share of the 10,133 generated matrices with
  κ ≥ 1e2 worse than the 1024-term series (existing: table 37, 0.37%; selector 24, 0.24%; Oleg's target 0.1%; WK, Chebyshev-PS
  and ISS by Code). Below κ = 1e2 is not a priority (Oleg), so it is excluded from both and said once.
- **Code's numbers have arrived** (`phase1_logm/results/deck_2026-11-24.md`, `job_summary/2026-11-24/`): use these in the slides. Cost, pooled T94 + held-out: selector 24.7, table 24.1, WK 18.9
  (method 1 16.7). Reliability (κ ≥ 1e2, of 10,133): selector 24 (0.24%), table 37 (0.37%), WK 72 (0.71%), Chebyshev-PS 10 products 63 (0.62%), ISS 10 products 100%.
  Float32 eigendecomposition: 1.3e-5, 7.9e-5, 4.4e-4, 1.7e-3, 5.6e-3 at κ = 1e2 to 1e6 (the selector table is below it at 1e2 and 1e3, 5 to 9 times above from 1e4 up).
- **Caveat to state once** (analysis, section 4): the interval-only fit was fitted on the mixed training spectra, so it
  is not a hard ceiling for a method trained on realistic shapes (the selector table is 0.59 to 0.84 of the table on the
  validation family, so below the interval-only line there).

## 3. The deck, slide by slide

Provisional numbering of the new section (after slide 54); the cover is its first slide. Duration target for the main part
(S1 to S16): 20 to 25 minutes. Michael's path: S1, S4, S6 to S8, S10, S11, S15, S16.

### Main part

**S1. Cover.** "Weekly meeting, 24 November". Notes: order of the session; slide numbers; every plot of the section is an absolute error, no ratio.

**Context (4 slides), "where step 2 stood on 10 November"**

**S2 (C1). Step 2 on 10 November: the learned logarithm against classical baselines.** Reuse slide 30 after the fixes.
- Headline: "On built matrices, 10 learned products score 2 digits better than the 1024-term series; the fair classical
  baseline, Chebyshev with the true extremes, needs 7 to 18 products for the same accuracy."
- Content: the score table with rows learned quadratic (2.01 to 2.23, 1.7 to 1.9% worse), linear AutoSpec (about 0, 50 to 54%),
  ISS at 10 products (−0.85, 100%), ISS at 50 (2.58, 0), **Chebyshev 36 at 10 products (0.84 median, 0.89 mean, 1.0% worse)**,
  the 1024-term series itself (62 products). Existing: `step2_first_runs.md` (by band and overall),
  `step2_fixed_accuracy.md` Table 1 (products to match), correction of 10 November. Products to match small bar chart
  (ISS 50, Chebyshev 7 to 18) optional.
- Notes: score definition (−log10 of the squared error ratio, 2 = error 10 times smaller); built matrices defined;
  the small-κ failures (all below κ = 1e3); the "5 times fewer" holds against ISS only; Chebyshev fails less often (1.0%)
  than the learned model (1.7 to 1.9%) at equal cost but is 1.0 to 1.3 digits less accurate.

**S3 (C2). Real matrices: divergence, the reference, the objectives.** Reuse slide 31 after the fixes.
- Headline: "Trained on generated spectra the model diverges on 19 of 25 real matrices; fed only λmin and λmax it does not."
- Content: plot of step 2 as trained and method 1 on T94 (existing: the slide 31 figure, absolute error; labels "3 of 5 ...
  diverged"), left graph (failures per κ band, built, target 0.1%), the objectives list with Oleg's numeric target.
- New: plot P2, normalized spectra (training mix, T94, held-out, validation family: 5th largest / λmax and the sorted
  normalized spectra), the answer to Shenghao's request at 32:29 and 33:06. **Code**.
- Notes: why it diverges (5th largest eigenvalue 0.03 to 0.56 of λmax against about 0.94 in training); "26 of 30" in the
  meeting was 19 of 25; method 1 defined as the same network with λmax five times and λmin five times as input
  (a diagnostic); what we tried to improve (one line; the one-slide-per-method material is slides 34 to 47, not repeated).

**S4 (C3). The metric and the traditional baselines.** New.
- Headline: "One metric, relative error of log A, and four traditional baselines on the same real matrices."
- Plot P3: baselines only, T94 + held-out + validation family: 1024-term series, Chebyshev-PS 10 products, ISS 10 products,
  float32 eigendecomposition. **Code**.
- Content per baseline (one line each): series (Mercator, 62 products, no spectral information); Chebyshev-PS (one
  interpolant of degree 36 on [λmin, λmax], 10 products by Paterson-Stockmeyer; not quadratic); ISS (square roots by
  coupled Newton-Schulz then a series; product-only at 10); eigendecomposition (float32; the most used method).
  The cost number and the reliability number defined here.
- Notes: details are in E4 to E6; the reference for the error (float64 eigendecomposition; logm agrees to 1e-14 to 1e-12).

**S5 (C4). What could the recurrence reach? The oracle and the interval-only fit.** Rebuilt slide 32.
- Headline (no ratio on the slide): "Better coefficients are worth one to two orders of magnitude in error at κ ≤ 1e4; the interval alone already gives most of it."
- Plot P4: oracle (T94: 1.9e-6, 4.9e-5, 8.7e-4, 5.8e-3, 2.9e-2; pooled 1.7e-6, 4.7e-5, 7.8e-4, 8.1e-3, 3.2e-2) and
  interval-only fit (pooled 4.2e-6, 8.3e-5, 1.9e-3, 1.3e-2, 5.7e-2) as the focus lines, with Chebyshev-PS, series,
  eigendecomposition for scale. Existing: `step2_oracle.md` Parts 1 and 3 (pooled medians); per-set and validation family
  values **Code**.
- Content: the two definitions (draft text given in Records' review of slide 32): oracle = 130 coefficients fitted on the
  test matrix itself (Adam then L-BFGS, several starts, float32 evaluation), a ceiling, not a method; interval-only fit =
  one set per interval fitted on 128 training spectra with that interval, never on the test matrix, a lookup table in
  principle. Shape is worth the remaining 2 to 4 times (1.7 to 3.7).
- Notes: both local fits (upper bounds on the reachable error); float32 = float64 (1.00); gap depends on the spectrum
  (Shenghao: uniform spectra in large dimension close it; spikes and gaps open it); not reachable by any method that shares
  coefficients across matrices (transfer diagnostic, E11).

**Best methods (3 slides, the timing slide, then the conclusion)**

**S6 (M1). WK, the best network.** Title: "WK: the best network".
- Headline: "A 64-unit network reading only λmin and λmax, trained on realistic shapes at the right condition numbers,
  beats the first reference and holds on 4 seeds, but stays above the table."
- How it works (A/B/C box format of slides 34 to 47, one box): input (log λmax, log λmin), hidden layer 64, 13 coefficients per
  step, 10 products, loss log r + 0.3 max(0, log r)², training mix K.
- Plot P5: WK in focus, method 1 as previous line, baselines, ceilings. Existing errors: `methods_by_kappa.csv` (WK, s2int);
  baselines **Code**.
- Cost 19.4 (to recompute); reliability: **Code** (WK roughly 0.7 to 0.8% of the 10,133).
- Notes: held-out check, 4 seeds (quality varies 2 to 3.5 times), why not wider or deeper (E10 summary), why precision
  limits it (bends, E7).

**S7 (M2). The coefficient table.** Title: "A table of coefficients on log κ".
- Headline (no ratio on the slide): "One row of coefficients per condition number, fitted in float64 and linearly interpolated: continuous, 10 products, no network, and it reaches the interval-only ceiling."
- How it works: A rescaled to λmax = 0.5 (exact), 123 rows (20 per decade, κ 1.26 to 1.6e6), each fitted on 128 training
  spectra at that κ from WK's coefficients; linear interpolation in log κ; exactly a 64-unit ReLU network with the weights
  set from the table (1.00 on all 38 matrices). Not a discrete choice, not reinforcement learning.
- Plot P6: table in focus, WK previous, baselines, ceilings. Existing errors: `methods_by_kappa.csv` (arm "table"); baselines **Code**.
- Cost 24.4; reliability 0.37% (existing: 37 of 10,133).
- Notes: why continuous (answers Oleg's concern at 1:22:21: an embedding layer can train through it); the family switch at κ = 28
  (seed 8000's family below, 8100's above); 17.8% worse than the series at κ = 1e2 to 3e2, none above.

**S8 (M3). The selector table.** Title: "Selector table: realistic rows and a free probe".
- Headline: "Rows refit on realistic shapes, a second set refit on generated spectra, and φ1 from the trace choosing between them
  improve on the table at no product cost."
- How it works (A/B/C box): the v179 slide 59 text is the skeleton. Input λmin, λmax and φ1 = −log(tr A / (n λmax)) / ln κ.
- Plot P7: selector in focus, the table previous, baselines, ceilings, T94 + held-out + validation family. Selector absolute
  errors **Code** (existing as ratios to the table: validation 1.00, 0.59, 0.64, 0.71, 0.84; T94 1.00, 0.78, 0.97, 0.86,
  0.92; held-out 1.00, 0.76, 0.89, 0.82, 0.90; `realistic_table.md`).
- Cost 24.8; reliability 0.24% (24 of 10,133); worse than the series at κ = 1e2 to 3e2 11.5% (table 17.8%).
- Notes: nothing at κ = 1e2 (a mixed row cannot move: 5 of 512 extreme realistic spectra pin it); only the family label
  transfers (E12); Shampoo L at κ = 1e3 gains under no variant; no divergence.

**S9 (M4). Product-only methods on a GPU.** Title: "Wall time against the eigendecomposition". **Kept whatever the timing shows** (Thomas).
- Headline written after Code's timing (section 6, item 10), stating exactly what it shows: where ours is faster than float32 eigh and logm
  (large n, batches, low precision), where it is level, where it is slower, with the accuracy at each precision. No speedup claim beyond the data.
  Existing (T94, small n): eigh is about as fast as ours up to n = 2000 (`step2_realistic_dense.md`). **Do not reuse the old line "the eigendecomposition is 10 to 1000 times
  more accurate"** (head, 20 November, from Code's float32 results in `phase1_logm/results/deck_2026-11-24.md`): in float32 against float32 the selector table is more accurate
  than eigh at κ = 1e2 and 1e3 (3.9e-6 against 1.3e-5; 4.1e-5 against 7.9e-5) and 5 to 9 times less accurate from 1e4 up; Code is reconciling the old claim. State the accuracy
  comparison per κ, on the plot, with Code's numbers; the default headline is "cost is counted in matrix products; wall time is level with the eigendecomposition up to n = 2000"
  plus the accuracy statement per κ.
- Plot P8 (**Code**): time per matrix against n (and batch), float32 and bfloat16/float16, ours (selector table), Chebyshev-PS,
  eigh, logm.
- Notes: why products are the cost (matrix-matrix products are what GPUs do well; the eigendecomposition is hard to batch and has no low-precision
  version); the machine, the warm-up, the medians; the cases where it loses, stated plainly.

**S10. In brief (conclusion).** Title: "In brief".
- Headline: "With the same 10 matrix products, a table of precomputed coefficient sets, chosen by condition number and one free probe, is more
  accurate than the best traditional product-only method on real matrices; Chebyshev needs about 25 products to match it." (Wording final after Code's numbers.)
- Plot P1 (the final comparison): selector table (thick blue), table (blue), WK (grey), Chebyshev-PS 10 products, ISS 10 products, the 1024-term series,
  float32 eigendecomposition; T94 + held-out pooled with the validation family alongside; numbers on the three methods, Chebyshev-PS and the
  eigendecomposition (ceilings are on S5, not repeated here). **Code** (data) from the existing method errors (`methods_by_kappa.csv`: table, WK, method 1,
  oracle) and `realistic_table.md` (selector, as ratios to the table: absolute = ratio times table error; Code stores absolute).
- Under the plot: cost numbers (WK 19.4, table 24.4, selector 24.8, to recompute) and reliability (WK, table 0.37%, selector 0.24%, Chebyshev-PS, ISS; Oleg's
  target 0.1%), one line per method (what it is, in one sentence), the open band (κ = 1e2 to 3e2: selector 11.5% and table 17.8% worse than the series),
  and the pointer to the next steps. Below κ = 1e2 is not covered (not a priority, Oleg).
- Notes: how to read the plot; what each line is; why the selector improves on the table (family label), why WK stays above the table (bends, E7); the GPU result in one
  line (S9); where we lose. Never the old "eigendecomposition 10 to 1000 times more accurate" line: say where the selector table is more accurate than float32 eigh (κ = 1e2, 1e3)
  and where it is less (5 to 9 times from 1e4 up), with Code's numbers.

**Next steps (5 slides)**

**S11 (N1). How to improve the existing methods.** Title: "Next: improve the existing method".
- Headline: "The open band is κ = 1e2 to 1e3 (Oleg's priority); below 1e2 is not a priority."
- Cards, each with the evidence: (1) the 1e2 to 3e2 band: selector 11.5% and table 17.8% worse than the series, oracle 5%, so
  room exists; (2) keep the table as the backbone ("AutoSpec level zero", Oleg): precise coefficients are what counts
  (0.1% off costs 2 to 5 times); (3) group the matrices (the family label already transfers, finer shape bins do not):
  the pool approach below; (4) more products only if asked (20 products give about half the error, Chebyshev keeps pace;
  budget as an input later); (5) more realistic training families, with the validation family kept separate.
- Notes: the points that did not work, in one line each (E10 to E12).

**S12 (N2). Oleg's pool of recurrences.** Title: "Step 1: a pool of recurrences with a selector".
- Headline: "Choose among candidate recurrences from exact spectral features, trained on the probability-weighted loss; Chebyshev in the pool."
- How it works (Oleg's message, wording confirmed by the head): (a) **build the pool** from near-optimal recurrences of many synthetic matrices (varied spectral
  properties, decays, condition numbers), cluster them, prune the ones never needed; (b) **backbone**: a network takes exact spectral features and outputs a softmax
  over the candidates, trained by minimizing the probability-weighted average of the candidates' losses (differentiable through the probabilities);
  argmax at inference; (c) **then train the embedding layer** on approximate spectral information, as in the linear case. Oleg wants it as the main baseline, or at
  least a benchmark for the other approaches. Possibly per step (as inverse scaling and squaring switches Newton-Schulz then Pade); Chebyshev as an algorithm of equal
  cost in the pool, so the method is never worse than Chebyshev.
- Why it is promising (our results): the table is already a pool of 123 rows chosen by κ, the selector table a pool of two families chosen by a free probe;
  interpolation between neighbouring rows is safe (about 13% loss).
- Caveats (our results; the head's points sent to Oleg): build the pool from group fits, not single matrices (a recurrence fitted to one matrix is 3.4 times
  worse on its nearest neighbour); realistic shapes in training; keep interpolation in κ; mix losses or outputs, not coefficients (halfway between two coefficient
  sets the error rises up to 8 times).
- Goal and first experiment: starting from the selector table's pool, soft selection among its rows with exact features; goal = at least the selector table on the
  validation family and never worse than Chebyshev-PS at the same products. Risk: medium (pool size and pruning).

**S13 (N3). Chebyshev inside the architecture, and approximate bounds.** Title: "Steps 2 and 3".
- Step 2 (Oleg): explicit Chebyshev formula (the interpolant coefficients, the Paterson-Stockmeyer structure) and an analytic
  check that our 13-coefficient step can represent it (known in the linear AutoSpec; never checked for the quadratic one).
  Goal: the formula slide (E4) and a yes or no with a fit residual. If yes, Chebyshev becomes a pool member
  by construction.
- Step 3 (Oleg: AutoSpec's other advantage): all table methods use the exact λmax and κ; test the sensitivity to an
  estimated κ (error against a κ perturbation of 5%, 10%, 25%, 2 times), then the embedding layer. Goal: the error as a function of the κ error, and a backbone whose embedding layer can be trained on it. Order: once the backbone
  structure is settled (Thomas). Risk: low for the sensitivity test, medium for the embedding layer (continuity helps).

**S14 (N4). Oleg's adaptive probe.** Title: "Step 4: an adaptive probe".
- How it works (analysis section 2, item 3): after a few iterations, Ritz vectors of the current iterate (the iterate is fine,
  Shenghao), their Rayleigh quotients vᵀAv on the original A plus residuals added to the input as iterations go (recurrent
  network). Different from our arm P (Ritz values of the iterate fed to a network that produces all coefficients: 1.02 to 1.65
  times the table, no better than M). Hard to train (Oleg); last in the order; interesting beyond the logarithm (CFD, linear case). Goal: a probe that grows with the iterations and beats the interval-only methods on spiky or gapped spectra (Shenghao: where AutoSpec helps).

**S15 (N5). Steps and goals.** Title: "Next steps and goals". **No dates** (Thomas).
- Headline: "Four steps, in this order, each with a goal; the first two make the table method a proper AutoSpec backbone."
- One table, four rows: (1) pool of recurrences with a softmax selector, starting from the selector table: goal at least the selector table on the validation family
  and never worse than Chebyshev-PS; (2) can our recurrence represent Chebyshev, analytically: goal a yes or no with a residual, and Chebyshev as a pool member;
  (3) sensitivity to an estimated κ, then the embedding layer: goal an error against the κ error and a trainable embedding on approximate spectra; (4) the adaptive
  probe: goal a probe that beats the interval-only methods on spiky or gapped spectra. A last row: improve the existing methods in the band κ = 1e2 to 1e3 throughout.
- Notes: the order was agreed on 20 November (pool first, estimated κ once the backbone is settled, adaptive probe last); what each step needs from the previous one;
  the paper's claim as it stands (results on real dense matrices against Chebyshev-PS and the eigendecomposition); the ICML deadline (about 20 January 2027) is
  mentioned in the notes only, not as a schedule.

**S16. Questions for Oleg and Shenghao.** Closed: Q23 (below κ = 1e2 not a priority, 1e2 to 1e3 must be resolved), Q24 (a table may be
part of the method). Open: (1) Q25 partly answered by Oleg's pool message: is a coarse probe (φ1 from the trace) enough as
AutoSpec's spectral information, or should the pool backbone read richer features first; (2) the pool's first experiment and
goals (S12, S15); (3) what the paper claims: results on real dense matrices against Chebyshev-PS and the eigendecomposition.

### End slides (for Oleg and Shenghao, backup for Michael)

Each slide: title, headline, one table or figure, notes with sources. Title slide "Backup: for Oleg and Shenghao".

**E1. Double checks: the answers.** Table: item (analysis, section 8), answer, source. Rows: 1 normalization (Code); 2 spectra plot
(Code; shown in S3, repeated here); 3 ISS setup (E5); 4 the slide numbers "26 of 30" (19 of 25), "0.67" (K / method 1 pooled at
κ ≤ 1e4) and "0.21" (K / method 1 at κ = 1e2 on T94): both exist and Thomas's numbers were right, the meeting mixed pooled and per-κ numbers (K / B is 0.39, W / B 0.48;
method 1 is weak at small κ, as Oleg cautioned: absolute errors at κ = 1e2 2e-4 method 1, 6e-5 WK, 5e-6 table); 5 Chebyshev against the series ("all but 1%": 1.0% worse at 10 products, built set;
0.7% for least squares; confirm on real matrices, Code); 6 Shenghao's diagnostic (Code); 7 main plot errors (S4 to S8 and S10, Code);
8 and 9 the two tests (E13).

**E2. The meeting's corrections (1/2).** First line, large: "Chebyshev-PS is not quadratic: one interpolant of degree 36 evaluated by
Paterson-Stockmeyer in 10 products; near optimal among degree 36 polynomials, not among all 10-product methods
(compositions reach degree 1024)." Then rows of analysis section 3 down to 29:xx: Chebyshev "does not beat AutoSpec" (it does
on real matrices: 12, 19, 24, 30, 37 products to match the table, WK 10, 16, 20, 25, 26; better below κ = 1e2), Polar Express
versus ISS (different methods; Polar Express is for the polar factor and inverse square root, not log), "refit per
spectrum" and "grid on the training mix" explained, "26 of 30" (19 of 25).

**E3. The meeting's corrections (2/2).** Rows from 38:xx on: ratio direction (below 1 is more accurate; now no ratios), K "0.67" and
"0.21" (not errors: pooled and per-κ numbers were mixed), "5 times" (right for K at κ = 1e2, 1 / 0.21; about 3 times for WK, 6e-5 against 2e-4; about 40 times for the table), the ISS setup, "I didn't compare method 1 with classical
methods on real matrices" (method 1 is now a line on S6), backbone and embedding swapped, the 0.1 to 0.3% comparison (WK against the κ-grid fits, not
the oracle; comparing coefficients is weak; 0.1% in a coefficient costs 2 to 5 times), "divided κ into subintervals" (that is the table),
"oracle 1000 to 300 5% worse" (κ = 1e2 to 3e2: oracle 5%, table 17.8%, selector 11.5%), "130 coefficients against 1024" (the cause is
float32), the orange line is a ceiling (a lower bound on the room, and not reachable by a method that shares coefficients), "Chebyshev beats
the series on all but 1%" (1.0% worse, built set), "no new results on Tuesday" (selector table, stage 3, arm D).

**E4. How Chebyshev-PS works.** Formula slide (Oleg's request): interpolant of log on [λmin, λmax] at d + 1 first-kind nodes, coefficients by DCT,
map to [−1, 1], evaluation in the Chebyshev basis by Paterson-Stockmeyer, cost s − 1 + floor(d/s) − [s divides d]
(d = 36, s = 6: 10 products), same information as our interval methods, float32 needs the same products at our accuracy.
Existing: `phase1_logm/tools/step2/cheb_ps.py`, `step2_fixed_accuracy.md`. Example of the coefficient values for κ = 1e3: **Code** (item 11).

**E5. The 1024-term series and the ISS setup.** Series: Mercator, log A = −Σ (I − A)^k / k (Higham 11.3), truncated at 1024 terms on A scaled so
λmax ≤ 1, 62 products, no spectral information. ISS: k square roots by coupled Newton-Schulz (a root of j iterations costs 3j − 3 products, 1 if
j = 1), then the Taylor series of log(I − B) by Paterson-Stockmeyer, times 2^k; about 289,000 sequences of roots searched, each chosen on separate spectra,
counts checked on dense matrices; caveats: fixed Newton-Schulz coefficients, Taylor not Padé, Oleg's remark that the method normally
computes the roots to machine precision. Existing: `step2_baselines.md` section A, `job_summary/2026-11-10/step2_iss_ns.md`; the configuration at 10 products **Code**.

**E6. How the table is built and why it is continuous.** Existing text (analysis, section 4); a small figure of one coefficient against log κ across the rows
(piecewise linear) **Code**; table / 64-unit network 1.00; family switch at κ = 28.

**E7. Why networks are imprecise.** Each hidden unit is max(0, a log κ + b): coefficients are broken lines in log κ; WK has 2 to 11 bends per step (4 to 22 of 64 units
ever active); dead units get no gradient; capacity verdict (the network can represent the table, training does not reach it); width and depth do not fix it
(W256 0.75 of WK, W1024 worse, D no better, spread switch points: best 2.65 times the table). Existing: `step2_plan_b.md`, v179 slide 56 table.
Shenghao's diagnostic result goes here (item 6).

**E8. Normalization and the spectra.** The scaling function used in training and in every evaluation (`utils.logm_loss.scale_factor`, simulated norm estimate ε = 0.5, seeded
by the matrix name), the check of every script (**Code**, item 1), and the spectra plot P2 (on S3).

**E9. The validation family.** Why it exists (the training mix cannot detect losses on real matrices), what it contains (Laplacian kernel on 2,000 CIFAR-10 images,
κ = 1e2 and 1e3; Shampoo factors L and R of a CIFAR-10 MLP, κ = 1e2 to 1e6; 12 matrices, frozen before any stage 3 result), how it was used (choices only; T94 and
held-out are the final test). Existing: `valfam_dense.py`, `bases.json`.

**E10. New results not shown on 20 November (1/3): networks against the table.** Reuse v179 slide 56 with the absolute-error caption; S_table, S_random, WK0, W256, W1024
(two learning rates), D.

**E11. New results (2/3): stage 3 and the transfer diagnostic.** Reuse v179 slide 57: lr 1e-5, validation family, transfer diagnostic (barrier 7.9 times, neighbour 3.4 times
worse), lr 1e-4 (4 to 18% worse than the table on real matrices).

**E12. New results (3/3): which information carries over.** Reuse v179 slide 58 (realistic-only row 0.56 of the table on the validation family,
mixed 1.00, finer bins nothing) and nothing else: the methods tried are slides 33 to 47 (not reintroduced).

**E13. New tests on the best methods.** Two panels: (a) timing against the eigendecomposition and `logm` (P8; S9's source); (b) κ = 1e7 and 1e8 (P9): errors of the selector
table, the table, WK, Chebyshev-PS, ISS, float32 eigendecomposition; what the table does where rows are clamped. **Code**.

**E14. Details still open** (honest list): "26 of 30" and "0.67"/"0.21" if not resolved by Tuesday; the Chebyshev "all but 1%" on real matrices; the analytic Chebyshev check;
the sensitivity to an estimated κ; anything Code reports as not reproduced.

## 4. Slide-count and time check

Main part: cover, 4 context, 3 methods, the timing slide, "In brief", 5 next steps, questions: 16 slides (S1 to S16). Backup: 14 end slides (E1 to E14), then the existing
17 and 20 November slides. Michael's path: S1, S4, S6 to S8, S10, S11, S15, S16.

## 5. After Code: filling the slides

Records builds each slide from this file and Code's data in this order: plots P3, P4 (S4, S5), method slides S6 to S8 with P5 to P7, the timing slide S9 (P8), "In brief" S10 (P1), end slides E1 to E14, next steps
(no data needed). Thomas reviews the deck himself (the head does not).

## 6. For Code: every plot, number, look-up and test, with the exact data needed

Common settings: matrices T94 (25: 5 per κ at 1e2 to 1e6), held-out (13), validation family (12, `valfam_dense.py`, `bases.json`), built set (10,240 spectra, dimension 1000,
`kappa_bands.py`). Error: relative Frobenius error of log A against the float64 eigendecomposition; float32 dense recurrence for our methods and Chebyshev-PS; same
scaling as training (`scale_factor`, ε = 0.5, seed by matrix name). Save per-matrix errors in a CSV (columns: set, matrix, κ, method, error, products) under
`job_summary/2026-11-24/`, plus medians per κ for T94 + held-out pooled (8, 8, 8, 8, 6 matrices) and for the validation family.

1. **Normalization check (E8, E1 item 1).** List every evaluation script that scales test matrices (`realistic_dense.py`, `heldout_dense.py`, `valfam_dense.py`,
   `realistic_table.py`, `netarm_eval.py`, `stage3_eval.py`, `step2k_eval.py`, `oracle_*.py`, `cheb_ps.py` baselines) and confirm each calls the same
   `scale_factor` as training (same ε, same seeding). Report any difference and its effect on the median errors.
2. **Normalized spectra (P2, S3, E8).** For the training mix (generator half, realistic-shape half, κ-matched, dimension 1000, as scaled in training), T94, held-out and the
   validation family, after the evaluation scaling: (a) sorted eigenvalues divided by λmax, log scale, median and 10 to 90% band per κ group; (b) the distribution of
   λ5 / λmax and of the bulk position φ1. One figure, two panels.
3. **ISS setup (E5, E1 item 3).** At the 10-product budget: the chosen configuration (k, roots, series terms), how its 10 products split, how it was chosen (separate spectra), and
   its float32 dense error on T94, held-out and validation family. Write up in 8 lines.
4. **The meeting's numbers (E1 item 4).** Confirm and give files for: "26 of 30" (T94: step 2 as trained diverges on 3, 3, 4, 5, 4 of 5 = 19 of 25; held-out?); K / method 1 pooled at
   κ ≤ 1e4 (0.67), K / method 1 at κ = 1e2 (0.21), K / B 0.39, W / B 0.48.
5. **Chebyshev against the series (E1 item 5).** Share of matrices worse than s_1024: Chebyshev-PS degree 36 at 10 products on the built set (κ ≥ 1e2 and all), and its error against the
   series' error on T94, held-out, validation family (absolute errors per κ), float32 dense.
6. **Shenghao's diagnostic (E7, E1 item 6).** On WK's training mix (the same spectra), the mean training loss of (a) WK's network coefficients, (b) the interval-only grid fits
   (`interval_grid.json`) at the same κ, (c) the table rows, (d) the per-spectrum oracle on a subsample: which is lower? State whether the earlier 2.5 times was measured on the
   training loss.
7. **Baselines and main plot data (P1, P3 to P7; S4 to S8, S10).** Per matrix and per κ, errors of: the 1024-term series (62 products, float32), Chebyshev-PS degree 36 (10 products, true extremes,
   float32 dense), ISS at 10 products (item 3), float32 eigendecomposition (`torch.linalg.eigh`, float32, log of the eigenvalues; and float64 as a reference line if useful),
   plus the oracle and interval-only fit errors per matrix and per set (existing: `oracle_t94.json`, `oracle_heldout.json`, `interval_opt.json`, `oracle_by_kappa.csv`), WK (seeds 8000
   and 8100, median), method 1 (`s2int`), the table (`table_by_kappa.csv`), and the selector table (SEL-G, absolute errors; `realistic_table/eval.json`).
8. **Cost number (S6 to S8, S10).** Mean over κ = 1e2 to 1e6 of the products Chebyshev-PS needs to match our 10 for WK, the table, the selector table, on T94 + held-out pooled
   (per κ, then mean); report T94 and held-out separately too (existing T94: 10, 16, 20, 25, 26 / 12, 19, 24, 30, 37 / 12, 20, 24, 30, 38).
9. **Reliability number (S6 to S8, S10).** Share of the 10,133 built spectra with κ ≥ 1e2 worse than s_1024 (floored at float32 precision, as in training) for: WK (seeds 8000, 8100),
   the table (37, 0.37%), the selector table (24, 0.24%), Chebyshev-PS 10 products, ISS 10 products; for context the same share in κ = 1e2 to 3e2.
10. **Test 1: timing (S9, E13).** Wall time (GPU 3090, CPU), median of at least 7 runs after warm-up, same input matrices: n = 256, 512, 1024, 2048, 4096, 8192 (as memory allows); batches
    of 1, 16, 64 matrices at n = 256 to 1024; float32, and bfloat16 or float16 for ours and Chebyshev-PS (the eigendecomposition has no low-precision version: state it); methods: selector
    table, table, WK, Chebyshev-PS, ISS at 10 products, `torch.linalg.eigh` (GPU float32, CPU float64), scipy `logm` (CPU). For each timing the accuracy at that precision. The slide is kept whatever the result
    (Thomas): report the faster, level and slower cases with the accuracy at each precision.
11. **Chebyshev formula (E4, Plan 2).** For κ = 1e3 (λmax = 0.5) the 37 Chebyshev coefficients of the degree 36 interpolant, the Paterson-Stockmeyer decomposition (s = 6, block structure), and the
    product count, so the formula slide carries real numbers. Optional by Tuesday, required for the plan: a numerical check whether our 10-step, 13-coefficient recurrence can
    reproduce this polynomial (fit the recurrence's polynomial to the Chebyshev interpolant at the eigenvalues; report the residual against float32 precision).
12. **Test 2: κ = 1e7 and 1e8 (E13).** Build matrices at κ = 1e7 and 1e8 as in the validation family (Shampoo-like shapes by ridge or power, plus built spectra), 5 per κ, defined in float64 and
    scaled as in training; evaluate the selector table, the table, WK, Chebyshev-PS, ISS 10 products, float32 eigh (which may lose accuracy or return non-positive eigenvalues: report), with the
    table's rows clamped at κ = 1.6e6 and, as a diagnostic, with a row fitted at that κ. Report errors per κ and any divergence.
13. **The meeting's table of products to match for method 1 (E3).** Method 1's missing row: Chebyshev-PS and ISS products to match method 1 on T94 and held-out, and its absolute errors.
14. **Anything resolved differently from this file:** list in the HANDOFF entry so Records updates the slides.

## 7. Open points Records could not settle from the records

- "0.67" (K / method 1 pooled at κ ≤ 1e4, 14 matrices) and "0.21" (K / method 1 at κ = 1e2 on T94) both exist: Thomas's numbers and Oleg's "5 times" were right; the meeting mixed pooled and per-κ numbers (the head has fixed the analysis row).
- Reliability and cost for Chebyshev-PS and ISS on the generated matrices are not in the records (Code, items 8 and 9).
- The "Chebyshev beats the series on all but 1%": the 1.0% is for the built set at 10 products (`step2_first_runs.md`); no real-matrix version was found.
- Oleg's pool message: wording confirmed by the head (S12 follows its gist); Records has not seen the message text itself.
- One reading to confirm: slides 28 to 32 stay as the 20 November session and Tuesday's section is appended after slide 54 (section 0, item 6). If Thomas meant slides 29 to 32 to be reused in place for Tuesday, S2 to S5 would be those slides instead.
