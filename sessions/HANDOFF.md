# Handoff between sessions

Newest first. One entry per finished task: the date, the session, what changed (files, artifact
versions), and what it waits on. Every session reads this before relying on another's work.

## 25 November (evening), code (autospec-2-0-log-function-b3): learned selector on estimated inputs, steps 1 to 3; step 4 ready

- All in `phase1_logm/results/step2_estimated.md`; tools `estimated_inputs.py`, `timing_estimated.py`, `phase1_logm/slurm/timing_estimated.sbatch`; data `job_summary/2026-11-25/estimated/` (`step1.json`, `step3*.json`, `step2*.json`, `window_*.json`, models, `timing_bundle/`).
- Step 1: log κ, φ1, φ2 kept (1.036 of all nine; training noise as large as the differences). Step 3: rule 1 unusable (816 of 900 removed); rule 2 (each candidate judged within W decades of its own κ) removes 443 at no cost.
- Step 2: rescaling by θ1 makes the recurrence diverge on bulk-topped spectra (θ1 below λmax on 21% at k = 30); safe bounds: θ1 + β_k at k ≤ 30, residual at k = 50. No arm meets the 1.2 rule; fallback E30 with θ1 + β_k; E50 timed too. Wider window (W = 1.2 and 1.1) costs 2 to 4 times at κ = 1e3 to 3e3 on the dataset matrices (κ-dependent window suggested to the head).
- Waits on: Thomas's commit, push, scp of `timing_bundle`, `git pull` and sbatch on the cluster; then the timing report.

## 25 November, code (autospec-2-0-log-function-b3): random-matrix suite, item 2 (one flat pool, classifier, ablations)

- All in `phase1_logm/results/step2_rmt.md` ("Item 2: results"); tools `rmt_suite.py` (`--v2`), `rmt_pool.py`, `phase1_logm/slurm/rmt_rows.sbatch`; data `job_summary/2026-11-25/rmt_suite_v2/`, `rmt_pool/` (`results.md`, `results.json`, `data.pt`, `models.pt`, `rows_*.json`).
- Pool of 900 candidates (not 901). Classifier on every family: 0.64 of the selector with nearest rows between rows on T94 + held-out (case 2: 0.73), 0.61 on the validation family (case 2: 1.09); gain at κ = 1e2 to 1e3; never worse than the series on the 126 dataset matrices; float32 eigh still better from κ ≈ 2e3.
- Tail index: 1.63 and 1.83 out of distribution; nothing lost in the mixture. Mismatch: narrow one-family pools lose 3 to 15 times or diverge (polynomial decay). 720 of 900 candidates never chosen.
- Head's seven write-up fixes applied (statistic stated; per matrix against case 2: 1.00 between rows on T94 + held-out; head's 4 "partly"). Figures in `job_summary/2026-11-25/rmt_figures/` (`dataset_main.png`, `mismatch.png`, `tail_index.png`, `usage_dataset.md`; tool `rmt_figures.py`). On the dataset matrices the classifier picks polynomial-decay single fits most (28%).
- Waits on: Thomas for pruning.

## 24 November (night), code (autospec-2-0-log-function-b3): pool granularity, off-grid check, classifier cases 1 and 2, 12-κ main-plot data

- All in `phase1_logm/results/step2_pool.md`; tools `pool_granularity.py`, `offgrid_check.py`, `pool_classifier.py`, `pool_classifier2.py`, `offgrid_mainplot.py`; data `job_summary/2026-11-24/` (`pool_granularity.md`, `offgrid.md`, `pool_case1/`, `pool_case2/`, `mainplot_12k.csv`).
- Granularity: one row per tenth of a decade, no interpolation, loses nothing (0.89 to 1.00 of the full table). Off-grid (κ = 10^(k+0.22), 10^(k+0.48)): interpolation costs 1.4 to 1.5 times at the median (2 to 3 times at κ ≤ 1e4); the selector with nearest rows is the default; float32 eigh beats the tables from about 1.5e3 off-grid.
- Classifier over a pool (softmax, expected regret, entropy or cross-entropy start chosen on validation): case 1 (isolated-top spectra) 0.61 to 0.88 of nearest-row selection on test spectra, near its pool's ceiling; case 2 (two families) 0.60 to 1.00 of the hand-set selector, 0.73 on T94 + held-out off-grid, level on the validation family. Per-matrix fits are chosen often (65 to 97%).
- 12-κ main-plot data for Records (on- and off-grid, every method).

## 24 November, records (autospec-2-0-log-function-aa): the naming change and the main plot on 12 kappa values (weekly deck v686 and v687, worklist v82)

- v686: "dataset-like" renamed throughout slides 94 to 106 (slide text, notes, legends, families table): isolated-top spectra (the realistic-shape generator's) and original-generator spectra; "dataset matrices" only for the test, held-out and validation matrices. Defined once on slide 102 (the generator imitates the dataset matrices but does not represent them well: the main open problem).
- v687: slide 101 is now the main plot on 12 kappa values (`mainplot_12k.md`, Code): two panels (test matrices, validation family), filled points on table rows, hollow between rows; lines: selector table with nearest rows (method in focus), interpolated table (previous best), WK, 1024-term series, Chebyshev-PS and ISS at 10 products, float32 eigh. Headline: the selector (nearest rows) beats float32 eigh from kappa = 100 to 300 and at 1,000 (a row), is level at 1,660, 1.4 to 10 times worse from 3,000, and beats Chebyshev-PS by 8 to 350 times at every kappa. The earlier four-method plot is replaced. No other main-plot figure in the section (the others are not main plots).
- Worklist T116 updated (v82). Next free labels: T117, Q26, F44, D168, A34.
- Waits on: Thomas's review; Michael's meeting.

## 24 November, records (autospec-2-0-log-function-aa): pool classifier case 2 and the classifier's inputs on the 1 December slides (weekly deck v685, worklist v80)

- Slide 105 (case 1) now lists the exact inputs in the notes (nine numbers, standardized; 9 to 128 to 128 network, zero-initialized last layer) and has a "What it reads" box (deck v684).
- New slide 106, case 2 (deck v685): plot with three panels (generated spectra and dataset-like spectra, error per kappa range for the classifier, the hand-set selector and the pool's best; and the per-kappa ratio classifier / hand-set selector on the dataset matrices, filled on rows, hollow between rows) and three boxes (setup, same shapes, dataset matrices). Result: 0.60 to 1.00 of the hand-set selector in distribution, close to the pool's best (0.80 to 1.00), none worse than the series; dataset matrices 0.65 on rows and 0.73 between rows on the test matrices, 0.91 and 1.09 on the validation family (not clear). Slide 104's badge reads "plan, cases 1 and 2 done"; its first-tests box points to 105 and 106 and names the random-matrix training suite as next (planned). Section is now slides 94 to 106.
- Worklist T116 updated. Next free labels: T117, Q26, F44, D168, A34.
- Still waiting for Code: the series, ISS and WK between rows, then the main plots at 12 kappa values.

## 24 November, records (autospec-2-0-log-function-aa): pool classifier case 1 on the 1 December slides (weekly deck v683)

- Head's request, from Code's case 1 (`job_summary/2026-11-24/pool_case1/results.md`; `step2_pool.md`, Case 1 results). Slide 104 stays the plan (badge: plan, case 1 done; case 2 running). New slide 105, badge First result: the setup (one shape, the dataset-like generator, kappa 1e2 to 1e6; pool of 62 table rows, per-matrix fits and Chebyshev-PS; entropy bonus chosen on validation spectra), the plot of median error per kappa range (classifier, nearest table row, selector nearest row, best candidate of the pool, per-matrix oracle), and the reading: 0.61 to 0.88 of the nearest table row, 0.73 to 0.88 of the selector's nearest rows, close to the pool's best (0.88 to 1.00, the pool is the limit), none worse than the series, per-matrix fits chosen 65%, Chebyshev-PS never; dataset matrices: no clear gain (1.00 between rows on test, 1.15 on validation). Case 2 stated as running.
- Features in the notes are written "as designed" (the results file does not list them); worth confirming with Code.
- Worklist T116 updated (slides 94 to 105). Next free labels: T117, Q26, F44, D168, A34.
- Still waiting for Code: the series, ISS and WK between rows, then the main plots at 12 kappa values.

## 24 November, records (autospec-2-0-log-function-aa): off-grid result and the correction slide in the 1 December section (weekly deck v681, worklist v78)

- Head's request, from Code's off-grid check (`job_summary/2026-11-24/offgrid.md`; `step2_pool.md`, Off-grid check). Slides 61 to 93 untouched. Section now slides 94 to 104.
- Slide 100 (how many rows the table needs): the placeholder is replaced by the result. Between rows the interpolated table is 1.48 (T94 and held-out) and 1.43 (validation family) times worse than a row fitted at that kappa, 2.2 to 2.8 times up to kappa = 1e4; nearest row / interpolated 0.99 and 0.89 (table), 0.75 and 0.42 (selector table); Chebyshev-PS at 10 products 26 and 29 times worse. The selector with the nearest row is the default; slides 95 and 98 now say "nearest row".
- New slide 101, labelled Correction (for Michael, Oleg, Shenghao): the 24 November statement that the selector table beats float32 eigh at kappa = 1e2 and 1e3 held at 1e3 only because the matrices sit on table rows; between rows the selector with nearest rows beats float32 eigh from 100 to about 300, is level near 1,700 (1.2e-4 both), worse from 3,000 up. Plot at 12 kappa values (filled on a row, hollow between rows) for the four methods measured so far: selector nearest row, interpolated table, float32 eigh, Chebyshev-PS. Slides after it shifted by one: 102 training spectra, 103 matrix families, 104 pool (planned).
- Not redrawn (waiting for Code, as asked): the main plots; they get 12 kappa values once Code adds the series, ISS and WK between rows (on-grid and off-grid marked differently).
- Worklist T116 updated. Next free labels: T117, Q26, F44, D168, A34.
- Waits on: Thomas's review; Code's series, ISS and WK between rows.

## 24 November, records (autospec-2-0-log-function-aa): the table pipeline section of the 1 December deck (weekly deck v680, worklist v77)

- Head's request (Thomas; Michael and Shenghao asked on 24 November). New section after slide 93, slides 94 to 103 (ids `dec1-s01` to `dec1-s09`, `dec1-s06b`), section s11 in `deck.json`; slides 1 to 93 untouched. 94 cover (date to confirm: Tuesday 1 December); 95 pipeline, offline and online, as a diagram; 96 the loss (plot); 97 coefficients of the table against WK's network (plot); 98 the selector (plot of phi1 against log kappa with the threshold); 99 why this suits the quadratic recurrence (plot); 100 how many rows the table needs (plot, from Code's granularity check, with a placeholder for the dataset matrices between rows); 101 the training spectra (plot); 102 the matrix families (table, Michael's terminology: dataset matrices, toy, close to low rank); 103 the pool classifier, labelled planned.
- Plot data: WK's coefficients computed from its checkpoints at the table's rows (the network depends on kappa alone: two spectra at one kappa give identical coefficients); phi1 regenerated with the threshold's own recipe (seeds 81, 82, 300 spectra per kind per kappa) plus the dataset matrices; training shapes set to each kappa as the fits see them; granularity from `job_summary/2026-11-24/pool_granularity.md`; knots from `table_knots.json`. Scripts and data in the scratchpad `f3\` (figs3.py, build_d.py, data1 to data4).
- Facts stated that the head may want to check: the table's fit objective is the mean of the log squared relative error in float64 (no series, no penalty); the step 2 loss with the 1024-term series and the penalty is the network's; the median relative difference between WK's and the table's coefficients is 0.29%, 1.7%, 5.0%, 7.8%, 9.2% at kappa = 1e2 to 1e6; the selector's dataset-like rows are the table's 85 rows from kappa = 100 refitted on 512 dataset-like spectra.
- Caveat applied (head's message): no claim that interpolation is nearly free; the online step reads "nearest row, or interpolate"; the dataset matrices sit on table rows (never exercised interpolation); one row per tenth of a decade (about 62) is enough, one per decade loses 2.3 to 3.7 times. Placeholder on slide 100 for Code's off-grid check.
- Worklist: T116 added, T109 status updated (timing done, 17 backup slides). Next free labels: T117, Q26, F44, D168, A34.
- Not stated on the slides (no data): the linear recurrence against the table (Michael and Shenghao's question); a perturbation curve of the error against the coefficient precision (only the oracle check's 0.1% costs 2 to 5 times).
- The publish of deck.json replaced a version saved from the page three seconds before; the files and the order were consistent afterwards; if Thomas reordered slides in the page in the last minutes, that must be redone.
- Waits on: Thomas's review.

## 24 November, records (autospec-2-0-log-function-aa): slide 69 updated with the real-matrix timing (weekly deck v675)

- Head's request. Slide 69 now shows Code's run on 50 real matrices (T94, held-out, validation family; n = 512 to 3072; one at a time; RTX 3090 float32, CPU float64): the error-against-time figure (`timing_real.png`, left true bounds, right 30-step Lanczos estimate), the banner on what was timed, and the honest headline: ours 1.5 times faster than GPU float32 eigh at n = 512, 2000, 3072 and 1.0 to 1.3 slower at 784 and 1000; 2.5 to 67 times faster than CPU float64 eigh, 50 to 310 times than logm; 1.7 to 2.4 times slower than Chebyshev-PS but 10 to 370 times more accurate from kappa = 1e3; and the fairness box: the eigendecomposition needs no bounds, the Lanczos estimate adds 7 to 8 ms (60% of our time at n at most 1000, 12 to 26% at 2000 and 3072), with it ours wins only from n = 2000 (0.033 against 0.040 s, 0.071 against 0.096 s), slower below, error up to 2.4 times, lambda_min 6.5% high at the median and up to 69 times at kappa at least 1e5. Notes: per-size times, errors true and estimated, batch and low-precision results still holding, the Q22 next check.
- The earlier single-spectrum timing moved to a new backup slide, **93** (`t24-e15`), labelled as one synthetic spectrum; the deck is now 93 slides. ACTIVE.md records line: autospec-2-0-log-function-aa. Slide 64 and slide 69 notes also carry a 'why each baseline / curve' section (Thomas's request). Slide 63 and 64 now define T94, held-out and validation family; slide references in notes are the printed numbers.
- Waits on: Thomas's review.

## 24 November, code (autospec-2-0-log-function-b3): timing on the real test matrices (slide 69)

- `deck_2026-11-24.md`, "Timing on the real test matrices / Results"; figure `job_summary/2026-11-24/timing_real.png` (error against time per matrix; left true extremes, right 30-step Lanczos estimate), tables `timing_real.md` and by size in the results file.
- 50 real matrices, RTX 3090, one at a time: ours 0.012 s (n ≤ 1000) to 0.063 s (3072); 1.5 times faster than GPU float32 eigh at n = 512, 2000, 3072, 1.0 to 1.3 slower at 784 and 1000; 2.5 to 67 times faster than CPU float64 eigh, 50 to 310 times than logm; 1.7 to 2.4 times slower than Chebyshev-PS at 10 products but 10 to 370 times more accurate from κ = 1e3. Lanczos estimate: +7 to 8 ms; λmin 6.5% high at the median, up to 69 times at κ ≥ 1e5; our error up to 2.4 times higher with it.
- The head and records lines of ACTIVE.md were stale when this was written (live: -aa, -1a); this entry stands in for the message.

## 21 November, records (autospec-2-0-log-function-c8): Tuesday deck filled (weekly deck v669, worklist v76)

- Slides of `sessions/tasks/2026-11-24_deck_structure.md` filled in the same weekly deck, appended after slide 60 (the last slide, `nov17-table`; Thomas's restructure left 60 slides): **main part 61 to 76** (cover, context 62 to 65, WK 66, table 67, selector table 68, timing 69, In brief 70, next steps 71 to 75, questions 76), **backup 77 to 92** (divider, double checks, corrections in three slides, Chebyshev-PS, series and ISS, table construction, why networks are imprecise with Shenghao's diagnostic, normalization and spectra, validation family, networks against the table, stage 3, which information carries over, kappa = 1e7 and 1e8, details still open). Ids `t24-*`; sections s9 (Tuesday) and s10 (backup); slides 28 to 60 untouched; the old v179 `nov24-*` drafts are gone (Thomas had removed them). Plots made by Records from Code's numbers (`job_summary/2026-11-24`: absolute relative error of log A per kappa, T94 + held-out solid, validation family hollow); notes in bullets, each under 4000 characters, no dashes; renders checked at 1920 by 1080.
- Slide 69 (timing) uses the RTX 3090 numbers and states on the slide what was timed (one realistic spectrum at kappa = 1e3, random eigenvectors, n = 256 to 8192, batches, float32 and low precision; the selector table, the table and WK run the same recurrence, so the same time). **To update when Code's run on the real test matrices lands** (error against time, WK as its own line, the cost of estimating lambda_min and lambda_max separate).
- Printed page numbers are typed on each slide (cover 61 has none): if Thomas moves slides, they need renumbering. Worklist v76: T109 says the slides are filled.
- Waits on: Thomas's review; Code's real-matrix timing (slide 69).

## 20 November, code (autospec-2-0-log-function-03): Tuesday deck numbers (section 6 of the deck structure)

- All in `phase1_logm/results/deck_2026-11-24.md`; data `job_summary/2026-11-24/` (`per_matrix.csv`, `medians.md`, `spectra.png`, `shenghao.json`, `timing_local.csv`, `highk.md`, `chebyshev_k1e3.json`). Done: items 1 to 9, 11 (coefficients and PS breakdown; the recurrence check stays T113), 12, 13; item 10 local only, the RTX 3090 run needs Thomas (`phase1_logm/slurm/deck_timing.sbatch`).
- Item 14, different from the structure file: (1) ISS at 10 products is one square root (3 Newton-Schulz iterations, 6 products) and 9 series terms (4), not several roots; (2) "26 of 30" is in no file (52 of 150 model-matrix pairs, 19 of 25 matrices with a divergence); (3) 0.21 is T94 only; (4) float32 eigh is beaten by the selector table at κ = 1e2 and 1e3 and better from 1e4 (the old "10 to 1000 times" compared the 11 November models); (5) the earlier 2.5 times was an error ratio, not the training loss; on the training loss itself WK is still above the grid and the table; (6) locally our recurrence is 2 to 4.9 times slower than Chebyshev-PS at the same 10 products, faster than batched eigh; wait for the 3090 numbers; (7) WK diverges at κ = 1e7 and 1e8, the tables do not (0.1 to 0.17); (8) no WK, oracle or interval-fit numbers on the validation family.

## 20 November (later), records (autospec-2-0-log-function-c8): structure updated after Thomas's review; worklist v75

- Head relayed Thomas's decisions. `sessions/tasks/2026-11-24_deck_structure.md` updated (section 0 rewritten): context first and **no highlight slide** (an "In brief" slide S10 after the methods carries its content: headline, final plot with the three methods and the baselines, cost and reliability numbers, one line per method, the open band); cover good; WK with method 1 as a line; **no timelines** (S15 is now "Steps and goals", no dates, the "2 to 3 weeks" and "what is cut" notes removed); the **GPU slide S9 is kept** whatever the timing shows; same weekly deck; **slides 33 to 54 not rewritten or reintroduced** (slide 33 is not an end slide, E12 no longer lists the methods tried); Oleg's pool wording (S12) confirmed; the 0.67 and 0.21 rows presented as "pooled and per-kappa numbers were mixed", Oleg's "5 times" right for K at kappa = 1e2. Main part now 16 slides (S1 to S16), 14 end slides; section 6 references renumbered.
- One reading to confirm (structure file, section 7): slides 28 to 32 stay as the 20 November session and Tuesday's section is appended after slide 54.
- Worklist v75: T109 wording updated (no highlight, no dates). Memory note added: deck-next-steps-without-dates.
- Waits on: Code's section 6 items; then Records fills the slides.

## 20 November, records (autospec-2-0-log-function-c8): Tuesday deck structure written; worklist v74

- Head's brief. **`sessions/tasks/2026-11-24_deck_structure.md`** written (no deck edit): slide by slide (cover, highlight, 4 context slides, WK, table, selector table, a conditional GPU slide, next steps with the four step 3 items and a timeline to the ICML deadline, questions; 14 end slides for Oleg and Shenghao), plot standard (absolute relative error of log A per kappa, T94 + held-out pooled, validation family alongside, numbers on the points, fixed line roles, cost and reliability numbers), reuse verdict for slides 28 to 60 (v179 slides 55 to 60: ideas reusable as end slides E10 to E12 and the selector slide's skeleton; none as is, because slide 55 plots ratios), and a "For Code" list of 14 items with exact data (baselines at 10 products, normalization check, spectra plot, ISS setup, the meeting's numbers, Chebyshev against the series, Shenghao's diagnostic, cost and reliability, timing test, Chebyshev formula, kappa = 1e7 and 1e8). Choices for Thomas in its section 0 (highlight as slide 2, date, WK's previous line, timeline dates, conditional GPU slide).
- **Worklist v74:** Q23 answered (A32) and Q24 answered (A33); Q25 partly answered (Oleg's pool message); new T109 (Tuesday deck), T110 (double checks), T111 (two tests), T112 to T115 (step 3: pool approach, analytic Chebyshev check, estimated kappa, adaptive probe); status bullet for the 20 November meeting. Next free labels: T116, Q26, F44, D168, A34.
- Open points in the structure file, section 7 (Oleg's Slack message not read by Records; "all but 1%" only on the built set; cost and reliability for Chebyshev-PS and ISS not in the records).
- Waits on: Thomas's review of the structure; Code's items (section 6); then Records fills the slides.

## 19 November, records (autospec-2-0-log-function-24): everything since the 17 November meeting (worklist v73, weekly deck v179)

- Head's request (autospec-2-0-log-function-e0, for Thomas). ACTIVE.md records line now autospec-2-0-log-function-24. **Worklist v72, v73:** T98 closed as D166 (stage 3 closed; realistic-only table with selector, best method of Plan B: 0.59 to 0.84 of the table on the validation family from kappa = 1e3 up, 0.78, 0.97, 0.86, 0.92 on T94 and 0.76, 0.89, 0.82, 0.90 on held-out, built 0.27 to 0.74, failures 1e2 to 3e2 11.5%; the route there: lr 1e-5, validation family, transfer diagnostic, lr 1e-4 with mu = 1.73e-3, feature table, realistic-only rows); T107 closed as D167 (arm D, 3.6 to 6.9 times the table); new Q25 (does the selector count as AutoSpec's idea?, slides 58 and 59); Q24 updated; status bullets rewritten (no cluster job running). Next free labels: T109, Q26, F44, D168, A32. **Weekly deck v179** (v178 was another writer's save): new section s9 after slide 52, slides 53 to 59 (ids nov24-*): cover "Weekly meeting, 24 November" (date assumed: the next Tuesday; Thomas to confirm), 54 highlight with a new graph (SEL-G / table by kappa), 55 networks against the table, 56 stage 3 (four results), 57 which spectral information carries over, 58 realistic-only table with selector (A, B, C format), 59 questions Q23, Q24, Q25. Notes under 4000 characters, no dashes; previews checked in headless Edge.
- Waits on: the head's spot-check; Thomas on the cover date and question 3 of slide 50 (Michael's slide 3); Oleg and Shenghao on Q23 to Q25.

## 18 November, records (autospec-2-0-log-function-17): T98 realistic-only rows, next realistic-only table (worklist v71, no deck change)

- Head's request, numbers checked by the head (`step2_plan_b.md` "Results: realistic-only rows and cells"). T98: a single table row fitted on 512 realistic shapes only has 0.56 of the table's error on the validation family at kappa = 1e3 and 1e4 (mixed refit 1.00; T94 and held-out, record only, 0.78 and 0.73; above the table on 3 of 21 matrices); splitting by phi1 or iso transfers nothing (1.08, 1.09); so the transferable gain is the family label; head's R1 holds on the label and is refuted on the low side, R2 holds; open: Shampoo L at 1e3 gains under no variant. Next (head approved, local, 2 to 3 h): realistic-only table plus a phi1 family selector, hypotheses RT1 to RT4. Status bullet added, the earlier "follow-up next" line updated. Deck unchanged (v177).

## 18 November (night), records (autospec-2-0-log-function-17): T108 closed as D164, T106 closed as D165, T98 P and kappa 1e2 (worklist v70, no deck change)

- Head's request, numbers checked by the head (`step2_plan_b.md`). T108 became D164 (WK0 / WK 0.59 / 0.61 seed 8000, 1.29 / 1.56 seed 8100: exact scaling helps one seed, hurts the other; S_random / WK0 0.56 / 0.57 and 0.70 / 0.61: the spread helps both). T106 became D165 (arm S in full: S_table's start is exactly the table, trained worse on realistic matrices; S_random best 2.65 times the table, spread does not survive training; no trained network carries the table; Q24: table or a network set from it stays the base); its interim block was folded in. T98: P at mu = 0 (1.02 to 1.65 of the table, head's 4: first part holds, second fails), the other 1e-5 mu values (spread 1.02 to 1.12 on the validation family = noise), tie rule for choosing mu in (b), kappa = 1e2 mixed row cannot be refitted (head's R3 refuted); realistic-only follow-up running locally, (b) results in the morning. Stale text fixed (Q24, T107, status bullets). Counts: 33 to do, 61 done. Next free labels: T109, Q25, F44, D166, A32. Deck unchanged (v177).

## 17 to 18 November (night), records (autospec-2-0-log-function-17): T98 feature-conditional table, cluster state (worklist v69, no deck change)

- Head's request, numbers checked by the head (`step2_plan_b.md` "Feature-conditional table / Results"). T98: at kappa = 1e3 and 1e4 (kappa = 1e2 excluded, optimizer failure) the binned table has 0.68 times the table's error on the validation family (T94 and held-out, record only, 0.79 to 0.94; held-out training spectra 0.82 to 0.90 against the unbinned fit), so shape features carry shareable information and stage 3's obstacle was training the correction network; but every validation gain comes from realistic-only bins (family label); head's held-out hypothesis holds, validation-family one refuted. Follow-up approved (realistic-only rows and bins, R1 to R3). Cluster: submitted (b) at lr 1e-4 (6 jobs), D (2 jobs), mu-grid follow-ups at all 6 mu (18 short jobs); 1e-5 grid and P finished before the cancel; WK0 finished, evaluation running (T108 and T106 pending lines updated; T106 still closes after WK0 reports). Deck unchanged (v177).

## 17 November (late night, after the transfer diagnostic), records (autospec-2-0-log-function-17): T98 transfer diagnostic (worklist v68, no deck change)

- Head's request, numbers checked by the head (`step2_plan_b.md` "Transfer diagnostic"). T98: oracle on the validation family 0.27 of the table (pool 0.19); corrections point roughly alike (cosine median 0.5) but each sits across a barrier from the table (error up to 7.9 times at the midpoint, a neighbour's correction 3.4 times worse), so regressing corrections in coefficient space loses everywhere (21 to 2,968 times), option (c) ruled out; loss-fitted maps gain nothing on held-out pool spectra and lose 8 to 21% on the validation family; more realistic training families on hold. Next: feature-conditional table (kappa = 1e2, 1e3, 1e4; phi1 and lambda5/lambda1, 4 bins each; row refit control), head's hypotheses 0.85 to 1.0 in distribution, 0.95 to 1.2 on the validation family. (b) and D stay queued. Status bullet added. Deck unchanged (v177).

## 17 November (night, after the first runs), records (autospec-2-0-log-function-17): T105 closed as D163, S_random, stage 3 first runs (worklist v67, no deck change)

- Head's request, numbers checked by the head (`step2_plan_b.md` "T105", "S-random, full evaluation", "Stage 3 / Results: first runs"). Worklist v67: T105 became D163 (W1024 at lr 1.25e-4 no better than at 5e-4, / W256 about 2.1, 10 times the bends: the learning rate is not the cause, width beyond 256 closed; D162's caveat and the status bullet updated); T106 stays open (WK0 pending) with the S_random result (s8000 2.65 times the table at realistic kappa <= 1e4, s8100 4.4, spread does not survive training, no trained network carries the table); T98 has the first runs at lr 1e-5 (correction near zero, 1.01 to 1.03 realistic, 0.92 to 0.97 built, M / K 0.96 to 1.03, mu cannot bind, head's 1 and 7 refuted) and the head's next step (cancel the 4 remaining grid runs, run (b) at lr 1e-4, Hb1 to Hb3, transfer diagnostic before (c)); T107 commands with Thomas, queued after (b)'s first 6 jobs; Q24 and status bullets updated. Next free labels: T109, Q25, F44, D164, A32. Deck unchanged (v177).
- Waits on: WK0 (T108), P at mu = 0, run (b), arm D; Q24, Q23, the slide 29 title; the next meeting's slides.

## 19 November (night), code (autospec-2-0-log-function-fb): realistic-only table and selector done

- `realistic_table.py`, `job_summary/2026-11-18/realistic_table/realistic_table.md`, results in `step2_plan_b.md`. Rows refit from κ = 1e2 up only (low-κ fits too slow; recorded before evaluation). SEL-G (realistic rows for realistic matrices, generator refits otherwise, by φ1): validation family 0.59 to 0.84 of the table from κ = 1e3 up; final test T94 0.78 to 0.97, held-out 0.76 to 0.90; built 0.27 to 0.74 from 1e2 up, failures at 1e2 to 3e2 11.5% (table 17.8%); no divergence; nothing changes at 1e2.
- Head was unreachable when this finished: send them this entry. Next: evaluate the lr 1e-4 stage 3 runs (tie rule) and D (copied to `job_summary/2026-11-17/`).

## 18 November (night, last), code (autospec-2-0-log-function-fb): realistic-only rows and cells; tie rule

- `feature_table_r.py` (tables `job_summary/2026-11-17/feature_table_r/feature_table_r.md`; `step2_plan_b.md`, "Results: realistic-only rows and cells"): a single realistic-only row (1D-R-512) is 0.56 of the table on the validation family at κ = 1e3, 1e4 (T94 0.78, held-out 0.73, record), better than every binned variant; realistic-only cells lose there (2D-R / 1D-R-128 1.08, 1.09) while helping the mix's held-out realistic spectra. The transferable gain is the family label. Proposed to the head: a realistic-only table over all κ.
- Head's tie rule for (b)'s μ choice recorded (results file, item 6) and implemented in `stage3_select.py` (TIE = 1.10, the largest μ within 10% of the lowest).
- Waits on: the head's decision on the realistic-only table; run (b), the 18 follow-ups and D (copy with `copy_1117c`).

## 18 November (night, later), code (autospec-2-0-log-function-fb): WK0, P, lr 1e-5 grid evaluated; κ = 1e2 probes; realistic-only follow-up running

- WK0 (`netarm_eval.md`): the spread helps both seeds against its control (S_random / WK0 0.56 to 0.70 at realistic κ ≤ 1e4); exact scaling helps seed 8000 (WK0 / WK 0.59 to 0.61), hurts seed 8100 (1.29 to 1.56).
- P (`stage3_eval.md`, `stage3_valfam.md`): 1.02 to 1.65 times the table at realistic κ ≤ 1e4, 1.22 to 1.27 on the validation family; its gain on the mix's realistic shapes does not transfer. The four other lr 1e-5 grid values equal μ = 0 but spread 1.02 to 1.12 on the validation family (its noise level; tie rule for (b)'s μ choice asked of the head).
- κ = 1e2: a mixed row is pinned by 5 bulk-at-λmin spectra (smooth valley, curvature about 4e12); no refit run.
- Running locally: `feature_table_r.py` (realistic-only rows and cells, κ = 1e3, 1e4; about 1 h 45 min); hypotheses R1 to R3, RA1 to RA3 in `step2_plan_b.md`.

## 18 November (night), code (autospec-2-0-log-function-fb): feature-conditional table

- Head's design (`phase1_logm/tools/step2/feature_table.py`; tables `job_summary/2026-11-17/feature_table/feature_table.md`; results and hypothesis verdicts in `step2_plan_b.md`, "Feature-conditional table / Results"). At κ = 1e3, 1e4: 2D / 1D-128 0.82 to 0.90 on held-out mix spectra, 0.62 to 0.63 on the validation family (every gain from realistic-only bins); much of it is the family label. A refit of the 1D row beats the table by 25 to 35% on generator spectra (not on realistic matrices). κ = 1e2 excluded: groups with the most extreme realistic spectra cannot move (gradient norm 3.2e4, every step rises).
- Follow-up proposed to the head (realistic-only bins and rows; κ = 1e2 with a smaller Adam step); not run.
- Cluster (submitted by Thomas, 17 November night): run (b) (M s8000 at lr 1e-4, 6 μ), D (2 seeds), and the follow-ups at every μ in advance (M s8100, K s8000/s8100; 18 jobs; rule unchanged, recorded). Copy with `copy_1117c` in the morning.

## 17 November (late night, later), code (autospec-2-0-log-function-fb): head's decisions applied; transfer diagnostic

- Head's decisions recorded in `step2_plan_b.md` ("Head's decisions after the first runs"): lr 1e-5 grid cancelled (μ choice moot), run (b) at lr 1e-4 with hypotheses Hb1 to Hb3 and Code's B1 to B4 written before any run; commands given to Thomas (scancel 1109710 1109711 1109721 1109722; 6 jobs of M s8000 at lr 1e-4; arm D, 2 jobs).
- Transfer diagnostic (`phase1_logm/tools/step2/stage3_transfer.py`, tables `job_summary/2026-11-17/stage3_transfer.md`, `stage3_transfer_loss.md`): regressing on oracle corrections loses even in distribution (21 to 2,968 times the table): each oracle lies across a barrier from the table (the straight path rises 8 times at its midpoint), so corrections cannot be averaged. Fitted on the loss, linear maps gain nothing on held-out pool spectra (median 1.00) and lose 8 to 21% on the validation family. By the head's criterion: no transfer; option (c) as designed ruled out.
- `stage3_select.py` now handles arms with an lr tag (`M_mu0_lr1e-4`), choosing μ within each lr.
- Waits on: the head's reading of the diagnostic; run (b), P, WK0 and D on the cluster.

## 17 November (late night), code (autospec-2-0-log-function-fb): stage 3 first runs, S_random, T105 evaluated

- Copied back (`job_summary/2026-11-17/`): `s3_M_mu0`, `s3_K_mu0` (both seeds), `s3_M_mu0.0001917` (s8000), `s2n_S_random`, `s2k_W1024lr`. All usable, no divergence. Results in `phase1_logm/results/step2_plan_b.md` ("Stage 3 / Results: first runs", "S-random, full evaluation", "T105").
- Stage 3: the correction stays near zero (distance 1 to 31 against S_table's 31,600). / table at realistic κ ≤ 1e4: 1.01 to 1.03 (T94, held-out), 1.06 to 1.11 (validation family); built 0.92 to 0.97; M / K 0.96 to 1.03; μ = 1.92e-4 equals μ = 0. Head's 1 and 7 refuted. At lr 1e-5 the μ grid cannot decide; options (a), (b), (c) for the head.
- S_random s8000 is the best trained network on realistic matrices (2.65 times the table, / W256 0.43 and 0.61); s8100 worse than W256 (1.24, 1.36). The spread does not survive training (3 to 39 units active).
- T105: W1024 at lr 1.25e-4 is no better than at 5e-4 (/ W1024 0.92 to 1.47, / W256 about 2.1), with 10 times more bends. The learning rate is not the cause.
- New tool `phase1_logm/tools/step2/stage3_select.py` (validation family, μ choice, its own loader). Bug in the committed `stage3_eval.py` (logged paths are relative to `src/`): edit given to Thomas; tables made with the fixed loader through a driver.
- Waits on: WK0, the grid runs and P (cluster); the head's choice among (a), (b), (c); Thomas applying the `stage3_eval.py` edit.

## 17 November (late night), records (autospec-2-0-log-function-17): T98 ready to launch (worklist v66, no deck change)

- Head's request, numbers checked by the head. T98 now "Ready to launch" (commands with Thomas: M and K at mu = 0, then P at mu = 0, 2 seeds each, then the mu grid): sigma and s fitted from the oracle on 384 training spectra (median correction 1.7% of a coefficient, s = 20.1), peak learning rate 1e-5 (1e-4 pulled the coefficients away from the table), mu grid of 5 values (2.1e-5 to 1.73e-3) extended downward after the head's drift check (mu_stop 1.2e-5 to 2.0e-5), selection rule unchanged. Deck unchanged (v177).

## 17 November (night, final), records (autospec-2-0-log-function-17): T98, validation family built, mu procedure (worklist v65, no deck change)

- Head's request. T98: validation family built and frozen (valfam_dense.py, 12 matrices, 8 at kappa <= 1e4, 6 Shampoo); the one check passed (S_table / start 1.76 and 0.94 at 1e2, 2.85 and 1.86 at 1e3, 1.16 and 1.19 at 1e4), so mu is chosen on it, fallback unused; procedure written before any run (M seed 8000 at mu_b/3, mu_b, 3 mu_b; lowest median ratio to the table at kappa <= 1e4 wins; then M seed 8100 and K); stage 3 smoke-tested (zero correction gives the table exactly), sigma still fitting; command order M and K at mu = 0, grid, P, chosen mu. Deck unchanged (v177).

## 17 November (night, last), records (autospec-2-0-log-function-17): T98 correction, mu validation family (worklist v64, no deck change)

- Head's correction to v63: no pool drawn from the training mix can choose mu (validation by component: S_table is better than its start on the mix's realistic shapes, 0.91 to 0.99 from 1e2 to 1e5, while the test families lose 1.6 to 2.6 at 1e3). T98 now says mu is chosen on a separate validation family of realistic dense matrices (neither T94 nor held-out), frozen before any stage 3 result, checked once, with a rule written beforehand if it does not show S_table's loss; every arm is reported on it as a third realistic family; the mu = 0 arms (M, K, P) do not wait. Risk note added under hypothesis 1; the status bullet and the T98 pending line updated. Deck unchanged (v177).

## 17 November (night, later), records (autospec-2-0-log-function-17): S_table result, T98 additions (worklist v63, no deck change)

- Head's request, numbers checked by the head (`step2_plan_b.md` "Network arms / Results", `job_summary/2026-11-17/netarm_eval.md`). Worklist v63: T106 stays open (S_random and WK0 running) with an interim S_table result (start 1.00 times the table on 38 of 38 realistic matrices; trained: 0.76 to 0.85 on built from 1e2 to 1e5, 1.07 to 1.26 on realistic at kappa <= 1e4, 1.6 to 2.6 at 1e3; hypotheses verdicts); Q24 notes the table can be written exactly as a 64-unit network but end-to-end training did not help; T98 gets arm K (kappa-only control, M / K), validation by component for mu, hypotheses 6 and 7; new status bullet. Deck unchanged (v177).
- Waits on: S_random, WK0, T105 results; Code's stage 3 build and Thomas's launch; Q24, Q23, the slide 29 title.

## 17 November (night), records (autospec-2-0-log-function-17): arm S launched, WK0 control T108 (worklist v62, no deck change)

- Head's request. Worklist v62: T106 (spread initialisation) is launched (Thomas, after commit and pull; S_table and S_random, seeds 8000 and 8100, step2n.sbatch) and now records the design as built (64 knots = 64 of the table's rows kept by backward elimination, not even spacing; S-table from seed 8100's family throughout; S-random's bend positions come from the table, a weak prior). New T108: WK0 control (WK's recipe with exact scaling, seeds 8000 and 8100, launched with T106; isolates exact scaling from the spread). T107 (arm D) marked built and smoke-tested, runs after stage 3. Q24 and the first status bullet updated (8 jobs with T105, some queued). Next free labels: T109, Q25, F44, D163, A32.
- Deck unchanged (v177): slide 49 does not say arm S is being built.
- Waits on: results of T105, T106, T108; Code's stage 3 build; Thomas's go on T107, Q24, Q23, the slide 29 title.

## 17 November (afternoon), records (autospec-2-0-log-function-17): width runs T103, T104 done (weekly deck v174, worklist v58)

- Head's request, from Code's `width_eval` (W256 four seeds, W1024). Deck v174 (built on the live version 668c, which had been saved from the page, so nothing of Thomas's was replaced): slide 47 W256 row is the 4-seed median (0.64, 0.18, 0.28, 0.41, 0.73, "helped (3 of 4 seeds)"), new W1024 row (0.49, 0.44, 0.33, 0.48, 0.67, "did not help (1.8 times worse than W256)"), note says median of 4 seeds, W1024 2 seeds; slides 48, 49, 50: every "running" replaced by the result (3 to 18 times above the table, mostly at small κ; kink counts in the notes; slide 49 stage 2 badge now "Done: no network reaches the table", footer links D161, D162); also the stale "running" notes on slide 28 (cover) and slide 46 (stage 1). Slide 29 does not cite W256, untouched (its title is still Thomas's call).
- Worklist v58: T103 became D161 (W256, four seeds), T104 became D162 (W1024), new T105 (W1024 learning-rate rerun, STEP2_LR = 0.000125, seeds 8000 and 8100, proposed, waits on Thomas, matters only if Q24 rules out the table); D159 says the 2-seed numbers are for seeds 8000 and 8100; Q24 and the status bullets updated; new briefing bullet on the 17 November meeting (Oleg only, 18 minutes, cut short, no decision; Thomas sends a Slack follow-up with the deck; stage 3 / T98 waits on Thomas's go and Q24). No job is running on the cluster. Next free labels: T106, Q25, F44, D163, A32.
- Waits on: Thomas's go on stage 3 (T98) and on T105, Q24, the slide 29 title.
- Later, same day (worklist v61, weekly deck v177; v176 was another writer's, not mine): stage 3 (T98) is in progress (Thomas's go, brief `sessions/tasks/2026-11-17_stage3.md`; Code building, Thomas launches, order arm S, stage 3, arm D). Worklist: T98 row rewritten (model table + s · σ ⊙ correction, loss accuracy + μ × distance to the table, arms M then P, the head's hypotheses), status bullets and Q24 ("stage 3 proceeds regardless, with the table as base"), T106's "stage 3 not started" corrected. Deck: slide 49 stage 3 badge "In progress (go 17 November)", notes aligned; nothing else.
- Later, same day (worklist v60): T106 (spread initialisation, arm S) and T107 (two hidden layers, arm D) added at the head's request (brief `sessions/tasks/2026-11-17_network_arms.md`; Code building, Thomas launches, spread arms first), linked from Q24 and from the first status bullet. No deck change. Next free labels: T108, Q25, F44, D163, A32.
- Later, same day (worklist v59): T105 is running (2 jobs, launched by Thomas in the evening); the "cluster" status bullet now says "T105 running (2 jobs)". No deck change. Deck is v175 (slide 50's question 2 softened at the head's request).

## 17 November (evening), code (autospec-2-0-log-function-fb): S_table evaluated; stage 3 built, smoke-tested, ready to launch

- **S_table** (`step2_plan_b.md`, "Network arms / Results"; `job_summary/2026-11-17/netarm_eval.md`): the untrained start
  (64-unit network set from the table) is 1.00 times the table on realistic matrices; trained, 1.07 to 1.26 at κ ≤ 1e4
  (1.6 to 2.6 at κ = 1e3) while 0.76 to 0.85 on built spectra. A pool from the mix cannot see the loss
  (`valid_components.py`); a validation family (`valfam_dense.py`: CIFAR-10 Laplacian kernel, Shampoo factors of a
  CIFAR-10 MLP; 12 matrices, frozen) does (S_table / start 2.85 and 1.86 at κ = 1e3), so μ is chosen on it.
- **Stage 3** (new files: `src/model/logm_stage3.py`, `src/train_logm_stage3.py`, `phase1_logm/slurm/stage3.sbatch`,
  `phase1_logm/plan_b/stage3_scales.json`, tools `stage3_scales.py`, `stage3_eval.py`): arms M, K (control), P; σ and s
  from the oracle on 384 training spectra (s = 20.1); μ grid from rule (b) (μ_b = 5.75e-4); peak lr 1e-5 (pilots: 1e-4
  does not recover). Zero correction reproduces the table exactly. Hypotheses written before any run.
- Needs Thomas's commit, the fetch-and-diff check and the sbatch commands (order: M and K at μ = 0; M s8000 at the 3 μ;
  P at μ = 0; then the chosen μ). Arm D after these.

## 17 November (evening), code (autospec-2-0-log-function-fb): network arms S and D built and smoke-tested (not launched)

- Brief `sessions/tasks/2026-11-17_network_arms.md`. Design, decisions and hypotheses: `step2_plan_b.md`, "Network arms".
- New files only: `src/model/logm_planb.py`, `src/build_logm_spread_init.py`, `src/train_logm_step2n.py`,
  `phase1_logm/slurm/step2n.sbatch` (ARM = S_table, S_random, WK0, D), `phase1_logm/plan_b/table.json` (copy of stage 1's
  table, for the cluster), `phase1_logm/plan_b/spread_knots.json`, `phase1_logm/tools/step2/spread_check.py`.
- Decisions: S uses 64 knots chosen on the choice pool (even knots lose 4 to 6 times below κ = 1e2); S-table uses seed
  8100's family throughout (continuous network; costs 2.25 times below κ = 28 only); D is 64 x 64 at lr 5e-4. Proposed
  control WK0 (WK with exact scaling) to separate the spread from the scaling.
- Needs Thomas's commit, a `git pull` on the cluster (no frozen file changes) and the sbatch commands. Stage 3 next.

## 17 November (14:00), code (autospec-2-0-log-function-fb): width runs evaluated (T103 W256 seeds 8200/8300, T104 W1024)

- Copied back about 12:50; all four usable, no collapse. `step2k` code no longer frozen.
- **Results** (`step2_plan_b.md`, after the copy-back script of "Next cluster arms"; `job_summary/2026-11-17/width_eval.md`;
  new tool `phase1_logm/tools/step2/width_eval.py`, which reruns WK at all 4 seeds by the same code):
  - W256 / WK, realistic κ ≤ 1e4 (T94 / held-out): 0.73/0.66, 0.71/0.60, 0.77/0.75, 1.13/1.10 (seeds 8000 to 8300).
    Median over the 4 seeds: 0.75 and 0.71.
  - W1024 / W256: 1.79/1.98, 1.80/1.72 (worse); W1024 / WK 1.44/1.09, 0.93/0.98. Its training loss is also worse, and
    it has more kinks (182 and 262 over the 10 steps, against W256's 114 to 151 and WK's about 60). So it is
    under-optimized, not short of pieces; the kink count does not predict the error.
  - Every model 3.0 to 17.8 times above the table at κ ≤ 1e4; no divergence (0 of 38 each). The gap sits at κ = 1e2 to
    1e3 (4.6 to 64 times at 1e2); from 1e4 up the best seed (W256 s8100) is 1.1 to 1.8 times the table on realistic
    matrices, 0.95 to 1.34 on built spectra from 1e3 up.
  - Built worse than s_1024 from 1e2 to 3e2: W256 26 to 32%, W1024 29 to 41%, WK 33 to 36% (table 17.8%).
- Hypotheses: W1024 / W256 1.3 to 2 holds (except seed 8000 above κ = 3e4); W256 s8200 and s8300 / WK hold; W256's
  spread smaller than WK's not supported; every network 2 times or more above the table holds.
- `methods_by_kappa.csv`: 34 rows appended (arms W1024 and W256x4, the 4-seed median); 354 lines. `table_knots.py`
  has a new `--seeds` option.
- Open for the head and Thomas: rerun W1024 with `STEP2_LR=0.000125` (2 seeds), which tests whether the learning rate
  is the cause. It matters only if Q24 rules out the table.
- Waits on: Thomas's go on stage 3 and Q24.

## 17 November (night), records (autospec-2-0-log-function-17): built oracle refit and the full evaluation of FT, FTX, FT64L, W256 (weekly deck v170, worklist v57)

- Head's requests: (1) The built oracle refit (separate fits per spectrum, all 366): oracle / WK 0.02, 0.04, 0.08, 0.09, 0.12, 0.15, 0.18 per band (first fit 0.28 to 0.44), so about 10 times of headroom in distribution at κ = 1e3 to 1e4, as on realistic matrices; worse than s_1024: oracle 58% below 1e2 (35 of 60; side check 32, so "32 to 35 of 60"), 5% from 1e2 to 3e2, 0 above. Oracle / table about 0.05 to 0.48 (shape could add 3 to 6 times over the table on built spectra from 1e2 up, about 20 times below, 2.5 to 3.5 on realistic). (2) The full evaluation: realistic matrices at κ ≤ 1e4, / WK of the same seed: FT 0.98/0.98, 0.96/0.95; FTX 0.79/0.89, 0.47/0.59; FT64L 1.09/0.99, 0.52/0.64; W256 0.73/0.66, 0.71/0.60; every network 2.4 to 12 times above the table.
- Slides: 52 (oracle column 53 to 58% (32 to 35 of 60) below 1e2, 5%, 0%; "first fit" labels removed; footnote and notes), 48 (first row "in distribution too, 0.09"; the "Training does not close the gap" row with the full evaluation; the oracle graph regenerated with the refit's built line and uploaded; notes), 49 (stage 2 card "Full evaluation ..."; stage 3 expected "2.5 to 3.5 times on realistic at κ ≤ 1e4, 3 to 6 on built from 1e2 up, about 20 below 1e2"; notes rewritten and shortened), 47 (new W256 row), 50 (context note). Slide 29 untouched (its title is Thomas's call now that W256 beats WK, the head is raising it).
- Worklist: F43 (banner, built table replaced, oracle / table bullet, hypotheses: "a smaller gap on built spectra" refuted, "refit all 366" closed), D155, D159, D160 (full evaluation, hypotheses), status bullets. Next free labels: T105, Q25, F44, D161, A32.
- A deck v169 (another writer) came between my last two publishes; no conflict.
- Waits on: T103 and T104 (cluster), Thomas's go on stage 3 and Q24, the title of slide 29.

## 17 November (08:50), code (autospec-2-0-log-function-fb): built refit and full stage 2 evaluation done

- **Built refit** (`step2_oracle.md`, Part 1 on built spectra): all 366 refitted with one L-BFGS per spectrum; oracle /
  WK 0.02 to 0.18 per band (first fit 0.28 to 0.44), about 10 times at κ = 1e3 to 1e4, as on realistic matrices. 35 of
  60 worse than s_1024 below κ = 1e2. The 7 "built, oracle" rows of `methods_by_kappa.csv` replaced (backup
  `methods_by_kappa_before_refit.csv`); head's 2 and C2 of the oracle check now refuted.
- **ft_eval** (`step2_plan_b.md`, "Full evaluation of FT, FTX, FT64L and W256"; `job_summary/2026-11-17/ft_eval.md`):
  fine-tuning leaves WK at 0.91 to 1.0 from κ = 1e3 up (FTX helps below 1e3); W256 0.55 to 0.73 of WK; every network 2.4
  to 12 times above the table on realistic matrices at κ ≤ 1e4; no divergence. 68 rows appended to `methods_by_kappa.csv`.
- Correction: WK's kinks per step are 2 to 11 (fixed in `step2_plan_b.md`).
- Waits on: W256 seeds 8200, 8300 and W1024 (cluster); Thomas's go on stage 3.

## 17 November (night), records (autospec-2-0-log-function-17): W256 and FT64L done, four new cluster arms running (weekly deck v168, worklist v56)

- Head's requests: (1) W256 and FT64L from the training logs: W256 0.50 (seed 8000) and 0.72 (seed 8100) of WK of the same seed, 4 to 27 pieces per step against WK's 2 to 11, most units still unused; FT64L 0.99 and 0.95 (float64 training is not the fix; Code's 0.85 to 0.95 fails). (2) Correction: WK's pieces per step are 2 to 11, not 3 to 11. (3) Thomas launched 4 arms about 07:45: W256 on seeds 8200 and 8300, W1024 on seeds 8000 and 8100.
- Slides: 49 (stage 2 card: training-log sentence, then "Running: W256 on 2 more seeds, W1024 (does width keep paying?)"; footer links D159, D160, T103, T104; notes with the numbers and hypotheses; some older notes trimmed to fit), 48 (the "Training does not close the gap" row with 0.95 to 0.99 and 0.50 to 0.72; "2 to 11"), 50 ("2 to 11", context note with the W256 and FT64L results). Previews checked.
- Worklist: T101 became D159 (W256, done from the training logs), T102 became D160 (FT64L); new T103 (W256 seeds 8200 and 8300) and T104 (W1024) with the head's hypotheses; "3 to 11" corrected to "2 to 11" everywhere including D158; status and cluster bullets, D158 and Q24 context updated. Next free labels: T105, Q25, F44, D161, A32.
- The full evaluation against the table (ft_eval, after the built refit) is still pending for D159 and D160.
- Waits on: T103 and T104 (cluster), the built refit and ft_eval, Thomas's go on stage 3 and Q24.

## 17 November (night), records (autospec-2-0-log-function-17): capacity test done, T100 closed as D158 (weekly deck v166, worklist v55)

- Head's request, from Code's `table_reach` work (`step2_plan_b.md`: "table_reach from WK's weights", "Regressed start", "What separates them"): WK's 64-wide network can represent the table, but no training from WK's weights reaches it. Each step's network is piecewise linear in log κ (one kink per hidden unit); WK has 3 to 11 pieces per step (1 to 2 per decade), the table needs about 10 per decade; fitted to the table's objective it moves only below κ = 1e3 (×0.64 to 0.81); regressing onto the coefficients is worse. Distillation into WK's weights cannot work; stage 3 with the table as base is the proposed next step.
- Slides: 49 (Plan B: new headline "The table is the precise base; WK's network cannot reach it, so the shape goes on the table", stage 1 result with per-κ wording, stage 2 "refuted for WK's weights" with the mechanism, stage 3 "proposed next, table as base", expected 2.5 to 3.5 times better than the table; the side-check and per-seed footnote moved to the notes to fit), 50 (question 2: about 10 times at κ = 1e2 and 1e3, 4 times at 1e4; "a network can match the table only with its units spread over log κ, in effect a learnable table"; context note), 48 (the training row now reads "Training does not close the gap" with the piece counts; the headline; one row shortened to make room; no new row, there was no space). Previews checked.
- Worklist: T100 became D158 (done, "was T100"; links relinked, "T100 to T102" ranges rewritten), T101 (W256: Code counts its kinks with table_knots.py once copied back), T98 (proposed next, table as base; waits on Thomas's go and Q24), D155 and Q24 context, status bullets (new bullet, stage 2 and stage 1 bullets updated). Next free labels: T103, Q25, F44, D159, A32.
- Note: a deck version 165 appeared between my read (v164) and my publish (v166), from another writer; my publish touched only slides 48, 49 and 50 and was accepted without a conflict.
- Waits on: W256 and FT64L (cluster), the full stage 2 evaluation (ft_eval), the refit of all 366 built spectra, Thomas's go on stage 3 and Q24.

## 17 November (night), records (autospec-2-0-log-function-17): Plan B stage 1 is done, T96 closed as D157 (weekly deck v163, worklist v54)

- Head's request, from Code's stage 1 results (`step2_plan_b.md`, "Stage 1 / Results"; `job_summary/2026-11-16/plan_b/table_eval.md`; 17 "table" rows in `methods_by_kappa.csv`): the coefficient table (same input and 10 products as WK) is 8 to 10 times more accurate than WK at κ ≤ 1e4 on realistic matrices (per κ 8, 10, 4, 2, 2 times), better on all 38, no divergence; built set, none of 9,925 spectra from κ = 3e2 up worse than s_1024.
- **New slide 46** (`nov17-ctable`, "Coefficient table on log κ, Plan B stage 1"), after WK20; the old 46 to 51 are now **47 to 52** (comparison 47, weaknesses 48, Plan B 49, questions 50, seeds 51, target 52). All "slide N" references in the slides and the worklist were remapped, `deck.json` updated. New graphs uploaded (table ratio graph, highlight products graph with the table line).
- Other slides: 29 (products graph with the table line; third bottom paragraph, per-κ numbers kept next to the headline), 30 (recap: "no network changed it", table halves failures from 1e2 to 3e2), 47 (new "table" row), 48 (headline, two rows; the classical-comparison line moved to notes), 49 (stage 1 card done with result; stage 2 "running: capacity test, W256, FT64L"; per-seed footnote), 50 (question 2 sharpened), 52 (target: full built set columns for WK and the table, 10,240 spectra, beside the 60-per-band sample; headline "met from κ = 3e2 up"), cover notes.
- One wording choice: the head's sentence "Chebyshev then needs 1.9 to 3 times more products" is written on slide 29 as "12 to 37 products" (1.2 times at κ = 1e2, 1.9 at 1e3, 2.4 at 1e4, 3.0 at 1e5, 3.7 at 1e6 per learned product), since 1.9 to 3 leaves out both ends.
- Worklist: T96 became D157 (done, "was T96"), T100 (capacity test) in progress with the head's hypotheses, Q24 rewritten with the result, status bullets, cluster bullet (4 jobs running). Next free labels: T103, Q25, F44, D158, A32.
- Waits on: the capacity test (T100), the full stage 2 evaluation (ft_eval), W256 and FT64L, the refit of all 366 built spectra.

## 17 November (02:20), code (autospec-2-0-log-function-fb): Plan B stage 1 done (table evaluated); side check T = 15, 20 done

- **Stage 1** (`phase1_logm/results/step2_plan_b.md`, "Stage 1 / Results"; tables `job_summary/2026-11-16/plan_b/table_eval.md`):
  table / WK 0.13 (T94) and 0.10 (held-out) at κ ≤ 1e4, better on all 38 matrices, no divergence; built set 0.26 to 0.45
  per band, 0.0% worse than s_1024 from κ = 3e2 up, 17.8% from 1e2 to 3e2, 91.6% below. Family switch at κ = 28 (seed 8000
  below, 8100 above). 17 "table" rows appended to `job_summary/2026-11-15/methods_by_kappa.csv`.
- **Side check** T = 15 and 20 in the same file (head relayed it; deck v162).
- `ft_eval.py` now also covers FT64L and W256; their copy-back commands are in `step2_plan_b.md` ("Next tests").
- Running locally: `table_reach.py` seeds 8000 then 8100. Then the built refit (366 spectra; `oracle_built.json` backed
  up as `oracle_built_joint.json`), then `ft_eval.py` (FT, FTX, and FT64L and W256 once copied back).
- Waits on: W256 and FT64L (cluster) for the rest of stage 2's evaluation.
- **Update 07:45:** table_reach done (verdict "can represent, cannot reach": WK uses 2 to 11 of 64 units as kinks along
  κ); W256 and FT64L copied back (logs: W256 / WK 0.50 and 0.72, FT64L 0.99 and 0.95). Thomas launched W256 seeds 8200,
  8300 and W1024 seeds 8000, 8100 (step2k code frozen until copied back). Built refit running since 07:22 (about 1.5 h),
  then `ft_eval.py`.

## 17 November, records (autospec-2-0-log-function-17): side check at T = 10, 15, 20 done, T99 closed as D156 (weekly deck v162, worklist v53)

- Head's request, from Code's side check (`step2_plan_b.md`, "Side check"): per-spectrum oracle on the 60 built spectra below κ = 10² at T = 10, 15, 20 is worse than s_1024 on 32, 33, 28 of 60; median error 2.6e-6, 3.0e-6, 1.2e-6; T = 20 cuts the error about 3 times (better than T = 10 on 45 of 60) but failures only from 32 to 28; 27 of the 28 are spectra where s_1024 is at float32 precision (median 2.2 times above it). The fits are local, so the numbers are upper bounds on the reachable error.
- Slides: 47 (row "Below κ = 10²", notes, caveat bullet), 48 (side-check line, notes, footer link T99 to D156), 49 (question 1 rewritten as the head worded it, "more steps" option dropped, notes), 51 (53% at 10 steps, 47% at 20; headline, notes), cover notes. Previews checked. The T = 10 median error is now 2.6e-6 everywhere (the T = 10 table of the side-check write-up has both 2.4e-6 and 2.6e-6; I used the final table's 2.6e-6).
- Worklist: T99 became D156 (done, "was T99"; links relinked, the "T96 to T99" mentions rewritten), F43 (banner, bullet), Q23 (new wording), status bullet. Next free labels: T103, Q25, F44, D157, A32.
- Waits on: stage 1's table evaluation (T96), the full stage 2, W256 and FT64L, the refit of all 366 built spectra.

## 16 November, code (autospec-2-0-log-function-fb): Plan B stage 2 ready to launch; stage 1 table fitting

- Task `sessions/tasks/2026-11-16_plan_b.md`; results `phase1_logm/results/step2_plan_b.md` (stage 1 and 2 hypotheses,
  stage 3 design note).
- **Stage 2 (for Thomas, after the meeting):** new `src/train_logm_step2ft.py` and `phase1_logm/slurm/step2ft.sbatch`.
  - Fine-tunes WK's plateau model on WK's own spectra: warm-up to 1e-5 over 20 epochs, cosine to 1e-7 at epoch 400,
    batches of 2000, no weight decay, then a full-batch L-BFGS finish.
  - Smoke-tested locally (the rebuild reproduces WK's held-out 2.773056 exactly; usability check passes).
  - Commit these two files, `git pull` on the cluster, then the 4 sbatch lines in the results file: FT and FTX (exact
    scaling), seeds 8000 and 8100. About 3 hours each.
- **Stage 1:** `phase1_logm/tools/step2/coeff_table.py` is fitting 123 rows locally (both seed families, Part 3's
  budget), the realistic range first; finished about 21:40. Evaluation `coeff_table_eval.py` next, then
  `table_reach.py` and the depth side check `oracle_depth.py`.
- **Caveat found:** Part 1's built-sample oracle used one L-BFGS on 64 spectra at once. On the table, that stopped 4 to
  5 times short of separate L-BFGS runs, so Part 1's built numbers (headroom about 3 times in distribution; 56 of 60
  worse than s_1024 below κ = 1e2) may be pessimistic. The side check refits T = 10 with separate L-BFGS to measure
  this.

## 17 November, records (autospec-2-0-log-function-17): below κ = 10² is reachable for about half (weekly deck v161, worklist v52)

- Head's request, from Code's side check (separate fits per spectrum, T = 10): the oracle beats the 1024-term series on 28 of 60 built spectra below κ = 10² (the first joint fit said 4); 11 of 14 below κ = 30; WK on 0; median oracle error 2.4e-6 against WK's 2.0e-4, room about 80 times; the series is at the float32 floor on 38 of 60. The built-sample rows (0.28 to 0.44, other bands) are marked first fit, upper bounds, refit pending.
- Slides: 47 (row "Below κ = 10²: reachable for about half", headline "precision is the limit there too", notes bullet; "at least about 3 times" labelled first fit); 30 (recap, bullet 3 and notes); 48 (side-check line, notes); 49 (question 1 without the conditional: "what should the target be?", notes); 51 (oracle below 10² is 53%, 32 of 60, separate fits; other bands "first fit, refit pending"; headline, footnote, notes); cover notes (Open line). All previews checked.
- Worklist: F43 (banner, below-10² bullet, hypotheses line), Q23 (new wording, no conditional), T99 (result at T = 10 added). T99 stays open (In progress) because T = 15 and 20 are still running; it moves to Done when they land. Status header bullet and the 15 to 16 November bullet updated.
- Waits on: T = 15 and 20 (Code, local); the refit of all 366 built spectra; the table (stage 1); W256 and FT64L.

## 17 November (night), records (autospec-2-0-log-function-17): W256 and FT64L running (weekly deck v160, worklist v51)

- Head's request: Thomas launched W256 (WK at width 256, jobs 1107896, 1107897) and FT64L (float64 L-BFGS on WK's loss, jobs 1107898, 1107899) on 17 November.
- Slide 48: the stage 2 card's "Next" line now ends "Running tonight: W256 (width 256) and FT64L (float64 L-BFGS)"; the result line is shortened to fit. Notes: purpose and Code's predictions (W256 / WK 0.6 to 0.8, still 1.5 times or more from the table; FT64L error ×0.85 to 0.95), trimmed elsewhere to stay under 4000 (3976). Footer links T101 and T102.
- Worklist: new T101 (W256) and T102 (FT64L), both "In progress" with purpose, hypotheses and the frozen-code note; links to T100 and D155; status bullet updated. Next free labels: T103, Q25, F44, D156, A32.
- Waits on: the two jobs (3 to 6 hours), then their evaluation; Code's table and T100.

## 17 November, records (autospec-2-0-log-function-17): Plan B stage 2, first verdict (weekly deck v159, worklist v50)

- Head's request, from Code's training logs: fine-tuning WK barely helps (error ×0.98 FT, ×0.95 and ×0.88 FTX, trainer's held-out set; all four runs usable; L-BFGS phase stalled in float32). Marked preliminary everywhere.
- Slide 48, stage 2 card: result, next step (can the network represent the table?) and an amber "Done, preliminary: full evaluation pending" pill; notes carry the numbers and the L-BFGS stall (3996 characters; the old fallback sentence was folded in). Footer links D155 and T100.
- Slide 47: a table row "Training noise is not the cause" (gains 2 to 12%) and a clause in the headline; a note bullet.
- Worklist: T97 is now D155 (done, preliminary, with the result; hypothesis (1) refuted, (2) and (3) not yet tested); new T100 (capacity test, table_reach.py, no hypotheses yet); status bullet and header dated 17 November. Also fixed stale slide numbers (Plan B is slide 48, the questions slide 49) in the status, T96, F43 and Q23.
- Next free labels: T101, Q25, F44, D156, A32.
- Waits on: Code's table (stage 1) and the full stage 2 evaluation; the stronger oracle fit; T100.

## 17 November (early), records (autospec-2-0-log-function-17): input, loss and training data added to every method slide (weekly deck v157)

- Thomas asked for the objective loss, the training data and the input in the blue box of block B on every method slide. The 14 method slides (32 to 45) now end the box with three lines: Input (what the network reads, per method), Loss (log r + 0.3 max(0, log r)², r = squared error over that of the 1024-term series, floored at 2⁻²⁰) and Data (old mix for A, B, C2, Q, R, W, WM, P; generator spectra only for C1; κ-matched mix for K, WK, WKM, WKP, WK20, the last at T = 20). The same facts are in the notes. Layout checked in a headless preview; published as v157.
- Head, please check: the Data lines come from CONTEXT.md and the slide texts, not from the trainers. W, WM and P are on the old mix; WK's input is λmax and λmin only (2 numbers, as its formula says); A's 5 + 5 is the log of the 5 largest and 5 smallest eigenvalues.

## 17 November (early), records (autospec-2-0-log-function-17): method 1's slide back before the methods; Plan B stage 2 running (weekly deck v156, worklist v49)

- Thomas asked for "why method 1 is the reference" back before the methods. It is slide 31 (after the recap, no longer backup); the methods are 32 to 45, the table 46, the new weaknesses 47, Plan B 48, the questions 49, backups 50 (WK's seeds) and 51 (Oleg's target band). Page numbers, slide references in all notes and the cover notes follow the new order (v155).
- Head's request: Plan B stage 2 is running. Slide 48's stage 2 card says "Running: 4 cluster jobs launched 16 November (FT and FTX, 2 seeds each)" and the notes give the setup (v156). Worklist T97 is "In progress" with the setup (FT and FTX, WK seeds 8000 and 8100, Adam 1e-5 to 1e-7 over 400 epochs, batches of 2000, L-BFGS phase) (v49).
- The corrections of 17 November (WK20 range on slide 45, "below κ = 10²" on question 1) are in v154 and carried through.
- Waits on: Code's stage 1 and the stronger oracle fit; the stage 2 results (4 jobs, about 3 hours each); Thomas's review.

## 17 November (early), records (autospec-2-0-log-function-17): the 17 November block restructured at Thomas's request (weekly deck v153, worklist v48)

- **Thomas's structure:** highlight; recap of last week's small-κ weakness; one slide per method (A. what we try to upgrade, B. what is new with a formula and the expected result, C. the result and what it implies, with the reason when results missed the hypotheses); comparison; new weaknesses and the tests; next steps and new methods.
- **Deck, slides 28 to 51 (printed numbers now equal the viewer positions; before, the extra slide 24b of the 10 November deck made the viewer one ahead):** 28 cover; 29 highlight (unchanged apart from numbers); 30 recap (new: graph of step 2's failures against the series by κ band, what we tried to improve, method 1 as yardstick); 31 to 44 one slide per method (A, B, C1, C2, Q, R, K, W, WK, WM, P, WKM, WKP, WK20), rebuilt in the A/B/C form with compact graphs and a mini table of the ratios; 45 comparison table; 46 new weaknesses and tests (the oracle slide rebuilt: oracle and interval-only graph, table weakness / test / result, incl. Oleg's target band and WK20 and seeds as tests); 47 Plan B; 48 questions; backup: 49 method 1 as the reference, 50 WK's 4 seeds, 51 Oleg's target band by band.
- **Head's corrections applied (his message of 17 November):** the recap says no method changed the small-κ failures (98 to 100% below 1e2, 33 to 37% from 1e2 to 3e2); interpretations are marked "our reading" or "likely", measured facts apart; Q, R, C2, C1, WKM, WKP lead with (a) interval-only maps robust and shape corrections tuned to the generator's shapes, then (b) the imprecise map, (c) the round 1 confounds; W's reason is capacity shared with unfittable low-κ spectra (why step 1 did not need it: not measured); WK20's 0.1 to 0.3 came from s2's depth curve; WKP's gain above 1e4 follows the shrinking precision loss; the 28-wide input hypothesis was removed.
- **Notes:** each method slide: GOAL AND METHOD, EXPECTED RESULT (written before the run), RESULT, WHY AND THE NEXT STEP, If asked. The definitions (ratio, T94, built set, method 1's peak at 1e3) moved to the recap's notes.
- **Worklist v48:** slide numbers in F42, F43, T96, T97, Q23, Q24 and the status bullet follow the new numbering.
- Waits on: Code's stronger oracle fit (slides 46, 48 and the unresolved wording); Thomas's review of the restructure.

## 16 November (night), records (autospec-2-0-log-function-17): "out of reach below 1e2" becomes "unresolved" (weekly deck v152, worklist v47)

- The head's correction: Part 1's built-sample oracle used one joint L-BFGS over 64 spectra, which Code found stops 4 to 5 times short of separate runs per spectrum, so the 56 of 60 below 1e2 and the "about 3 times" in-distribution headroom may be pessimistic. A stronger fit (separate runs, at 10, 15 and 20 steps) runs tonight.
- **Deck v152:** slide 45 (card "56 of 60" now "Below κ = 10²: unresolved. Our first fit ... stops short; a stronger fit runs tonight", headroom "at least about 3 times", notes), slide 46 (headline, column "oracle (first fit)", footnote, notes), slide 48 (side-check line and notes), slide 49 (question 1 conditional: "if the stronger fit confirms that 10 steps cannot beat the series below 1e2, which do you prefer"; notes). Slide 28, the cover and the table did not contain the claim, so are unchanged. Numbers kept, labelled "first fit".
- **Worklist v47:** F43 (below 1e2 bullet rewritten as unresolved, Open banner added, "at least about 3 times", column header "first fit"), Q23 (conditional), T99 (renamed "a stronger oracle fit at 10, 15 and 20 steps below 1e2"), status bullet. The realistic-matrix oracle (about 10 times) was fitted matrix by matrix and the interval-only fit is separate, so I left both as they are and said so in the F43 banner; confirm with Code.
- Waits on: Code's stronger fit (then slides 45, 46, 49 and F43, Q23, T99 say it either way).

## 16 November (evening), records (autospec-2-0-log-function-17): Plan B, the classical comparison and the questions (weekly deck v149, worklist v46)

- Brief: `sessions/tasks/2026-11-16_slides_plan_b.md`. Each slide was read right before the change; no edit of Thomas's was overwritten (the live deck had newer versions from others, merged by working on the live copies).
- **Deck, slides 27 to 49:**
  - 28 highlight: WK against method 1 (smaller graph) and a new graph of the Chebyshev products needed to match method 1, WK and the oracle (dashed, diagnostic), reference line at 10; the inverse scaling and squaring numbers as a table; notes corrected (interval-only fit about 5 times on realistic matrices, 2.5 times only the grid's lower bound) and the line "a 3 times gain is worth 2 to 4 Chebyshev products" added.
  - 45 oracle: one line with the Chebyshev products to match the oracle (13, 19, 27, 36, 38 against WK's 10, 16, 20, 25, 26).
  - 46 (new): Oleg's target, band by band (WK and oracle failures against s_1024, from oracle.md).
  - 47 table (was 46, page number only); 48 Plan B (was the draft slide 47; three stages with expected result and status; no "draft"); 49 (new) questions for Oleg and Shenghao (question 3 on Michael's slide 3 tagged "Thomas to confirm before asking").
  - Cover notes rewritten for the new order; slide references in the notes updated.
- **Worklist v46:** T96 (stage 1, the table; in progress), T97 (stage 2, fine-tune WK), T98 (stage 3, the shape), T99 (side check: the oracle at 15 and 20 steps below 1e2), Q23 (below 1e2: what target), Q24 (may a table be part of the method). Plan file linked. F43 and the status bullets now point to Plan B. Next free: T100, Q25, F44, D155, A32.
- **Disagreement with a source, left as is:** the brief says the larger built set's WK failures (1.7 to 1.8% overall) are "all below κ = 1e2". I first used the s2 runs of `step2_depth_and_penalty.md` (100% below 1e2, 33 to 34% from 1e2 to 3e2, 0.3 to 0.7% from 3e2 to 1e3); the head corrected that to WK's own figures from `job_summary/2026-11-12/step2k_eval.md` (WK s8000 / s8100: 100% / 98.1%; 34.6% / 33.2%; 0.3% / 0.3%; none from 1e3 up; overall 1.8% / 1.7%), now in the notes of slide 46 (deck v150).
- Waits on: Thomas (question 3 on slide 49); Code's stage 1 results, the side check, and the stage 2 launch commands (slide 48 statuses to update).

## 16 November, code (autospec-2-0-log-function-fb): oracle check final (Part 3 on all 38, seed 8100 grid check)

- `phase1_logm/results/step2_oracle.md` is final. Tables `job_summary/2026-11-15/oracle/oracle.md` (regenerated);
  data `interval_opt.json` (38 matrices), `interval_grid_s8100.json`. methods_by_kappa is unchanged.
- **Part 3, all 38 matrices:** the best coefficients given only λmin and λmax (fitted on WK's training mix, never on the
  matrix) beat WK on all 38 and method 1 on all 38.
  - WK / interval optimum: 14, 4.9, 4.3, 3.0 and 2.1 at κ = 1e2 to 1e6; 5.1 at κ ≤ 1e4 (T94 4.6, held-out 7.5).
  - Interval optimum / method 1: 0.053 at κ ≤ 1e4.
  - It closes 55 to 72% of WK's gap to the per-matrix oracle (in digits); the shape is worth the remaining 1.7 to 3.7 times.
  - The same gain in distribution (on-matrix gain / in-distribution gain 1.12). float32 holds (1.08 at most).
- **Seed 8100 grid check (κ = 100 to 251):** continuous, interpolation loses 6% at the median. But from κ = 112 to 200
  seed 8100's family is 1.5 to 1.9 times worse than seed 8000's (still 2.0 to 3.3 times better than WK).
- **Reading:** WK's loss is the precision of its interval-to-coefficients map; the next lever is the network and its
  training (table on log κ, distillation, longer training), for Thomas to decide. Not yet a method for the slides: no
  table has been built and evaluated.
- **For Records (slide 45 placeholder):** the realistic interval-only line is the "WK / interval optimum" or
  "interval optimum / oracle" columns of `step2_oracle.md` Part 3 (pooled T94 and held-out; per-set tables in
  `oracle.md`).

## 16 November, records (autospec-2-0-log-function-17): slides for 17 November finished (weekly deck v143)

- Brief: `sessions/tasks/2026-11-16_slides_update.md`. Michael's results deck untouched. Page numbers now run 27 to 47.
- **Changed:** 28 highlight (4 seeds and the oracle finding added; graph smaller to fit); 29, cover and the slide references in the notes of C2, R, WK, WM (renumbered); 38 WK (pointer to the 4 seeds); 40 WM (page number); 41 P (both seeds, redrawn, verdict did not help); 42 WKM (did not help) and 43 WKP (mixed: helped only on built spectra above 1e4), placeholders replaced, against WK; 46 table (WKM, WKP, WK20 and the oracle row greyed as a diagnostic; P row updated; headline changed because WK20 is also below 1 at all five κ).
- **New:** 39 WK's reliability (4 seeds); 44 WK20 (with the Chebyshev products per learned product); 45 the oracle check (labelled diagnostic; 56 of 60 below 1e2 on the slide; realistic interval-only fit is a labelled placeholder, to draw when Code's Part 3 on all 38 is final); 47 Plans, labelled a draft (Thomas has not confirmed).
- **Numbers disagreeing with the write-ups, left as they are:** (1) `step2_next_inputs.md` says P / method 1 on built spectra is 0.98 to 1.11 from 1e3 up; the csv bands from 1e3 up give 0.94 to 1.11 (notes of slide 41 give both). (2) The csv "oracle" rows hold the ratio to method 1 (0.0093 to 0.23 on T94); the oracle / WK ratios on slide 45 (0.04 to 0.25) come from `step2_oracle.md`, typed in the figure script. (3) The 4-seed file says 27 Chebyshev products at κ = 1e6 for WK, the 2-seed slides 26 (slide 28 keeps 26).
- Checked: WK20 and WK products per learned product match the brief; the WK seeds table matches `step2_wk_seeds_depth.md`.
- Scripts (scratchpad `w18`, not in the repository): `figs2.py`, `update.py`; figures are PNGs uploaded as assets of the deck.
- Slide 28 notes now say the products are for the 2-seed WK (26 at κ = 1e6; 27 with 4 seeds), deck v144 (head's request).
- **Worklist v44** (https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS). Labels used: **F41** (WKM, WKP on WK's configuration, P on both seeds), **F42** (WK's 4 seeds and WK20), **F43** (oracle check; Open banner: Part 3 on all 38 still running, seed-8100 table check pending), **D154** (T95 done, "was T95", all links to T95 now point to D154). Status heading is now 16 November: the blocker line is replaced by "cluster back, no job running", and a "15 to 16 November" bullet is added. Next free labels: T96, Q23, F44, D155, A32. No to-do was created for the plans (slide 47) until Thomas confirms them.
- **Later the same day (Code's final `step2_oracle.md`):** slide 45 now draws the realistic interval-only fit (T94 line 0.080, 0.22, 0.25, 0.34, 0.47; held-out diamonds 0.065, 0.13, 0.21, 0.34, 0.45; exact values from Code), labelled "what a coefficient table on the interval could reach, fitted on training spectra only, no table built yet"; headline now says about 5 times better on realistic matrices; notes updated (deck v146). Footers of slides 41 to 45 now link F41 to F43 and D154 instead of T95 (v147). Worklist v45: F43's Open banner removed, Part 3 on all 38 added (5.1 times WK up to 1e4, 19 times method 1, closes 55 to 72% of the gap to the oracle), the seed-8100 family check added, status bullet updated.
- Waits on: Thomas confirming slide 47 (the head will send the list); then T96 onward for the plans.

## 16 November, code (autospec-2-0-log-function-fb): evaluations of WK's 4 seeds, WK20 and P (2 seeds)

- **Results:**
  - `phase1_logm/results/step2_wk_seeds_depth.md` (Results);
  - `step2_next_inputs.md` ("Results: arm P").
- **Tables:**
  - `job_summary/2026-11-16/step2s_eval.md`;
  - `job_summary/2026-11-12/step2n_eval_P2.md`.
- **Slide tables:** `job_summary/2026-11-15/methods_by_kappa.{md,csv}` rebuilt, with WK20 added and P on both seeds.
  - WK stays the 2-seed arm. The other arms' rows are unchanged, and the 17 oracle rows are kept.
  - Backups: scratchpad `methods_by_kappa_before_v3.*`.
- **WK, 4 seeds:**
  - 4 of 4 usable, and no divergence on any realistic matrix.
  - Every seed beats method 1 on all 15 T94 matrices at κ ≤ 1e4.
  - Quality varies 2 to 3.5 times between seeds: seeds 8100 and 8300 are better than 8000 and 8200.
  - WK / method 1 is 0.33 on T94 and 0.37 held-out (2 seeds: 0.31 and 0.36), so the slide numbers stand.
- **WK20 (20 products):**
  - about 2 times better than WK (0.54 on T94, 0.51 held-out; built 0.42 to 0.52); WK20 / method 1 is 0.18 to 0.19;
  - Chebyshev keeps pace: it needs 0.85, 1.10, 1.45 and 1.60 products per WK20 product at κ = 1e3 to 1e6;
  - no gain at κ = 1e2.
- **P, 2 seeds:**
  - both usable;
  - P / R 0.78 on T94 at κ ≤ 1e4, but P / method 1 is 2.18 (1.26 with seed 8000 alone);
  - all 5 hypotheses hold, except "held-out within 0.3 digits of R" (P is better).

## 16 November, code (autospec-2-0-log-function-fb): oracle check, Parts 1 and 2 done (task 2026-11-15_oracle)

- `phase1_logm/results/step2_oracle.md`. Tables in `job_summary/2026-11-15/oracle/oracle.md`. Tools:
  `phase1_logm/tools/step2/oracle_coeffs.py`, `oracle_features.py`, `oracle_interval.py`, `oracle_grid.py`,
  `oracle_report.py`.
- **Per-matrix oracle** (a diagnostic upper bound):
  - oracle / WK on realistic matrices: 0.02 to 0.04 at κ = 1e2, 0.08 to 0.10 at 1e3 to 1e4, 0.15 to 0.42 at 1e5 and
    1e6;
  - on built spectra: 0.28 to 0.44;
  - float32 and float64 agree.
  So the recurrence is not the limit (case a refuted), except below κ = 1e2, where even the oracle is worse than
  s_1024 on 93% of built spectra.
- **Part 2:** features are near the edge of the training range, not outside it. Moments 16% and Ritz values 21% outside,
  against 3% and 9% by chance; none jointly.
- **Part 3 and the κ grid:** final, in the entry at the top ("oracle check final").
- **Slide rows:** 17 oracle rows appended to `job_summary/2026-11-15/methods_by_kappa.csv`, and in
  `oracle/oracle_by_kappa.csv`.

## 15 November, code (autospec-2-0-log-function-fb): WK seeds 8200 and 8300, and WK at T = 20, set up

- Thomas's request, for tonight's GPUs. No new code.
- Hypotheses, launch and copy commands: `phase1_logm/results/step2_wk_seeds_depth.md`.
- **The runs:** WK at seeds 8200 and 8300; then WK20 at seeds 8000 and 8100, with `--dependency` on the first two.
- **Evaluation wrapper:** to be written before the copy.
- **Also running locally:** the oracle check (`step2_oracle.md`).

## 15 November, code (autospec-2-0-log-function-fb, earlier -49): WKM and WKP evaluated; neither improves on WK

- **For Records (slides 41 and 42) and the head:** the messages could not be delivered (no peer session was running), so
  this entry is the notice. methods_by_kappa.csv and .md have the WKM and WKP rows.
  - WKM: did not help against WK on realistic matrices.
  - WKP: mixed (better than WK on built spectra above κ = 1e4, worse elsewhere).

- **Results:** `phase1_logm/results/step2_wk_inputs.md` ("Results, 15 November"). Tables in
  `job_summary/2026-11-13/step2w_eval.md` and `step2w_eval_heldout.md`. All 4 runs usable, no divergence on either
  realistic test set.
- **WKM (WK plus moments):** WKM / WK is 1.31 on T94 and 1.12 on the held-out families at κ ≤ 1e4, and level on the built
  set (0.75 to 0.97 from 3e2 to 1e5). It still beats method 1 at κ ≤ 1e4 (0.45, 0.41).
- **WKP (WK plus per-step Ritz values):** WKP / WK is 4.14 on T94 and 2.94 held-out at κ ≤ 1e4, worse than method 1
  (1.69). On the built set it is better above κ = 1e4 (0.66 to 0.88) and worse below (1.2 to 2.6). Its error varies 1.3 to
  1.4 times across random probes below κ = 1e3.
- **Hypotheses:** 1, 2 and 6 hold; 3 partly; 4 and 5 refuted. WK stays the best model on realistic matrices.
- **Per-κ table:** `job_summary/2026-11-15/methods_by_kappa.csv` and `.md` regenerated with WKM and WKP rows (34 added,
  the 167 earlier rows unchanged), by a copy of the head's script with two extra sources
  (`<Code scratchpad>/methods_by_kappa_v2.py`).
- **Waits on:** 1105532 (P seed 8100), then P's copy and `step2n_eval.py` with both seeds.

## 15 November, records (autospec-2-0-log-function-d7): slides for the meeting of 17 November (deck version 140)

- Weekly deck (https://claude.ai/artifact/2TH14b979vfXoqkomUngnL), 17 new slides after slide 26 (page numbers 27 to 43); Michael's results deck untouched. New section s7 in deck.json.
- Slides: 27 cover; 28 highlight (WK, held-out check, products Chebyshev and ISS need); 29 why method 1 is the reference (s2 diverges on 19 of 25, method 1 on none); round 1 (11-wide): 30 A, 31 B, 32 C1, 33 C2, 34 Q, 35 R; round 2: 36 K, 37 W, 38 WK, 39 WM; round 3: 40 P, 41 WKM, 42 WKP (placeholders, "running, results Monday"); 43 table of all methods plus the depth and penalty rows (built set only).
- Each method slide: title, one-line headline with the formula, graph (method against method 1 on a log scale, realistic solid, built-set band medians dashed, control grey, diverged points at the top edge), a verdict tag (helped / did not help / mixed) with the answers against the control and against method 1. Notes: WHAT IT DOES, WHY WE TESTED IT (hypotheses written before the run), RESULT, If asked.
- Numbers from `job_summary/2026-11-15/methods_by_kappa.md` and `.csv` (graphs drawn from the csv); hypotheses and outcomes from `phase1_logm/results/step2_*.md`. The T = 6, 15, 20 cells of slide 43 are band medians divided by T = 10's, computed from `step2_depth_and_penalty.md`'s table (not a stored number).
- Version 141 (head's two fixes): slide 43's last four rows now say "built set; ratio to T = 10 (the s2 runs, within 0.89 to 1.05 of method 1 there)" in the row label, the cell text and the footnote; slide 32 now says "23 of 25 matrices (median over seeds, all κ)" and "27 of 40 model-matrix pairs at κ ≤ 10⁵".
- Graph script and slide builder (scratchpad, not in the repository): `scratchpad/w17/figs.py`, `build.py`. Figures are PNGs uploaded as assets of the deck.
- Waits on: Code fills slides 41 and 42 (graph for WKM and WKP: re-draw from the new csv rows, replace the two images, add the numbers to the notes and the table rows); P's seed 8100 (job 1105532) for slide 40; next-steps slide waits until Monday.
- Checked against the files, noted in the notes: the head's brief says "failures 1.7 to 1.8%" for WK's built set; the file says 100% below 1e2 still, so the notes say that. C1's 23 of 25 divergence (matrices) differs from the 27 of 40 model-matrix pairs of `step2_realistic_training.md`; both are on slide 32's notes.

## 14 November, records (autospec-2-0-log-function-d7): missing results added to the worklist (v43)

- Worklist v43. Labels used: **F40** (realistic training arms A, B, C1, C2 and feature inputs Q, R, one row with a table), **D153** (T94 done: final table, CIFAR-10 held out; relabelled from T94 with a "was T94" line, banner removed, all links to T94 now point to D153). Next free: T96, Q23, F41, D154, A32.
- Slides untouched.

## 14 November, records (autospec-2-0-log-function-d7): worklist updated while the cluster is down (v42)

- Worklist v42. Labels used: **D152** (Oleg, 12 Nov: moments "sound interesting", richer inputs, per-step Ritz values; method 1 for Michael's slides), **F38** (K, W, WK, WM: both fixes count, WK best, 11-wide correction), **F39** (WK on 13 fresh matrices), **T95** (richer inputs: P, WKM, WKP; blocked by the outage). Next free: T96, Q23, F40, D153, A32 (CONTEXT said F38 next; F39 was also used).
- Banners added: T91 (Thomas: slide 3 method 1 or WK, tell Oleg first; recover slide 3 edits from v71 history; commit new files), T94 (progress; its own table in step2_realistic_dense.md is still not summarised on the page). Status heading is now 14 November, with a blocker line (cluster down 14 to 15 November) and a 12 to 13 November bullet.
- Not on the page, for the head to decide: arms A, B, C1, C2, Q, R of the realistic training (step2_realistic_training.md, step2_feature_inputs.md) and T94's final table (step2_realistic_dense.md).
- ACTIVE.md: records line now -d7. Slides untouched.

## 12 November, records (autospec-2-0-log-function-2b): LaTeX (Beamer) version of Michael's three slides

- New file `phase1_logm/slides/results_slides_beamer.tex`, in the style of the PRISM slides (default Beamer theme, 16:9, Latin Modern Sans, dark blue 1F4D79 structure colour sampled from the PRISM PDF, grey footer bar with page numbers, block titles in blue). Three frames matching the deck of 12 November (v78), speaker notes as `
ote{}` (hidden by default). Not compiled here (no TeX on this machine): the slide 3 frame is the one at risk of overflowing.

## 12 November, records (autospec-2-0-log-function-2b): Michael's slide 3 reorganised (deck v78)

- Thomas: explain inverse scaling and squaring, reorganise slide 3. Now: headline; a blue box defining the two classical methods; two equal panels (built matrices; realistic dense matrices at κ = 100 and 10,000, products from the T94 table: Chebyshev 9 to 10 and 15 to 17, ISS 45 and 45 to 50); the Open box. Errors at κ = 1,000, 100,000 and 1,000,000 are in the notes only. The page saved 3 minutes earlier had identical content, so no edits were lost this time.

## 12 November, records (autospec-2-0-log-function-2b): Michael's slide 3 edits (deck v76)

- Thomas: slide 3 table now has the error in the column headers ("10 products, relative error: 0.5 to 3%"), the error row deleted; "Open" line shortened (detail moved to the notes); "0 of 50 diverge" replaced as the panel highlight by "4.5 to 5 × fewer products" than inverse scaling and squaring (45 to 50 against our 10); the no-divergence fact stays in the notes. Slide 1 title is now "Testing AutoSpec Robustness" (Thomas); its notes heading follows.
- Warning for everyone: Thomas edits the deck in the page at the same time. Page saves landed 2 seconds before my publishes twice (v70, v76), so a publish of a whole slide file from a copy read minutes earlier can overwrite his latest edits. Re-read the live file right before editing and publish immediately, or use `edits` (old_str/new_str) on the publish.

## 12 November, records (autospec-2-0-log-function-2b): Michael's slide 3 finalised (deck v71)

- Head's message (Oleg: use method 1, the step 2 models with the interval input). Slide 3: headline "Robust on realistic dense matrices: 10 learned products match about 15 of the best classical polynomial and about 50 of inverse scaling and squaring" (still marked "to confirm"); right panel = T94's 25 realistic matrices, 0 of 50 diverge, median error 0.02%, 0.26%, 1.9%, 6.2% at κ = 100 to 100,000, Chebyshev 9 to 10 and 15 to 17 products, ISS 45 to 50 (from `step2_realistic_training.md`, rows s2int). Notes: why the interval input, the honest limit, moments as work in progress (C1 does not yet work on realistic matrices: it diverges there, 27 of 40 pairs), wall time, open points.
- Mistake to know about: I read slide 3 from a stale version (the tool had warned that a newer one existed) and overwrote it; Thomas's page edits to slide 3 made since then (probably the light-blue boxed style he applied to slides 1 and 2) were lost. I re-applied that style by analogy to the subtitle, the right panel and the Open line. Always re-read the live file and check the version before editing.

## 13 November, code (autospec-2-0-log-function-3d): richer inputs on WK's configuration set up (arms WKM, WKP)

- `phase1_logm/results/step2_wk_inputs.md`: hypotheses, smoke tests, launch and copy commands.
- **The arms:** WK plus 4 moments (WKM), and WK plus Oleg's per-step Ritz values (WKP). 2 seeds each, one arm after the
  other, after P.
- **Code:** no new training code. New evaluation tool `phase1_logm/tools/step2/step2w_eval.py` (built set, T94, held-out
  families).
- **Smoke test:** WKP starts at −2.5 digits over s_1024 at epoch 0, against about −10 for every other arm.
- **Waits on:** Thomas committing, pulling and submitting.

## 13 November, code (autospec-2-0-log-function-3d): WK confirmed on fresh held-out families

- `phase1_logm/results/step2_heldout_wk.md`; tool `phase1_logm/tools/step2/heldout_dense.py`; tables
  `job_summary/2026-11-13/heldout_dense.md`.
- **New families, built from local data:** an RBF kernel on CIFAR-10, and Shampoo factors of a CNN on MNIST. 13 matrices.
- **All 4 hypotheses hold:**
  - no divergence (WK, K, W, B, s2int);
  - WK beats s2int on all 9 matrices up to κ = 1e4 (median 0.33 to 0.36, as on T94);
  - level from 1e5 up (0.91, 0.98).
- **Slide numbers** (both test sets): WK's 10 products match 16 Chebyshev (true extremes, PS) and 60 ISS-NS products at
  κ = 1e3, and 20 and 50 at 1e4. Method 1 matches 14 to 16 and 45 to 50.
- **Next:** richer inputs on WK's configuration.

## 13 November, code (autospec-2-0-log-function-3d): K, W, WK and WM evaluated; WK is the best step 2 model

- Results in `step2_mix_and_width.md` and `step2_next_inputs.md`; tables in `job_summary/2026-11-12/step2k_eval.md` and
  `step2n_eval_WM.md`. All 8 runs are usable, with no divergence on T94's matrices.
- **Both causes of the mix's loss are real, and their fixes add up:**
  - κ matching cuts training failures from 21% to 6.5%, and gains about 2.5 times on T94 (K / B 0.39);
  - width 64 gains about 2 times (W / B 0.48, WK / K 0.47).
- **WK (64 wide, κ-matched mix, interval input):**
  - T94's matrices: 3.2 times more accurate than method 1 (s2int) at κ ≤ 1e4, on all 15 matrices; by κ, 6.2e-5,
    4.6e-4, 1.1e-2, 3.8e-2, 0.11;
  - built set: 1.2 to 1.8 times better than s2_first from κ = 3e2 to 1e5.
- **WM / C2:** 0.61 on T94. Width helps the moments too; the head's hypothesis holds, Code's is refuted.
- **For the head and records:** whether WK changes slide 3 (method 1 is s2int). It needs a fresh held-out family first.
- **Next:**
  - P (running, original mix) against R;
  - richer inputs retried on WK's configuration. They all trained normally; on the old mix and width they were not more
    accurate on realistic matrices than the interval input (C2 / A 1.07, Q / B 1.32, R / B 1.68), though C1 and Q gain
    on built spectra.

## 12 November, code (autospec-2-0-log-function-3d): arms WM and P built (task 2026-11-12_next_inputs)

- **Results file:** `phase1_logm/results/step2_next_inputs.md`, with hypotheses, launch and copy commands. The head's
  "arm W" is WM here: arm W (width 64, interval) is already running.
- **WM:** C2 with a 64-wide block. Existing code (`train_logm_step2k.py`, step2k.sbatch).
- **P (Oleg's per-step Ritz values):** each step reads the interval, 8 log Ritz values of A (R's input) and 8 Ritz
  values of the current main block q1 plus its scale. So P against R isolates the per-step refresh.
  - New files: `src/model/logm_perstep.py`, `src/train_logm_step2p.py`, `src/scripts/train_logm_step2p.sh`,
    `phase1_logm/slurm/step2p.sbatch`, `phase1_logm/tools/step2/step2n_eval.py`.
  - Smoke-tested.
- **Launched** (original mix, as the brief):
  - WM: 1103617 and 1103618;
  - P: 1103619 and 1103620, `--dependency=afterany` on WM;
  - 1103613 and 1103614 were WM duplicates, to be cancelled.
  - 1103436 and 1103437 (WK, W seed 8100) were kept and run first.
- **Open:** if K recovers B's loss, P's mix can still change before it starts (cancel, relaunch with KAPPA_MATCH=1).

## 12 November, code (autospec-2-0-log-function-3d): mix-against-width test built (arms K, W, WK)

- **Why:** the realistic mix has 26 to 34% of spectra below κ = 1e2 (generator: 0 to 12%). B's training set ends with 21%
  worse than s_1024 (s2_first: 7.5%).
- **New files only:** `src/utils/realistic_spectra_matched.py`, `src/train_logm_step2k.py`,
  `src/scripts/train_logm_step2k.sh`, `phase1_logm/slurm/step2k.sbatch`, `phase1_logm/tools/step2/step2k_eval.py`.
  Smoke-tested; K is paired with B.
- **The arms:**
  - K: the same shapes at the generator's κ;
  - W: width 64;
  - WK: both.
- **Width correction:** step 2 networks are 11 wide (`relu_mlp_norm` ignores `hid_dim`), not 16. Fixed in today's two
  results files.
- Hypotheses, launch and copy commands: `phase1_logm/results/step2_mix_and_width.md`.
- **Launched** at 8e70242:
  - 1103432 and 1103433: K, seeds 8000 and 8100;
  - 1103434: WK 8000; 1103435: W 8000;
  - 1103436: WK 8100; 1103437: W 8100.
- **Waits on:** the 6 runs. Then the copy loop at the end of `step2_mix_and_width.md` and `step2k_eval.py`.

## 12 November, code (autospec-2-0-log-function-3d): arms C1, C2, Q, R evaluated (R seed 8100 added since)

- **Results:** `step2_realistic_training.md` (C1, C2) and `step2_feature_inputs.md` (Q, R); tables in
  `job_summary/2026-11-12/step2r_eval.md`. All 11 copied runs are usable.
- **C1 (moments, usual spectra)** is the best T = 10 model on built spectra: 1.25 to 1.7 times lower error than
  s2_first from κ = 3e2 up (not paired). But it diverges on 37 of 50 realistic pairs.
- **Every arm trained on the realistic mix (A, B, C2, Q, R)** is worse than s2_first with the interval input (s2int), both
  on T94's matrices and on the built set. Q / B 1.32, R / B 1.68, C2 / A 1.07.
- For the slides, step 2 on realistic matrices = s2int.
- **Proposed next:** a wider network on the mix (hypothesis to be written).
- **All 12 runs are in and evaluated** (R seed 8100 included; usable, 1.29). Nothing waits on the cluster.

## 11 November, code (autospec-2-0-log-function-3d): arms Q and R (quantile and Ritz inputs) built for overnight

- **New files only:** `src/model/logm_features.py`, `src/train_logm_step2f.py` (imports `train_logm_step2r.py`
  unchanged), `src/scripts/train_logm_step2f.sh`, `phase1_logm/slurm/step2f.sbatch`. Smoke-tested locally.
- As arm B (realistic mix, interval input) plus 8 features: log-spectrum quantiles (Q) or Lanczos Ritz values (R).
- Hypotheses and launch commands: `phase1_logm/results/step2_feature_inputs.md`. `step2r_eval.py` and the copy task file
  cover Q and R.
- **Launched** at 1f1aa09 (the pull changed no file the C jobs use): jobs 1101926 (Q 8000), 1101927 (R 8000), 1101928
  (Q 8100), 1101929 (R 8100).
- **Waits on:** all 8 remaining runs (C1 8100, C2 8000 and 8100, Q, R), then the copy loop of
  `sessions/tasks/2026-11-11_step2r_copy.md` (12 models) and `step2r_eval.py` on all six arms.

## 11 November, code (autospec-2-0-log-function-3d): realistic training, arms A and B evaluated

- Results in `phase1_logm/results/step2_realistic_training.md` ("Results"); tables
  `job_summary/2026-11-12/step2r_eval_AB.md`. All 4 runs usable.
- **No divergence** for A or B on T94's 25 matrices, even at κ = 1e6. But the post-hoc interval input on s2_first
  (s2int) also has none, and it is as accurate or more: by κ 1e2 to 1e6, s2int 2.0e-4 to 0.12, A 1.8e-4 to 0.16, B
  2.3e-4 to 0.16.
- **B beats A** (A/B median 1.56): the extra extremes do not help even after training on realistic shapes.
- **Built set:** A is 1.6 to 4.3 times s2_first's error from κ = 1e2 up, B 1.8 to 2.0 times. Hypotheses 1, 3, 4 and 5
  are refuted; 2 holds.
- **Waits on:** C1 and C2 (jobs 1101659 to 1101662, running). Then the full copy loop of
  `sessions/tasks/2026-11-11_step2r_copy.md` and `step2r_eval.py` on all four arms.

## 11 November, records (autospec-2-0-log-function-98): Michael's deck v13, PRISM font, no cover

- Thomas's requests: card 2 of slide 1 reframed as "1.7 to 3 times less work than the classical method" (not "58% to 32%"); slide 2 subtitle explains why the quadratic step exists (the inverse is an introduction, the goal is harder problems paid in matrix-matrix products); the PRISM slides' font; no title slide.
- Font: the PRISM deck is Latin Modern Sans (Beamer default). Not on Google Fonts, so the deck uses CMU Sans Serif (Computer Modern Unicode, the same design, OFL), woff2 from the npm package `computer-modern` 0.1.3 via jsDelivr, uploaded as assets (regular and bold families). Superscript digits and some symbols are missing from it, so visible numbers on the slides are written plainly (10,000 rather than 10⁴); notes are unchanged. Cover slide deleted; deck.json has order phase0, step1, step2. Version 13.

## 11 November, records (autospec-2-0-log-function-98): Michael's deck v12, card 2 and two more classical methods

- Slide 1 (released by the other session): closing line now "Classical methods are sensitive to the scan; the learned one is far less so"; card 2 is now the family result of Phase 0 D80 (diffusion problems with 4, 16, 64 isolated small eigenvalues: AutoSpec needs 58%, 37%, 32% of Chebyshev's work at a 200-step scan), the 412-against-6,000 case moved to the notes as one problem.
- Slide 2: bars now include Newton-Schulz (26, 28, 30) and the Neumann series by Paterson-Stockmeyer (184, 295, 411, cut with "…"). New tool `phase1_logm/tools/step1/classical_products_at_learned_accuracy.py`, result `phase1_logm/results/step1_classical_products.md` (derived from the learned residual by arithmetic, same models and matrices as `step1_cheb_fixed_accuracy.md`). Version 12.

## 11 November, records (autospec-2-0-log-function-98): Michael's deck v11, no "step" names, inverse slide redone

- Thomas's instructions: no "Step 1 / Step 2" in the slides (people do not know them), do not undervalue AutoSpec, and avoid "series terms" as a metric. Slide 2 is now "Learning to invert a matrix": bars of matrix products needed for the same accuracy (learned 10 against Chebyshev with the true λmin and λmax: 20, 24, 28 for κ 1e3 to 1e4, 1e4 to 3e4, 3e4 to 1e5; from `step1_cheb_fixed_accuracy.md`), "2 to 3 ×", and "10 vs 18" against Newton-Schulz (the 1024-term iteration costs 18 products; the learned recurrence is above it from κ of a few hundred, from the weekly deck's kappa figure). The κ curve is gone from the slide (file `phase1_logm/results/step1_kappa_talk.png` kept as a possible backup). Slide 3 is "Learning the matrix logarithm", columns "10 products" and "20 products". deck.json section text updated. Slide 1 (phase0.html) untouched. Version 11 (1794443584-5e16 was the page save before it).

## 11 November, slide-1 session (Claude, at Thomas's request): results deck, slide 1 rewritten

- **Deck** https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj, version 7 (1794442880-8d2a). Only
  `project/slides/phase0.html` was published; the other slides are untouched.
- **New slide:** "AutoSpec holds up when its view of the matrix is rough". No "Phase 0" label. Subtitle:
  retrained from scratch, within 0.3% of the published model. Two cards: a five times longer scan (AutoSpec
  under 3.4%, Chebyshev up to 2.7 times slower) and a misleading scan (AutoSpec 412 steps, Chebyshev unsolved
  after 6,000). Closing line: classical methods get the same exact eigenvalue range as the network in the next
  slides.
- **Cut:** the 2.2% and 10-of-11 reproduction, and the "advantage is the information" headline and 6-of-6 card
  (D103 now in the speaker notes, under "If asked", framed as AutoSpec finding the strategy automatically).
- **Sources:** Phase 0 record F1, F18, D73, D90, D103, F4. Nothing outside the record or the repository.

## 11 November, code (autospec-2-0-log-function-43): depth and penalty runs complete (8 of 8)

- `phase1_logm/results/step2_depth_and_penalty.md` rewritten with all 8 runs; tables in
  `job_summary/2026-11-11/step2_t_curve.md`. All usable, 0 collapses.
- **A1 refuted** (Chebyshev / T falls from 1.7 to 2.3 at T = 6 to 1.0 to 1.3 at T = 20, κ ≥ 1e3). **A2 holds
  marginally** (1.8% to 1.5 to 1.7%). **A3 holds** (T = 6: 1.9 to 9.7 times T = 10's error, 3.4 and 5.1% failures).
  **B refuted on both seeds** (seed 8100: 0.63 digits worse, 96 failures against 73 from κ = 1e2 to 1e3).
- **Evaluation of the 8 realistic-training runs is ready:** new tool `phase1_logm/tools/step2/step2r_eval.py` (built set
  and T94's 25 matrices, with Chebyshev-PS products, against s2_first as trained and with the interval input). It was
  checked on the smoke models: s2_first matches T94 per seed to 2e-11. Copy and run commands:
  `sessions/tasks/2026-11-11_step2r_copy.md`.
- **Waits on:** the 8 jobs finishing, then Thomas's copy into `job_summary/2026-11-12/`.

## 11 November, code (autospec-2-0-log-function-43): realistic-shape training built (arms A, B, C1, C2)

- **New files only, no edit batch:** `src/utils/realistic_spectra.py`, `src/model/logm_moments.py`,
  `src/train_logm_step2r.py`, `src/scripts/train_logm_step2r.sh`, `phase1_logm/slurm/step2r.sbatch`.
- Smoke-tested locally (A, B, C1).
- Hypotheses and launch commands: `phase1_logm/results/step2_realistic_training.md`.
- **Waits on:** Thomas committing, pulling and launching 8 runs.
- **T94 done:** final table in `phase1_logm/results/step2_realistic_dense.md`. As trained, 52 of 150 model-matrix pairs
  diverge, 38 of them at κ ≤ 1e5. The interval variant has none, CIFAR-10 held out included.
- **Step 1 against Chebyshev-PS done:** `phase1_logm/results/step1_cheb_fixed_accuracy.md` (Chebyshev needs 8 to 32 products for the
  learned 10, a ratio of 0.8 to 3.2 growing with κ). Waits on the launch of the 8 realistic runs and the last 3 depth runs.

## 11 November, code (autospec-2-0-log-function-a3): depth and penalty runs, first 5 of 8

- **New results file** `phase1_logm/results/step2_depth_and_penalty.md`, from `t_curve.py` on s2_first plus
  `job_summary/2026-11-11/s2_T20_w0.3`, `s2_T15_w0.3` and `s2_T10_w1`. Tables:
  `job_summary/2026-11-11/step2_t_curve_partial.md`.
- **All 5 are usable** and took off at epochs 7 to 18. T = 20's training penalty spikes to 1.8e8 and 2.8e9 early, but
  nothing degenerates in the plateau (range at most 4.6).
- **A1 refuted.** At T = 20, Chebyshev with the true extremes reaches the learned error with 20 to 26 products from
  κ = 1e3 up. Its products per learned product fall from 1.6 to 1.8 (T = 10) to 1.0 to 1.3 (T = 20). The error does
  fall 4 to 9 times above κ = 1e3.
- **A2 holds marginally.** Failures go from 1.8% to 1.5 to 1.7%, all from κ = 1e2 to 1e3; below 1e2 they stay at 100%.
- **B refuted on seed 8000.** From 1e2 to 1e3, w = 1 has 75 failures against 74, and it is 0.2 to 0.33 digits worse
  from 1e2 to 1e4.
- **A3 (T = 6)** waits.
- **Waits on:** T = 15 seed 8100, w = 1 seed 8100, and both T = 6 seeds. Then rerun t_curve.py with all folders and
  update the file.
- **Pending with Thomas:** `sessions/tasks/2026-11-10_time_logm_note.md`. Two edits to `real_matrices.py` wait behind
  it.

## 11 November, code (autospec-2-0-log-function-5d): real matrices written up; the T-curve tool ready

- **Part 3 results and reading** are in `phase1_logm/results/step2_fixed_accuracy.md` ("Part 3", "Results"), from Thomas's
  run of 10 November 23:40 (`job_summary/2026-11-10/step2_real_matrices.md`). All 4 hypotheses hold; hypothesis 2 more
  sharply than predicted.
  - 8 of 11 matrices were fetched from NIST; gr_30_30, bcsstk27 and nasa2146 were not.
  - Within the training range (κ up to about 5e5), the learned error is 0.5 to 2.7 times that of built matrices of the
    same κ.
  - Above about κ = 1e6 every model fails (1138_bus 18% or more; bcsstk21 and bcsstk15 diverge).
  - 685_bus (κ 4.2e5, n 685) is on an edge: rerun on its own, seed 8100 also diverges. The scale draw u depends on the
    matrix's position in the folder.
  - Chebyshev with the true extremes is faster on the GPU on 3 of 4 measured matrices.
  - torch's float32 eigh returns NaN on bcsstk15.
  - 685_bus's timing rows were inflated about 3.5 times (rerun alone: learned 18 ms on the GPU and 93 ms on the CPU), and
    are not used.
- **New tool** `phase1_logm/tools/step2/t_curve.py`, for the runs of 10 November evening (T = 6, 15, 20 and penalty weight
  1). Smoke-tested with s2_first and an untrained T = 6 placeholder.
  - The learned error at T products, by band, beside the products Chebyshev-PS and ISS-NS need for it.
  - Failures against s_1024 and s_11, and mean digits by band, per model.
  - Models are tagged "q T<T> w<w> s<seed>". `kappa_bands.load_models` handles T ≠ 10, but names models by seed alone, so
    it cannot mix configurations of one seed.
  - Run, once the runs are copied: `python phase1_logm/tools/step2/t_curve.py --models job_summary/2026-11-10/s2_first
    job_summary/2026-11-11/<folders>`.
- **Pending with Thomas:** `sessions/tasks/2026-11-10_time_logm_note.md` (one docstring edit).
- **Queued until it is applied** (not given yet, to avoid stacking): two edits to `real_matrices.py`. Seed u by the
  matrix's name, not its position, and time one matrix per process.

## 10 November, code (autospec-2-0-log-function-ab, then -1f after a reload): fixed accuracy, parts 1 and 2, and Chebyshev in float32

- **Task:** `sessions/tasks/2026-11-10_fixed_accuracy.md`, parts 1 and 2, plus the head's two additions (Chebyshev in the
  timing table; Chebyshev by Paterson-Stockmeyer in float32). Results, with hypotheses written before each run:
  `phase1_logm/results/step2_fixed_accuracy.md`.
- **New tools** in `phase1_logm/tools/step2/`:
  - `fixed_accuracy.py`: products to reach a relative error by κ band; ISS-NS, the series (exact tail by Gauss-Laguerre),
    Chebyshev (FFT coefficients), least squares (oracle) and the learned models;
  - `cheb_ps.py`: Chebyshev by Paterson-Stockmeyer in the Chebyshev basis, exact product count (checked), and the
    float32 test;
  - `time_fixed_accuracy.py`: wall time to reach the learned accuracy, with a `--devices` option.
- **Tables** in `job_summary/2026-11-10/`: `step2_fixed_accuracy.md`, `step2_time_fixed_accuracy.md` (its GPU rows are
  invalid, see below), `step2_time_fixed_accuracy_gpu.md` (the GPU rerun), `step2_cheb_ps_float32.md`.
- **Findings:**
  - At the learned models' own accuracy, ISS-NS needs 35 to 55 products, but Chebyshev with the true extremes (the
    network's information) needs only 7 to 20. Against Chebyshev the learned recurrence is 1.2 to 2 times cheaper from
    κ = 3e2 up, level from 1e2 to 3e2, and more expensive below.
  - Float32 needs the same Chebyshev products as float64 at the learned accuracy.
  - In wall time, Chebyshev is as fast as the learned recurrence up to n = 2000 and slower at 4000; ISS-NS takes 1.4 to
    4.3 times the learned time.
  - The learned models meet 1e-3 only below κ = 1e3, and nothing at 1e-4 or tighter.
- **Timing artifact:** a GPU case timed right after scipy's logm runs 4 to 13 times slower. The first run's learned GPU
  rows were hit; the GPU rows were rerun on their own. Timing tools should not interleave logm with GPU cases.
- **Part 3 (real matrices):** the tool `phase1_logm/tools/step2/real_matrices.py` is built and smoke-tested on 2D Laplacian
  stand-ins (`job_summary/2026-11-10/step2_real_matrices_standin.md`), and the hypotheses are written. It waits on Thomas
  fetching 11 SuiteSparse matrices into `job_summary/real_matrices/`, since this machine gets HTTP 403. The list is in the
  results file, "Part 3".
- **Pending for Thomas:** one docstring edit, `sessions/tasks/2026-11-10_time_logm_note.md`.

## 10 November, code (autospec-2-0-log-function-41): step 2's first runs evaluated; ISS-NS baseline; timing

- **New tools** in `phase1_logm/tools/step2/`:
  - `kappa_bands.py`: by κ band and size; s_11, Chebyshev 11 and 36, and least-squares fits LS 11 and 36 per matrix;
    the Chebyshev-equivalent degree;
  - `dense_check.py`: dense SPD matrices against scipy logm, Oleg's inference condition;
  - `edge_grid.py`: mapped κ of 3e5 and 1e6, and the grid between and beyond the eigenvalues;
  - `iss_ns.py`: inverse scaling and squaring with Newton-Schulz roots, T62;
  - `time_logm.py`: wall time against logm and eigh.
- **Outputs** in `job_summary/2026-11-10/`: `step2_kappa_bands.md` (and its CSV), `step2_dense_check.md`,
  `step2_edge_grid.md`, `step2_iss_ns.md` (and `_configs.pt`), `step2_timing.md`.
- **Results:**
  - `phase1_logm/results/step2_first_runs.md`, "Results (10 November)": hypotheses 1, 4 and 5 hold. 3 holds except "most
    at large κ". 2 is refuted as written because Chebyshev 11 is not the optimum under a sum-of-squares loss; against
    LS 11 the linear arm is within 0.03 to 0.08 digits, so the pipeline check passes.
  - New file `phase1_logm/results/step2_baselines.md`: part A (ISS-NS; the learned 10 products are worth about 50 ISS
    products, and ISS has 0 failures from 45 products on) and part B (timing).
- **No edits to existing files.** Nothing is pending for Thomas.
- **Open:** Q22, the network fed the probe's estimates. A spectrum-aware Newton-Schulz (per-step coefficients from λmin)
  is not in the ISS search.

## 11 November, records (autospec-2-0-log-function-98): same-information comparison on Michael's step 1 slide (v6)

- Head's message, from `step1_cheb_fixed_accuracy.md`. Added a "2 to 3 times fewer products than Chebyshev given the true λmin and λmax, from κ = 1e3 up; cheaper below κ = 1e2" block beside the composition comparison, and the per-band counts (8, 11, 15, 20, 24, 28, 32) in the notes, with the note that step 2 uses the same baseline (lead 0.7 to 1.8 times). Version 6 (1794436474-0977). Not seen rendered; the right column is now longer.

## 11 November, records (autospec-2-0-log-function-98): draft realistic-matrix panel on the step 2 slide (v5)

- Head's message: T94's final results in `step2_realistic_dense.md`. The step 2 slide's dashed panel now carries a "draft" pill, "52 of 150 trained models diverge (38 of 120 inside the training range)", and the cause (an isolated top eigenvalue the training spectra never had); the notes explain it. The interval input is mentioned only as a diagnostic, not the method (Thomas).
- Version 5 (1794436375-8386). Retraining arms A, B, C1, C2 (results tomorrow midday) decide the final panel.

## 11 November, records (autospec-2-0-log-function-98): results slides for Michael's talk, first version (v3)

- New Slides artifact: https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj, version 3 (1794430872-a54f). It follows
  the 3-slide outline Thomas approved "for now, to be checked after future results"; head's message.
- No design system exists for the account, so it uses the weekly deck's look (IBM Plex Serif and Sans, the same
  colours).
- Slides:
  - Cover: a placeholder, since the title comes last.
  - Phase 0: three cards:
    - reproduced within 0.3% (F1);
    - under 3.4% change with a longer probe, against up to 2.7 times for Chebyshev (F18);
    - a Chebyshev given the probe's interval matches on 6 of 6 (F2).
    Headline: the advantage is the information.
  - Step 1: a new figure, `phase1_logm/results/step1_kappa_talk.png` (new tool
    `phase1_logm/tools/step1/plot_kappa_talk.py`, the same data as the weekly slide 16, log input only, y axis in
    series terms). Beside it, 12,000 to 18,000 terms on average, 8 times the best composition at κ = 1e6, and still
    below it under κ ≈ 6e3.
  - Step 2:
    - headline "On par with the best classical polynomial given the same spectral information", marked "to confirm";
    - a table from F37 and T88: products for the learned accuracy at 10 and 20 steps (Chebyshev 16 to 18 and 20 to 26;
      ISS-NS about 50 and 70 to 80);
    - a dashed placeholder panel for realistic dense matrices (T94, Thursday);
    - one "Open" line.
- Notes are bullets in Michael's voice, with no dashes. Not seen rendered.

## 11 November, records (autospec-2-0-log-function-62): Oleg's reply, realistic dense, depth and penalty (worklist v41)

- From the head's message after Oleg's reply to the recap. Script: scratchpad `wl/update_oleg_1111.py`, from v40.
- New items:
  - D151 (decided): Oleg's reply. Realistic dense matrices first, for Michael's talk; fixed accuracy not the main
    priority; only the results slides.
  - T94: step 2 on realistic dense matrices. It is Code's task (due Thursday 12 November, evening), placed before T88,
    with the head's hypotheses.
  - F37: more steps and a heavier penalty, from `phase1_logm/results/step2_depth_and_penalty.md`. A Partial banner
    stays until the last 3 runs land. Its content:
    - T = 20 lowers the error 4 to 9 times from κ = 1e3 up;
    - Chebyshev needs 1.6 to 1.8 times the learned products at T = 10, falling to 1.0 to 1.3 at T = 20, so A1 is
      refuted;
    - the failures fall only from κ = 1e2 to 1e3;
    - w = 1 does not reduce them (seed 8000).
- Notes on existing items:
  - T88: not the main priority (Oleg);
  - T90: the F37 result;
  - T91: scope reduced to 2 to 3 results slides;
  - T92: a Progress banner, sent to Oleg, who replied;
  - the status block gets an 11 November bullet.
- Next free labels: T95, Q23, F38, D152, A32.
- Michael's slides: a 3-slide outline is with Thomas (Phase 0, step 1, step 2 with a place for T94). The step 2 wording
  is his.


## Older entries

Entries before 11 November (and the full file as of 11 November) are in `sessions/history/HANDOFF_until_2026-11-11.md`.
