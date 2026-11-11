# Records, 10 November: two step 2 slides for the deck (Thomas's request)

From the head. Thomas asked, once Code's step 2 evaluation is complete, for (1) a slide explaining step 2's first results
with a full comparison of the quadratic method against the linear arm and inverse scaling and squaring, and (2) a slide on
what to try next to improve the model. This lifts the earlier "don't mention step 2" for these two slides. Same deck style
as the other nov10 slides (titles, headline, results only; notes as bullets; plans labelled as plans; numbers from the
files, not from this brief, where they differ).

Sources (read these, not only this brief):
- `phase1_logm/DESIGN_STEP2.md` (the loss and the references), `phase1_logm/results/step2_first_runs.md` (hypotheses and
  "Results (10 November)"), `phase1_logm/results/step2_baselines.md` (part A: ISS-NS; part B: timing),
  `job_summary/2026-11-10/step2_kappa_bands.md`, `step2_iss_ns.md`, `step2_dense_check.md`, `step2_edge_grid.md`.
- CONTEXT.md, the step 2 entries from "Step 2 built (Code, 9 November)" on.

## Slide A: "Step 2: learning the logarithm" (results)

**Thomas's direction (10 November): keep the slide simple.** No detailed scoring method on the slide: only a broad idea of
what is measured, and a catchphrase. Every explanation he may need if asked goes in the speaker notes.

On the slide:
- One line on what step 2 is: the same recurrence (10 matrix products), now trained to output log(A).
- One line on what the numbers measure: the error compared with a long classical series (higher is better; positive
  means more accurate than that series).
- Catchphrase headline, for example: **"AutoSpec is 5 times cheaper: 10 learned products match 50 classical ones"**. The
  "classical" method is inverse scaling and squaring with Newton-Schulz square roots, products only. If part B shows
  the learned recurrence is not also faster in wall time at the sizes measured, say "5 times fewer products" rather
  than "cheaper", and put the timing in the notes.
- A sub-headline for the weakness: "but about 2% of matrices, all with small condition number, still fail".
- Keep the comparison table small: the quadratic arm, the linear arm, the classical method at 10 and 50 products, and
  one Chebyshev line at most. The rest (κ bands, dense check, timing, edge) goes in the notes, or in one compact row.

In the notes (complete enough for Thomas to answer questions):
- The loss: log r + 0.3 max(0, log r)², r = squared error over that of the 1024-term series s_1024 (Oleg's reference),
  floored at float32 precision; the penalty term acts only where the model is worse than s_1024.
- The score: digits over s_1024 = −mean log10 r. Positive is better than s_1024. 1 digit in squared error is a factor of
  about 3 in the Frobenius error, 2 digits a factor of 10.
- Why s_1024: what 10 Newton-Schulz-type steps reach on the inverse (2^10 terms); Oleg asked for it everywhere in the
  loss. It costs 62 products itself.
- How "5 times" was measured: about 289,000 configurations of the classical method (number of roots, iterations per root,
  series length), the best chosen on separate matrices for each budget; 45 to 55 products to match the models from κ =
  1e2 up, 30 to 35 below.
- Everything else listed below (κ bands, plain accuracy, timing, robustness, caveats).

The numbers, for the small table and the notes (dimension 1000, 10,240 fresh matrices, medians or means as in the files):
- quadratic arm, 4 seeds, 10 products: +1.93 to +2.16; worse than s_1024 1.7 to 1.9%;
- linear arm, 2 seeds, 10 products: −0.31 / −0.29 (plateau medians; Code's band table to come); worse than s_1024 on
  about 53%;
- the 11-term series s_11, 5 products: −1.85;
- Chebyshev 11 (exact interval): −0.65; Chebyshev 36 (10 products by Paterson-Stockmeyer): +0.89; worse 1.0%;
- ISS-NS (Newton-Schulz square roots + series): 10 products −0.85; 30: +0.30; 50: +2.58 (matches the models);
  0 failures from 45 products;
- s_1024 itself costs 62 products.

By κ band (a small table or a figure if the deck has room): models against Chebyshev 36 and ISS at 10 and 50; the models
are above Chebyshev 36 from κ = 3e2 and below it under 3e2 (below 1e2: −4.6 to −4.1, worse than s_1024 on 100%).
Products ISS needs to match: 30 to 35 below 1e2, 45 from 1e2 to 3e2, 50 from 3e2 to 1e5.

In plain terms (dense check, 1000 × 1000, against scipy logm): relative error about 1e-4 below κ = 1e3, 0.1 to 0.7% from
1e3 to 1e4, 1.5 to 2% from 1e4 to 3e4, 2 to 5% from 3e4 to 1e5. float32 equals float64. The whole computation uses the
state matrices only (Oleg's inference condition), apart from the network's input (Q22).

Timing (part B; `job_summary/2026-11-10/step2_timing_run.log` until Code writes it into `step2_baselines.md`). At n = 2000
(laptop: i7-12700H CPU, 4 GB GPU; median of 7), relative Frobenius error against scipy logm in brackets:
- GPU float32: learned 10 products 0.137 s (8.1e-3), ISS-NS 50 products 0.313 s (7.1e-3), torch eigh 0.427 s (1.1e-4);
- CPU float64: learned 1.8 s, ISS-NS 50 5.79 s, numpy eigh 3.3 s (4e-14), scipy logm 12.9 s.
So at n = 2000 the learned recurrence is 2 to 3 times faster than ISS-NS at the same accuracy, and faster than logm and
eigh, which are far more accurate. At n = 500 overheads dominate (smoke run: learned 26.5 ms against 7.9 ms for ISS-50
on GPU): the network's forward and the rescaling's small operations. n = 4000 to come. So the headline "5 times
cheaper" is in products; in the notes, "2 to 3 times faster in wall time at n = 2000, slower at n = 500".

Notes (bullets): all 6 runs usable and took off (quadratic at epochs 5 to 14); no degeneration (states' range at most
3.6 decades); half the gain in the cool-down; the linear arm beats Chebyshev 11 because the loss is a least-squares error
over eigenvalues, so Chebyshev is a reference line here, not the optimum (Code checking the least-squares optimum); the
ISS caveat (classical Newton-Schulz; coefficients tuned from λmin, Polar Express style, would do better); edge (κ = 1e6
mapped: up to 1.9% worse than s_11, seed 8200 clean); above λmax the seeds differ a lot (seed 8000's error grows up to
1e10), relevant to Q22.

## Slide B: "Next: improving the model" (a plan, labelled as such)

The head's proposals for Thomas to edit; order is the head's priority.
1. **Small κ (below 3e2), the main weakness of both steps.** Below κ = 1e2 the models are 4 digits short of the float32
   floor that ISS reaches at 40 products. Candidates: a structured step whose every point is a composition (Newton-Schulz
   type steps with coefficients from λmin, λmax; T77, F31's needle); more steps (Oleg: 20 steps against 2048 terms).
2. **Robustness to Oleg's 0.1% target** (now 1.7 to 1.9%; ISS meets it from 45 products). Candidates: a larger penalty
   weight, more training weight at small κ, or the structured step of item 1.
3. **Inference without the true spectrum (Q22).** Train on the probe's estimates of λmin, λmax (or with noise on them),
   since the models extrapolate badly above λmax.
4. **Harder spectra** (decision 1, step 4; Oleg: training must cover the structures seen at test time): high κ at every
   size, then the edge test again.
5. **Accuracy against cost** (decision 6): more steps, and models trained at looser or tighter targets.
6. **Stronger baselines:** Newton-Schulz with per-step coefficients tuned from λmin; the least-squares optimum at each
   degree; timing at large n.
