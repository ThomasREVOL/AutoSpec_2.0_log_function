# 24 November meeting: analysis (head)

Source: `Doc/Meeting transcript - 2026-11-24.md` (Michael, Oleg, Shenghao, Thomas; 1 h 35; Michael left at about
58 min). No experiment run for this analysis. Numbers checked against the results files; "to check" where not.

## 1. Decisions and directions

1. **Next step (Oleg, concrete; Shenghao agrees):** train a classifier backbone over a pool of recurrences.
   - generate many recurrences by direct fits on training matrices (the pool);
   - draw a new training set; precompute the loss of every pool recurrence on every new matrix (stop early and give a
     large loss to recurrences that clearly fail);
   - train a network: input = cheap spectral information (trace, Frobenius norm, a few largest and smallest eigenvalue
     estimates, "whatever is feasible to obtain cheaply at inference"), output = softmax over the pool; argmax at
     inference;
   - **start with the simplest case** (Shenghao): one spectral shape, varying κ, as a prototype; then several shapes.
   - Thomas's idea, endorsed by Oleg as the end goal: several pools by matrix characteristics (for example a
     heavy-tail parameter, spikes), a network linking a matrix to its pool.
2. **Training spectra (Michael, Shenghao, Oleg):** a synthetic suite built on random matrix theory, with parameters:
   Gaussian / Marchenko-Pastur bulk; spiked (rank k plus Gaussian noise); heavy-tailed (HTMP, a parameter sets the
   heavy tail); low rank plus small noise (the "toy" case); slow decay. Shenghao adds qualitatively different shapes:
   uniform, log-uniform, polynomial decay, clustered, mixtures; visualize them. Train on synthetic, test on real.
   - Out-of-distribution test across the heavy-tail parameter in both directions (Michael).
   - **Must-have ablation for the paper (Oleg, Shenghao):** when training and test spectra differ the method fails;
     when they are close it works.
   - Michael: a random rank-10 matrix does not look like rank 10 plus small noise (the random bulk carries mass); worth
     showing against a Marchenko-Pastur baseline at MNIST's effective rank.
3. **Real test matrices from an optimizer (Oleg):** record gradient, weight and other matrices from their GPT-2
   optimizer runs and send them to Thomas; train on synthetic (HTMP), test on these. Michael: check that they cover the
   taxonomy (Gaussian, spiked, heavy-tailed), which may depend on step size. **Action for Oleg** (Thomas to follow up).
4. **Terminology (Michael):** the MNIST and CIFAR-10 covariance, kernel and Shampoo matrices are "toy", nearly low rank,
   not "realistic". Use clearer names and a table of matrix families. They remain a good corner case (Oleg: AutoSpec
   failed on them until such shapes were in training).
5. **Paper scope (Michael):** "AutoSpec prime" = spectrum-only; define the boundary clearly and stay forward compatible
   with subspace and sketching methods (AutoSpec double prime, PRISM). Include a "hello world" illustration of one
   extension (a figure) so others follow up from it. Which extension to give away (sketching / PRISM, or the optimizer
   extension Oleg sketched: choose the preconditioner to reduce the training loss at each step) is undecided; Michael
   thinks the optimizer extension may be worth keeping. To discuss next time.
6. **Design choices as principles, negative results as ablations (Michael):** explain why the inputs are what they are
   (the interval is necessary for any Chebyshev-type method, Shenghao; Krylov-type methods would not need it), make
   the input modular, and show by ablation that the wrong choice breaks. A variable-size embedding (transformer, RNN)
   is future work; keep the current size now.
7. **Framing of the pool (Michael):** "mixture of experts", or "voting on experts, keep the best". Oleg: close but not
   the same, since the pool is fixed offline. Michael wants the details next time.
8. **Next meeting (Shenghao, Michael):** go over the table pipeline in detail (training data, loss, training,
   architecture), how the selector chooses, the training spectra, and why it suits the quadratic case and not the
   linear one.
9. Thomas to send the next steps on Slack.

## 2. Errors and imprecisions

| Time | What was said | Correct version |
|---|---|---|
| 1:09:32 | The selector "network is going to choose between the two" tables | No network: a fixed rule. φ1 (from the trace, λmax, κ) is compared with a threshold fixed on training spectra; it picks the realistic-shape rows or the generator rows; within the family, linear interpolation in log κ. Nothing is trained to select, and nothing is chosen on the test matrix's performance. |
| 1:30:47 to 1:33:06 | Selection "according to the condition number"; then "λmax, λmin and the trace" | The second is right (see above). The rows themselves are chosen by κ. |
| 1:13:26 | One recurrence for all matrices with κ in a small interval: "I didn't perform an experiment on that" | Related evidence exists. The table resampled at 64 knots (about 10 per decade) stays within 1.12 times of the full table from κ = 1e2 up; at 8 to 16 knots (about 1.3 to 2.6 per decade) it loses 1.7 to 35 times; neighbouring κ-grid sets differ by 1.9 to 2.2%; linear interpolation between grid points loses about 13% at the median. So one recurrence per decade (Shenghao's Polar Express intuition) is far too coarse at our precision. Those used interpolation; a single recurrence per interval (no interpolation) is untested and would be worse. **To check directly.** |
| 1:03:40 | The table works for the quadratic case because "the degree is so much bigger; tweak the highest coefficients and you get a completely different recurrence" | The measured reason: the error is very sensitive to the coefficients (0.1% off costs 2 to 5 times), and a trained network cannot set them that precisely (too few bends in log κ; dead units get no gradient). The table fits them directly per κ. |
| 1:16:53 to 1:20:10 | Shenghao: a weighted average of recurrences could work; Oleg: it cannot | Both partly right, per our results: averaging distinct solutions fails (halfway between the table and a matrix's own optimum the error rises up to 8 times; the mean of 10 neighbours' corrections is 40 times worse), but interpolating neighbouring rows of one smooth family works (about 13% loss). |
| 6:58 | Michael: "probably anything does well on those because they're pretty low rank" | Not for product-only polynomial methods at these κ: the hard part for log is the small eigenvalues (κ is set by a ridge, the bulk sits near λmin). Chebyshev-PS at 10 products has errors from 5e-5 to 0.3 on them, and the first networks diverged. Easy for Krylov methods, not for fixed polynomials. |
| 3:43 to 5:53 | Spectra plot with internal labels | Michael could not read it: future plots use descriptive labels (no worklist names). |
| throughout | "Realistic matrices" | Rename (Michael): "dataset matrices (toy)", or by family; keep "realistic shapes" only for the generator's shapes, or drop it. |

## 3. To check or answer (no runs yet)

1. **Granularity (Oleg's question):** error when one recurrence (one table row, no interpolation) is used for every
   matrix in a κ interval of width w (one decade, a third of a decade, a twentieth), normalized λmax. Cheap, from the
   table rows; it sizes the pool.
2. **Pool from per-matrix fits or group fits:** Oleg's plan fits recurrences per training matrix. Our transfer result
   (a matrix's own optimum is 3.4 times worse than the table on its nearest-κ neighbour) suggests group fits transfer
   better. The classifier experiment can test both: put both kinds in the pool and see which are chosen and how they do
   on held-out matrices.
3. **The existing training spectra:** describe and plot the generator's five distributions and the realistic-shape
   generator, with descriptive labels, for the next meeting (Shenghao, Michael).
4. **A table of matrix families** with descriptive names (Michael).

## 4. Proposed next steps (for Thomas to confirm)

1. Slack message to Oleg, Shenghao and Michael with the next steps (Thomas promised it).
2. Classifier over a pool, simplest case (one shape, varying κ): pool from direct fits (table rows and per-matrix
   fits), precomputed losses on a fresh set, softmax network on cheap features (trace, Frobenius norm, extreme
   eigenvalue estimates), probability-weighted loss, argmax at inference; compare with the table and the selector.
3. Granularity check (item 3.1), before building the pool.
4. Synthetic suite (Marchenko-Pastur, spiked, HTMP, low rank plus noise, slow decay, clustered) with plots; then
   several pools and the train/test mismatch ablation.
5. Test on Oleg's GPT-2 optimizer matrices when they arrive.
6. For the paper: scope (AutoSpec prime), principled design choices with ablations, the mixture-of-experts framing,
   one "hello world" extension figure. ICML about 20 January.
7. Next meeting: the table pipeline in detail, the selector, the training spectra.
