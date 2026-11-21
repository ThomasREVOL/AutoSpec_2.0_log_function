# 20 November meeting: analysis, corrections, decisions for Tuesday 24 November

Head, 20 November. Source: `Doc/Meeting transcript - 2026-11-20.md` (Oleg, Shenghao, Thomas; 2 h 06). Read with
`phase1_logm/results/step2_plan_b.md` and `CONTEXT.md`. For Records (Tuesday's deck) and Code (plots, look-ups,
checks). Every number below was checked by the head against the results files unless marked **to check**.

Context for planning: Thomas's internship ends mid-February 2027; the paper is for ICML, due about 20 January 2027.
Michael attends Tuesday but usually leaves early and is not interested in technical detail: Tuesday shows the best
methods against traditional baselines, then next steps, not every method tried.

## 1. Decisions and agreements from the meeting

- **Below κ = 1e2 is not a priority (Oleg).** κ = 1e2 to 1e3 must be resolved. Q23 can close on this basis.
- **A table may be part of the method (Q24: yes).** Oleg: "AutoSpec level zero", "I really like the table idea, keep
  it up"; Shenghao: "we should lean on that idea".
- **Oleg's pool approach (his Slack message after the meeting) is to be the main baseline or benchmark:** build a
  pool of candidate recurrences from synthetic matrices; a backbone takes exact spectral features and outputs a
  softmax over candidates, trained on the probability-weighted average of the candidates' losses (differentiable);
  argmax at inference; then train the embedding layer on approximate spectral information, as in the linear case.
  Thomas has replied to Oleg (head's points: build the pool from group fits, not single matrices; realistic shapes in
  training; keep interpolation in κ; averaging losses, not coefficients, avoids the barrier).
- **For Tuesday (Shenghao):** a few slides on one or two successes and a plan, efficient for Michael. Oleg: one
  consistent metric, absolute errors, clear classical baselines on real matrices.

## 2. New directions raised (for the next-steps section)

1. **Pool of recurrences with a selector** (Oleg, Shenghao). Candidates chosen or softly mixed by an embedding
   layer, possibly per step (as inverse scaling and squaring switches Newton-Schulz then Padé); Chebyshev in the pool
   so the method is never worse than Chebyshev; pool built by clustering near-optimal coefficients of synthetic
   matrices with varied properties, then pruned (Oleg: at small κ, 100 and 200 may need different recurrences; at
   large κ one may cover a factor of 2). Already supported by our results: the table is a pool of 123 rows chosen by
   κ; the selector table a pool of two families chosen by a free probe. Caveats from our results: a recurrence fitted
   to one matrix transfers badly (3.4 times worse than the table on its nearest neighbour), group fits transfer; mixing
   coefficient sets can be much worse than either (error up to 8 times halfway between the table and an oracle), so
   mix losses or outputs, not coefficients; interpolation between neighbouring κ rows is safe (about 13% loss).
   Chebyshev is not a recurrence of our form: the pool becomes a pool of algorithms of equal cost.
2. **An architecture that can provably output the Chebyshev method** (Oleg): a slide with the explicit Chebyshev
   formula and coefficients, then check whether our 13-coefficient step can represent it. In the linear case AutoSpec
   has this property; for the quadratic recurrence it was never checked.
3. **Oleg's adaptive probe ("the ultimate method", hard to train):** after a few iterations, Ritz vectors of the
   current iterate (Shenghao: the iterate is fine, no residual needed), then their Rayleigh quotients vᵀAv on the
   original A plus residuals, added to the input as iterations go (recurrent network). Different from our arm P
   (Ritz values of the iterate fed to a network producing all coefficients), so P does not rule it out.
4. **Robustness to approximate spectral bounds** is AutoSpec's other advantage, even for uniform spectra (Oleg). All
   table methods use the exact λmax and κ; sensitivity to an estimated κ (Q22) is untested. Thomas: to address once
   the backbone structure is settled.
5. **When AutoSpec helps** (Shenghao): uneven spectra (spikes, gaps); for uniformly spread eigenvalues in large
   dimension the interval-only optimum and the per-matrix optimum coincide. Worth one line in the write-up.
6. **Product budget as an input** (Oleg): later.

## 3. Errors and imprecisions in the meeting (for the end slides)

| Time | What was said | Correct version |
|---|---|---|
| 06:43 | Chebyshev baseline is "a quadratic Chebyshev" (Thomas: yes) | It is not quadratic: one Chebyshev interpolant of log of degree 36 on the exact interval, evaluated by Paterson-Stockmeyer in 10 products. Near optimal among degree 36 polynomials only, not among all 10-product methods (compositions reach degree 1024). Oleg's and Shenghao's view that it is near the best interval-only method rested on the "quadratic" answer. |
| 06:52 | Oleg: "AutoSpec does not beat Chebyshev"; Thomas unsure | It does, on real matrices too (not only training spectra, as Oleg then assumed at 17:11). Chebyshev-PS with the true λmin, λmax needs 12, 19, 24, 30, 37 products to match the table's 10 at κ = 1e2 to 1e6 on T94 (WK: 10, 16, 20, 25, 26); same picture on held-out. Below κ = 1e2 Chebyshev is better. |
| 11:16 | "Inverse scaling and squaring Newton-Schulz is the Polar Express comparison" | Different methods. In step 1 (inverse) a separate "Polar Express-style" baseline was compared at 10 products (degree 2 × 6 and 5 × 3; `step1_condition_number.md`). Polar Express itself is for the polar factor / sign (Shenghao: also inverse square root), not the log. |
| 26:59 | "I don't know what refit per spectrum or grid on the training mix are" | "Refit per spectrum": the built oracle refit (separate fits per spectrum, replacing an under-converged joint fit). "Grid on the training mix": Part 3b, interval-only coefficients fitted on WK's mix at 61 values of κ. |
| 29:xx | "26 out of 30 matrices diverge" | **To check** against the slide. Record: as trained, 52 of 150 model-matrix pairs diverged (38 of 120 at κ ≤ 1e5); with the interval input none. |
| 38:xx | "When it is bigger than one it is good" | Reversed: ratios are error / method 1's error, below 1 is better. |
| 39:53 to 43:17 | Mix K "gives 0.67" of the error; "0.21 on matrices lower than 10" | Correct numbers (Records found them, 20 November; the head's first correction was wrong): K / method 1 is 0.67 pooled at κ ≤ 1e4 and 0.21 at κ = 1e2 on T94 ("lower than 10" should be κ = 1e2). The meeting mixed pooled and per-κ values; K / B is 0.39, W / B 0.48. Oleg's caution holds (method 1 is weak at small κ): show absolute errors. At κ = 1e2: method 1 2e-4, WK 6e-5, table 5e-6. |
| 46:43 | "5 times smaller error" (agreed) | Right for K at κ = 1e2 (0.21); WK is about 3 times better than method 1 there and the table about 40 times. |
| 53:50 | ISS: "three matrix products every iteration, or another method" | Setup: k square roots by coupled Newton-Schulz (a root of j iterations costs 3j − 3 products, 1 if j = 1), then the Taylor series of log(I − B) by Paterson-Stockmeyer, times 2^k; about 289,000 sequences of roots searched, each configuration chosen on separate spectra; counts checked on dense matrices. Caveats: plain Newton-Schulz with fixed coefficients, Taylor rather than Padé. Oleg: the method normally needs roots to machine precision. |
| 1:17:22 | "I didn't compare method 1 against classical methods on real matrices" | Chebyshev-PS products to match exist on T94 and held-out for WK and the table; ISS-NS needed 50 to 60 products to match WK on held-out. Missing: method 1 in that table, and absolute errors. |
| 1:37:39 | "The backbone turns the approximation into better spectral information, then feeds the embedding" | Swapped: the embedding layer maps approximate spectral information to the input; the backbone produces the coefficients. |
| 1:42:08 | "WK's coefficients differ from the oracle by 0.1 to 0.3%" | That is WK against the interval-only fits on the κ grid (Part 3b), not the per-matrix oracle; the median change per coefficient at κ ≤ 1e3 (90th percentile 1 to 4%; 2 to 6% at 1e4 to 1e5). Oleg and Shenghao were right that comparing coefficients is weak (non-unique parameterization; early steps matter more). Better: a 0.1% change in a coefficient costs 2 to 5 times in error. |
| 1:45:13 | Oleg: the network "divided κ into subintervals" | That is the table; the network is continuous. |
| 1:56:06 | "Oracle at 1000 to 300 has 5% worse" | κ = 1e2 to 3e2: oracle 5%, table 17.8%, selector table 11.5%; none from 3e2 up. |
| 1:59:15 | The oracle loses to the series below 3e2 because "130 coefficients against 1024" | The reason is float32: the 1024-term series (62 products) reaches float32 precision there and our errors sit a few times above it. At T = 20 the per-matrix oracle passes the float32-relative target on all 60 spectra. The loss already measures error against the series' error floored at float32 precision (δ_f = 2^-20) but does not exclude matrices where even the oracle cannot win (Oleg's question). |
| 18:04 / 20:xx | The orange (per-matrix oracle) line is a ceiling "we won't go past" | A lower bound on the room (local fits), and not reachable by any method that shares coefficients across matrices (transfer diagnostic). |
| 6:31 | "Chebyshev beats the 1024 series on all but 1% of matrices" | **To check**: no record found. |
| 53:00 | Tuesday will have no new results | The selector table, the end of stage 3 and arm D came after the 20 November slides: new results exist. |

## 4. Details that were missing or unclear in the meeting (for the end slides)

- **How Chebyshev-PS works:** Chebyshev interpolant of log on the exact [λmin, λmax] (d + 1 first-kind nodes,
  coefficients by DCT), mapped to [−1, 1] so |T_k| ≤ 1, evaluated in the Chebyshev basis by Paterson-Stockmeyer:
  cost s − 1 + floor(d/s) − [s divides d] products, so degree 36 (s = 6) costs 10 products (`phase1_logm/tools/step2/cheb_ps.py`).
  It uses the same information as our interval-input methods (true λmin, λmax). Float32 on dense matrices needs the
  same products at our accuracy.
- **The 1024-term series:** Mercator's series log A = −Σ (I − A)ᵏ/k (Higham 11.3) truncated at 1024 terms, on A scaled
  so λmax ≤ 1; 62 products by Paterson-Stockmeyer. It uses no spectral information. Oleg's target: fewer than 0.1% of
  matrices worse than it in every κ band.
- **The coefficient table:** after rescaling A to λmax = 0.5 (exact: log(cA) = log A + (log c) I), interval-only
  coefficients depend on κ alone. 123 values of κ from 1.26 to 1.6e6 (20 per decade); each row fitted in float64
  (Adam then L-BFGS) on 128 training spectra at that κ, from WK's coefficients; at test time linear interpolation in log κ
  between neighbouring rows, then the same 10 products. Not a discrete choice and not trained by RL (correction sent to
  Oleg on 17 November). It is exactly a 64-unit ReLU network with weights set from the table (1.00 on all 38 realistic
  matrices), so it is continuous in κ and an embedding layer can train through it (answers Oleg's concern at 1:22:21).
- **Why the network is imprecise (Shenghao's question at 1:44):** each hidden unit is max(0, a log κ + b), so
  coefficients are broken lines in log κ; WK has only 2 to 11 bends per step (4 to 22 of 64 units ever active); dead
  units get no gradient, so training cannot add bends. WK's network can represent the table but training does not reach
  it (capacity verdict). Width and depth do not fix it (W256 0.75 of WK; W1024 worse; D no better than W256).
- **Shenghao's diagnostic (network loss vs oracle loss on the same training data):** largely answered. The
  interval-only fits on WK's own training mix beat WK about 2.5 times while staying within 0.1 to 0.3% of its
  coefficients: an optimization problem, not the loss (**to check** that this comparison was made on the training loss,
  as Shenghao asks). For transfer to real matrices it is a data problem: S_table lowered the training loss and lost on
  real matrices; the training mix's realistic shapes do not represent real matrices.
- **The validation family** (needed because the training mix could not detect losses on real matrices): Laplacian
  kernel on CIFAR-10 and Shampoo factors of a CIFAR-10 MLP, 12 matrices, frozen before use.
- **The normalization question (Oleg, 30:49):** the evaluation of realistic matrices scales them with the same
  function as training (`utils.logm_loss.scale_factor`, simulated norm estimate with ε = 0.5, seeded by matrix name;
  `realistic_dense.py`). **To check** that every evaluation script does the same.
- **Training and test spectra differ** (Shenghao, 32:29): known from T94: real matrices have an isolated top (5th largest
  eigenvalue 0.03 to 0.56 of λmax, against about 0.94 in training) and a bulk near λmin. **To plot** (normalized).
- **The eigendecomposition reference:** how exact log A is computed (float64); for SPD matrices it is also the most
  used method in practice. T94 timing: on GPU up to n = 2000, as fast as our method and 10 to 1000 times more accurate.

## 5. Results since the 17 November meeting not presented on 20 November

- **Selector table** (best method of Plan B): rows refit on realistic shapes from κ = 1e2 up plus generator refit rows;
  φ1 from the trace (no product) picks the set; same 10 products. / table: validation family 0.59, 0.64, 0.71, 0.84 at
  κ = 1e3 to 1e6 (1.00 at 1e2); T94 0.78, 0.97, 0.86, 0.92; held-out 0.76, 0.89, 0.82, 0.90; built 0.27 to 0.74 from 1e2
  up; worse than the series at 1e2 to 3e2: 11.5% (table 17.8%); below 1e2 95.3% (91.6%); no divergence; Chebyshev-PS
  12, 20, 24, 30, 38 to match. Without the selector, built spectra are 1.26 to 3.28 times the table.
- **Stage 3 closed:** trained corrections on top of the table lose 4 to 18% on real matrices at every μ and learning
  rate (lr 1e-4, μ = 1.73e-3 by the tie rule: M / table 1.10, 1.18 validation, 1.05 T94, 1.04 to 1.05 held-out); the
  moments add nothing over κ alone beyond 6 to 9%.
- **Arm D (two hidden layers):** 3.6 to 6.9 times the table, 1.25 to 1.64 times W256.
- **Transfer diagnostic:** each matrix's best coefficients sit across a barrier from the table; corrections cannot be
  averaged or regressed.
- **Feature-conditional table and realistic-only rows:** the only spectral information that transfers is the family
  label (realistic or generated): a realistic-only row gives 0.56 of the table on the validation family (mixed refit
  1.00); finer shape bins transfer nothing.
- **WK0 control:** spreading the switch points helps both seeds against its own control (0.56 to 0.70).

## 6. Metric, baselines and plots fixed for Tuesday (Thomas, 20 November)

- **Main measure:** relative error of log A, ‖X − log A‖_F / ‖log A‖_F, median per κ (1e2 to 1e6) on the real test
  matrices (T94 and held-out), the validation family alongside. One plot per comparison, numbers on the points, no
  table. Never ratios to method 1.
- **Lines on the plot:** the method in focus; the previous best (WK when presenting the table, the table when
  presenting the selector table); the 1024-term series; Chebyshev-PS at 10 products (the best traditional product-only
  method, same information); product-only inverse scaling and squaring at 10 products (secondary, setup in a footnote);
  eigendecomposition in float32 (the most used method, accuracy reference); the per-matrix oracle and the interval-only
  fit, labelled as ceilings (the interval-only fit and the table nearly coincide, 0.96 to 1.02: say so).
- **Cost (one number):** mean over κ = 1e2 to 1e6 of the products Chebyshev-PS needs to match our 10 (table 24, WK 19 on T94).
- **Reliability (one number):** share of generated matrices with κ ≥ 1e2 worse than the 1024-term series (table 37 of
  10,133 ≈ 0.37%; selector table 24 of 10,133 ≈ 0.24%; Oleg's target 0.1%).
- **Tests only on the best methods presented Tuesday (selector table, table, WK):** timing against the
  eigendecomposition and `logm` (GPU, larger n, batches, float32 and lower precision) to support or drop the GPU
  argument; κ = 1e7 and 1e8 (beyond the table's range, where rows are clamped).

## 7. Tuesday's deck: Thomas's structure (Records to detail)

1. **Context:** where step 2 stood on 10 November (original log results against classical baselines, divergence on
   real matrices, what we try to improve); one slide on the metric and the traditional baselines; one slide on the
   oracle and the interval-only fit.
2. **Best methods and results:** WK (best network), the table (the new structure), the selector table; how they work,
   why product-only suits GPUs (only if the timing supports it), and plots against the traditional baselines (and WK to
   compare the two architectures). Not every method tried.
3. **Next steps:** the new directions of section 2, how they work, whether interesting and feasible; above all how to
   improve the existing methods. A timeline to the ICML deadline (about 20 January).
4. **End slides (for Oleg and Shenghao, backup for Michael):** the answers to every double check Thomas promised;
   the corrections of section 3 (Chebyshev not quadratic first); the missing details of section 4 (how Chebyshev-PS
   works, the series, the table, ISS setup, why networks are imprecise, the normalization, the validation family); the
   new results of section 5.

Order of work: Records writes the detailed slide structure (every plot and number named), Thomas reviews; Code
produces the plots, numbers, look-ups and the two tests (section 8); Records fills the slides.

## 8. Double checks and their status (for Code, then the end slides)

Look-ups or plots from existing data:
1. Normalization: every evaluation script scales test matrices as training does (`scale_factor`).
2. Normalized spectra, training mix against T94, held-out and validation family (plot).
3. ISS setup written up (split of products, search, selection, caveats).
4. The slide numbers "26 of 30 diverge", "0.67" and "0.21".
5. Chebyshev against the 1024-term series ("all but 1%").
6. Shenghao's diagnostic: was the interval-only fit vs WK comparison made on the training loss?
7. The main plot's errors at 10 products on the real matrices for Chebyshev-PS, ISS and float32 eigendecomposition, if
   not saved.

New computations (only on Tuesday's best methods):
8. Timing against the eigendecomposition and `logm`.
9. κ = 1e7 and 1e8.
