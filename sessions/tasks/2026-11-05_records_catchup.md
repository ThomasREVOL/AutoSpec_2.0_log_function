# Task for Records, 5 November: bring the worklist and the 10 November slides up to date

**From:** the head session (`autospec-2-0-log-function-2a`). Read `sessions/records.md` first (how the
worklist is edited), then this file. Report back as usual: a HANDOFF entry, and a message to the head with
the worklist and deck versions and the labels used.

## Where the record stops

The last Records session closed after its entry "3 November, records (9)" in `sessions/HANDOFF.md`.
- **Worklist:** version 22 (`1793736819-9eac`), "Where things stand, 3 November".
- **Deck:** the 10 November section (slides 12 to 18) still holds the placeholders of 3 November: the
  highlight's second sentence, T73, T75, T76 and Part E's table.

Since then, three days of results and several decisions are missing from both.

**Sources, in this order:**
1. `CONTEXT.md`, from "Slack with Oleg, 3 November" to the end of the "Meeting of 3 November" section.
   It is the head's summary and gives the numbers.
2. `sessions/HANDOFF.md`, every entry above "3 November, records (9)".
3. The result files in `phase1_logm/results/`, each with its hypotheses stated before the run:
   - `step1_matrix_product_baselines.md` (Part A, T73);
   - `step1_condition_number.md` (Part C, T75);
   - `step1_robustness.md` (Part D, T76);
   - `step1_coefficients.md` (Part E, T77);
   - `step1_dense_grid.md` (Part F);
   - `step1_loss_balance.md` and the figure `step1_cond_penalty_collapses.png` (the cond penalty);
   - `step1_exact_checks.md` (the exact rescaling);
   - `step1_neumann_penalty_checks.md`, `step1_robustness_neu1.md` and `step1_penalty_robustness.md`
     (the per-matrix penalty);
   - `step1_effective_interval.md` (hedging on λmin);
   - `step1_small_kappa.md` (the two runs now on the cluster).
4. The runs themselves, in `job_summary/` (not in git, but on this disk): the `stdout.log`,
   `plateau.json` and `index.txt` of each folder.

Record only what was measured or decided. Where this brief and a source disagree, the source wins; tell
the head.

## 1. Worklist

Next free labels: T79, Q21, F24, D123, A30. The split below is a suggestion; the labels are yours.

### Close the finished to-do items (Done, each with its result)

- **T72**, quadratic seeds 8000 to 8300 at 1300 epochs, still with the cond penalty (Part 0): HANDOFF
  "3 November, head: step 1's loss caps the accuracy; Part 0 done".
- **T73**, step 1 against matrix-product methods (Part A). The result:
  - the best composition at 10 products is 5 x 5 x 5 (degree 124), the best of all 618 that fit;
  - the models with the cond penalty were well below it (about 150 against 1094);
  - the exact models are about level with it on average (Part A's draw: means 825 to 1153), but far above
    it from κ ≈ 3e4 and below it under 1e4;
  - Chebyshev of degree 1024 needs 18 or more products, so it is an upper bound, not a competitor.
  Compare with the hypothesis written in T73.
- **T75**, the speedup by condition number (Part C). It is not uniform:
  - below κ = 1e3 the models are below the degree-63 composition;
  - above 3e4 they beat every composition;
  - at κ = 1e6 they are 4.7 to 8.2 times 5 x 5 x 5 on natural spectra.
- **T76**, robustness (Part D). The hypothesis is refuted: the failures sit at the smallest κ, not the
  largest. The exact models do worse than the floored 1024-term series on 2.8 to 4.6% of the matrices at
  dimension 1000, and on 13 to 18% at the training sizes, all below κ = 1e3.
- **T77 stays open** (it is for the meeting). Add Part E's result: the step 1 ties hold. With median
  coefficients the exact models keep 26 to 82% of their score (`step1_coefficients.md`).

### Decisions

- **The reference in the loss is the Neumann series of degree 2^d** (1024 for 10 steps), "everywhere in
  the loss".
  - Decided on Slack on 3 November (Oleg; Thomas agreed). It replaces D110's m = N + 1 and step 1's
    10-term series.
  - It is floored where the series is below float32 rounding (Thomas; Oleg: "good"). The training floor
    is 2^-16, measured (`step1_neumann_penalty_checks.md`).
  - This answers Q18, so Q18 moves to Answered.
- **Report by κ band, and as a fraction of the optimum, not as a plain mean** (Oleg, Slack, 3 November).
- **Step 1's loss without the cond(P) penalty** (`log_ratio_exp`). It is in use for every run since
  3 November, and departs from decision 1's "change nothing else".
- **`state_norm = exact` for the quadratic arm.** It is in use since 4 November. Thomas proposes it for
  step 2 too, in place of "rms after every step except the last" (2 November). That is a change to an
  earlier decision.
- **The per-matrix penalty (weight 1) is not the default.** The reference configuration stays exact with
  `log_ratio_exp` until small κ is understood.

The last three were announced to Oleg and Shenghao by Thomas's message of 5 November (section 3).

### Findings (F24 onwards, one claim each)

- **The cond(P) penalty capped step 1's accuracy.**
  - Without it the quadratic arm goes from about 150 to 690 to 980, and the linear arm reaches about 99% of
    Chebyshev of degree 11, its optimum.
  - Reason: the penalty charges for cond(P), but a good inverse needs cond(P) close to κ.
  - Figure: `step1_cond_penalty_collapses.png`.
- **The rms rescaling made the polynomial depend on the interior of the spectrum.** Exact removes that
  dependence. All runs are usable, at 830 to 1250 on the trainer's held-out set.
  - Diverging matrices on spectra mapped to κ 1e5 to 1e6: from up to 82 of 640 down to at most 5, except
    seed 8000 with up to 60.
  - None diverges on natural spectra.
- **The models beat every composition at 10 products above κ ≈ 3e4, and are weak below 1e3.**
  - From 1e2 to 1e3 they are below the degree-63 composition, which the step can represent exactly.
  - So training does not find a solution the architecture holds.
- **The per-matrix penalty helps only from κ = 1e2 to 1e3** (`step1_penalty_robustness.md`).
  - On the 4 seeds that have a twin without the penalty, failures go from 13 to 18% to 8 to 11% at the
    training sizes.
  - The 4 other seeds give 8 to 16%.
  - Below κ = 1e2 every matrix still fails, for all 12 models.
  - The mean drops by 18 to 38% on 3 of 4 paired seeds.
- **The coefficient network is 11 wide, not 16.**
  - `relu_mlp_norm` ignores `hid_dim`, and it has no normalization layer, so it reads raw eigenvalues.
  - Phase 0's LinsolveBackbone is the same (see the question to Thomas below).
- **The networks hedge on λmin, but that explains at most a factor of 1.5 at small κ**
  (`step1_effective_interval.md`). Below κ = 1e2 the polynomial is poor even on the interval it aims at.

The penalty, small-κ and network-width findings wait on the two runs now on the cluster: give them a
pending banner.

### One entry per model trained

Each entry gives what changed, seeds, jobs, the usability verdict, results and folder:

| Run | Folder (`job_summary/`) | Jobs |
|---|---|---|
| quadratic, cond penalty, 1300 epochs (T72) | `2026-11-03/q1300` | see HANDOFF |
| linear, no cond penalty | `2026-11-03/l1300_nocond` | 1086703, 1086704 |
| quadratic, no cond penalty, rms | `2026-11-03/q1300_nocond` | 1086693 to 1086696 |
| quadratic, no cond penalty, exact | `2026-11-04/q1300_exact` | 1089288 to 1089291 |
| quadratic, exact, per-matrix penalty (8 seeds) | `2026-11-05/q1300_neu1` | 1089543 to 1089550 |

### New to-do items

- **The two small-κ runs** (running; hypotheses in `step1_small_kappa.md`):
  - training on κ < 1e3 only (jobs 1091007 and 1091008);
  - the coefficient network 64 wide (1091009 and 1091010).
- **If neither helps:** start training from the hand-set composition.
- **Later:**
  - a log-eigenvalue input, aimed at the hedging at large κ;
  - the penalty at weight 0.3.
- **Update `phase1_logm/DESIGN_STEP2.md`** (the head):
  - exact with the true scale;
  - the 2^N reference with its floor;
  - no cond penalty.

### Questions

- **Q17:** add that it is still open whether the 0.1% target is measured against the 1024-term series.
- **Q16:** add one fact. κ below 1e2 is 4.6% of the matrices but 51 to 54% of L_obj (rms models without
  the penalty, `step1_dense_grid.md`). The weakest band already carries the most loss.
- **Q20:** still open (section 3).

### Status

Rewrite "Where things stand", dated 5 November.

## 2. Deck, meeting of 10 November (same deck, slides 12 onwards)

Keep the pointers of 3 November (memory `weekly-deck-style.md`):
- the highlight first, and results before Michael leaves;
- the objective next to every result ("step 1's, the inverse");
- matched cost or matched degree, said each time;
- every ratio explained. A score ratio of 5 means 5 times as many correct digits at the same 10 matrix
  products.

Fill and add:
- **Highlight**, second sentence: above κ = 3e4 the learned recurrence beats every composition of
  low-degree polynomials at the same 10 matrix products, 5 to 8 times as many correct digits at κ = 1e6.
- **T73** (slide 14): the 10-product table from `step1_matrix_product_baselines.md`:
  - Newton-Schulz;
  - Chebyshev 10, and Chebyshev by Paterson-Stockmeyer;
  - the 1024-term series;
  - the compositions 2 x 6, 3 x 4 and 5 x 5 x 5;
  - the models.
  Plus the degree-about-1024 table.
- **T75** (slide 15): score by κ band, exact models against 5 x 5 x 5 and 2 x 6. A figure would help
  here; making it is yours (figures under `phase1_logm/results/`, tool in `phase1_logm/tools/step1/`).
- **T76** (slide 16): failures against the floored series, by κ band, against the 0.1% target; then the
  per-matrix penalty.
- **New slide, the loss:** the cond penalty and why it was dropped, with `step1_cond_penalty_collapses.png`.
  This is an announced change.
- **New slide, the rescaling:** exact, and the proposal for step 2. This is an announced change.
- **New slide, small κ:**
  - the diagnosis (below a composition the step can express);
  - the 11-wide network;
  - the two runs, as "running".
  Leave a slot: their results arrive on 6 November, and the head will send them.
- **T77** (block form): Part E's table.
- **Questions** (slide 18):
  - Q18 becomes the announcement of the 1024-term reference, already agreed with Oleg;
  - Q17 gains the open point above.
  Thomas finalises the questions slide and a next-steps slide on Monday morning.

## 3. Thomas's answers (5 November)

- **The message to Oleg and Shenghao was sent on 5 November.** So the three changes (no cond penalty, exact,
  the penalty not the default) are "announced", and the to-do item for the announcement is not needed. The
  message covered:
  - the cond penalty;
  - the exact rescaling, proposed for step 2;
  - small κ and the per-matrix penalty;
  - the 11-wide network and the two runs.
- **Shenghao has not answered Q20**, so it stays open. Add one line to Q20: Part A has since searched every
  composition that fits in 10 products, so his answer would confirm the baseline or adjust it.
- **Yes to a dated correction on the Phase 0 record** (`https://claude.ai/artifact/FDWSX7CJSGStZjFeczjrFx`).
  The text, for you to place where the architecture is described:
  - Phase 0's LinsolveBackbone used `relu_mlp_norm` (`TwoLayerReluMLPwithNorm`,
    `src/model/modules.py`), which is Linear(11, 11), ReLU, Linear(11, 14).
  - It ignores `hid_dim`, so the coefficient networks were 11 wide whatever the setting. They have no
    normalization layer, so they read the raw eigenvalues.
  - Found on 5 November in Phase 1.
  - Leave every other line unchanged: it is a correction note, not a rewrite. Link it from the Phase 1
    finding on the 11-wide network.
