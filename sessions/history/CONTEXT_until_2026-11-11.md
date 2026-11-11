# AutoSpec 2.0: learning an algorithm for the matrix logarithm

This repository is the follow-up to AutoSpec (Zihang Liu et al., NeurIPS 2026), which learns
polynomial preconditioners for CG from a spectral probe. The project has two phases.

- **Phase 0, closed 26 October 2026:** robustness of AutoSpec's CG preconditioners. Its scripts
  are in `phase0_cg/tools/`, one folder per question, with its batch jobs and result tables
  beside them (indexed in `phase0_cg/README.md`); its results are in the Phase 0 worklist (below).
- **Phase 1, now:** learn an algorithm that computes log(A) for a dense symmetric positive
  definite matrix with matrix products only, and compare it with inverse scaling and squaring.

People: Thomas Revol (runs every git command and every cluster job), Oleg Balabanov,
Shenghao Yang and Michael Mahoney (supervisors), Zihang Liu (AutoSpec's author).

## Plan and records

- The plan and the decisions: https://claude.ai/artifact/6KmoHibPSvY2QXYSN6gZcH (Claude Docs).
- The Phase 1 worklist (to-do items, questions, findings, done, meeting notes):
  https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS. Next free labels: T95, Q23, F38, D152, A32.
- The Phase 0 record (everything up to 26 October): https://claude.ai/artifact/FDWSX7CJSGStZjFeczjrFx.
  Labels are never reused across the two pages.
- Meeting transcripts and papers live outside the repository, in `../autospec_dev/Docs/`.
- History note: on 27 October the Claude co-author lines were removed from the commit messages,
  so every commit since 12 September has a different hash here. Hashes quoted in the Phase 0
  records refer to branch `thomas/code-exploration` of `zihanghliu/autospec_dev`.

## Decisions of 27 October (Oleg, Shenghao)

1. Steps: (1) add the quadratic transition (paper's Appendix A.1, eq. 10) and change nothing
   else; check it trains. (2) Change the objective to the logarithm. (3) Only if end-to-end
   training fails, add knowledge: scaling with the condition number, prescribed kinds of updates.
   (4) Harder spectra.
2. SPD matrices only; train on diagonal matrices, as AutoSpec does.
3. Normalise A so that ||A|| < 1: the randomized norm estimate is within 1 +/- eps, eps < 1/2,
   so divide by a further 2. No scaling with the condition number at first (it takes away the
   discovery). log(cA) = log A + (log c) I restores the scale.
4. Loss: squared Frobenius norm of log A - X; each matrix's loss normalised by a baseline that
   ignores the spectrum: the truncated series -(B + B^2/2 + ... + B^m/m), B = I - A, with
   m = N + 1 for a recurrence of N matrix products (settled 27 October, T55); penalise the
   recurrence wherever it does worse than that baseline.
5. Cost: the number of matrix-matrix products. Baselines: inverse scaling and squaring with
   Newton-Schulz square roots, and Chebyshev on the probe's interval. `logm` is software, not
   a method: a reference for the error only.
6. Accuracy: train several models at different targets; does a looser target buy a shorter
   recurrence?

## Decisions since (Thomas)

- 30 October: the usability rule for Phase 1 backbones (below, and worklist D114).
- 31 October: quadratic backbone runs use a 400-epoch schedule (`BACKBONE_EPOCHS=400`): the quadratic
  arm reaches its level within the first fifth of training, and four seeds at 400 epochs gave the
  same level as 1300 epochs, all usable, in a third of the time (worklist D115). A choice for speed,
  not evidence of better reliability. The linear backbone's 1300 epochs are unchanged.
  Measured since (2 November): 26 of 26 seeds usable at 400 epochs (D117); seed 6000, not usable
  at 1300, is usable at 400 with the same spectra and starting network (D116); but 13 of the 26
  still collapse after start-up and recover before the plateau, the latest at epoch 335 (F22).
  Replaced for new runs by 1300 epochs (meeting of 3 November, point 5).
- 31 October, step 2's two open choices:
  - The penalty of decision 4 is per matrix: on each matrix where the recurrence's error is larger
    than the series', a penalty growing quadratically with the excess (no exponential). The
    per-eigenvalue form is the first variant to try.
  - A collapse in step 2: an evaluation in which more than 1% of the held-out matrices are worse
    than the series (error ratio above 1). The rest of the usability rule is unchanged. Step 1's
    line carried over (worse than returning zero) was considered and not chosen.
- 2 November, step 2's design choices (for `phase1_logm/DESIGN_STEP2.md`):
  - In training, the norm estimate is simulated as the largest eigenvalue times a random factor in
    [1 - eps, 1 + eps] with eps = 0.5, and A is divided by twice it: the largest eigenvalue lands
    anywhere in (1/3, 1). This replaces step 1's random scale factor.
  - The state is rescaled (`rms`) after every step except the last, so the output keeps its size.
  - Step 1's training spectra are kept; harder spectra are tested later, on the logarithm objective.
  - The target is log(A) as a matrix, not log(A)b (reaffirmed), so the linear arm's matrix-vector
    shortcut does not count in the comparison.
  - The Chebyshev references keep their form, one degree per matrix product (degree 10 in step 1's
    trainer, 11 in step 2's design), and the ratios to them stay as reported. Paterson-Stockmeyer
    reaches degree 36 with the same 10 matrix products (127 on step 1's objective, the quadratic arm
    about 1.2 times that; worklist F23, `phase1_logm/results/step1_chebyshev_ps.md`); this is shown as a
    note in the deck. The same remark applies to the series of decision 4 (degree 11); nothing changed for now.

## Meeting of 3 November (Oleg, Shenghao, Michael until 57 minutes)

Transcript: `Meeting transcript - 2026-11-03.md` (repository root for now). Implementation choices are
Thomas's; a change to an earlier decision is announced to the supervisors with its reason.

1. Step 1 is not closed until it is compared with matrix-product methods for the inverse (Oleg:
   "we absolutely have to", there might be an error or a non-optimality): Newton-Schulz, the Neumann
   series of degree 1024, and an optimal composition of low-degree polynomials in the style of Polar
   Express (Shenghao); keep Chebyshev for the analysis. Compare at matched cost and matched degree.
2. Oleg's theory question: what guarantee does Newton's iteration (a polynomial of degree 2^d) give
   compared with the optimal polynomial of degree 2^d; how should the speedup depend on the condition
   number? Then measure the speedup by condition number (is it uniform?), test on ill-conditioned
   matrices (condition number about 1e4, and up to 1e6), and only then decide whether to weight the
   training matrices by condition number.
3. Robustness target (Oleg): fewer than 0.1% of matrices where the algorithm does not beat the
   truncated series.
4. The reference in a loss must be spectrum-agnostic (Oleg: not Chebyshev). Shenghao: for the
   quadratic arm, the reference should be of the same kind (a Newton-Schulz-type recurrence, or a
   series of comparable degree), so that the ratio means something.
5. New experiments run at 1300 epochs (Oleg): do not optimise training now. This replaces the
   400-epoch schedule of 31 October for the step 1 comparisons, the condition-number study and the
   robustness test (points 1 to 3; new quadratic seeds 8000 to 8300 at 1300). Once those are done,
   step 2 starts, and may go back to fewer epochs depending on how it trains (Thomas).
6. Next meeting: the quadratic transition in block-matrix form (transition operators as in the
   paper), to see which coefficients could be removed.
7. Later, after the logarithm (Michael, Shenghao, Oleg): the framing as a template for dense linear
   algebra with approximate primitives; a learned correction around approximate square roots (PRISM),
   which is also step 3's backup; certificates for each box; formalization as a final section.
8. Admin: send every meeting transcript to Shenghao (this one sent); Oleg asked Thomas to ask Michael
   about the proposals' funding (not urgent).

Tasks: `sessions/tasks/2026-11-03_step1_baselines.md` (Code: 1300-epoch runs, the comparisons, the
condition-number study, robustness, coefficients) and `sessions/tasks/2026-11-03_meeting_record.md`
(Records: the worklist and next week's slides). The theory note for Oleg (point 2) is the head's.

Slack with Oleg, 3 November (after Part A):
- The reference in the loss is the Neumann series of degree 2^d, what d steps of a quadratic
  recurrence (Newton-Schulz) reach: 1024 terms for 10 steps, not 10 (Oleg: "everywhere in the loss";
  Thomas agreed). It replaces decision 4's m = N + 1 and the step 1 score's 10-term series as the line
  to beat. In step 1's ratio-of-logs objective it only multiplies every matrix's L_obj by 102.4; it
  acts through the per-matrix penalty for doing worse than the reference (31 October), which "will
  ensure that we get a good polynomial uniformly for each matrix" (Oleg). Head's count from Code's
  Part A and D files: the quadratic models do worse than the 1024-term series on 34 to 39% of the
  held-out matrices (every one with κ below 1e3, about half from 1e3 to 1e4), the optimal composition
  at the same 10 products on 0.8%, Paterson-Stockmeyer degree 36 on 6.2%.
- A plain mean of the score over matrices of different κ is "not fully correct" (Oleg): the
  achievable score depends on κ. Report by κ band and as a fraction of the optimum.
- The reference is floored at the precision limit where the 1024-term series is below float32
  rounding (κ below about 60), so the penalty does not push where no method can win (Thomas; Oleg:
  "good"). Open: whether point 3's 0.1% target is measured against the 1024-term series.

Step 1's loss caps the accuracy (head, 3 November; `phase1_logm/results/step1_loss_balance.md`): its
cond(P) penalty, cond(P)/8000 per matrix, punishes what a good inverse needs (cond(P) close to κ), and
every trained model sits where it balances the exponential guard; the trainer's loss rates them 5 times
better than the degree-63 composition. Test (Thomas, 3 November): the Part 0 runs again with loss
`log_ratio_exp` (L_obj + L_reg, no cond penalty), seeds 8000 to 8300 at 1300 epochs, jobs 1086693 to
1086696 (`phase1_logm/slurm/backbone_loss.sbatch`); the linear arm the same way, seeds 6000 and 7000,
jobs 1086703 and 1086704, so that the two arms are compared under the same loss. Linear result (4 November, `job_summary/2026-11-03/l1300_nocond/`): 2 of 2 usable, no
collapse, held-out 14.13 and 14.04 (with the penalty: 11.9 and 9.9); on Part A's draw 99.5% and 99.1% of
Chebyshev degree 11 (the optimum at its degree, 14.2) for κ from 1e3 to 1e5, 98% to 99% from 1e2 to 1e3
(with the penalty: 84% and 70%). Without the penalty the linear arm reaches its optimum.
Quadratic result (4 November, `job_summary/2026-11-03/q1300_nocond/`):
- 4 of 4 usable, no collapse in the plateau, 0 or 1 after start-up (with the penalty: 0 to 3).
- Held-out 944.2, 982.2, 817.4 and 687.2 (plateau.json; with the penalty: 146.5 to 156.9). On Part A's draw 720 to 952:
  above the compositions of degree 63 (349) and 80 (529), below that of degree 124 (1094). The seeds now
  differ by 30%.
- By κ, on Part A's draw:
  - from 3e4 to 1e5, about twice the degree-124 composition (2285 to 3219 against 1477), better than it on
    95 to 100% of those matrices;
  - from 1e4 to 3e4, about equal to it;
  - from 1e3 to 1e4, between the degree-63 and degree-80 compositions;
  - below 1e3, worse than the degree-63 composition.
- Worse than the floored 1024-term series on 4.5 to 6.7% of the matrices (with the penalty: 35 to 39%):
  all of those below κ = 300, and 27 to 52% of those from 300 to 1e3.
- The fingerprint is gone: cond(P)/κ is 0.7 to 1.1, no longer 1 - r.
- `phase1_logm/results/step1_loss_balance.md` has the per-band tables; the figure is
  `phase1_logm/results/step1_cond_penalty_collapses.png` (`phase1_logm/tools/step1/plot_loss_pairs.py`).
- Dropping the cond penalty departs from decision 1's "change nothing else"; announced to Oleg and
  Shenghao with the reason in Thomas's message of 5 November.
- Of the 637 compositions that fit in 10 products (Part A's file; the head's scratch count was 618) (any sequence of step degrees, counted by `pe_products`),
  (5, 5, 5) is the best, on average and in every κ band (head's search on Part A's draw). So the models'
  advantage above κ = 3e4 is over every composition. Chebyshev of degree 1024 needs 18 or more products:
  it is an upper bound, not a competitor at 10.
- The rescaling did not stop the models from passing 349. Its test is still worth running, for two
  reasons:
  - the rms rescaling may cost accuracy at small κ, since the network cannot see s;
  - it may also help at large κ, since s carries information about the whole spectrum.
  It waits on Thomas's go-ahead.
- Code's rerun (4 November; HANDOFF's code entry; `phase1_logm/results/step1_dense_grid.md`).
  - Medians 425 to 549, against means of 720 to 952; median Chebyshev-equivalent degree 69 to 80
    (5 x 3: 125). The mean is lifted by large κ.
  - On natural spectra the models are above 5 x 3 from κ = 3e4 to 1e6: 4.3 to 5.4 times it at 1e6.
  - κ below 1e2 is 4.6% of the matrices but 51 to 54% of L_obj (`step1_condition_number.md`, section 3;
    the exact models: 45 to 56%).
  - New failure mode: a residual above 1 on 0 to 3 matrices per set, at κ 1e4 to 1e6. The penalty models
    have none.
  - Part E's structure survives the change of loss.
  - Part F: the gain above κ = 3e4 is the polynomial's. It is as good on the whole interval as at the
    eigenvalues (median ratio 1.00).
  - But the polynomial depends on the interior of the spectrum through the rms. Replace the interior by a
    geometric one, keeping the 10 eigenvalues the network sees: seeds 8000 and 8300 diverge on most
    matrices above κ = 1e3. Within the generator's family the models keep 45 to 118% of their score; the
    penalty models keep 81 to 123%.
  - So the rescaling is now a robustness question: the head recommends the corrected rescaling test next,
    before Oleg's per-matrix penalty.
  - Code's four tool edits were applied and pushed by Thomas (4 November).
- The rescaling test, briefed to Code on 4 November.
  - A new `state_norm='exact'`: mathematically equal to `none`, so the polynomial depends only on the 10
    eigenvalues the network sees, but safe in float32. Its edits go to Thomas as before/after.
  - Then seeds 8000 to 8300, loss log_ratio_exp, 1300 epochs: twins of `q1300_nocond` with only the
    rescaling changed. The linear arm is unaffected (no fixed terms in its step).
  - Built by Code (4 November; `phase1_logm/results/step1_exact_checks.md`, `src/test/test_logm_exact.py`).
    - It equals `none` to 8e-13, where `none` is finite.
    - The interior fills change nothing, to 7e-13.
    - The hand-set composition gives 349.1, against -754.8 under rms.
    - float32 is finite at κ = 1e6 x 1.75.
    - A step costs about 2.4 times an rms step on CPU.
    - Edits are with Thomas; the job script's DATA_DIR now includes STATE_NORM.
    - Step 2 would need the true scale (the log scale l1, which the code returns), and would no longer
      need "rms except after the last step".
  - Launched 4 November: jobs 1089288 to 1089291, seeds 8000 to 8300, `--time=12:00:00` (MaxWall of
    qos-student is 36 h). A first submission with the old job script was cancelled. No `git pull` on the
    cluster while they run.
  - Result (`job_summary/2026-11-04/q1300_exact/`): 4 of 4 usable, no collapse in the plateau, 4, 0, 0 and
    0 after start-up.
    - Trainer held-out 832.4, 1249.5, 1005.4 and 990.2 (plateau.json), against 944.2, 982.2, 817.4 and 687.2 under rms
      (paired by seed: 8000 lower, the other three higher).
    - Part A's draw (head's scratch check):
      - means 825 to 1153 and medians 336 to 851, against 720 to 952 and 425 to 549 under rms;
      - κ 3e4 to 1e5: 2873 to 3641, against 2285 to 3219 (5 x 3: 1477), so the large-κ gain does not
        need s;
      - κ below 1e3 better than rms (300 to 1e3: 129 to 214, against 105 to 116), but still far below
        5 x 3 (525);
      - worse than the floored 1024-term series on 1.9 to 4.4%, against 4.5 to 6.7%, all below κ = 1e3;
      - no residual above 1 on this draw; float32 = float64.
    - The seed spread stays wide (825 to 1153), so it does not come from the rms either.
    - Head's recommendation: `exact` for the quadratic arm from now on, and for step 2 in place of "rms
      except after the last step" (a change to the 2 November choice).
  - Thomas's message to Oleg and Shenghao, sent 5 November, announced:
    - the cond penalty dropped;
    - exact, proposed for step 2;
    - small κ and the per-matrix penalty (not the default);
    - the 11-wide network and the two small-κ runs.
    No reply yet. Shenghao has not answered Q20 (the Polar Express-style construction, asked 3 November).
  - Records was closed after 3 November. A catch-up brief for a new Records session:
    `sessions/tasks/2026-11-05_records_catchup.md`. It covers the worklist, the deck of 10 November, and a
    dated correction on the Phase 0 record (the 11-wide network; Thomas, 5 November).
- Next run, briefed to Code on 4 November: Oleg's per-matrix penalty.
  - The loss is log_ratio_exp plus w * mean(max(0, 1 - ρ)²), with ρ = log r / log r_ref and r_ref the
    1024-term series floored at a measured float32 limit.
  - L_obj and L_reg are unchanged, so only one thing changes. The weight goes in the loss name
    (log_ratio_exp_neu_1 for w = 1).
  - Seeds 8000 to 8300 under exact. The edits come as their own batch, after the rerun's.
  - If failures barely move, the next diagnostic is training on small κ only (capacity or input, not
    weighting).
  - Head's size check on the exact models (Part A's draw, float32): with w = 1 the penalty would be 0.0058
    to 0.0070, against L_obj 0.0021 to 0.0032 and L_reg 0.0001 to 0.0006. So it would be the largest term.
    The floor (2^-24 or 2^-20) barely changes it.
  - Built by Code (5 November, 00:00), loss `log_ratio_exp_neu_1`.
    - The floor NEU_FLOOR = 2^-16 (1.5e-5) is measured: the trainer's float32 residual for Chebyshev of
      degree 124 reaches 7e-7 to 9e-6 for κ from 10 to 100. So the series is replaced by the floor below
      κ ≈ 92, and 2^-24 is out of reach in float32.
    - Penalty gradients are 2.2 to 3.6 times L_obj's. w = 1 is kept as the strongest test; w = 0.3 is the
      fallback if large κ loses more than 20%.
    - At start-up the untrained model has r > 1 at large κ, where log r_ref is about -1e-3, so the penalty
      is huge in the first epochs (2468 at epoch 0). Clipping caps it; no NaN in the smoke run.
    - Launched 5 November around 00:40 (commit 0ebe494): jobs 1089543 to 1089550, seeds 8000 to 8700,
      quadratic, exact, `--time=12:00:00`. Two rounds of 4; 8000 to 8300 are paired with
      `job_summary/2026-11-04/q1300_exact`. The 17 tests pass in the autospec environment. No `git pull`
      on the cluster until all 8 finish.
- Penalty result (5 November, `job_summary/2026-11-05/q1300_neu1/`): the hypothesis is refuted, the
  alternative holds.
  - 8 of 8 usable, no collapse after start-up. Trainer held-out 608.5 to 978.2, median of the 8 about 760.
  - Part A's draw (head's scratch check):
    - failures against the floored series 1.6 to 4.5% across the 8 seeds; the same with floor 2^-16 or
      2^-24;
    - paired, against exact: 2.66 to 2.50, 1.88 to 1.56, 4.38 to 1.56 and 2.97 to 1.88%; still all below
      κ = 1e3, and every matrix below 1e2 fails;
    - means, paired: 825 to 961, 1153 to 711, 952 to 778, 1027 to 785;
    - κ 3e4 to 1e5: +11, -31, -15 and -18%;
    - small κ gains a little (κ < 3e2: 62 to 79 becomes 77 to 107).
  - Code's Part D on the penalty models (10,240 matrices per set), below the floored series, exact to
    penalty, paired by seed:
    - dimension 1000: 3.3 to 3.2, 2.8 to 2.4, 4.6 to 1.9 and 3.5 to 2.4%;
    - training sizes: 14.2 to 11.1, 12.6 to 9.3, 17.5 to 7.6 and 14.7 to 8.8% (unpaired 8.4 to 16.2%).
    - All of the gain is from κ = 1e2 to 1e3, most of it from 1e2 to 3e2 (86 to 100% becomes 41 to 95% at
      dimension 1000); seed 8200 also goes from 21% to 0 from 3e2 to 1e3, its larger share at dimension 1000.
      Below κ = 1e2 every matrix fails for all 12 models; above 1e3 none fails.
    - Over the 8 penalty seeds the ranges overlap the exact ones: 1.9 to 4.6% at dimension 1000, 7.6 to 16.2%
      on the training sizes (seed 8600: 4.6% and 16.2%, as bad as the worst exact seed).
    - The floor 2^-16 gives the same counts as 2^-24.
    - So the penalty does act, but only on the 1e2 to 3e2 band, and at a cost at large κ.
  - Correction to the divergence caveat (Code's Part F CSV): on mapped spectra a residual of at least 1 at
    the eigenvalues themselves, with the worst point at λmax (x P(x) about 0 there).
    - exact seed 8000: 18, 37 and 60 of 640 at κ = 1e5, 3e5 and 1e6; 8300: 1 and 5; 8200: 1; 8100: none.
    - rms twins at 1e6: 72, 78, 14 and 82.
    - None on natural spectra.
  - Key fact: from κ = 1e2 to 1e3, where float32 is not the limit, every model (exact or penalty) is below
    the 2 x 6 composition, which the step can express exactly under exact. So training does not find a
    solution the architecture holds.
  - Next, proposed (`sessions/tasks/2026-11-05_small_kappa.md`, waits on Thomas):
    - arm 1, training on κ < 1e3 only, which separates competition between bands from optimization;
    - arm 2, hid_dim 64 on the full range, which tests capacity;
    - 2 seeds each, under exact with log_ratio_exp.
  - Head's recommendation: keep exact with log_ratio_exp (no penalty) as the reference configuration
    until small κ is understood.
  - Arm 1's design (5 November, Code and head): `--max_kappa` filters the held-out set too, so the rule
    and the plateau model judge κ < 1e3, and the comparison is made offline.
  - Lead (head, from Code's Part F): below κ = 1e3 the exact models score about the same on
    [λmin/2, λmax] as at their eigenvalues, while the composition falls from about 470 to 159. So the
    learned polynomial looks built for a wider interval, as if the network hedged on λmin, which an
    asymmetric cost would explain (too large blows up, too small only costs accuracy).
    - Code checks it offline: the effective lower end l_eff, and λmin / l_eff by band.
    - If confirmed, the second arm should be a log-eigenvalue input rather than hid_dim 64 (no such option
      exists yet; `input_values` has only ori_svals, krylov_approx and subspace_iter).
    - Result (Code, `phase1_logm/results/step1_effective_interval.md`): the networks hedge at every κ,
      most at large κ.
      - λmin / l_eff, exact models on Part D's dimension-1000 set: 1.3 to 3.5 below 1e3, about 1.1 to 1.6
        from 1e3 to 1e4, and 1.5 to 7.5 above 1e4. On Part A's draw: 1.2 to 3.3 below 1e3, 1.9 to 6.7 above
        1e4.
      - Chebyshev-equivalent degree, on [λmin, λmax] then on [l_eff, λmax]:
        - below κ = 1e2, about 20 to 26 even on its own interval (124 available, 63 for the hand-set
          composition);
        - from 3e2 to 1e3, 42 to 60 becomes 62 to 106;
        - above 1e4, 128 to 134 becomes 160 to 359.
      - So at small κ hedging explains a factor of at most about 1.5. The polynomial is poor on the interval
        it aims at, which points to optimization or competition, not input resolution.
      - Arms 1 and 2 stay as planned. Log input is a later candidate, aimed at the large-κ hedging.
  - The coefficient network is 11 wide, not 16 (Code, 5 November; checked by the head).
    - `relu_mlp_norm` (`TwoLayerReluMLPwithNorm`, `src/model/modules.py` lines 124 to 135) is
      Linear(state_dim, state_dim), ReLU, Linear(state_dim, 14), with state_dim = 11. It ignores `hid_dim`,
      which only reaches the checkpoint path, and it has no normalization layer: the network reads raw
      eigenvalues.
    - The same holds for Phase 0's LinsolveBackbone, a correction for the Phase 0 record.
    - Arm 2 as first written (HID_DIM=64) would have trained the same network, so it is replaced by a new
      block `relu_mlp_norm_hid` that uses `hid_dim` (width 64, seeds 8000 and 8100).
    - All four jobs launch together after both edit batches.
    - Launched 5 November (commit 9d4e507), all under exact with log_ratio_exp, 1300 epochs,
      `--time=12:00:00`:
      - arm 1 (MAX_KAPPA=1e3): jobs 1091007 and 1091008, seeds 8000 and 8100;
      - arm 2 (MLP_BLOCK=relu_mlp_norm_hid, HID_DIM=64): jobs 1091009 and 1091010.
      The hypotheses are in `phase1_logm/results/step1_small_kappa.md`. No `git pull` on the cluster until
      all four finish.
    - Result (5 November evening, `job_summary/2026-11-06/q1300_k1e3/` and `q1300_h64/`; head's scratch check
      `small_kappa_arms.py`):
      - Sets: Part A's draw, and fresh κ < 1e3 sets from the generator (512 spectra each at sizes 100, 500
        and 1000).
      - 4 of 4 usable, no collapse in the plateau, none after start-up.
      - Trainer held-out: arm 1 212.1 and 174.9 (on κ < 1e3 only); arm 2 1044.9 and 951.6 (twins 832.4 and
        1249.5).
      - **Arm 1 (κ < 1e3 only) helps a little but stays below 2 x 6, so H1 is refuted and H2 holds.**
        Dimension 1000, arm 1 against the twins against 2 x 6:
        - κ 1e2 to 3e2: 123 and 106, against 70 and 80, against 154;
        - κ 3e2 to 1e3: 261 and 209, against 173 and 227, against 234 (seed 8000 above 2 x 6 there);
        - κ 30 to 1e2: 44 and 37, against 27 and 29, against 95.
        - 5 x 5 x 5 on the same set: 192, 328 and 543 (30 to 1e2, 1e2 to 3e2, 3e2 to 1e3).
        - Worse than the floored series below 1e3: 16 and 19%, against 33 and 26%.
        - Code's "rises by less than 30%" is refuted from 1e2 to 3e2 (+75 and +32%).
      - **Arm 2 (64 wide) does not help small κ, so capacity is not the cause.**
        - From 1e2 to 3e2: 83 and 78, against 70 and 80.
        - From 3e2 to 1e3: 162 and 138, against 173 and 227.
        - Failures 29 and 33%.
        - Large κ kept within the seed spread: 3e4 to 1e5, 3522 and 3086, against 2873 and 3641.
        - Part A mean 1030 and 887, against 825 and 1153.
        - Code's prediction (more than +30% at small κ) is refuted.
      - Below κ = 1e2, every model of every arm still fails against the floored series on 100% of the
        matrices, while 2 x 6 passes them all. Neither the weighting (L_obj already puts about half its
        weight there), nor competition with large κ (arm 1), nor capacity (arm 2) explains it.
      - What remains is the training path from the linear start (H2).
      - Code's section in `step1_small_kappa.md` (5 November night) adds Part D below κ = 1e3, dimension
        1000. The scores agree with the head's: from 1e2 to 3e2, arm 1 116 / 100, arm 2 80 / 75, twins 66 / 75,
        2 x 6 149.
      - **Hedging comes with training on large κ, not with width.** Arm 1's λmin / l_eff, against the twins':
        - 1.00 and 1.01 from 3e2 to 1e3 (twins 2.19 and 3.02);
        - 1.41 and 1.13 from 1e2 to 3e2 (twins 2.02 and 3.55).
        Arm 2 hedges like the twins. Unhedged, arm 1's polynomial is still worth only Chebyshev degree 24 to 28
        below 1e2 and 42 to 49 from 1e2 to 3e2 (2 x 6: 63). A possible link with the flat regions: a
        polynomial built for a wider interval tolerates coefficient errors better.
      - **The linear arm also weakens at small κ** (head, `linear_small_kappa.py`, the two `l1300_nocond`
        models). Against Chebyshev of degree 12 with the score's normalized residual 2ε/(1 + ε), which gives
        CONTEXT's 14.2, it reaches:
        - 96 to 99% from κ = 1e2 to 1e3;
        - 85 to 93% from 30 to 1e2;
        - 69 to 75% below 30.
      - **The head's reading (a hypothesis): both arms fall short where the degree exceeds √κ.** There the best
        polynomial depends sharply on [λmin, λmax].
        - The linear arm (degree 12) weakens below κ ≈ 144.
        - The quadratic models overtake 5 x 5 x 5 between κ = 1e4 and 3e4, near 124² ≈ 1.5e4.
        - The network may not produce coefficients that are precise enough functions of λmin and λmax (raw
          eigenvalue input, nonsmooth max-residual objective).
    - Next, approved by Thomas (5 November evening), for runs tonight
      (`sessions/tasks/2026-11-05_composition_start.md`, briefed to Code):
      - (A) a start at the 2 x 6 composition: the network learns a correction, zero at the start;
      - (B) a log-eigenvalue input;
      - 2 seeds each, under exact with log_ratio_exp.
      - Hypotheses: H_path for A, it stays at or above 2 x 6 from 1e2 to 1e3; H_loss, it drifts below; for
        B, the hedging shrinks.
      - Fallback if the edits are not ready before Thomas sleeps: `log_ratio_exp_neu_0.3`, seeds 8000 and
        8100 (existing code, T82).
      - Built by Code (5 November, late):
        - new `src/model/logm_composition.py`, the 2 x 6 rewritten so nothing cancels in float32 (the original
          formulas divide by 0 below κ ≈ 20, even in float64);
        - before/after edits for Thomas; 29 tests pass;
        - the model at init equals the composition: 349.12 in float64, 348.96 in float32.
      - **Code's loss check: the trainer's loss rates 2 x 6 10 to 20 times worse than the exact models, through
        L_reg alone.**
        - 99% of that L_reg comes from κ above 1e4, where 2 x 6 scores about 400 against 1270 to 3641.
        - On L_obj alone, the composition is twice as good as the exact models below κ = 1e3 (0.0083 against
          0.0169 to 0.0191).
        - Arm 1, trained where L_reg ≈ 0, ends at L_obj 0.0126 to 0.0143 below 1e3, worse than the
          composition. So arm 1 stopped at a worse point of its own loss than one the step can express:
          evidence for H2 (the training path) before any new run.
        - Code predicts for A H_loss through L_reg (below 2 x 6 from 1e2 to 1e3, but above its twin), and for B
          a large-κ gain with small κ unchanged.
      - Added (head): A at κ < 1e3, seeds 8000 and 8100, queued after the four. There L_reg ≈ 0 and L_obj
        prefers the composition, so it is the clean test of the training path.
      - B's log input checked active. Its epoch-0 score equals its twin's only because both are saturated
        (P changes sign on 615 and 640 of 640 matrices).
      - **A cannot hold its start (Code, `step1_composition_start.md`).**
        - Epoch 0 scores 348.4. After one epoch at lr 3.8e-6 the score is 40.6, every band 7 to 30 times
          lower, and its own loss is ten times higher, so the optimizer overshoots.
        - The composition is extremely sensitive to its 13 coefficients per step. Noise of 1e-6 (absolute, on
          coefficients that are zero in it) destroys it; 1e-6 relative costs 2.5% at large κ. One Adam step
          moves each coefficient by about 1e-5.
        - So A's four jobs are held (head and Code agree).
      - The finding matters beyond A. The precise polynomials that small κ needs sit at extremely sharp points
        of the coefficient space, which Adam cannot reach or hold. That fits H2, and Code's remark that a
        polynomial built for a wider interval tolerates such errors better may explain the hedging.
      - A clean version needs a parameterization whose every point is a composition (each doubling's
        (a_k, b_k) learned as functions of λmin and λmax). That meets Oleg's T77 question of which
        coefficients can be removed. It is for Thomas and the supervisors, not tonight.
      - Tonight: B only, on seeds 8000, 8100, 8200 and 8300, paired with the exact twins.
      - **The trained models sit in flat regions, the composition on a needle** (head, `coeff_sensitivity.py`,
        Part A's draw, float64). Each coefficient is perturbed once per matrix and step; the result is the
        mean score by band as a share of the unperturbed one.
        - Composition 2 x 6:
          - relative noise 1e-4: 93, 64, -18 and -201% (κ below 1e3, 1e3 to 1e4, 1e4 to 3e4, 3e4 to 1e5);
          - absolute noise 1e-6: 35, -14, -183 and -412%.
        - The four exact models:
          - relative 1e-4: 99 to 100% everywhere;
          - absolute 1e-4: 63 to 99%;
          - relative 1e-2: still -3 to 67%.
        - So training finds solutions 100 to 10,000 times more robust to their coefficients than the
          composition written in our 13 coefficients.
        - At large κ those robust solutions also beat the composition. At small κ the robust ones it finds are
          worse.
        - The needle comes from the parameterization (zeros multiplying growing terms), not from the
          polynomial. A step parameterized as composition steps would hold it, which argues for the structured
          step (T77, Oleg's coefficient question).
        - A side point for the paper: the learned recurrences tolerate coefficient errors of 1e-4, which bears
          on low precision (Michael's direction).
      - Proposed for the same night, queued after B (existing code, Thomas's go pending):
        - **linear arm with log input**, seeds 6000 and 7000, rms as in `l1300_nocond`. Hypothesis: if the
          raw-eigenvalue input limits the coefficients' precision, the linear arm moves from 69 to 93% of
          Chebyshev 12 below κ = 1e2 to above 95%, unchanged above 1e2. If not, the input is not the limit
          even at degree 12.
        - **penalty at weight 0.3** (T82), seeds 8000 and 8100. Hypothesis: most of w = 1's gain from 1e2 to
          1e3, with less loss at large κ (w = 1 lost 15 to 31% from 3e4 to 1e5 on 3 of 4 seeds); below 1e2
          still 100% failures.
    - Launched (commit 32f8ce9), all `--time=12:00:00`:
      - B, log input: jobs 1091314 to 1091317, seeds 8000 to 8300;
      - linear arm with log input: 1091318 and 1091319, seeds 6000 and 7000;
      - w = 0.3: 1091320 and 1091321, seeds 8000 and 8100.
    - **Night result (6 November; `job_summary/2026-11-06/q1300_inlog`, `l1300_inlog`, `q1300_neu03`)**. Head's
      quick check: `night_runs.py`, on Part A's draw and fresh κ < 1e3 sets at sizes 100 and 1000. Code's full
      evaluation is pending. 8 of 8 usable, no collapse in the plateau.
      - **The log input is the largest gain since dropping the cond penalty.**
        - Trainer held-out 1830.9, 1683.1, 1509.9 and 1181.5, against the twins' 832.4, 1249.5, 1005.4 and
          990.2: +120, +35, +50 and +19%.
        - Part A means 1797, 1572, 1446 and 1230, all above 5 x 5 x 5 (1094).
        - By band on Part A's draw:
          - κ 1e3 to 1e4: 1008, 810, 897 and 802, about 5 x 5 x 5's 1016 (the twins: 325 to 720);
          - 1e4 to 3e4: 1811 to 2748 (twins 1270 to 1434);
          - 3e4 to 1e5: 3009 to 5108 (twins 2873 to 3641; 5 x 5 x 5: 1477).
        - Small κ, dimension 1000, fresh set:
          - 1e2 to 3e2: 94, 88, 84 and 80, against 66, 76, 63 and 69 (+16 to +40%; 2 x 6: 149);
          - 3e2 to 1e3: 252, 233, 226 and 210, against 170, 221, 132 and 156 (2 x 6: 231; two seeds above it).
        - Worse than the floored series: 22.5 to 25.6% of that κ < 1e3 set, against 26.4 to 47.5%; on Part
          A, 1.6 to 1.7% against 1.9 to 4.4%. The seeds are much more alike on failures.
        - B's hypothesis (large κ improves) holds. Small κ improves moderately but stays below 2 x 6 from
          1e2 to 3e2. Hedging and Part D are with Code.
        - Code's Part D (10,240 per set), B against its twin, dimension 1000:
          - worse than the floored series on 2.32 to 2.69%, against 2.79 to 4.57%; training sizes 9.9 to
            11.5%, against 12.6 to 17.5%; no residual above 1;
          - by band: below 1e2, 100% for every model; from 1e2 to 3e2, 63 to 81% against 86 to 100%; from 3e2
            to 1e3, 0% against 0 to 20.8%; above 1e3, 0.
          - Better in every band up to 3e4 on all four seeds.
          - From 3e4 to 1e5: +74, +40, +14 and -4% against the twins (Code's correction: only 8300 is
            lower). From 1e5 to 1e6 (6 matrices), 8200 and 8300 are lower.
        - **Robustness at the edge (Code, Parts C and F).** Residual at least 1 at the eigenvalues, per 640,
          B against its twin (seeds 8000, 8100, 8200, 8300), on spectra of dimension 1000 mapped to:
          - κ = 3e5: 0/37, 5/0, 4/0, 10/1;
          - κ = 1e6: 2/60, 29/0, 79/1, 91/5.
          - On natural spectra, B has at most 1 per set; Part D shows none in 20,480 matrices.
          - The failures sit at residual 1: x P(x) ≈ 0 at the top of the spectrum, as before.
          - Part C at natural 1e6: 9.5, 9.9, 6.5 and 4.8 times 5 x 3, against 4.7, 8.2, 6.1 and 7.3.
          - Mapped dimension 1000 at κ ≥ 3e5 is a size-κ pair the training never shows. Code reads it as a
            seed property. The head notes a possible input mechanism: in log, an unseen λmin is far outside the
            training range and the ReLU network extrapolates linearly, while in raw input it sits near 0 like
            every large-κ λmin. Four seeds cannot settle it.
        - Effective interval (Code): the hedging largely goes above 1e4 (λmin / l_eff 1.15 to 1.33, against 1.48
          to 7.47; Chebyshev-equivalent degree 152 to 194, against 128 to 133). It is smaller below 1e3 on most
          seeds.
        - Results files: `step1_composition_start.md` ("Results for B") and `step1_linear_log_and_neu03.md`.
          Code's tools reseed the generator for Part A's draw (`condition_number.part_a_draw`).
          - Code's prediction (small κ within the seed spread) is refuted from 1e2 to 1e3.
        - Code's Part D for w = 0.3: 2.21 and 2.24% at dimension 1000, against exact 3.27 and 2.79%; 0% from
          3e2 to 1e3; no large-κ loss.
        - Code's linear-log check agrees with the head's: below 1e2 it does not exceed 95%.
      - **The linear arm with the log input: no change, hypothesis refuted.**
        - Held-out 14.03 and 13.96, against 14.13 and 14.04.
        - Share of Chebyshev 12 below κ = 30: 60 to 72%, against 63 to 71%; from 30 to 1e2, 88 to 95%,
          against 85 to 92%.
        - So the input format is not what holds the linear arm back at small κ.
      - **w = 0.3 keeps w = 1's small-κ gain without its large-κ loss (2 seeds); hypothesis holds.**
        - Large κ (3e4 to 1e5): 3020 and 3698, against exact 2873 and 3641 and w = 1's 3190 and 2501.
        - From 1e2 to 3e2: 99 and 98, against exact 66 and 76 and w = 1's 87 and 93.
        - Failures on the κ < 1e3 set: 20.3 and 21.3%, against exact 32.4 and 26.4% and w = 1's 32.4 and
          22.1%.
      - Reproducibility note: `generate_linsolve` draws from a module-level generator, which
        `torch.manual_seed` does not reset. So `test_spectra(0)` is "Part A's draw" only as the first draw
        in a fresh process. The head's linear Part A table of 5 November used a later draw.
    - **Decision (Thomas, 6 November): the log input is the standard configuration for now.** Quadratic
      arm, exact, log_ratio_exp, `INPUT_TRANSFORM=log`. The edge limitation is recorded, and a Slack message
      to Oleg and Shenghao asking their opinion is drafted (head). Worklist D141.
      - Records' figure (`step1_kappa_bands_inlog.png`) shows the gain fading beyond κ = 1e5. On natural
        spectra the log input's median is slightly below the raw input's at 1e5 and 3e5 (6437 against 6596,
        9677 against 10290), and above it at 1e6.
    - Launched by Thomas on 6 November and finished the same day: log input plus penalty 0.3, seeds 8000 to
      8300, paired with `q1300_inlog`; to be copied to `job_summary/2026-11-06/q1300_inlog_neu03`. Hypothesis
      (head, before the results): failures fall below the log input's 2.3 to 2.7% (dimension 1000), large κ
      kept; the edge behaviour is unknown.
      - Result (head's quick check, `combo_runs.py`; jobs 1092614 to 1092617). Code's full evaluation, with
        the edge, is pending.
      - **Seed 8100 never learned, yet the rule calls it usable.** Its held-out score sits at 6 to 7 from
        about epoch 100 to the end, below Chebyshev 10's 12, and it fails against the series on 100% of
        matrices. D114's rule only looks for collapses below 0, so it passes. Its twins learned normally:
        log input without the penalty (1572), and raw input with w = 0.3 (1042).
        - **A hole in the usability rule:** a run that never takes off counts as usable. To decide
          (Thomas): add a take-off condition, for example plateau held-out above the 1024-term series'
          102.4 for the quadratic arm.
      - The other three seeds (8000, 8200, 8300) against their log-input twins:
        - Part A mean 1182, 1511 and 1216, against 1797, 1446 and 1230;
        - κ 3e4 to 1e5: 3651, 4262 and 3210, against 4990, 3655 and 3009 (-27, +17, +7%);
        - κ 1e3 to 1e4: 625, 845 and 734, against 1008, 897 and 802.
        - Small κ, fresh dimension-1000 set: from 1e2 to 3e2, 102, 101 and 98 against 94, 84 and 80; from 30
          to 1e2, 38 to 40 against 30 to 34.
        - Failures on the κ < 1e3 set: 20.3, 20.5 and 20.3%, against 22.5, 23.8 and 25.6%. From 1e2 to 3e2,
          53% against 63 to 79%. Below 1e2, still 100%.
        - On Part A: 1.6%, against 1.6 to 1.7%.
      - Reading: a small further gain at small κ, the seeds very alike on failures, and large κ mixed. One
        seed in four failed to learn. The head recommends not adopting w = 0.3 with the log input for now.
      - Code's Part D (10,240 per set), over the three that learned:
        - failures 2.14 to 2.22% at dimension 1000, against 2.32 to 2.69% for the log input alone, the same
          level as w = 0.3 alone; so the head's hypothesis holds;
        - from 1e2 to 3e2, 54 to 58% against 63 to 81%; below 1e2 still 100%; training sizes 8.6 to 9.2%;
        - large κ: seed 8000 -27 to -39% from 1e3 up; the other two about equal or better.
        - **The penalty removes the log input's edge failures** (Part F). Residual at least 1, per 640,
          seeds 8000, 8200 and 8300, against the log input alone:
          - mapped to κ = 1e6: 0, 0, 0 against 2, 79, 91;
          - mapped to 3e5: 0, 0, 0 against 0, 4, 10;
          - natural: at most 1 per set.
          - Part C at mapped 1e6: 8.3, 8.4 and 6.2 times 5 x 3, against 9.5, 5.8 and 3.6.
          - A plausible reason: at large κ the floored series' log is about -1e-3, so a residual near 1
            costs the full penalty. Training thus guards against the failure that shows at the edge.
        - Results file: `step1_log_input_neu03.md`.
        - Head's revised reading: over the three that learned, log input plus w = 0.3 has fewer failures, a
          clean edge, and large κ kept on 2 of 3 seeds. The open cost is reliability (one run in four never
          took off). If a rerun shows that was chance, it is the better standard configuration.
      - **Why seed 8100 never took off: the investigation** (Thomas, 6 November, before 24 hours offline;
        `sessions/tasks/2026-11-06_stuck_seed.md`).
        - Ruled out by the head (`dead_units.py`): the stuck network is neither dead nor input-independent. It
          has 1 to 8 dead hidden units of 11 per step, against 4 to 10 in healthy runs, and its coefficients
          vary across matrices like theirs. It sits at a bad polynomial, about Chebyshev degree 8: it never
          learned to compose.
        - Candidate causes: a fragile escape from the low stage every run passes through (seed 8100 is a
          hard start; D116's seed 6000 is a precedent); the penalty deepening the trap; the guard L_reg
          dominating there.
        - Code, locally: escape tests from the stuck checkpoint (penalty off, guard off, noise), and a
          gradient replay of the twins' first epochs.
        - Cluster, launched by Thomas on 6 November (commit 32f8ce9, `--time=12:00:00`):
          - 1093045: combined seed 8100 again (determinism);
          - combined, seeds 8400 to 8900: 1093046, 1093048, 1093050, 1093052, 1093054 and 1093056;
          - log input alone on the same seeds: 1093047, 1093049, 1093051, 1093053, 1093055 and 1093057.
          About 18 hours in total. No `git pull` on the cluster until all 13 finish.
        - Code's hypotheses are in `step1_stuck_seed.md`. Its prediction: the escape test with the penalty
          off escapes and the unchanged loss does not (cause 2), because at ρ ≈ 0 the penalty pulls hardest
          at large κ, against L_obj's pull at small κ.
        - Thomas: the take-off condition waits on the outcome. If it was bad luck, apply it; if not,
          understand and fix the cause first, or find a new rule.
        - Code's P1(a), first observation: the stuck point reproduces locally (held-out 6.93, residual 0.975).
          - At the stuck point, the gradients of L_obj, L_reg and the penalty are almost parallel (cosines 0.88
            to 1.00 at most steps).
          - The penalty is about a fifth of the others.
          - The norm before clipping is 4 to 160, so every step is clipped.
          - So the terms do not pull against each other there, which counts against Code's "cancelling pulls"
            guess.
          - Head's note: a steady, steep gradient with no progress suggests a narrow valley whose steep
            direction dominates, which fits the sharpness of F31. P1(b) (penalty off) and P1(d) (larger steps)
            will test it.
        - P1 (a) to (c) done (Code, `step1_stuck_seed.md`, "Results"; 6 November): none escapes in 30 epochs at lr
          5e-4. Held-out at epoch 29: (a) same loss 6.90, (b) penalty off 5.24, (c) guard off 6.45 (best of the 30
          epochs: 7.09, 7.17, 7.16). Residual 0.975 to 0.980 throughout. (The head's first read, 6.84, 7.00 and
          7.03, was the epoch-28 entry of eval_stats.npy, which omits the last evaluation.)
          - (b) refutes Code's prediction: the penalty does not hold the model at the stuck point. It may still
            have pushed it there during start-up (P2 tests that).
          - Gradients (120 logged steps per run): every step clipped, norm before clipping 3.3 to 222, median about
            50. The term cosines rise from about 0.45 at the start to 0.99 or more within a few epochs. In (a) the
            norms grow from 2.9, 0.70 and 0.36 (L_obj, L_reg, penalty) to 61, 59 and 13, while the loss only goes
            from 1.069 to 1.060. A steep, consistent direction with no progress: a narrow valley or a wall, not
            cancelling pulls.
          - Caveat in (c): its logged L_obj gradient includes the penalty; the training loss itself is right.
          - (d) (lr 2e-3, 1% noise) and (e) (lr 5e-5, 1e-5): no escape after 3 to 5 epochs of a first, parallel
            launch (at 1e-5 the score frozen at 7.22, the loss at 1.047). Run in parallel on the 4 GB GPU they took 8
            to 13 min per epoch, against 0.5 for (a) alone, so Code restarted them one after another (about 20:30),
            followed by P2.
          - (d) done (head's read, 7 November): no escape either, held-out 6.32 at epoch 29, best 7.04. So larger
            steps with 1% weight noise do not free it. (e) and P2 were stalled overnight (the laptop apparently
            slept) and resumed on 7 November afternoon.
        - **The 13 cluster runs (7 November, `job_summary/2026-11-07/q1300_inlog_neu03` and `q1300_inlog`;
          head's quick checks `rerun_identity.py`, `takeoff_epochs.py`, `n7_runs.py`, scratch).** All COMPLETED.
          - **Training is deterministic** (worklist F33). The rerun of combined seed 8100 is identical to the first run, bit for
            bit: the same 1300 held-out scores, the same plateau model (weight difference 0.0), plateau median
            7.2289. So rerunning a seed tests nothing, and "bad luck" can only mean a bad seed (starting network,
            training spectra, batch order), not GPU noise. Code's "GPU nondeterminism gives a new path" is refuted.
          - **Reliability.** The 12 new runs all took off (plateau median 989 to 1917). Over seeds 8000 to 8900:
            combined 9 of 10 took off, log input alone 10 of 10. Code's threshold for blaming the penalty (2 or more
            stuck in the combined arm) is not met; 1 in 10 against 0 in 10 cannot separate the arms.
          - **The stuck run is the end of a broad spread, not an isolated accident.** First epoch with the held-out
            score above 12 and staying there 10 epochs:
            - most runs 9 to 50;
            - slow: combined 8800 (84) and 8900 (110), alone 8000 (72), 8100 (90) and 8900 (80, back to 10 at
              epoch 150);
            - alone 8600 collapsed repeatedly until epoch 314, and ends the weakest model;
            - seed 8100 is slow in every configuration: exact 79, w = 0.3 alone 93, log input alone 90 (raw input
              with w = 1: 21).
            - Combined 8900 was at 6.9 at epoch 50 and 20 at epoch 100, about where 8100 was (4.9 and 6.7), and
              escaped by epoch 130.
          - **Quality, paired by seed** (Part A's draw; fresh κ < 1e3 set at dimension 1000, seed 1777). Medians
            over seeds, alone (10) against combined (9 that learned):
            - Part A by band (below 1e2, 1e2 to 3e2, 3e2 to 1e3, 1e3 to 1e4, 1e4 to 3e4, 3e4 to 1e5): 30, 89, 229,
              923, 2311, 4482 against 36, 101, 220, 845, 2209, 3759;
            - failures against the floored series on Part A: 1.6 to 2.7% against 1.6 to 1.7%;
            - on the κ < 1e3 set: 19.1 to 32.8% (median 22.0) against 18.8 to 20.5% (median 19.1); from 1e2 to 3e2,
              median 57.7% against 41.8%; below 1e2 every model fails every matrix.
            - So the penalty buys fewer failures at small κ and more alike seeds, for 4 to 16% less above 1e3.
          - Head's verdict for Thomas's rule: not only bad luck. The outcome is fixed by the seed. Every run must
            leave a low stage, the time it takes varies from 9 to over 300 epochs, and about 1 log-input run in 20
            never leaves. The take-off condition detects that; it does not fix it. The cause is what P1 (e) and P2
            should explain.
          - Code's full evaluation (Part D, the edge) of the 12 new runs: requested 7 November, after (e) and P2.
        - **P1 (d) and (e) at 5e-5 (Code, 7 November): no escape.**
          - (d), lr 2e-3 plus 1% noise: knocked to 6.06 (gradient norm 1391 at step 1), then back to 6.3 to 6.9.
          - (e) 5e-5: 7.08 to 7.24 throughout, loss 1.046 to 1.051. The median gradient norm falls to 23 (49 in
            (a)), as the valley picture predicted, but the model does not get out. (e) 1e-5 still running, then P2.
          - Code's note: with Adam, clipping to norm 1 barely changes the update (Adam divides by the gradient's
            running size). So "every step clipped" means a large gradient, not truncated steps.
          - So from the stuck point neither larger nor smaller steps, noise, a fresh optimizer, nor removing the
            penalty or the guard frees it in 30 epochs: it behaves like a real local minimum. That says nothing yet
            about whether a different start-up schedule would have avoided it (P1 starts from epoch 1300).
        - **Start-up of all 20 log-input runs (Code, `takeoff_summary.py`; take-off epochs agree with the
          head's).**
          - Paired by seed, the combined run takes off later on 6 seeds, earlier on 3, tied on 1 (sign test p about
            0.5; medians 40 and 44 epochs). A lean, not a separation.
          - 10 of 20 runs spend 30 or more epochs in the low stage. All leave during the warm-up (the first 130
            epochs) except alone 8600 (repeated collapses, 314) and the stuck run.
          - Seed 8900 is a near miss in both arms: from epoch 20 to 50 both sit at 4 to 7 with the stuck run's L_reg
            (0.6 to 0.8) and penalty (0.27 to 0.29), but they climb about 1 point per 5 epochs from epoch 40, where
            the stuck run levels at 6.7 by epoch 80. The two 8900 runs track each other, so the slowness belongs to
            the seed. Alone 8100 sat at the stuck level (5.3 to 7.7) from epoch 40 to 80 and left within 20 epochs.
        - **P1 and P2 finished (Code, 7 November; `step1_stuck_seed.md`, "Reading").**
          - (e) 1e-5: frozen at 7.21 to 7.24. The median gradient norm falls with the learning rate (49, 23 and 7.8
            at 5e-4, 5e-5 and 1e-5), but the model does not move along the valley. **Thomas's smaller-steps idea is
            refuted as a way out.** No P1 variant escapes: the stuck point is a real minimum, or a region training
            cannot leave, with or without the penalty or the guard.
          - **P2: the entry is chaotic.** The local replay does not reproduce the cluster: the locally generated
            spectra differ in the fifth digit (step-0 objective 6.852805 against 6.853046), and the outcome reverses.
            The local combined replay is above 12 from epoch 15 (16.5 at epoch 39), while the local log-input-alone
            replay is still at 3.2 at epoch 40 (its cluster twin left at about 90). The twins' weights separate
            smoothly (0.09% at epoch 1, 2.4% at 10, 12% at 40).
          - Code's P2 prediction is refuted: the penalty's gradient is at least half of L_reg's on only 7% of steps,
            and opposes L_obj on only 22% (but this describes a run that escaped).
          - **Verdict (Code and head): cause 1, bad luck in a precise sense** (worklist F34; the investigation is
            D143). The trap is real once entered, and
            whether a run enters it is decided by differences as small as the fifth digit of the training spectra.
            Rate: 1 in 20 log-input runs (1 in 10 with the penalty, 0 in 10 without; not separable). The penalty
            neither holds the model there ((b)) nor visibly raises the rate. This is the branch of Thomas's rule
            where the take-off condition applies.
          - Head's choice of follow-up: continue the local log-input-alone replay to about epoch 200, after Parts D,
            C and F. If it sticks, the trap exists without the penalty. The replay with the cluster's spectra folder
            is skipped: it would only show which numerical difference flips the outcome.
            - Queued by Code to start after Parts D, C and F. It reruns from the start with the trainer's schedule
              (no optimizer state was saved at epoch 40) on the same local spectra, stopping at epoch 200. Its first
              40 epochs also check local determinism against the earlier replay.
            - **Result (Code, 7 November; `step1_stuck_seed.md`, the subsection before "Reading"): it takes off at
              epoch 125, so it does not show a trap without the penalty.**
              - Its first 40 epochs are identical to the earlier replay's, so local training is deterministic too.
              - It spends 98 epochs in the low stage (4 collapses, all before epoch 40): 7.0 at epoch 80, 12.7 at 100,
                erratic from 0.8 to 67 between 105 and 124, then 101 at 130, 195 at 170 and 221 at 195.
              - It is still erratic near the peak lr (6 of epochs 150 to 199 below 12, none below 0). The cluster's
                runs without the penalty look the same there, so this is normal turbulence, not a relapse.
              - Both local runs of seed 8100 escaped, with and without the penalty. Counts: without the penalty, 0
                stuck of 11 runs (10 on the cluster, this one); with it, 1 of 11.
              - These counts cannot separate the two arms, so whether the trap exists without the penalty stays open.
                Nothing contradicts cause 1.
        - **Decision (Thomas, 7 November): the take-off condition is applied** (worklist D145, answering Q21, now
          A31). For the quadratic arm, a run is usable
          only if, besides having no collapse in its plateau, its plateau median model scores above Chebyshev of degree
          10 on the held-out half (about 12). The linear arm is unchanged. Briefed to Code as one batch of before/after
          edits (`plateau.py`, the trainer's plateau.json, `report_backbones.py`), with a rejudging of every quadratic
          run (expected: only combined seed 8100 changes).
          - Built by Code (7 November): `sessions/tasks/2026-11-07_takeoff_edits.md` (19 before/after edits, with
            Thomas) and `src/test/test_plateau_takeoff.py` (11 tests).
            - The line is the run's own Chebyshev of degree 10 on the held-out half, the same matrices as
              median_held_out. The trainer now logs it as "Take-off line" and writes takeoff_line / took_off in
              plateau.json. Older logs only have the selection-half value (11.94 to 11.99; 11.24 for the κ < 1e3 arm),
              which `report_backbones.py` uses for them.
            - Rejudging (81 quadratic runs, 23 linear): only combined 8100 changes, both copies, to not usable (no
              take-off). Seed 6000 at 1300 (D116) now shows both reasons. Every other quadratic median is above 100.
            - The head checked the trainer edit against the code: the line uses the same normalization as the held-out
              score.
            - Part 2, optional: a WARMUP variable in the launcher and `backbone_loss.sbatch`, default 0.1. Code
              recommends WARMUP=0.001 for a test without the warm-up: one epoch at lr 0, then the peak, with the same
              cosine. 0.0 would also change the end of the schedule (an absolute eta_min of 1e-5). DATA_DIR gains
              `_w<value>`.
            - Applied by Code at Thomas's request, this once (7 November evening), parts 1 and 2. 47 of 47 tests pass.
              The rejudging on the real files is unchanged.
        - **The no-warm-up test (Thomas, 7 November).** Launched on 7 November in the evening, at commit 7e3e09f (the
          take-off condition, WARMUP, and the step 1 records): jobs 1095029 to 1095038, seeds 8000 to 8900 in order,
          `--time=12:00:00`. No `git pull` on the cluster until all 10 finish.
          - Runs: log input alone, exact, log_ratio_exp, 1300 epochs, WARMUP=0.001, seeds 8000 to 8900. They are paired
            with `q1300_inlog` (2026-11-06 for 8000 to 8300, 2026-11-07 for 8400 to 8900). The launch must set
            STATE_NORM=exact and BACKBONE_LOSS explicitly.
          - Hypotheses: `phase1_logm/results/step1_warmup.md`.
            - Head: most seeds take off sooner, and fewer runs spend 30 or more epochs in the low stage (today 10 of
              20). Quality stays within the seed spread. Early collapses are the possible cost.
            - Code: sooner on at least 8 of 10 seeds (a sign test needs 9 for p < 0.05); median take-off below 25
              epochs, against 43.5; at most 2 of 10 with 30 or more low-stage epochs, against 5; more early collapses on
              6 of 10 or more.
          - It cannot test the 1-in-20 trap rate.
          - **Result (8 November, `job_summary/2026-11-08/q1300_inlog_w0001/`; head's quick check `warmup_pairs.py`,
            scratch). Without the warm-up, take-off is much sooner, but the full learning rate wrecked 2 runs of 10.**
            - 9 of 10 COMPLETED; 1095034 (seed 8500) FAILED, presumably through the final `--check`.
            - Take-off (first epoch from which 10 consecutive held-out scores are above 12): sooner on all 9 seeds that
              took off. Without the warm-up 5, 45, 13, 8, 1, 17, 3, 9 and 12 (seeds 8000 to 8400 and 8600 to 8900);
              with it 72, 90, 19, 31, 11, 314, 16, 27 and 80. Median 9 against 31 on the same 9 seeds.
              - Correction (Records, 8 November): the head's scratch window was one epoch short (the epoch and the next
                9, instead of the next 10). Code's `takeoff_summary.py` applies the definition literally and is the
                reference. The only seed that changes is 8800 with the warm-up: 56 instead of 27. With Code's tool the
                twins' median is 43.5 over the 10 and 56 over the 9 paired seeds. The no-warm-up arm, recomputed with
                Code's tool, is pending.
            - Runs with 30 or more epochs in the low stage: 2 of 10 against 5. Collapses before take-off: 1 per run,
              against 1 to 147.
            - Seed 8500 never trained. During epoch 1 every training matrix goes negative, the objective loss is
              clamped to 0 and L_reg sits at 3269017.75 = exp(15), the guard at residual 2. The held-out score is
              exactly -804.1 from epoch 1 to 1299. NOT usable.
            - Seed 8300 took off at epoch 8 (45.8 at epoch 20), fell at epoch 22 to exactly its untrained value
              (-778.7, mean residual about 2), stayed there until epoch 187, then climbed slowly to 147.
              - It is usable by the rule but an order of magnitude below the others. So the take-off line (about 12)
                does not catch a run damaged this way.
            - The other 8 seeds: plateau medians 1317 to 2032 against their twins' 989 to 1917. 4 up, 4 down, median
              about the same.
            - Head's reading, to be verified by Code. Under the max normalization, a residual of exactly 2 (the largest
              |P(x)x| negative) is locally constant, so every gradient vanishes there. Only AdamW's decoupled weight
              decay still moves the weights, which may be how 8300 got out. This is Phase 0's flat-cap lesson, reached
              through the residual's saturation.
            - So the head's timing hypothesis holds. Code's prediction of more early collapses is refuted as a count
              but borne out as damage: 2 runs wrecked.
            - Neither schedule is reliable. The warm-up gives a slow take-off and about 1 stuck run in 20; no warm-up
              gives a fast take-off and 2 wrecked runs in 10.
            - Candidates, not decided: a short warm-up (about 20 epochs), a cap on the step size, or a guard without
              the flat region. 8300 crashed at epoch 22, after taking off at full lr, so a short ramp alone may not be
              enough.
            - Asked of Code: paired_eval, take-off with its own definition, verification of the mechanism, and a view
              on the next step.
            - **Code's interim findings (8 November). The flat states are a common failure under both schedules; the
              warm-up is not the root cause.**
              - Seed 8500's plateau model has a residual of exactly 2 on all 1280 test matrices, with the largest
                |P(x)x| negative on every one. Its hidden units are not dead (4 to 10 of 11 per step).
              - The gradient is rounding noise, not exactly zero: L_reg's gradient norm is 1e-3 to 1e-2 at a value of
                3.3e6, and L_obj's is 0. Adam turns that noise into full-size steps in random directions, on top of
                weight decay. The weight norm fell from about 7.9 to 4.88, close to what decay alone predicts (4.1).
              - Seed 8300's exit was abrupt. At epoch 188 every matrix flipped at once from residual exactly 2 to
                exactly 1, a second flat state (score 0, L_reg 1). It stayed there until epoch 252, then climbed. So it
                was a shared quantity crossing zero under the random walk, not learning.
              - The warm-up-0.1 runs enter the same states. Alone 8600 spent 146 epochs at residual 2 and 95 at
                residual 1, which is why it took off at 314. Alone 8800 spent 27 epochs at 2 (epochs 67 to 93).
                Several others spent 1 to 9 epochs there. The -914 "collapses" in the start-up traces were these
                states.
              - The plateau boundary: the logged lr has 6 decimals, so with WARMUP=0.001 the check starts the cool-down
                at 1035 instead of the trainer's 1034, on all 10 runs. This changes the median epoch (8000: 1229 against
                1266). The earlier "0 DISAGREES" was vacuous for job_summary copies: read_run looks for plateau.json,
                but the copies are named <name>_plateau.json.
              - The head's copy commands wrote index.txt as "seed path". The evaluation tools then silently fell back
                to rms and scored the models at about 0. The head rewrote the index in the standard format (backup kept)
                and Code is rerunning Parts C, D and F.
              - Next from Code: the write-up with (a) to (d). (d) is now centred on removing the flat states, rather
                than on the schedule. Then one batch of edits: load_models fails loudly; the plateau boundary is read
                exactly; copies are compared with their plateau.json. Then a recheck of all runs against their
                plateau.json.
            - Code's batch, `sessions/tasks/2026-11-08_report_fixes.md`, has 3 files and 6 edits, plus the new test
              `test_report_cooldown.py`. It is with Thomas, reviewed by the head.
              - The cool-down start is read from the trainer's "Plateau:" line, and the trainer prints lr as %.6e.
              - Copies are compared with their <name>_plateau.json. With the fix, all 61 copies agree on the verdict
                and the median epoch.
              - load_models stops on a model missing from index.txt.
              - The boundary was off by one epoch on all 61 copied runs, under both schedules. That moved the reported
                median epoch (held-out within about 0.2%) but changed no verdict, and never the models.
        - Worklist labels: the no-warm-up test is D146 (formerly T87); the flat states are F35, confirmed.
        - **Decision (Thomas, 8 November; worklist D147): no redesign of step 1's loss. Step 1's tests were there to prepare step 2,
          so we move to step 2 and work on the logarithm's loss.**
          - Code finishes `step1_warmup.md` with what was measured. Instead of a step 1 fix, it checks whether step 2's
            loss can reach a flat state.
          - Head's reading of the step 2 draft: it cannot. There is no max normalization (e_rec is a sum of squares)
            and no L_reg guard.
          - The draft (section 5) now records the take-off condition as decided (line s_11) and keeps WARMUP=0.1.
          - Step 2's code waits on Thomas confirming section 9 of the draft.
        - **Code's write-up of the no-warm-up test (8 November, `step1_warmup.md`, "Results (8 November)" and "Next
          step"; tool `warmup_eval.py`).** It was written before the scope-down reached Code.
          - Take-off, by Code's tool: sooner on 9 of 10 seeds (p = 0.02), median 12.5 epochs against 43.5. No run spends
            30 or more epochs in the low stage (against 5).
          - The 8 normal seeds:
            - Part D 2.18 to 2.60%, against their twins' 2.13 to 3.42%; mean score up on 4 seeds and down on 4;
            - edge failures at mapped κ = 1e6: 216 matrices in total, against 206;
            - Part C 4.8 to 11.7 times 5 x 3, against 4.1 to 10.3.
          - Seed 8300: 26.8% failures, mean score 148. Seed 8500: 100% failures.
          - Code's "more early collapses" prediction is refuted; the cost came as two wrecks.
          - The mechanism is confirmed and sharpened. In 8500, P(x)x is negative at every eigenvalue and falls to about
            1e-86 of the top at the smallest: a spike at λmax.
            - The range of the states across eigenvalues per step is 3.9, 4.1, 4.4, 5.0, 6.3, 8.9, 14, 24, 45 and 86
              decades: a factor of about 1.6 to 1.9 per step from step 6, close to pure squaring. The five healthy
              models checked stay below 7.5. These are the final model's states; the path into them during training
              was not measured.
            - With τ = 12 the hinge would act at steps 7 and 8. From step 9 the range is past float32's (about 38
              decades), so it is flat there. And X keeps a gradient at the few largest eigenvalues, not only at λmax.
            - So everything below the top underflows: the residual is exactly 2, L_obj is clamped and the guard sits
              at its cap.
            - In 8300, the flip at epoch 188 into residual exactly 1 is the same spike, now positive.
            - 21 of 91 quadratic logs show these states. Alone 8600 entered at lr 2.7e-5, during the warm-up.
          - The stuck seed is a separate trap: residual 0.975, L_obj active, gradient about 50 with aligned terms, and a
            non-degenerate polynomial.
          - Code's view on fixes:
            - Fixes on the final residual cannot reach the state, because everything below the top has underflowed. A
              negativity penalty is constant there. A signed normalization gives exactly 1. An unnormalized guard
              brings back the scale.
            - What reaches it is a hinge on the states' range per step, max(0, R_t − τ)² with τ about 12, whose gradient
              is still representable at steps 5 to 8.
            - The degeneration is a property of the recurrence in float32, so step 2 can inherit it (X about 0 except
              at λmax) even though it does not inherit the residual saturation.
          - Head's resolution, within Thomas's direction (no step 1 runs):
            - the step 2 trainer logs the range per step and the number of matrices above τ = 12;
            - it carries the hinge as an option, off by default, switched on only if the first runs show the
              degeneration;
            - this is item 7 of the draft's section 9.
          - Code's report-fixes batch has 7 edits (not 6). Compared on 114 runs, it changes no verdict, so "only combined
            8100 changes" still holds.
          - Applied by Thomas on 8 November and verified by Code (now session -41): 51 of 51 tests pass;
            report_backbones on job_summary gives 61 "plateau.json agrees", 0 DISAGREES and the same 9 runs not usable.
            The tests must run in the autospec environment, since conda base has no torch. No edit is unapplied.
        - **Oleg's reply (Slack, 9 November) to Thomas's step 1 message.**
          - The starting point for the log objective (log input, exact rescaling, penalty 0.3 against the 1024-term
            series) looks good. The condition: every scaling used in training must also be possible at inference, when
            the spectrum is unknown and only the state matrices are seen.
          - The reference: keep the 1024-term series for the logarithm (draft section 9 item 2, settled). Later, more
            steps may be needed (for example 20 steps against 2048 terms).
          - "Training needs to cover the spectral structures encountered at test time" (on the stretched spectra).
          - He asked for clarification on one point (his 3).
          - Head's check of the inference condition:
            - exact divides each block by its rms over the eigenvalues, which is ||X||_F / √n of the state matrix, so it
              is available at inference, and `apply_quadratic_dense` exists;
            - A's scaling is the randomized norm estimate (decision 3);
            - step 1's max normalization of P(x)x needed the eigenvalues, and step 2 drops it;
            - the open part is the network's input: true extreme eigenvalues in training, but only the probe's estimates
              at inference (the embedding stage).
          - Thomas's reply, sent 9 November:
            - (e): the first log-objective runs keep the current training spectra; extending them to high κ at every
              size is the next step if training goes well;
            - point 3, read as the reliability item: the low stage, the stuck run and the take-off rule;
            - the scalings at inference, ending with "Do you think that will be enough?".
        - **Step 2 design confirmed (Thomas, 9 November; the draft's section 9, renamed to
          `phase1_logm/DESIGN_STEP2.md`).**
          - Penalty 0.3 from the start; reference s_1024 (Oleg).
          - Collapse line: more than 1% of the held-out matrices worse than s_11, checked at each plateau epoch.
          - Loss log r + 0.3 max(0, log r)²; a new trainer file.
          - Quadratic seeds 8000 to 8300 and linear seeds 6000 and 7000. The linear arm checks the pipeline (known
            optimum, Chebyshev 11) and gives the cost-matched comparison.
          - The range is logged, with the hinge off.
          - Code is building it. Records updates the deck for 10 November with step 1 only; step 2 is mentioned to
            Michael only if it succeeds (Thomas decides tonight).
          - Records (session d6), 9 November: worklist v36 and deck v91.
            - Oleg's reply is D149, the message D148; Q22 is the network's input at inference.
            - The deck has new slides 20 to 22 (the stuck run, the warm-up test, the flat states), and slide 16's
              robustness table is updated. Step 2 is removed.
            - T77 is in the deck: slide 23 (the step in block form) and slide 24 (Code's coefficient table, a
              raw-input exact model).
            - Which coefficients could go beyond the 12 redundant by construction is unanswered: zeroing any one
              collapses a model, so only retraining with fewer coefficients would tell.
            - Deck v92 (Thomas's request, applying the 3 November comments) replaces slides 20 to 22 with two slides.
              - Slide 20, "Training start-up": a figure `phase1_logm/results/step1_startup.png` (tool
                `plot_startup.py`), with and without the warm-up, and a table (did not train 1 and 1; fell back 0 and 1;
                median take-off 39.5 and 12.5; median final score 1528 and 1579).
              - Slide 21, "Where the loss is flat".
              - The block form, coefficients and questions are now slides 22 to 24.
        - **Step 2 built (Code, 9 November).**
          - New files: `src/utils/logm_loss.py`, `src/train_logm_step2.py`, `src/scripts/train_logm_step2.sh`,
            `phase1_logm/slurm/step2.sbatch`, `src/test/test_logm_loss.py` (14 tests), and the tools
            `phase1_logm/tools/step2/floor_and_spread.py` and `range_margin.py`.
          - Batch for Thomas: `sessions/tasks/2026-11-09_step2_edits.md`, 12 edits.
            - `plateau.py`: judge(..., collapsed=None).
            - `report_backbones.py`: reads step 2 logs, with the take-off line s_11.
            - `logm_utils.apply_quadratic_dense(..., return_scale=True)` returns l1, so the true X can be formed at
              inference, which is Oleg's condition.
            - `logm_model.py` needs no edit.
          - Measurements (`phase1_logm/results/step2_floor_and_spread.md`):
            - δ_f = 2^-20; the floor replaces s_1024 below κ of about 30;
            - log10 r spans about 10 decades across spectra, so the log form is kept;
            - at start-up the penalty is about 7 times the log r term.
          - Range margin: with the 10% quantile of |q_t|, healthy models reach at most 5.9 decades and seed 8500 reaches
            254, so τ = 12 has a 6-decade margin. The minimum-based range reaches 10.6 on healthy models. DESIGN_STEP2
            section 5 is corrected.
          - Hypotheses and commands: `phase1_logm/results/step2_first_runs.md`.
            - References on the held-out half, in digits over s_1024: s_11 about -1.8 (the take-off line), Chebyshev 11
              about -0.65, Chebyshev 36 about +0.89.
            - Linear within 0.1 digits of Chebyshev 11.
            - Quadratic above 0 and more than 1 digit above linear.
            - Failures concentrated below κ = 1e3.
            - No degeneration in the plateau.
            - Reviewed by the head.
          - Commit 11f95d2 (9 November) has the new files but not the batch. Thomas then applied the batch; Code verified
            it (65 of 65 tests, report_backbones output byte-identical). The batch's 3 files still need a commit before
            the launch.
          - Launch plan (head): the 6 full runs directly, with their first epochs as the smoke test, since they cannot
            finish before the 10 November meeting.
          - First launch (jobs 1097882 to 1097887, at 11f95d2) cancelled. The cluster lacked the batch, so judge(...,
            collapsed=) would have crashed every run at the end. Seed 8000 was healthy at epoch 73:
            - held-out -0.28 to -0.88 digits over s_1024 (Chebyshev 11: -0.63);
            - worse than s_11 on 0 or 1 of 640;
            - states' range at most 3.3 decades.
          - Batch committed as dba2d71. Launched again on 9 November: jobs 1097972 to 1097975 (quadratic, seeds 8000 to
            8300) and 1097976 and 1097977 (linear, seeds 6000 and 7000), `--time=24:00:00`. The checkpoint folder was
            cleared first. No `git pull` on the cluster until all 6 finish.
          - About 11 s per epoch: the quadratic jobs took 3 h 44 to 4 h 02.
          - **Quadratic result (10 November, `job_summary/2026-11-10/s2_first/`; head's quick read, scratch
            `step2_quick.py`; Code's evaluation requested).**
            - 4 of 4 usable, all took off, 0 collapses.
            - Plateau medians, in digits over s_1024 (−mean log10 of the ratio of squared errors): 1.92, 2.09, 2.17 and
              2.00 for seeds 8000 to 8300. References on 8000's held-out half: s_11 −1.87, Chebyshev 11 −0.67,
              Chebyshev 36 +0.88. So, geometric mean of the Frobenius error:
              - about 10 times smaller than the 1024-term series;
              - about 20 times smaller than Chebyshev 11;
              - about 90 times smaller than the 11-term series of the same cost.
            - Worse than s_1024 on 8 to 13 of 640 held-out matrices (1.3 to 2.0%); worse than s_11 on none. On the
              training batches, about 7.5% worse than s_1024 (small sizes, presumably small κ).
            - Take-off at epochs 8, 14, 5 and 5 (10 consecutive held-out values above s_11), never below the line
              again.
            - Much of the gain comes in the cool-down: held-out at epoch 600 was 0.88, 0.61, 0.49 and 1.13.
            - States' range (10% quantile) in the plateau at most 2.3 to 3.6 decades, none above τ = 12. Above 12 only
              transiently: 8000 at epoch 116; 8100 on 13 epochs from epoch 1; 8200 at epoch 45; 8300 on 6 epochs up
              to 33.
            - Hypotheses (`step2_first_runs.md`): 1 holds; 3 holds as far as testable without the linear arm (above 0
              and above Chebyshev 36, failures far below half); 5 holds. Hypothesis 2 and "more than 1 digit above
              linear" wait for the linear runs, and hypothesis 4 (failures below κ = 1e3) waits for Code.
            - Asked of Code, in order:
              1. by κ band, against s_1024, s_11 and Chebyshev 11 and 36 (Oleg: by band, not a plain mean);
              2. Part D failures;
              3. a dense check of Oleg's inference condition (`apply_quadratic_dense` with return_scale against
                 logm);
              4. the edge and the dense grid.
            - **Code's evaluation (10 November; `step2_first_runs.md`, "Results (10 November)"; tables
              `job_summary/2026-11-10/step2_{kappa_bands,dense_check,edge_grid}.md`; tools `kappa_bands.py`,
              `dense_check.py`, `edge_grid.py` in `phase1_logm/tools/step2/`).** Hypotheses 1, 3 (apart from the
              linear comparison), 4 and 5 hold.
              - On 10,240 fresh dimension-1000 spectra: mean 1.93 to 2.16 digits over s_1024 (Chebyshev 36 0.89,
                Chebyshev 11 −0.65).
              - Worse than s_1024: 1.7 to 1.9% at dimension 1000 (Chebyshev 36 1.0%), every failure below κ = 1e3.
                On the training sizes 7.1 to 7.9% (16 to 18% at size 100, 0.05 to 0.15% at 2000). Worse than s_11:
                1 matrix in 10,240 (κ below 5, the same for all seeds).
              - Mean digits by band (Chebyshev 36):
                - below 1e2: −4.6 to −4.1 (−0.25), worse than s_1024 on 100%;
                - 1e2 to 3e2: 0.1 to 0.5 (0.90), worse on 28 to 39%;
                - 3e2 to 1e3: 2.3 to 2.6 (1.25);
                - 1e3 to 1e4: 2.2 to 2.6 (1.03);
                - 1e4 to 3e4: 1.8 to 2.0 (0.69);
                - 3e4 to 1e5: 1.5 to 1.8 (0.53).
                So the models are above Chebyshev 36 from κ = 3e2, below it under 3e2: step 1's small-κ weakness
                again.
              - Chebyshev-equivalent degree (medians): 18 to 21 below 1e2, rising to 84 to 98 from 3e4 to 1e5 and 89
                to 108 above. That is lower than step 1's inverse models at large κ (128 to 194 above 1e4). Not
                directly comparable; an open question.
              - **Dense check (Oleg's condition), 14 matrices of size 1000.** log A = q1 exp(l1) + log(2 est) I from
                `apply_quadratic_dense(exact, return_scale=True)`, with true extremes as input (Q22).
                - It equals the eigenvalue route to 0.001 digits; float32 equals float64.
                - Relative Frobenius error against scipy `logm`: about 1e-4 below κ = 1e3, 0.1 to 0.7% from 1e3 to
                  1e4, 1.4 to 1.9% from 1e4 to 3e4, 2.3 to 5.4% from 3e4 to 1.1e5.
              - Edge, mean digits:
                - mapped 3e5: 1.17 to 1.30 (Chebyshev 36 0.35);
                - mapped 1e6: 0.44 to 1.02, worse than s_11 on 8, 8, 0 and 12 of 640 (seed 8200 clean). No
                  non-finite values.
              - Grid:
                - on the interval, the worst point is always an eigenvalue;
                - below λmin/2, the error is 1.5 to 4 times larger, still below Chebyshev 36's;
                - above λmax (to 1.25 λmax), 8200 and 8300 stay within 0.1 to 12 times, 8100 reaches 660, and 8000
                  reaches 50 to 1e10 (Chebyshev 36: 1e11 to 1e13). Relevant to Q22: a probe that underestimates
                  λmax would break seed 8000.
            - **Linear result (10 November, jobs 1097976 and 1097977, same folder):**
              - 2 of 2 usable, 0 collapses.
              - Plateau medians −0.311 and −0.293 digits over s_1024 (Chebyshev 11 −0.70 on 6000's held-out half).
              - Worse than s_1024 on 348 and 335 of 640; worse than s_11 on none.
              - Hypothesis 2 is refuted in the favourable direction: the arm is 0.4 digits above Chebyshev 11.
                Head's reading, sent to Code to check: the loss is a sum of squares over the eigenvalues, so the
                optimum at a degree is a weighted least-squares fit, not Chebyshev interpolation (step 1's optimum
                for the max residual). Code asked for the linear models by band and the least-squares optimum.
              - The quadratic arm is 2.2 to 2.5 digits above the linear arm, so "more than 1 digit" holds.
            - **ISS-NS baseline, part A (Code, `step2_baselines.md`; tool `iss_ns.py`; tables
              `job_summary/2026-11-10/step2_iss_ns.md`).**
              - Search: 288,937 root sequences; configuration selected on 6,656 separate spectra.
              - At 10 products ISS is below the models (by 1.5 to 6 digits) and below Chebyshev 11 in every band.
                The head's hypothesis holds.
              - **The learned 10-product recurrence is worth about 50 products of ISS-NS:**
                - 45 to 55 from κ = 1e2 up;
                - 30 to 35 below 1e2.
                - Same in float32 and float64, and for both variants (one configuration, or per matrix from λmin and
                  λmax; the second saves at most 5 products).
              - s_1024 costs 62 products by Paterson-Stockmeyer, so the loss's reference is itself a member of the
                family.
              - **ISS-NS is the more robust method from 45 products:** 0 of 20,480 matrices worse than s_1024 (meets
                Oleg's 0.1%), and at the float32 floor below κ = 1e2, where the models are 4 to 5 digits short.
              - Caveat: the per-step coefficients of Newton-Schulz are not tuned from λmin (Polar Express), so 50 is
                for the classical method, not the best one given the spectrum.
              - Code's predictions of products needed were too high above κ = 1e3 (refuted: 50, not 60 to 160).
              - Part B (timing), n = 2000 on the laptop, error against logm in brackets:
                - GPU float32: learned 0.137 s (8.1e-3) against ISS-NS 50 at 0.313 s (7.1e-3) and torch eigh at
                  0.427 s (1.1e-4);
                - CPU float64: learned 1.8 s, ISS-NS 50 5.79 s, numpy eigh 3.3 s, logm 12.9 s.
                - The learned recurrence is slower at n = 500 (overheads) and about equal at 1000. n = 4000 running.
            - **Deck v122 (Records, 10 November; Thomas's request; brief `sessions/tasks/2026-11-10_step2_slides.md`).**
              - Slide 23, "Step 2: learning the logarithm", headline "AutoSpec needs 5 times fewer products: 10 learned
                match 50 classical".
              - Slide 24, the next steps (a plan).
              - The questions move to slide 25, with Q22 added.
              - Pending: the linear row by band (the head flagged it as a mean among medians), and the timing at
                n = 4000.
            - **Code's final numbers (10 November night; `step2_first_runs.md`, "The linear arm, and the true optimum
              of each degree"; `step2_baselines.md` part B; `job_summary/2026-11-10/step2_timing.md`).**
              - The head's reading is confirmed: under the sum-of-squares loss, the optimum of degree d is the discrete
                least-squares fit at the eigenvalues (LS d).
              - Dimension 1000, mean / median digits over s_1024:
                - LS 11 −0.21 / 0.02; linear −0.26 / −0.02 and −0.24 / 0.00;
                - LS 36 1.29 / 1.26 (worse than s_1024 on 0.7%); quadratic 1.93 to 2.16 / 2.01 to 2.23.
              - **The pipeline check passes:** the linear arm is within 0.02 to 0.08 digits of LS 11 in every band from
                κ = 1e2 up, and 0.5 to 0.75 short below.
              - Quadratic against LS 36 (needs the whole spectrum): above by 0.4 to 1.2 digits from κ = 3e2 up; below
                by 0.75 to 1.1 from 1e2 to 3e2, and by about 4 below 1e2.
              - Quadratic minus linear: 2.2 to 2.4 digits overall. Largest at moderate κ (3.4 to 3.7 from 3e2 to 1e3),
                smallest at large κ (1.35 to 1.6), so hypothesis 3's "most at large κ" is refuted.
              - Chebyshev-equivalent degrees overstate the degree under this loss: the degree-11 linear arm reads as 16
                to 27.
              - **Timing** (laptop; seed 8200 including the network and scaling, against ISS-NS at 50 products):
                - 2.2 to 4.7 times faster on CPU from n = 1000;
                - 2.3 to 3.3 times faster on GPU float32 from n = 2000;
                - about equal at n = 1000 on GPU, 3 times slower at 500 (per-step overhead);
                - logm is 6 to 9 times slower on CPU;
                - eigh is beaten on time only on GPU float32 from n = 2000, at far lower accuracy.
                - At n = 4000 the only matrix has κ = 1.9e5.
              - Forwarded to Records for slide 23. The head proposed adding the LS 36 row and a one-line timing
                summary.
              - **Deck v124 (Records):**
                - slide 23's linear row is now the median on 10,240 matrices;
                - "Best polynomial of degree 36 (least squares)" replaces Chebyshev 36, which moves to the notes;
                - a one-line wall-time summary, and the full timing table in the notes;
                - slide 24, item 6 adds the per-step overhead.
                Checked by Records against the tables.
              - **Deck v125 and v126 (Records, Thomas's request):** a new slide 24, "Step 2: speed", with headline
                "Faster than the classical method at every size on CPU and from n = 2000 on GPU; for full accuracy,
                eigh". It has GPU float32 and CPU float64 tables. The plan is now slide 25 and the questions slide 26.
                Slide 23's wall-time line was aligned with it in v126.
            - Queued after those (Thomas, 10 November; results to `phase1_logm/results/step2_baselines.md`):
              - A. T62, decision 5's baseline: inverse scaling and squaring with coupled Newton-Schulz square roots
                and a truncated series, products only. Evaluated at the eigenvalues, by κ band, at budgets of 10 to 80
                products. The configuration is chosen on a selection set, in two variants: one for all matrices, or
                one per matrix from λmin and λmax (the network's information).
              - B. Timing against `logm` (scipy) and the eigh route, CPU and GPU, n = 500 to 4000, each with its
                accuracy. `logm` stays the error reference, framed as cost at a given accuracy.
        - **Code's Parts D, C and F on the 12 new runs (7 November; `step1_log_input_neu03.md`, "Replication on
          seeds 8400 to 8900"; tables `job_summary/2026-11-07/paired_eval_n7.md`, tool `paired_eval.py`): the
          penalty's clean edge does not replicate.**
          - Edge, residual of at least 1 per 640 at mapped κ = 1e6, seeds 8400 to 8900: combined 0, 32, 2, 51, 0 and
            11; alone 0, 51, 36, 24, 36 and 0. At mapped 3e5: combined only 8700 (11); alone 8700 (6) and 8800 (5).
            Natural spectra: at most 2 per set.
          - Over the 9 pairs that learned (with seeds 8000, 8200, 8300): combined fails at the edge on 4 of 9 seeds
            (96 matrices), alone on 7 of 9 (319). The penalty reduces the edge failures on average but does not
            remove them, and seed 8700 is worse with it (51 against 24). Code withdrew the 6 November reading.
          - Part D, dimension 1000, worse than the floored series: combined 2.11 to 2.30%, alone 2.13 to 3.42%,
            lower with the penalty on 5 of 6. From κ = 1e2 to 3e2: 52 to 62% against 53 to 100%. All failures below
            1e3 (100% below 1e2), except one matrix of combined 8700 from 3e4 to 1e5. Training sizes: 8.4 to 9.4%
            against 8.9 to 14.1%.
          - Large κ (3e4 to 1e5), combined against alone: -10, -9, +23 (8600, the weak alone run), -15, -8 and -13%.
            Overall mean lower on 5 of 6. Part C at mapped 1e6 (times 5 x 3): combined 9.0, 4.7, 2.4, 4.3, 8.6 and
            5.9; alone 9.5, 3.3, 4.1, 9.6, 8.4 and 10.3.
          - The 8100 rerun evaluates as the stuck model again.
          - **Reading (Code and head; worklist D144): over 9 seeds that learned, w = 0.3 with the log input gives slightly fewer
            failures (about 2.2 against 2.4%), costs about 10% at large κ, and cuts the edge failures by half to two
            thirds without removing them. Not a clear improvement.** The edge stays an open limitation of the log
            input (candidates: training spectra at high κ for every size, an input clamp).
          - Head's recommendations: for step 1, the log input alone stays the standard (D141 unchanged). For step 2,
            decision 4 requires a penalty, so w = 0.3 stays favoured as a modest gain, from the start (no
            `penalty_start`), with a take-off check in the trainer; the step 2 draft is updated accordingly.
          - **The revised Slack draft of 6 November (item 4, the summary, question 2) says the penalty removes the
            edge failures.** Thomas had not sent it (7 November). One merged message, covering everything since the
            message of 5 November with the corrected edge result and the take-off condition, was drafted for him on
            7 November (worklist T86).
    - **Step 2 design, revised draft** (head, 6 November): `phase1_logm/DESIGN_STEP2_draft_2026-11-06.md`, to
      replace `DESIGN_STEP2.md` once Thomas approves. Changes from the first draft:
      - the 1024-term series as the loss reference, floored at a measured float32 limit, with the 11-term
        series kept as the cost-matched line;
      - `exact` with the true scale (no `norm_last`);
      - the log input;
      - no structural term;
      - the penalty weight to confirm (0.3 favoured), possibly switched on after the start;
      - 1300 epochs.
      Two new points to confirm:
      - the collapse line against the 11-term series, since against the 1024-term series every step 1 model
        would count as collapsed;
      - whether the 1024-term series is the right loss reference for the logarithm, since no 10-product
        method produces it there (a question for Oleg).
      - **Seed 8100's start-up** (Code, new tool `startup_trace.py`):
        - every run of that seed passes through a stage scoring 4 to 8, with every matrix below the series;
        - the other runs leave it: combined 8000 by epoch 20, log input alone 8100 by about epoch 100,
          w = 0.3 alone 8100 by about epoch 100;
        - combined 8100 never does.
        - The penalty's gradient is not zero there (about 0.6), and both twins escaped. So one run cannot
          tell a penalty effect from chance.
        - Cheap test: the same configuration again on seed 8100 (GPU nondeterminism gives a new path), plus
          one or two new seeds.
      - **No earlier Phase 1 run sat this low and passed the rule** (68 quadratic logs). The lowest usable
        median before this one is 140.6. The only other run this low, seed 6000 at 1300 epochs (D116,
        median 9.67), failed through collapses. A take-off condition (plateau median above Chebyshev 10's
        about 12) would separate them cleanly.
    - **Step 2 starts on 6 November (Thomas).** Step 1's remaining runs go on alongside it.
  - Code applied batch 1 itself at Thomas's request (5 November, as relayed by Code). Code's small-κ edits
    (`--max_kappa`, HID_DIM, job script) are built and checked, and go to Thomas next. The hypotheses
    file is `phase1_logm/results/step1_small_kappa.md`.
  - Code's session -24 closed on 5 November. Its exact rerun's E and F, and the result files for A, C and
    D, did not reach the repository; they are listed in the task file.
- Code's rerun on the exact models (A, C and D reported to the head; E and F unfinished):
  - Part C at κ = 1e6: 4.7 to 8.2 times 5 x 3 on natural spectra, 3.9 to 8.2 on mapped ones. Seed 8000's
    mapped drop is gone (3.91, against 0.58 under rms).
  - Part D: below the 1024-term series 2.8 to 4.6% at dimension 1000 (rms 5.0 to 6.4%) and 13 to 18% on
    the training sizes (rms 19 to 21%), all below κ = 1e3. No residual above 1 in either set (rms 0 to 3).
  - Part E: the step 1 ties hold; with median coefficients the models keep 26 to 82% of their score (rms
    13 to 57%).
  - Part F (Code -4b, 5 November, scratch copy):
    - on the interval as at the eigenvalues (ratio 1.00 in every set);
    - below λmin, from κ = 1e5 to 1e6, 2794 to 6386 against 752 to 778 for 5 x 3.
    - Caveat: on mapped spectra from κ = 1e5, seed 8000 changes sign inside the interval on 1 to 5 of 640
      matrices, and below λmin on 15 to 28 (8300 on up to 4, 8200 on 1, 8100 on none; rms up to 115). So
      "no residual above 1" holds for Part D's natural sets only.
  - Part D at dimension 1000: 3.3, 2.8, 4.6 and 3.5% below the series floored at 2^-24. From κ = 1e2 to 1e3,
    26.5 to 44.2% (rms 48 to 59%). By size, 29 to 37% at size 100, down to 0.2 to 0.4% at 2000.
  - Code was restarted as session -4b. On 5 November it was asked to bring the rerun into the repository
    with Part D on the penalty models, then to prepare the small-κ task.
- Code's label edit to `phase1_logm/tools/report_backbones.py`, lines 95 to 97 (the loss in the run's label), is
  applied. The take-off batch (`sessions/tasks/2026-11-07_takeoff_edits.md`, parts 1 and 2) was applied by Code at
  Thomas's request on 7 November. No edit is unapplied.

## Meeting of 10 November (Oleg, Shenghao, Michael until he left early)

The recording was lost. Thomas's spoken recap: `../autospec_dev/Docs/Meeting transcript - 2026-11-10.md`, with
Michael's deck instructions at its end. The step 1 changes were not presented, and the questions slide was not reached.

1. **Michael's talk next week** (AutoSpec, PRISM and the initiative). He wants a deck of about 12 slides, by Friday 13
   November at noon: about 3 on motivation and 3 on the framework (both from the AutoSpec deck), 3 on how PRISM fits
   in, and 3 on empirical results. High level. Thomas's work goes into the results: Phase 0, step 1, and step 2's first
   results if they are confirmed. Source decks: `C:\Users\thoma\Downloads\AutoSpec Slides 15min.pdf` and
   `main_20mins_version.pdf`. Brief: `sessions/tasks/2026-11-10_records_meeting_and_talk.md`.
2. **Oleg: the objective is uniformity over condition numbers.**
   - With the log objective, beat the 1024-term series in every κ band, with fewer than 0.1% of matrices worse than
     it. A method strong only at large κ is not enough.
   - He wants the results checked before building on them.
   - Runs that fail to train matter less than this uniformity.
   - Small κ (below about 500) is worth studying, because it shows what the method lacks.
   - Next: the loss (the penalty term), then other spectra and training without the true spectrum.
3. **Oleg: compare at fixed accuracy.** Count the products (and time) each method needs to reach a given accuracy,
   rather than comparing accuracy at 10 products. Due today: `sessions/tasks/2026-11-10_fixed_accuracy.md`.
4. **Speed slide.** Oleg took the error under each time for an error on the time. A second table, with accuracy as
   the target and the error in its own column, goes with item 3.
   - He also asked whether the matrices were real or built. They were built: A = Q diag(λ) Q^T, with λ from our
     generator (κ 1e3 to 1e4) and Q random orthogonal (`time_logm.py`).
   - Real SPD matrices (n ≤ 4000, for example from SuiteSparse) are part 3 of the fixed-accuracy task, after the
     tables due today.
5. **Fixed accuracy, part 1 (Code, `phase1_logm/results/step2_fixed_accuracy.md`, tool `fixed_accuracy.py`): the "5
   times fewer products" holds only against the spectrum-agnostic methods.** Relative Frobenius error of log A, for
   the median matrix per band, dimension 1000. The learned models' own error at 10 products: 2.4e-4, 3.3e-4 and 7.6e-4
   below κ = 1e3, then 5.4e-3, 1.8e-2 and 3.2e-2 up to 1e5.
   - Products needed to reach that error, by band (below 1e2 to 3e4 to 1e5):
     - ISS-NS 35, 45, 50, 50, 50, 50;
     - Chebyshev on the exact interval, by Paterson-Stockmeyer, 7, 10, 14, 16, 16, 18;
     - least squares (oracle) 8, 10, 12, 14, 14, 14;
     - the series 40 to 300.
   - So against Chebyshev with the network's own information (Phase 0 lesson), the learned recurrence is 1.2 to 2 times
     cheaper from κ = 3e2 up, level from 1e2 to 3e2, and more expensive below 1e2.
   - The head checked it by another route: the earlier Chebyshev-equivalent degrees, put through the
     Paterson-Stockmeyer count (about 2√d), give the same products.
   - The learned models reach no target of 1e-4 or tighter in any band. All but 0.1% of matrices reach only 1e-1. The
     classical methods reach 1e-5 (ISS-NS with 45 to 100 products, Chebyshev with 9 to 55).
   - Caveat: Chebyshev was computed in float64. Whether a float32 Paterson-Stockmeyer evaluation at degree 100 or more
     holds is being measured by Code, with Chebyshev's wall time in the part 2 table.
   - Consequence: slide 23's headline ("5 times fewer products") needs qualifying, in the weekly deck (a dated
     correction) and in Michael's talk deck (held). Thomas decides the wording.
   - Part 2, time to reach the learned accuracy (`job_summary/2026-11-10/step2_time_fixed_accuracy.md`, tool
     `time_fixed_accuracy.py`, written 17:16; not yet in the results file).
     - Chebyshev with true extremes, by Paterson-Stockmeyer, is faster than the learned recurrence on GPU float32 at
       every n: 10.5 against 18.4 ms at n = 500, 23 against 217 ms at 1000, 117 against 404 ms at 2000, and 0.96
       against 1.01 s at 4000.
     - On CPU float64 the two are about level up to n = 2000; the learned one is faster at 4000.
     - Caveat: the learned GPU times disagree with `time_logm.py`'s earlier run on the same matrices (0.217 against
       0.042 s at n = 1000, 0.404 against 0.137 s at n = 2000), while ISS-NS agrees. The new Code session is asked to
       find the cause and rerun before part 2 is reported.
     - Either way, "2 to 3 times faster" holds against ISS-NS only. Records holds the speed claims too.
   - **Resolved (Code `-1f`, `step2_fixed_accuracy.md`): the GPU inconsistency was a timing artifact.** Any GPU case
     timed right after scipy's logm runs 4 to 13 times slower, likely MKL threads spinning or the GPU clocking down.
     Rerun with the GPU cases on their own, the learned times reproduce the first run (25, 34, 136 and 719 ms at
     n = 500 to 4000). CPU rows were unaffected.
   - **After the rerun, time to reach the learned accuracy:**
     - GPU float32: Chebyshev with true extremes is faster at n = 500, 1000 and 2000 (1.6, 1.25 and 1.05 times); the
       learned recurrence is 1.4 times faster at n = 4000 (κ = 1.9e5). ISS-NS is the fastest at n = 500.
     - CPU float64: Chebyshev is faster at n = 500 and 1000 (1.4 and 1.1 times), level at 2000, and the learned one is
       1.8 times faster at 4000.
     - Against ISS-NS the learned recurrence is 2 to 4 times faster from n = 1000 (GPU from 2000).
   - **Float32 Chebyshev holds** (Paterson-Stockmeyer in the Chebyshev basis, n = 1000, 14 matrices). Float32 needs
     the same products as float64 for the learned accuracy and for 1e-3, and at most 1 more for 1e-4. So "1.2 to 2
     times fewer products than Chebyshev, from κ = 3e2" stands.
   - **Net reading.**
     - The 10 learned products replace 35 to 55 of ISS-NS and 40 to 400 of the series.
     - Against Chebyshev with the same spectral information, the advantage is 1.2 to 2 times in products from
       κ = 3e2, and none in wall time up to n = 2000, because a learned step costs more than a plain product.
     - The models stop at about 1e-3 (small κ) to a few percent (large κ); the classical methods reach 1e-5.
   - Part 3 (real matrices) is next with Code.
   - **Weekly deck v135 (Records):**
     - new slide 24b, "Step 2: time to reach the same accuracy", whose headline says Chebyshev with true extremes is
       as fast as the learned recurrence up to n = 2000;
     - amber "Correction, 10 November" lines on slides 23 and 24; the headlines stay as presented.
     - Caveat: Thomas saved the deck 3 s before this publish, so his edits to deck.json, the cover and slides 23 and
       24 may be lost. Thomas to check. He also removed backups B1 and B2 from the order.
   - **Part 3, real matrices (Code, new tool `real_matrices.py`; hypotheses in `step2_fixed_accuracy.md`, "Part 3").**
     - It needs Thomas to download 11 SuiteSparse SPD matrices (n ≤ 4000) into `job_summary/real_matrices/`. This
       machine gets HTTP 403 from sparse.tamu.edu, and Code rightly stopped short of bypassing it.
     - Smoke test on 2D Laplacian stand-ins (not real matrices): the learned error is 2.5 to 5 times that of built
       matrices of the same κ. A first sign of sensitivity to spectral structure (many eigenvalues near λmin), which
       bears on Oleg's "training must cover the structures seen at test time".
   - **Part 3 result (run by Thomas, finished 10 November 23:40; `job_summary/2026-11-10/step2_real_matrices.md`;
     head's reading, since Code's session closed before writing it).** 8 NIST Harwell-Boeing matrices: 1138_bus,
     685_bus, bcsstk09, bcsstk10, bcsstk15, bcsstk21, nos3, nos5. gr_30_30, bcsstk27 and nasa2146 were not fetched.
     - The dense route equals the eigenvalue route on every matrix, so the inference path works on real matrices.
     - Hypothesis 1 holds. Within the training range, the learned error is 0.6 to 3 times that of built matrices of
       the same κ: bcsstk09 (κ 9.5e3) 6e-3 to 1.6e-2, nos5 (1.1e4) 1.0e-2 to 1.3e-2, nos3 (3.8e4) 3.7e-2 to 7.1e-2.
       Records' correction: nos5 is better than the built median of its band (1.8e-2), about 0.6 times.
     - Hypothesis 2 holds, more sharply than predicted. Beyond the range:
       - 685_bus (κ 4.2e5) and bcsstk10 (5.2e5): 5.5e-2 to 9.1e-2 on three seeds, but seed 8300 reaches 3.7 on 685_bus;
       - 1138_bus (8.6e6): 0.18 to 0.54, and 2.8 for 8300;
       - bcsstk21 (1.8e7): 2.1 to 320;
       - bcsstk15 (6.5e9): 1e8 to 1e53.
       So above about κ = 1e6 every model fails (relative error 18% or more, mostly divergence).
     - Hypothesis 3 holds. At the learned error, Chebyshev with true extremes needs 9 to 17 products for κ ≤ 5e5. For
       1e-2, Chebyshev needs 13 to 48 and ISS-NS 40 to more than 160.
     - Hypothesis 4 holds. On GPU float32, Chebyshev is faster than the learned recurrence on nos5, nos3, bcsstk09 and
       685_bus (15 against 24 ms up to 20 against 64 ms), and level on bcsstk10. ISS-NS is also faster on those four at
       these sizes (nos5 8.6 against 24.4 ms, 685_bus 13.8 against 64.2; Records). eigh is about as fast (21 to 46 ms)
       and far more accurate.
     - Worklist v39: F36 (this result), with T88's progress. Next free labels: T94, Q23, F37, D151, A32. Code is `-5d`,
       Records `-20`.
     - torch's float32 eigh returns NaN on bcsstk15 (κ 6.5e9).
     - Reading: on real spectra the models generalize within their κ range, but real matrices often lie far beyond it.
       That makes training on high κ at every size (Thomas's reply to Oleg, 9 November; decision 1, step 4) a
       prerequisite for real use and for T93.
     - **Code `-5d` wrote Part 3 into `step2_fixed_accuracy.md`.** All 4 hypotheses hold. Corrections to the reading
       above:
       - the ratio to built matrices of the same κ is 0.5 to 2.7; bcsstk10 matches the training-sizes set above 1e5.
         So the grid stand-in's 2.5 to 5 times did not recur;
       - **685_bus (κ 4.2e5) is on an edge.** Rerun alone, with a different simulated norm-estimate factor u (the
         tool seeds u by the matrix's position in the folder), seed 8100 also diverges (49, against 8.4e-2), and 8300
         stays diverged. So near the top of the κ range, divergence depends on the norm estimate's random factor;
       - 685_bus's timing rows are not usable (logm residue; alone, the learned recurrence takes 18 ms on GPU). On
         GPU, Chebyshev is faster on nos5, nos3 and bcsstk09 (1.3 to 1.7 times), and the learned recurrence 1.1 times
         faster on bcsstk10;
       - for 1e-2, Chebyshev needs 13 to 53 products up to κ = 2e7, and ISS-NS 40 to 100 (more than 160 from 1e6);
       - torch float32 eigh is as fast as the learned recurrence and 16 to 1800 times more accurate.
     - Code holds two edits to `real_matrices.py` (seed u by matrix name; time one matrix per process) until the
       pending docstring edit is applied.
   - **Tonight's runs, evaluation ready (Code):** a new tool, `phase1_logm/tools/step2/t_curve.py`, tags models by T,
     w and seed. `kappa_bands.load_models` names by seed alone, so runs of the same seed would collide. It gives:
     - the learned error per band at T products, with the Chebyshev-PS and ISS-NS products for that error;
     - failures by band.
     Run it after copying the runs to `job_summary/2026-11-11/`.
   - One before/after edit is pending with Thomas: `sessions/tasks/2026-11-10_time_logm_note.md` (docstring only).
   - Observed at epoch 45 of the T = 20 runs: the training penalty is about 1.4e6 (T = 10: 9.9 at the same epoch).
     So some training matrices diverge, likely the large-κ ones of size 2000, while the held-out score is normal
     (−0.49). Only 2 of the 8 jobs are running (the cluster's GPUs are busy). To check: whether the penalty falls.
   - At epoch about 105 (cluster clock 08:09 CET on 11 November, which is 23:09 in Berkeley, about 40 minutes after
     launch, so about 23 s per epoch as expected):
     - T = 20, seed 8000: training penalty back to 7.3, held-out −0.50;
     - seed 8100: penalty still 1252 but held-out +0.25, ahead of the T = 10 run at the same epoch.
     - Note: the cluster prints Paris time, and Thomas works in Berkeley time (9 hours behind).
6. **Future objective (Thomas, missing from his recap): AutoSpec as a black box inside an ML framework.**
   - The idea (Michael's, as Thomas recalls it): show that a trained AutoSpec engine works as a drop-in component of a
     machine learning framework, for example a PyTorch layer or optimizer step that needs a matrix function.
     Candidates: log(C) in covariance pooling or SPD networks; inverse roots in Shampoo; the polar factor in Muon.
   - PRISM did this for its own iterations (Shampoo and Muon training).
   - It extends the meeting of 3 November, point 7: AutoSpec and PRISM as primitives replacing exact black boxes in
     linear algebra algorithms, a template for dense linear algebra with approximate primitives.
   - Prerequisites already open: inference from the probe (Q22), robustness (D150), the per-step overhead, and
     backpropagation through the recurrence.
   - Worklist T93, future, not scheduled.
7. **Proposed for tonight (head, `sessions/tasks/2026-11-10_tonight_runs.md`; waits on Thomas).**
   - A: step counts T = 6, 15 and 20 (seeds 8000 and 8100), so that the learned method gets its own curve of products
     against accuracy (Oleg's fixed-accuracy question, decision 6). Hypothesis: the advantage over Chebyshev-PS grows
     with T, since the step doubles the degree while Paterson-Stockmeyer needs about 2√d products.
   - B: penalty weight 1 at T = 10 (Oleg's "add the penalty"). Hypothesis: it helps from κ = 1e2 to 1e3, but not below
     1e2, where the penalty already dominates.
   - It needs one small edit, which makes T an option of the step 2 launcher and job script (before/after in the task
     file). No edit is unapplied before it.
   - Applied by Thomas. The head caught a broken TAG line, merged with the echo line by the brief's partial "after", and
     Thomas fixed it. 65 of 65 tests pass. Committed as 0548850 (with the day's results, tools and task files) and pulled
     on the cluster; the TAG and echo lines were checked there.
   - Launched 10 November evening, all quadratic, at 0548850:
     - T = 20: jobs 1100948 and 1100949 (seeds 8000 and 8100, `--time=24:00:00`);
     - T = 15: 1100950 and 1100951 (24 h);
     - penalty weight 1: 1100952 and 1100953 (12 h);
     - T = 6: 1100954 and 1100955 (12 h).
     No `git pull` on the cluster until all 8 finish (expected by midday on 11 November).
   - **First 5 runs (11 November; copied to `job_summary/2026-11-11/s2_T20_w0.3`, `s2_T15_w0.3`, `s2_T10_w1`).** All
     usable, took off, 0 collapses. States' range at most 3.8, none above 12, so deeper recurrences do not
     degenerate.
     - Held-out digits over s_1024 at epoch 1299 (T = 10, w = 0.3 from `s2_first`: 1.92 and 2.09 for seeds 8000 and
       8100):
       - T = 20: 3.49 and 3.66 (plateau medians 3.45 and 3.61), that is +1.5 digits, about 5 times smaller
         Frobenius error;
       - T = 15, seed 8000: 3.14 (+1.2);
       - T = 10 with w = 1, seed 8000: 1.77 (−0.15).
     - Worse than s_1024: 9 to 11 of 640 in every run, as at T = 10. So depth raises the mean but does not remove
       the small-κ failures, and w = 1 does not reduce them on seed 8000.
     - Head's expectation, to be checked by `t_curve.py` (Code): hypothesis A1 is likely refuted, since Chebyshev by
       Paterson-Stockmeyer gains degree at about 2√d products and should need only about 20 to 25 products for the
       T = 20 accuracy. A2 looks refuted on the counts; B looks weak.
     - Still running: T = 15 seed 8100, w = 1 seed 8100, and both T = 6 runs.
   - **Code's evaluation of the 5 (Code `-a3`, `phase1_logm/results/step2_depth_and_penalty.md`; tables
     `job_summary/2026-11-11/step2_t_curve_partial.md`).**
     - Training: deeper runs diverge on some training matrices early (training penalty peaks 3.7e4 at T = 15, and
       1.8e8 and 2.8e9 at T = 20), then settle to a final penalty of 1.4, below T = 10's 1.6.
     - **A1 refuted.** Learned error (band median) at T = 10, 15 and 20, with the Chebyshev-PS products for it:
       - from κ = 1e3 to 1e4: 5.4e-3, 1.0e-3, 5.8e-4 (16, 20, 20);
       - 1e4 to 3e4: 1.8e-2, 5.9e-3, 3.7e-3 (16, 23, 23);
       - 3e4 to 1e5: 3.2e-2, 1.2e-2, 8.7e-3 (18, 23, 26);
       - below 1e3: 1.8e-4 to 7.6e-4 at every T (7 to 14).
       So Chebyshev's products per learned product fall from 1.6 to 1.8 at T = 10 to 1.0 to 1.3 at T = 20. ISS-NS's
       ratio falls from 3.5 to 5 to 2 to 4.
     - Depth does buy accuracy: the error falls 4 to 9 times from κ = 1e3 up between T = 10 and 20. But each extra
       learned step buys about 0.1 decade of error, against about 0.24 per extra Chebyshev product. **Training does not
       exploit the step's degree doubling.**
     - **A2 holds marginally.** Worse than s_1024 goes from 1.8% to 1.5% (seed 8000) and from 1.8% to 1.7% (8100) at
       T = 20, all of it from κ = 1e2 to 1e3. It stays at 100% below 1e2, far from Oleg's 0.1%.
     - **B refuted (seed 8000).** w = 1 has 75 failures from κ = 1e2 to 1e3, against 74 at w = 0.3. It costs 0.2 to
       0.33 digits from 1e2 to 1e4, not at large κ as predicted.
     - Reading (Code, head agrees): neither depth nor the penalty's weight fixes small κ. That is step 1's limit again:
       how precisely the network sets the coefficients where the best polynomial depends sharply on λmin and λmax
       (F31).
     - **Head's strategic reading for Thomas.** With the true extremes as input, the learned recurrence is at best
       on par with Chebyshev-PS given the same information, and the gap closes with T. Two directions would play to
       learning's strengths:
       - (a) **inexact spectral information.** Q22, Oleg's "without the true spectrum", and AutoSpec's own pitch:
         classical filters "rely on exact spectral knowledge". Compare the learned recurrence (trained on probe-like
         noisy extremes) with Chebyshev given the same noisy estimates. Chebyshev extrapolates badly outside its
         interval;
       - (b) **a structured step** whose every point is a composition (T77, F31's needle), to exploit the degree
         doubling that plain training does not find.

8. **Oleg's reply to the meeting recap (11 November):** "The summary looks right."
   - Point 4 (fixed accuracy): good, but not the main priority for now.
   - **5b (real matrices) is important for Michael's presentation: prioritize it, with realistic DENSE matrices, not
     sparse ones.** "Let's see the results on realistic matrices, and see what can be improved."
   - Point 7: Thomas prepares only the slides on current results, not the whole AutoSpec and PRISM deck.
   - Acted on (head):
     - Code `-a3` has `sessions/tasks/2026-11-11_realistic_dense.md`: covariance, kernel and optimizer-statistic
       matrices with a ridge, n ≤ 4000, κ from 1e2 to 1e6, in a new tool, results by Thursday evening;
     - Records `-62` drops the 12-slide outline and prepares 2 to 3 results slides, due Friday noon.
   - Worklist v41 (Records):
     - D151, Oleg's reply;
     - T94, step 2 on realistic dense matrices;
     - F37, more steps and a heavier penalty (partial, 5 of 8 runs).
     - A 3-slide outline for Michael is with Thomas: Phase 0 in one line or slide; step 1 against the best
       composition by κ; step 2 with the head's headline marked "to confirm" and a panel for T94's results.
   - **Realistic dense matrices, interim (Code `-a3`, `phase1_logm/results/step2_realistic_dense.md`, new tool
     `realistic_dense.py`).** 20 matrices: MNIST pixel covariance (784), an RBF kernel on 2000 MNIST images, and
     Shampoo L (1000) and R (784) from an MLP on MNIST, each with ridges for κ = 1e2 to 1e6. The data are plain
     downloads into the git-ignored `data/datasets/`.
     - **As trained, the models diverge on realistic matrices, even inside the training range:**
       - RBF kernel at κ = 1e2: all 6 models (T = 10 and 20) diverge;
       - Shampoo R at 1e2: seed 8100 diverges;
       - MNIST covariance at 1e4: seed 8000 diverges;
       - from 1e5 up, most models diverge on 3 of the 4 families.
     - **The cause is the network's input.** It reads the 5 largest and 5 smallest eigenvalues. In the generator's
       spectra the 5th largest is about 0.94 λmax; in these matrices it is 0.03 to 0.56, since kernels, covariances and
       Shampoo factors have isolated top eigenvalues, an input never seen in training. Setting the 5 largest inputs
       to λmax brings every model back (RBF at 1e2 goes from 1e23 to 5e-5 to 4.5e-4).
     - **Post-hoc "interval input"** (λmax five times and λmin five times, what Chebyshev uses and what a probe
       estimates, Q22):
       - no divergence on any of the 20 matrices up to κ = 1e6;
       - on built spectra the median error by band changes by at most 16%. So the network uses essentially only λmin
         and λmax, which fits its parity with Chebyshev given the same two numbers;
       - against built matrices of the same κ (up to 1e5): 0.3 to 2.2 times;
       - Chebyshev with true extremes needs 9 to 22 products for the T = 10 error, 9 to 29 for T = 20; ISS-NS 45 to 80.
     - The spectra put 26 to 99% of eigenvalues within 2 λmin at κ ≤ 1e4 (generator: 2 to 7%).
     - Caution (head): the interval input was chosen after seeing these failures. CIFAR-10 covariance (3072) and any
       further family are its held-out check, with the hypothesis written first and both inputs reported. Until
       then it is a post-hoc inference variant, not a trained configuration.
     - Decisions for Thomas: the interval input as the standard inference input; whether to retrain with it (and
       then with noisy probe-like extremes, Q22).
   - **Thomas, 11 November:**
     - first, better results for Michael's slides. The slides go to Oleg on Thursday evening, and the title comes last;
     - the head applied the time_logm.py docstring edit, at Thomas's request, this once. No edit is pending;
     - Records builds a first version of the 3 slides (outline approved for now);
     - **interval input: Thomas does not want it as the method.** AutoSpec's point is to use more than λmin and λmax.
       The head's view: the goal is right, but the current 5-and-5 input does not embody it. On built spectra the
       network already ignores the 8 inner values (≤16% change), and they are what breaks it on realistic matrices.
       The way forward is training spectra with realistic shapes, and an input that describes the bulk (the
       least-squares optimum, which uses the whole spectrum, beats Chebyshev by 0.35 to 0.55 digits at degree 36).
       The interval input stays as a control and a fallback.
     - Code reloaded as `-43`, Records as `-98`.
   - **Michael's results slides, first version (Records, https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj, v3):**
     - placeholder cover;
     - Phase 0 in three cards (F1, F18, F2), whose headline says the advantage is the probe's information;
     - step 1 with a new simplified figure (`phase1_logm/tools/step1/plot_kappa_talk.py`, y axis in series terms
       for the same accuracy): 12,000 to 18,000 terms on average, 8 times the best composition at κ = 1e6;
     - step 2 with the "on par" headline marked "to confirm", a table at T = 10 and 20, and a placeholder for T94.
     - Head's note: step 1 is compared only with compositions, not with Chebyshev-PS given the true extremes.
       From its Chebyshev-equivalent degrees (152 to 194 above κ = 1e4), Chebyshev-PS would need about 24 to 27
       products, so about 2.5 times. It should be measured (Code, after T94) before the talk, for consistency with
       step 2.

New sessions: Code `-ab`, Records `-14`. The head drafted Thomas's recap message to Oleg.
- Worklist v37 (Records):
  - D150, Oleg's objective;
  - T88, the fixed-accuracy comparison and the speed table;
  - T89, checking step 2's first results;
  - T90, the loss for uniformity;
  - T91, Michael's deck;
  - T92, the recap to Oleg and Shenghao.
- The deck outline is with Thomas.

## Lessons from Phase 0 that apply here

- A trained model counts only if it passes the usability rule. Phase 1 backbones (from 30 October,
  `src/utils/plateau.py`): no held-out collapse (log ratio below 0) in the plateau, the second
  half of the cool-down (the epochs whose learning rate is below a tenth of its peak); the model
  kept is the plateau's median one, `plateau_model.pth`. Phase 0's rule (median of the last 300
  within 0.5 of the best) judged the best checkpoint, not the run (worklist D114). Embedding, for
  now as in Phase 0: the median of its last 100 within 0.5 of its best, at most 1% of held-out
  samples failing at the end, `model.pth` written after the first tenth of training, at least
  90% of epochs completed. Report reliability (seeds passing) and quality (the passing models'
  results) separately; never select a model on test results.
- Keep the 20-epoch embedding warm-up. Train on two seeds at least.
- State each experiment's hypothesis, and whether the run can test it, before running it.
- Give the baselines the same spectral information the network gets; otherwise a gain from
  information reads as a gain from learning.
- Check the learned function on a dense grid of the whole interval and beyond it, not only at
  the training eigenvalues.
- AutoSpec's exponential guard exp(15(e - 1)) froze embeddings: flat at its cap, nearly vertical
  just below it. Avoid that shape in any new penalty.

## Working rules

- Changes to existing files: give exact before/after edits for Thomas to apply. New files
  (tools, tests, new modules, scripts) may be written directly, and so may this file,
  `CONTEXT.md`, which Claude keeps up to date itself (Thomas, 30 October).
- Do not stack edits: while edits given to Thomas are still unapplied, a session that finds more
  tells him what is pending and stops until he has applied them (Thomas, 31 October).
- Git: Thomas runs every git command. No `Co-Authored-By` lines in commit messages.
- Never change code that a queued or running cluster job uses.
- Local shell is Windows PowerShell 5.1: no `&&`, use `;` or `if ($?) { ... }`.

## Parallel sessions

Several Claude Code conversations may run at once on this repository, each with a role:
`sessions/head.md` (discussion, decisions, `CONTEXT.md`), `sessions/code.md` (new code, tests,
before/after edits), `sessions/records.md` (the worklist and the weekly decks). One writer per file
or page. Sessions do not see each other's conversations: each finished task gets an entry at the top
of `sessions/HANDOFF.md`, and tasks pass between sessions by message (`SendMessage`) or through Thomas.

Session names change at every start or reload. So **every session, when it starts, runs `ListAgents` to
learn its own name and writes it on its role's line in `sessions/ACTIVE.md`** (Thomas, 6 November). To
message a peer, read its name there and confirm it with `ListAgents`.

## Cluster (Telecom Paris)

- `ssh revol-24@gpu-gw.enst.fr`; this repository is at `~/autospec_project/AutoSpec_2.0_log_function`,
  the Python environment at `~/.venvs/autospec`, logs in `~/autospec_project/logs/`.
- Partition 3090, at most 4 CPUs per GPU and 4 jobs at once. Concurrency is the limit, not GPU hours.
- One-off jobs (use `.`, not `source`, inside `--wrap`, which runs under sh):

```bash
sbatch --account=students --partition=3090 --qos=qos-student --gres=gpu:1 --cpus-per-task=4 \
  --mem=16G --time=06:00:00 --job-name=<name> -o ~/autospec_project/logs/<name>_%j.out \
  --wrap ". ~/.venvs/autospec/bin/activate && cd ~/autospec_project/AutoSpec_2.0_log_function && python -u <script> <args>"
```

- Results come back with `scp` into `job_summary/<date>/` (ignored by git).

## Code

- The linear-solve task is the template for the logarithm: `LinsolveBackbone` and
  `LinsolveEmbedding` (`src/model/model.py`), the layer blocks (`src/model/modules.py`),
  `compute_linsolve_loss` and the probe input (`src/utils/train_utils.py`),
  `src/train_linsolve_backbone.py` and `src/train_linsolve_embedding.py`. The map of what the
  logarithm reuses is `phase1_logm/CODE_MAP.md`.
- The logarithm task so far: the quadratic transition's design, `phase1_logm/DESIGN_T57.md`;
  `QuadraticBackbone` and the step, `src/model/logm_model.py`; padding, mask and dense applier,
  `src/utils/logm_utils.py`; the trainer, `src/train_logm_backbone.py` (launcher
  `src/scripts/train_logm_backbone.sh`); the usability rule, `src/utils/plateau.py`; tests,
  `src/test/test_logm_model.py`. Job script for backbone runs: `phase1_logm/slurm/backbone.sbatch`
  (one spectra folder per job: the cache file name has no seed). Reports and figures:
  `phase1_logm/tools/report_backbones.py` (the rule, reliability and quality per configuration),
  `phase1_logm/tools/step1/`.
- Layout: `src/` is AutoSpec, and the logarithm task goes there; `src/scripts/` holds the training
  and evaluation entry points; `tools/` holds utilities for both phases (`screen_models.py`,
  `plot_training_spectra.py`, `plot_training_curves.py`, `worklist/`); `phase0_cg/` is the Phase 0
  record. Phase 1's analyses go in `phase1_logm/tools/<question>/`, the same way.
