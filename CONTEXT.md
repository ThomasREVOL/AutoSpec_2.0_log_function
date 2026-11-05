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
  https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS. Next free labels: T79, Q21, F24, D123, A30.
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
- Held-out 944.9, 983.2, 817.4 and 686.8 (with the penalty: 146.5 to 156.9). On Part A's draw 720 to 952:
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
- Dropping the cond penalty departs from decision 1's "change nothing else"; to be announced to Oleg and
  Shenghao with the reason.
- Of the 618 compositions that fit in 10 products (any sequence of step degrees, counted by `pe_products`),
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
  - κ below 1e2 is 4.6% of the matrices but 51 to 54% of L_obj.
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
    - Trainer held-out 832.0, 1249.5, 1005.4 and 991.2, against 944.9, 983.2, 817.4 and 686.8 under rms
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
      except after the last step" (a change to the 2 November choice, to announce).
  - The message to Oleg waits for Code's rerun of Parts A, C, D, E and F on the exact models (Thomas).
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
    - All of the gain is from κ = 1e2 to 3e2 (86 to 100% becomes 41 to 95%). Below κ = 1e2 every matrix
      fails for all 12 models; above 1e3 none fails.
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
      - λmin / l_eff is 1.3 to 3.5 below 1e3, about 1.1 to 1.6 from 1e3 to 1e4, and 1.5 to 7.5 above 1e4.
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
- All six jobs are done, so Code's label edit to `phase1_logm/tools/report_backbones.py`, lines 95 to 97, can
  be applied (cosmetic: the loss in the run's label).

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
