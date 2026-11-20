# AutoSpec 2.0: learning an algorithm for the matrix logarithm

Follow-up to AutoSpec (Zihang Liu et al., NeurIPS 2026), which learns polynomial preconditioners for CG from a spectral
probe. Phase 0 (closed 26 October): robustness of AutoSpec's CG preconditioners (`phase0_cg/`). **Phase 1 (now):** learn
an algorithm that computes log(A) for a dense SPD matrix with matrix products only, and compare it with classical
product-only methods.

People: Thomas Revol (runs every git command and every cluster job; works in California, the cluster clock shows Paris
time), Oleg Balabanov, Shenghao Yang and Michael Mahoney (supervisors), Zihang Liu (AutoSpec's author).

**History.** This file was cut down on 11 November. Everything before (every run, number and decision since 27 October)
is in `sessions/history/CONTEXT_until_2026-11-11.md`; read it only when a detail is needed.

## Records

- Plan and decisions: https://claude.ai/artifact/6KmoHibPSvY2QXYSN6gZcH (Claude Docs).
- Phase 1 worklist: https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS. Next free labels: T109, Q25, F44, D166, A32 (v71, 18 November: T98 with P, the tie rule, κ = 1e2, realistic-only rows result, realistic-only table with selector next). D165: arm S (was T106); D164: WK0
  control (was T108); T107: two hidden layers (arm D), queued after (b). D161: W256 four seeds (was T103); D162: W1024
  (was T104); D163: W1024 lr rerun, no better (was T105); step2k, step2n and stage 3 files stay frozen while (b), its follow-ups and D run or queue; D159: W256 training logs (was T101); D160: FT64L (was T102); D158: capacity verdict (was T100); T98 (stage 3)
  proposed next, table as base, waits on Thomas's go and Q24; D157: stage 1 table (was T96); D156: side check, depth below κ = 1e2 (was T99); D155: stage 2 first verdict (was T97); T100: capacity
  test (table_reach.py); T101: W256; T102: FT64L.
  F41: WKM, WKP, P (2 seeds); F42: WK's 4 seeds and WK20; F43: oracle check; D154: T95 done; D153: T94. Plan B:
  T96 (table), T97 (fine-tune WK), T98 (shape network), T99 (oracle at T = 15, 20 below κ = 1e2); Q23 (target below
  1e2), Q24 (may a table be part of the method).
- Phase 0 record: https://claude.ai/artifact/FDWSX7CJSGStZjFeczjrFx. Labels are never reused across pages.
- Michael's results slides (talk next week): https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj.
- Weekly deck (one running deck): https://claude.ai/artifact/2TH14b979vfXoqkomUngnL. 17 November meeting: slides 27
  to 52 (v177: slide 49 stage 3 badge "In progress (go 17 November)"; v176 another writer's (Thomas?), slide 49
  untouched; v175: slide 50 question 2 softened (more units alone did not do it); v174: width results T103/T104 on 47 (W256 4-seed row, new W1024 row), 48 to 50, stale "running" removed on
  28 and 46, head spot-checked 47 and 49; v170: stage 1 table on 29, 30, 46 to 50, 52; per-κ gain (10, 10, 4, 2 times) on 29 and 49; capacity
  verdict and full evaluation on 48 to 50 (stage 2 "refuted for WK's weights", W256 best network, every network 2.4
  to 12 times above the table; W256 row on 47); built oracle refit on 48, 49, 52; running T103, T104; stage 3
  "proposed next, table as base"; slide 29's title "WK, the best model so far" left for Thomas); v165 and v169 were
  another writer's (Thomas?); worklist v57; below κ = 1e2 reachable for about half, more steps do not close
  the rest; stage 2 verdict; capacity test, W256 and FT64L running; restructured by Thomas; input, loss and data in
  every method box; printed numbers = viewer positions): 28 cover, 29 highlight
  with the classical comparison (table line added), 30 recap, 31 method 1 as the reference, 32 to 45 one slide per
  method, 46 coefficient table (Plan B stage 1), 47 comparison table, 48 new weaknesses and tests, 49 Plan B (stages 1
  and 2 done), 50 questions (1: float32-relative target or classical method below 1e2; 2: table as the base; 3: Michael's
  slide 3, waits on Thomas); backup 51 WK's seeds, 52 Oleg's target band by band (table met from 3e2). Data `job_summary/2026-11-15/methods_by_kappa.md`.
- Meeting transcripts and papers: `../autospec_dev/Docs/`.

## Standing decisions

- **27 October (Oleg, Shenghao):** steps (1) quadratic transition, (2) log objective, (3) add knowledge only if
  end-to-end training fails, (4) harder spectra. SPD only, trained on diagonal matrices. A is divided by twice a
  randomized norm estimate; log(cA) = log A + (log c) I. Cost = matrix-matrix products. `logm` is the error reference,
  not a competitor.
- **Usability rule (D114, D145):** no collapse in the plateau (the second half of the cool-down); the plateau's median
  model is kept; the quadratic arm must also pass a take-off line. Report reliability and quality separately; never
  select a model on test results.
- **Step 2 configuration (D-series, 9 November; `phase1_logm/DESIGN_STEP2.md`):** loss log r + 0.3 max(0, log r)², r =
  squared error over that of the 1024-term series s_1024 floored at float32 precision (δ_f = 2^-20); exact state
  rescaling with the true scale; log-eigenvalue input (5 largest, 5 smallest); norm estimate simulated with ε = 0.5;
  1300 epochs, warm-up 0.1; collapse line: more than 1% of held-out matrices worse than s_11; take-off line s_11.
  Trainer `src/train_logm_step2.py`, job script `phase1_logm/slurm/step2.sbatch` (STEP2_T sets the number of steps).
- **Oleg's objective (D150, 10 November):** uniform across condition numbers: beat s_1024 in every κ band, with fewer
  than 0.1% of matrices worse. Runs that fail to train matter less than this.
- **Oleg's reply (D151, 11 November):** realistic DENSE matrices first, for Michael's talk; fixed-accuracy comparison
  "good, but not the main priority"; Thomas prepares only the results slides (2 to 3), not a full deck.
- **Inputs (Thomas, 11 November):** AutoSpec's point is to use more than λmin and λmax, so the "interval input" (λmin and
  λmax only) is a control and a diagnostic, not the method.
- **17 November meeting (Oleg only, 18 minutes, cut short by the connection; `Meeting transcript - 2026-11-17.md`):**
  Oleg agreed with the float32/1024-term explanation below 3e2; suggested more MLP layers; asked about per-step Ritz
  values (wants the network to choose which matrix to probe, e.g. a residual), Polar Express for the log, and asked to
  double-check the ISS product counts ("a dangerous place"). He took the table for a discrete choice trained by RL and
  Thomas said yes; it is not. The head drafted Thomas's follow-up Slack to Oleg and Shenghao (scratchpad
  `slack_2026-11-17_oleg_shenghao.md`: summary, then 5 thread replies; stage 3 objective = accuracy loss + μ × distance
  to the table, μ = 0 one arm; Code's design has no distance term). Head's check for the float32 target (Code's saved
  oracle_depth files, no new fits): below κ = 1e2, failure = worse than both s_1024 and 10 × the float32 floor: per-spectrum
  oracle fails 9, 10, 0 of 60 at T = 10, 15, 20 (32, 33, 28 against s_1024 alone); WK 60; WK sits a median 300 times
  above the floor, the table about 90 (band median 5.6e-5 against a relative floor of 6.2e-7).

- **Oleg (12 November, D152 if free):** "Point 3 (moments) sounds interesting." For Michael's slides, use method 1
  (s2_first with the interval input). Next: richer descriptions of the spectrum; also, at each iteration, enrich the probe
  with a few Ritz values of that iteration's state matrix.
  - Slides: Records finalized slide 3 with method 1 (v71). Records overwrote Thomas's own edits to slide 3 from a stale
    read; Thomas is to recover them from the version history.
  - Code (`-3d`) has `sessions/tasks/2026-11-12_next_inputs.md`, run on 2 GPUs once the current jobs finish:
    - W: moments on the realistic mix with a 64-wide network (existing code, first);
    - P: per-step Ritz values of the state matrix, Oleg's idea (new code, second).
  - Code's report (`step2_next_inputs.md`):
    - WM (moments, realistic mix, width 64) and P (interval, A's 8 Ritz values, plus 8 Ritz values of the current
      main block at each step; 88 matrix-vector products for T = 10) are built and smoke-tested.
    - Already running, from another brief (`step2_mix_and_width.md`): K (κ-matched mix), W (width 64, interval
      input) and WK, jobs 1103432 to 1103437.
    - Width correction: step 2 blocks are 11 wide (15 for C2), not 16.
    - Decisions for Thomas:
      - the queued 1103436 and 1103437 (WK and W, seed 8100) take the 2 free GPUs first unless cancelled;
      - if K recovers B's loss, run WM and P on the κ-matched mix.
  - **WK, the best step 2 model so far** (64-wide, κ-matched realistic mix, interval input; `step2_mix_and_width.md`):
    - 3.2 times more accurate than method 1 on T94 at κ ≤ 1e4, better on all 15 matrices up to 1e4, with no
      divergence. Medians 6.2e-5, 4.6e-4, 1.1e-2, 3.8e-2 and 0.11 at κ = 1e2 to 1e6.
    - On the built set, 1.2 to 1.8 times better than s2_first from κ = 3e2 to 1e5. Failures 1.7 to 1.8%, still 100%
      below 1e2.
    - Both fixes count: κ matching (K / B 0.39) and width (W / B 0.48). WM / C2 is 0.61, so width helps moments
      too.
    - Caution: WK was chosen among arms scored on the same 25 matrices. Code is checking it on a fresh held-out family,
      with the Chebyshev-PS products, before any use in a talk. WK still reads only λmin and λmax.
    - **Held-out check passed (`step2_heldout_wk.md`).** On 13 fresh matrices (an RBF kernel on CIFAR-10, and Shampoo
      factors of a CNN on MNIST):
      - WK / s2int is 0.33 to 0.36 at κ = 1e2 to 1e4, with WK better on all 9 matrices, and level at 1e5 and 1e6;
      - no divergence;
      - Chebyshev-PS needs 16 products at κ = 1e3, 20 at 1e4 and 21 to 25 at 1e5 to match WK's 10, and ISS-NS needs
        50 to 60.
      - Next (Code): moments and per-step Ritz values on WK's configuration, 2 seeds each, after P.

## Where step 2 stands (11 November)

- **Built matrices, 10 steps:** about 2 digits better than s_1024 on average; worse than s_1024 on 1.7 to 1.9% of
  matrices, all with κ below 1e3 (100% below 1e2). Relative error of log A: about 2e-4 to 8e-4 below κ = 1e3, 0.5 to 3%
  from 1e3 to 1e5.
- **Fixed accuracy (T88, `step2_fixed_accuracy.md`):** our 10 products replace about 50 of inverse scaling and squaring
  (ISS-NS), but only 7 to 18 of Chebyshev with the true λmin and λmax evaluated by Paterson-Stockmeyer (1.2 to 2 times
  from κ = 3e2; worse below 1e2). Wall time level with Chebyshev up to n = 2000. Classical methods reach 1e-5; ours stop
  at 1e-3 to a few percent.
- **More steps and penalty (F37, `step2_depth_and_penalty.md`, 5 of 8 runs):** T = 20 cuts the error 4 to 9 times, but
  Chebyshev keeps up (its product ratio falls from 1.6 to 1.8 at T = 10 to 1.0 to 1.3 at T = 20). Failures barely move.
  Penalty weight 1 does not help. Small κ is limited by how precisely the network sets its coefficients (as in step 1).
- **Real sparse matrices (F36):** fine within the training κ range, all models fail above κ ≈ 1e6.
- **Realistic dense matrices (T94, `step2_realistic_dense.md`, interim):** covariance, kernel and Shampoo matrices from
  MNIST (CIFAR-10 is the held-out check). As trained, models diverge even at κ = 1e2: these matrices have an isolated top
  (5th largest eigenvalue 0.03 to 0.56 λmax, against about 0.94 in training) and a bulk near λmin. With the interval
  input nothing diverges and built-matrix accuracy changes by at most 16%: the network effectively uses only λmin and
  λmax. The training spectra are the problem.
- **Step 1 (inverse) against Chebyshev-PS with true extremes (`step1_cheb_fixed_accuracy.md`):** to match the learned
  10 products, Chebyshev needs 8, 11, 15, 20, 24, 28 and 32 products from κ below 1e2 to above 1e5. The lead grows with
  κ, to 2 to 3 times from 1e3 up (step 2: 0.7 to 1.8 times).

## Running and next (11 November)

- **Launched 11 November (Thomas, at fb9c691):** jobs 1101655 to 1101662, the realistic-training arms in the order A, B
  (seed 8000), A, B (8100), C1, C2 (8000), C1, C2 (8100). No `git pull` on the cluster until they finish.
- **All 8 depth and penalty runs are done and copied.** Plateau medians: T6 0.89 / 0.59; T15 3.11 / 2.87; T20 3.45 /
  3.61; T10 w1 1.77 / 1.46 (w0.3: 1.92 / 2.09). Final (`step2_depth_and_penalty.md`):
  - Chebyshev-PS products per learned product from κ = 1e3 up: T6 1.7 to 2.3, T10 1.6 to 1.8, T15 1.2 to 1.5, T20 1.0
    to 1.3 (A1 refuted);
  - failures 3.4 to 5.1% (T6), 1.8% (T10), 1.5 to 1.7% (T15, T20) (A2 marginal);
  - w = 1 worse on both seeds (B refuted). Penalty weight stays 0.3.

- **Cluster:** last 3 depth/penalty runs (T = 15 seed 8100, w = 1 seed 8100, T = 6 seeds 8000 and 8100). Copy with the loop
  in `sessions/tasks/2026-11-10_tonight_runs.md`'s follow-up (into `job_summary/2026-11-11/`), then Code runs
  `phase1_logm/tools/step2/t_curve.py`. No `git pull` on the cluster until they finish.
- **Code (tonight):** `sessions/tasks/2026-11-11_realistic_training.md`. Arms, all T = 10, seeds 8000 and 8100:
  - A: current plus realistic-shape spectra, usual 5+5 input;
  - B: same spectra, interval input (control);
  - C1 and C2: spectral moments added to the input, on the usual spectra (C1) and on the realistic mix (C2).
  Then T94's final table, and step 1 against Chebyshev-PS. Slide-ready table by Thursday midday.
  Built by Code, all in new files: `src/utils/realistic_spectra.py`, `src/model/logm_moments.py` (MomentBackbone,
  log tr(Aᵏ)/n, k = 1 to 4), `src/train_logm_step2r.py`, `src/scripts/train_logm_step2r.sh`,
  `phase1_logm/slurm/step2r.sbatch`. Hypotheses and launch commands: `phase1_logm/results/step2_realistic_training.md`.
  The moment arms are not paired with s2_first or A.
- **T94, CIFAR-10 held-out check:** as trained, the models diverge from κ = 1e2 up. The interval variant does not
  diverge; its error is 0.68 to 4.1 times the built error at the same κ (0.36 to 4.0 on the MNIST families). So the
  hypothesis's 2.2 fails at κ = 1e4.
- **T94 final (`step2_realistic_dense.md`, tables in `job_summary/2026-11-11/step2_realistic_dense.md`):**
  - as trained, 52 of 150 model-matrix pairs diverge (38 of 120 at κ ≤ 1e5);
  - with the interval input, none diverges;
  - wall time: Chebyshev is 1.7 to 2.1 times faster at κ = 1e2 and level from 1e3 to 1e4; the learned recurrence is
    faster at κ ≥ 1e5 on the large matrices; eigh is as fast and 10 to 1000 times more accurate.
- **Records:** Michael's 3 results slides (Phase 0, step 1, step 2; step 2 headline "on par with the best classical
  polynomial given the same spectral information", to confirm). Slides go to Oleg on Thursday evening; title last.
- **Later:** inputs from log-spectrum quantiles and Ritz values from a short Lanczos probe; noisy probe estimates of the
  extremes (Q22); higher κ in training; a structured composition step (T77); AutoSpec inside an ML framework (T93).

## Lessons that apply

- Give the baselines the same spectral information the network gets (this is why Chebyshev-PS is the fair baseline).
- State each experiment's hypothesis, and whether the run can test it, before running it. Never choose a configuration
  on the matrices it is then scored on: keep a held-out family.
- Check the learned function beyond the training eigenvalues and on realistic spectra, not only on the generator's.
- Avoid flat-capped or near-vertical penalties (AutoSpec's exp(15(e − 1)) guard froze training).

## Working rules

- Changes to existing files: exact before/after edits for Thomas to apply. New files may be written directly, and so
  may this file, which the head keeps short (history goes to `sessions/history/`).
- Do not stack edits: while edits are unapplied, tell Thomas and wait.
- Git: Thomas runs every git command. No `Co-Authored-By` lines in commit messages.
- Never change code that a queued or running cluster job uses.
- Local shell: Windows PowerShell 5.1 (no `&&`). Python: `& "$env:USERPROFILE\miniconda3\envs\autospec\python.exe"`.
- Supervisor messages: short, summary first, no em or en dashes.

## Sessions

Roles: `sessions/head.md` (decisions, this file), `sessions/code.md` (code, tests, edits), `sessions/records.md`
(worklist, decks). One writer per file or page. Finished tasks get an entry at the top of `sessions/HANDOFF.md` (keep
entries short; older ones move to `sessions/history/`). Every session, when it starts, runs `ListAgents` and writes its
name on its role's line in `sessions/ACTIVE.md`.

## Cluster (Telecom Paris)

- **WKM and WKP done (15 November, `step2_wk_inputs.md` "Results"): neither improves on WK on realistic matrices.**
  WKM / WK 1.31 (T94) and 1.12 (held-out) at κ ≤ 1e4; WKP / WK 4.14 and 2.94 (worse than method 1), though 0.66 to 0.88
  on built spectra above κ = 1e4. So far extra spectral information has paid only in distribution, never on realistic
  matrices. WK stays the best model.
- **Oracle check, final 16 November (task `sessions/tasks/2026-11-15_oracle.md`, `step2_oracle.md`; worklist F43):**
  - per-matrix optimal coefficients beat WK about 10 times at κ = 1e3 to 1e4 (oracle / WK 0.02 to 0.04 at 1e2, 0.08 to
    0.10 at 1e3 to 1e4, 0.15 to 0.42 at 1e5 to 1e6), on all 38 realistic matrices; float32 holds. So the recurrence
    is not the limit (case a refuted). Chebyshev-PS needs 19 / 27 to 28 / 30 to 36 products to match the oracle.
  - features of realistic matrices are near the edge of the training range, not outside (hypothesis 3 refuted).
  - Part 3, all 38 (interval-only optimum, fitted on WK's mix at each matrix's interval, never on the matrix): WK /
    interval optimum 14, 4.9, 4.3, 3.0, 2.1 at κ = 1e2 to 1e6 (5.1 at κ ≤ 1e4; 1.12 times its in-distribution
    value), better on every matrix; interval optimum / method 1 0.053 at κ ≤ 1e4. It closes 55 to 72% of WK's gap to
    the oracle in digits; the shape is worth the remaining 1.7 to 3.7 times. Not a method yet: no table has been built.
  - Parts 1 and 2: the first built-sample fit (one joint L-BFGS over 64 spectra, oracle / WK 0.28 to 0.44, 56 of 60
    failures below 1e2) was under-converged. **Built refit (17 November, separate fits per spectrum, `step2_oracle.md`
    "Part 1 on built spectra"):** oracle / WK 0.02, 0.04, 0.08, 0.09, 0.12, 0.15, 0.18 per band from below 1e2 to
    above 1e5, so the headroom in distribution is about 10 times at κ = 1e3 to 1e4, as on realistic matrices (head's 2
    refuted); better on 364 of 366 than the first fit; oracle beats WK on every spectrum. Worse than s_1024: 58% (35 of
    60; side check 32) below 1e2, 5% from 1e2 to 3e2, 0 above (WK 100%, 28%, 2%). Oracle / table (band medians, not
    paired) about 0.05, 0.16, 0.28, 0.33, 0.36, 0.35, 0.48: the shape could add 3 to 6 times over the table from 1e2
    up in distribution, about 20 times below 1e2 (2.5 to 3.5 on realistic matrices at κ ≤ 1e4). Local fits, so lower
    bounds on the room. The 7 built oracle rows in methods_by_kappa.csv are replaced (backup
    `methods_by_kappa_before_refit.csv`). Below 1e2 (side check, 17 November night): the T = 10 oracle beats s_1024 on
    about half; median error 2.6e-6 against WK's 2.0e-4 (75 to 80 times of room); s_1024 is at the float32 floor on 38
    of 60. Realistic oracle and Part 3 stand.
    **Depth (T99 done, 17 November 01:47, `step2_plan_b.md` "Side check"):** oracle worse than s_1024 on 32, 33, 28 of
    60 at T = 10, 15, 20; median error 2.6e-6, 3.0e-6, 1.2e-6 (T20 / T10 0.32). 27 of T20's 28 failures are where s_1024
    is at the float32 floor (about 8e-7); the oracle sits a median 2.2 times above it (at most 6.1). So below 1e2 the
    gap is float32 precision, not depth. Open for Thomas and Oleg (slide 49, question 1): a target relative to float32
    precision there, or a classical method below 1e2.
  - κ grid (Part 3b, 16 November): interval-only coefficients fitted on WK's mix at 61 values of κ (1e2 to 1e5,
    λmax = 0.5) beat WK 2.5 times (0.30, 0.34, 0.40 per decade). They are a smooth function of log κ: linear
    interpolation loses 13% at the median and still beats WK at all 56 points. They differ from WK's own coefficients
    by only 0.1 to 0.3% at κ ≤ 1e3 (2 to 6% above). So WK has the right map but sets it imprecisely: the lever is the
    precision of the coefficient map (table on log κ, distillation, fine-tuning), not richer inputs. Caveats: local
    fits from WK's start, noisy, and with a smaller budget than Part 3 (so 2.5 times is a lower bound); the two WK
    seeds give different sets that must not be mixed. Seed 8100 check: its family is continuous (no break) but 1.5 to
    1.9 times worse than seed 8000's from κ = 112 to 200, so the best family can change with κ.
- **Plan B (Thomas, 16 November): a precise network first, then the shape.** Code's task
  `sessions/tasks/2026-11-16_plan_b.md`: (1) coefficient table on log κ, the yardstick and base (local, now), plus the
  oracle at T = 15 and 20 below κ = 1e2; (2) fine-tune WK (lower learning rate, larger batches), Thomas launches after
  the 17 November meeting; (3) base plus a small shape correction (design only until stage 2 works). Records' slides
  brief: `sessions/tasks/2026-11-16_slides_plan_b.md` (classical comparison on slide 28, Oleg's target band by band,
  Plan B slide, questions slide).
  - **W256 and FT64L done, copied back 17 November 07:20 (`job_summary/2026-11-17/s2ft_FT64L`, `s2k_W256`; training
    logs, `step2_plan_b.md` "From the training logs"; ft_eval against the table after the built refit).** Error / WK
    on the trainer's held-out set: W256 0.50 (s8000), 0.72 (s8100), both usable; pieces per step 7 to 25 and 4 to 27
    (WK 2 to 11), 16 to 90 of 256 units active along κ: 4 times the units, about twice the pieces. FT64L 0.99, 0.95:
    float64 loss keeps falling but held-out does not follow, so float64 training is not the fix (Code's 0.85 to 0.95
    fails).
  - **Width runs T103, T104 done (17 November 14:00, `step2_plan_b.md` "Evaluation (width_eval.py)", tables
    `job_summary/2026-11-17/width_eval.md`; head checked every number):** all usable, no divergence; step2k no longer
    frozen. W256 / WK same seed, realistic κ ≤ 1e4 (T94 / held-out): 0.73/0.66, 0.71/0.60, 0.77/0.75, 1.13/1.10 (seeds
    8000 to 8300; median 0.75 / 0.71): helps on 3 of 4. W1024 / W256 1.79/1.98, 1.80/1.72 (level with WK), with more
    kinks (summed over steps: WK about 60, W256 114 to 151, W1024 182 and 262) and a worse training loss:
    under-optimized, not short of pieces; kink count does not predict error within a seed. Every network 3 to 18 times
    above the table at κ ≤ 1e4; gap at small κ (4.6 to 64 at 1e2; best W256 s8100 1.1 to 1.8 from 1e4 up). Built 1e2 to
    3e2 worse than s_1024: W256 26 to 32%, W1024 29 to 41%, WK 33 to 36%, table 17.8%. Head's prediction 0.7 to 0.9 for
    W1024 / W256 failed. Code proposes the W1024 lr rerun anyway (STEP2_LR=0.000125, seeds 8000, 8100, existing code;
    command in Code's message); only matters if Q24 rules out the table. Thomas asked (17 November) why not fix the
    network instead of using the table; head's answer: training, not the layer, is the obstacle (W1024 confirms);
    proposed arms alongside stage 3, not yet approved: two hidden layers (Oleg), switch points spread along log κ at
    initialisation.
  - Stage 2 launched by Thomas on 16 November evening (4 jobs, finished and copied): `src/train_logm_step2ft.py`, `phase1_logm/slurm/step2ft.sbatch`; fine-tunes
    WK's plateau model (warm-up to 1e-5 over 20 epochs, cosine to 1e-7 at 400, batches of 2000, then full-batch
    L-BFGS 10 × 50 on 20,000 spectra). Four jobs of about 3 h: FT seeds 8000, 8100 and FTX (exact scaling, FT_EPS=0)
    seeds 8000, 8100. Smoke test reproduces WK's held-out 2.773056. Code's hypotheses: Adam alone 0.6 to 0.8 of WK
    on built κ = 1e3 to 1e4, with L-BFGS 0.4 to 0.6.
  - Stage 2 first verdict (training logs, 16 to 17 November night): all 4 usable; error ×0.98 (FT) and ×0.95, ×0.88
    (FTX) on the trainer's held-out set; L-BFGS stalled (float32 loss cannot resolve the changes). WK sits near a
    minimum of its own loss: the gap to the table is not end-of-training noise (head's H1 refuted). Copied to
    `job_summary/2026-11-17/s2ft_FT`, `s2ft_FTX`. Next: `table_reach.py` (WK's network fitted to the table's objective
    in float64) tells capacity from optimization, which decides distillation against stage 3's table plus correction;
    `ft_eval.py` evaluates FT and FTX against the table on T94, held-out and built.
  - **Stage 1 done (T96, 17 November 02:30, `step2_plan_b.md` "Stage 1 / Results", `job_summary/2026-11-16/plan_b/`):**
    the coefficient table (123 rows, κ 1.26 to 1.6e6, 20 per decade; seed 8000's family below κ = 28, seed 8100's
    above, chosen on fresh training spectra; A rescaled to λmax = 0.5 with the true λmax; linear in log κ) gives the
    same 10 products and input as WK, much more precisely:
    - realistic, κ ≤ 1e4: table / WK 0.13 (T94), 0.10 (held-out); per κ on T94 0.12, 0.10, 0.24, 0.46, 0.47 at 1e2
      to 1e6. Table / method 1 0.04, 0.03. Better than WK on all 38; no divergence; float32 = float64;
    - table / Part 3's interval optimum 0.96, 1.02: it realizes the interval-only ceiling. Table / per-matrix oracle
      2.5 (T94), 3.5 (held-out): the room left for the shape;
    - built set, worse than s_1024: 91.6% below 1e2 (WK 100%), 17.8% from 1e2 to 3e2 (WK 33.7%), 0 of 9,925 from 3e2
      up. D150 met from κ = 3e2 up. Table / WK 0.26 to 0.45 per band;
    - Chebyshev-PS to match (T94): 12, 19, 24, 30, 37 at κ = 1e2 to 1e6 (WK 10, 16, 20, 25, 26);
    - one family as yardstick: seed 8100's table / WK s8100 0.62 (built 1e3 to 1e4); seed 8000's family is weaker
      there (1.27), so seed 8000's fine-tuned networks have little to gain against their own family.
    - Head's hypotheses 1, 3, 4 hold; 2 holds on held-out, not on T94 at 1e2 (1.62) and 1e5 (1.35).
    - It is a table of 123 × 130 numbers, not a network: Q24, slide 49 question 2.
  - **table_reach interim (T100, 17 November):** first run invalid (only 64 distinct κ; the interval network at
    λmax = 0.5 reads only κ); rerun with 2,048 κ, 20 rounds. From WK's weights, float64 L-BFGS on the table's objective
    moves WK only below κ = 1e3 (optimized / WK 0.64 to 0.81), not from 1e3 up (0.97 to 1.05). Optimized / own-family
    table, seed 8100: 2.21, 2.15, 1.72, 1.66, 1.52 per decade band from below 1e2 (seed 8000's family is weak, so 8100
    is the informative seed). Head's 1 fails, 3 holds; Code's R1 holds for 8100.
  - **Capacity verdict (T100, 17 November ~03:30, `step2_plan_b.md` "Regressed start", "What separates them"): WK's
    network can represent the table but cannot reach it from WK's weights.** The regressed start is worse (0.3 to 0.8%
    coefficient error gives 17 to 3.5e5 times the table's error; end to end 13.2 to 1.3 times), so rule 2 cannot
    decide. The mechanism: at fixed scale each step's network (Linear, ReLU, Linear) is piecewise linear in log κ with
    one kink per unit. WK uses 2 to 11 kinks per step in κ = 2 to 1e6 (4 to 22 of 64 units active there). The table at
    64 knots stays within 1.12 times from 1e2 up (seed 8100; 1.94 below); 8 to 16 knots lose 1.7 to 35 times, WK's
    gap. Dead units get no gradient, so no optimizer from WK adds pieces (explains FT, FTX, table_reach). Distillation
    into WK's weights fails; a fresh network with kinks spread at about 10 per decade is a learnable table (only buys
    Q24). Stage 3 with the table as base is the shorter path (head's recommendation, waits on Thomas). W256: count its
    kinks with `table_knots.py`.
  - **ft_eval done (17 November 08:45, `step2_plan_b.md` "Full evaluation of FT, FTX, FT64L and W256",
    `job_summary/2026-11-17/ft_eval.md`):** realistic κ ≤ 1e4, / WK same seed (T94 / held-out; s8000, s8100): FT
    0.98/0.98, 0.96/0.95; FTX 0.79/0.89, 0.47/0.59; FT64L 1.09/0.99, 0.52/0.64; W256 0.73/0.66, 0.71/0.60. Every
    network 2.4 to 12 times above the table; no divergence. FTX and FT64L s8100 gain only at κ = 1e2 to 1e3 (exact
    scaling). Built: fine-tuning 0.91 to 1.0 of WK from 1e3 up; W256 0.55 to 0.61 from 3e2 up, W256 / table 1.28 to
    1.55 from 1e3 up. Failures 1e2 to 3e2: 28 to 34% for every network (table 17.8%). Head's 1 refuted, 3 holds.
    W256 is the best network so far (2 seeds; worse than WK at κ = 1e2 for seed 8000).
  - Code's queue: network arms (Thomas approved 17 November evening; brief `sessions/tasks/2026-11-17_network_arms.md`;
    worklist T106, T107, v60): arm S, switch points spread over log10 κ 0.1 to 6.2 (S-table: starts equal to the
    64-knot table, precision regime; S-random: WK's recipe), first; arm D, two hidden layers (Oleg), second. New files
    only (T105 runs on step2k). Head's hypotheses: S-table within 1.3 times of the table at realistic κ ≤ 1e4;
    S-random / W256 below 0.8 but 1.5 to 3 times above the table; D / W256 0.7 to 1.3.
  - **Arm S built and smoke-tested (Code, 17 November evening; `step2_plan_b.md` "Network arms", head checked the
    design and `phase1_logm/slurm/step2n.sbatch`):** new files only (`src/model/logm_planb.py`,
    `src/build_logm_spread_init.py`, `src/train_logm_step2n.py`, `step2n.sbatch` with ARM = S_table, S_random, WK0, D,
    `phase1_logm/plan_b/table.json`, `spread_knots.json`, `tools/step2/spread_check.py`); outputs under
    `checkpoints/randnla/logm_step2_planb/`; it deletes only its own `data/logm_step2n_runs/<tag>`, reads WK's hid64
    cache (T105 uses the hid1024 cache). Knots: 64 of the table's rows kept by backward elimination on the choice pool
    (13, 15, 15, 10, 5, 5, 1 per decade), not even (even knots lose 7.6 times below κ = 28); S-random uses the same
    layer, so its bend positions come from the table (weak prior; to state when judging Q24). S-table: seed 8100's
    family throughout (costs 2.25 below κ = 28), start = the 64-knot broken line exactly. D: 64 × 64, lr 5e-4.
    Commands with Thomas: commit (not the meeting transcripts), git pull on the cluster after a diff check (no step2k
    import changed), then S_table and S_random, seeds 8000 and 8100. Code proposes control WK0 (WK's recipe with exact
    scaling, 2 seeds): S-random changes spread and exact scaling at once. Head recommends running it.
    **Launched by Thomas (17 November evening, after commit and pull):** S_table, S_random and WK0, seeds 8000 and
    8100, 6 jobs on step2n.sbatch; with `--partition=3090,P100` six ran at once (T105's 2, S_random, WK0); S_table
    both seeds finished in under 1 h 45 (Code checking they completed, copy-back script with Thomas). step2n's code is now frozen too
    (`train_logm_step2n.py`, `logm_planb.py`, `build_logm_spread_init.py`, `train_logm_step2ft.py`, `step2n.sbatch`,
    `plan_b/*.json` and shared imports): stage 3 in new files only, and its git pull only after a diff check that adds
    files and changes none of these or step2k's. If stage 3 is ready while WK0 still waits, Thomas can hold WK0
    (`scontrol hold`, then `release`) so stage 3 runs first.
  - **Stage 3 go (Thomas, 17 November evening; T98; brief `sessions/tasks/2026-11-17_stage3.md`):** order S, then
    stage 3, then D. Table(κ) frozen + s · σ ⊙ correction(features), zero start; loss = step 2 loss + μ ‖s ·
    correction‖² (μ = 0 arm, one μ > 0 chosen on a validation pool); precision regime on WK's mix. Arms M (moments,
    11 products) first, P (per-step Ritz values) second. Head's hypotheses: M / table 0.5 to 0.85 at realistic
    κ ≤ 1e4; no band above 1.1; failures 1e2 to 3e2 below 17.8%; P no better than M; μ arms within 1.2. Done by Records
    (worklist v61, deck v177).
  - **S_table evaluated (Code, 17 November; `step2_plan_b.md` "Network arms / Results", tables
    `job_summary/2026-11-17/netarm_eval.md`; head checked every number and the per-matrix counts):**
    - the untrained start (64-unit network, every weight set from the table at 64 knots) is 1.00 times the table on all
      38 realistic matrices at κ ≤ 1e4, 0.92 to 1.17 on the built bands: **the table is exactly a network of WK's size,
      weights set from the per-κ fits instead of trained end to end** (bears on Q24; WK's architecture is not the limit);
    - trained further (stage 2 regime on WK's mix, both seeds usable, 61 to 62 bends per step kept): better on built
      spectra (0.76 to 0.85 of the table from 1e2 to 1e5; 16.8% worse than s_1024 at 1e2 to 3e2, table 17.8%), worse
      on realistic matrices (1.07 to 1.26 at κ ≤ 1e4; 1.6 to 2.6 at κ = 1e3, worse on 8 of 8 and 7 of 8). The trainer's
      held-out half (640 generator spectra only, no realistic shapes; head's premise corrected by Code) said 0.80 of the
      start. Head's 1 and 4 hold on aggregates, not per κ at 1e3.
    - **Validation by component (Code, `valid_components.py`, `step2_plan_b.md` "Validation by component"):** fresh
      training-side draws; S_table / start: generator 0.78 to 0.81 in every band; the mix's realistic shapes 0.75/0.81
      below 1e2, then 0.91, 0.96 to 0.98, 0.98 to 0.99 up to 1e5: smaller gain, never a loss, while the test families
      lose 1.6 to 2.6 at 1e3. The test shapes are outside what the mix's realistic generator draws, so **a pool from the
      mix cannot choose μ**. Head chose Code's option (a): a separate validation family of realistic dense matrices
      (neither T94 nor held-out), built and frozen before any stage 3 result, checked once (does it see S_table's loss?);
      if it does not, fall back to (b), a rule for μ written into the results file now; no shopping for another family.
      μ = 0 arms (M, K, P) do not wait. Risk for stage 3 hypothesis 1: the correction is trained on shapes unlike the
      test shapes.
    - **Validation family built and checked (Code, `valfam_dense.py`, `job_summary/2026-11-17/valfam_dense/`, SHA-256
      in `bases.json`; head recomputed the check):** cifar_lap (Laplacian kernel, 2,000 CIFAR-10 images; κ 1e2, 1e3
      only) and Shampoo factors L, R of a CIFAR-10 MLP; 12 matrices, 8 at κ ≤ 1e4 (6 Shampoo). S_table / start 1.76/0.94
      at 1e2, 2.85/1.86 at 1e3, 1.16/1.19 at 1e4: it sees S_table's loss, so μ is chosen on it. μ grid μ_b/3, μ_b, 3μ_b
      on M s8000 (μ_b = rule (b), from σ), lowest median ratio to the table at κ ≤ 1e4 wins, then on M s8100 and K.
      Stage 3 smoke-tested (zero correction = table exactly). σ, s fitted (oracle on 384 mix spectra, 46 min; oracle /
      table 0.04 to 0.50 per band; |D|/|table| median 1.7%, 99th 270%; s = 20.1, the 99th percentile of |D|/σ);
      μ_b = 5.75e-4, grid 1.92e-4, 5.75e-4, 1.73e-3. Peak lr 1e-5 (not 1e-4), chosen on training-side pilots. Commands
      with Thomas: commit, fetch, diff --name-status (only A files and M on .md), pull, then M and K at μ = 0 (2 seeds)
      and P. Drift check (`drift_check.py`, `job_summary/2026-11-16/plan_b/stage3_drift_check.json`, head checked):
      S_table moved d = 31,561 / 28,523 in ‖ΔC/σ‖² (about 12σ per coefficient; the oracle's corrections about 1.5σ) for a
      mix-loss gain of 0.36, so μ_stop = 1.2e-5 to 2.0e-5, below the grid: every original value stops that drift. Grid
      extended downward (head approved): 2.1e-5, 6.4e-5, 1.92e-4, 5.75e-4, 1.73e-3 on M s8000, 5 jobs, after the μ = 0
      arms; selection rule unchanged.
  - **Stage 3 first runs, S_random, T105 (Code, 17 November late night; `step2_plan_b.md` "Stage 3 / Results: first
    runs", "S-random, full evaluation", "T105"; tables `job_summary/2026-11-17/stage3_eval.md`, `stage3_valfam.md`,
    `netarm_eval.md`, `w1024lr_eval/`; head checked every number):**
    - Stage 3 at lr 1e-5 (M, K at μ = 0, both seeds; M at μ = 1.92e-4, s8000; all usable, no divergence): the
      correction barely moves (distance 0.9 to 31 against S_table's 31,600). / table at realistic κ ≤ 1e4: 1.01 to
      1.03 (T94, held-out), 1.06 to 1.11 (validation family); built 0.92 to 0.97; failures 1e2 to 3e2: 35 or 36 of 208
      (table 37). M / K 0.96 to 1.03: the moments add nothing over κ alone. μ cannot bind (μ·d ≤ 1e-3 against a loss
      near −7.7): the grid at this lr gives one model. Head's 1 and 7 refuted, 2 fails narrowly, 5 and 6 hold.
    - S_random: s8000 2.65 times the table at realistic κ ≤ 1e4 (both families), the best trained network (/ W256 0.43,
      0.61), built 1.00 to 1.17 from 3e2 to 1e5, but 13.6 / 18.5 at κ = 1e2; s8100 4.4 (/ W256 1.24, 1.36). Units
      active 3 to 39 of 64: the spread does not survive WK's recipe. Seed matters more than arm. WK0 still running.
    - T105 (W1024, lr 1.25e-4): / W1024 0.92 to 1.47, / W256 about 2.1, 10 times the bends: the lr is not the cause.
      Width beyond 256 closed.
    - Head's decision: cancel the 4 remaining lr 1e-5 grid runs (same model); P continues; no step 4. Run Code's (b):
      lr 1e-4, M s8000 at μ = 0 and the 5 grid values, μ chosen on the validation family by the written rule, then M
      s8100 and K (both seeds) at that μ. Head's hypotheses for (b): μ = 0 drifts like S_table (built 0.75 to 0.9,
      realistic 1.05 to 1.3); the chosen μ gives M / table 0.9 to 1.05 at realistic κ ≤ 1e4 (no real gain, the mix
      lacks the test shapes); M / K 0.9 to 1.1. Before (c), a local transfer diagnostic: oracle corrections on the
      validation family's 12 matrices against the mix pool's (direction at matching κ; does a regressor fitted on the
      pool predict them well enough to gain?). If not, the next lever is the training distribution, not (b) or (c).
      Arm D queued now, after (b)'s first 6 jobs. `stage3_eval.py` loader fix is with Thomas.
    - **Transfer diagnostic (Code, `stage3_transfer.py`, `step2_plan_b.md` "Transfer diagnostic", tables
      `job_summary/2026-11-17/stage3_transfer.md`, `stage3_transfer_loss.md`; head checked):** oracle / table on the
      validation family 0.27 (pool 0.19); the family's corrections point roughly where the pool's do (cosine with the
      pool's mean at that κ median 0.5). But regressing corrections in coefficient space loses everywhere, even in
      distribution (21 to 2,968 times the table): on the straight line from the table to a spectrum's own oracle the
      error rises (7.9 times at the midpoint), and a neighbour's correction loses 3.4 times. **Each oracle is specific to
      its spectrum, across a barrier from the table: option (c) is ruled out whatever the distribution.** Fitted on the
      loss, the same maps (M and κ-only) gain nothing on held-out pool spectra (1.00) and lose 8 to 21% on the
      validation family, K as much as M. Training families on hold.
    - Head: the per-matrix oracle was the wrong ceiling (room no shared-coefficient method can reach). Next, local:
      a **feature-conditional table** (κ = 1e2, 1e3, 1e4; features φ1 and λ5/λ1; 4 quantile bins each; one coefficient
      set per cell fitted in loss on 128 mix spectra like the table rows; control: 1D refit on the same 512), scored on
      held-out mix spectra and the validation family (T94, held-out for the record). It tells "no shareable shape
      information" from "distribution" from "network training". Head's hypotheses: 2D / 1D refit 0.85 to 1.0 in
      distribution, 0.95 to 1.2 on the validation family. (b) and D stay queued. Design approved (Code: per feature
      separately, 8 cells per κ; isolation θ5/θ1 from 16-step Lanczos; quartile edges from 2,048 mix spectra; batched
      L-BFGS; oracle on 192 held-out spectra for the share; about 50 min), with a head-added sample-size control:
      1D-128 refits (2 random draws per κ), so 2D / 1D-128 is the main comparison; matrices outside the end bins flagged.
    - **Feature-conditional table done (Code, `feature_table.py`, `step2_plan_b.md` "Feature-conditional table /
      Results", `job_summary/2026-11-17/feature_table/feature_table.md`; head checked):** κ = 1e2 excluded (several fits
      could not move from the table row: gradient norm 3e4, every step raises the loss). At κ = 1e3, 1e4: held-out mix
      2D / 1D-128 0.82 to 0.90; **validation family 2D / table 0.68 (5 matrices)**; T94 and held-out (record only) 2D /
      table about 0.79 to 0.94 (head's computation). Every validation gain comes from realistic-only bins, so most is the
      family label (generator-only rows for generator spectra, realistic-only rows for realistic matrices). 1D refit /
      table 0.65 to 0.76 on generator spectra only (realistic 0.93 to 0.99, validation family 1.00): the table rows are
      under-converged for generator spectra in a way that does not carry over. By the head's rule: gain on both, so the
      features carry shareable information and stage 3's obstacle was training, not information. Head's held-out
      hypothesis holds (0.81 to 0.88), validation-family one refuted (larger gain). Follow-up approved (local, about 1 to
      2 h): realistic-only rows (1D-R) and cells (2D-R) at κ = 1e3, 1e4, 2 draws each, headline X / table; κ = 1e2 with a
      smaller Adam step. Head's R1: 1D-R / table 0.7 to 0.9 on the validation family; R2: 2D-R / 1D-R 0.9 to 1.0 held-out
      realistic, 0.85 to 1.1 validation; R3: κ = 1e2 groups move, gain under 10%.
    - **WK0, P, lr 1e-5 grid evaluated; κ = 1e2 probed (Code, 18 November; head checked):**
      - κ = 1e2: the mixed row cannot move because 5 of 512 extreme realistic spectra (bulk at λmin) give curvature
        about 4e12 along the gradient (best step about 1e-8, gain about 1e-4); not the float32 floor. Fitting the
        families separately is forced there (generator-only cells reached 0.26 to 0.32 of the stuck rows). R3 refuted.
      - WK0 (realistic κ ≤ 1e4, T94 / held-out): WK0 / WK 0.59 / 0.61 (s8000), 1.29 / 1.56 (s8100); S_random / WK0
        0.56 / 0.57, 0.70 / 0.61: the spread helps both seeds against its own control, exact scaling helps s8000 only.
        T106 and T108 can close.
      - P (μ = 0): / table at κ ≤ 1e4: T94 1.02, held-out 1.04 / 1.65, validation family 1.27 / 1.22: its gain on the
        mix's realistic shapes does not transfer. Head's 4: "no better than M" holds, "no longer worse" fails.
      - lr 1e-5 grid: one model on training spectra, but 1.02 to 1.12 on the validation family (Shampoo R at 1e2 near
        float32's floor): that is the family's noise. **Tie rule for (b), set before its results (head):** take the
        largest μ whose median / table at κ ≤ 1e4 is within 10% of the lowest.
    - **Realistic-only rows and cells (Code, 18 November, `feature_table_r.py`, "Results: realistic-only rows and
      cells", `job_summary/2026-11-17/feature_table_r/feature_table_r.md`; head checked):** at κ = 1e3, 1e4, **one row
      fitted on 512 realistic shapes only gives 0.56 of the table on the validation family** (mixed refit 1.00), 0.78
      on T94 and 0.73 on held-out (record), 0.75 / 0.64 on held-out realistic spectra; above the table on 3 of 21
      matrices. Binning within the realistic part transfers nothing (2D-R / 1D-R-128 1.08, 1.09 on the validation
      family). So the transferable gain is the family label: train the coefficients on realistic shapes. Head's R1
      holds on the label, range refuted low (0.56); R2 holds.
    - **Next (head approved): realistic-only table** (every row refit on 512 realistic shapes, current families) **plus
      a family selector** (φ1 from the trace routes to generator or realistic rows; threshold from training spectra;
      generator rows = the current table or generator-only refits, chosen on held-out generator spectra). Evaluated as
      stage 1: validation family main; T94 and held-out become the final test (nothing chosen on them); built set with
      failures; Chebyshev-PS. Head's RT1: / table 0.5 to 0.8 on the validation family, 0.65 to 0.9 on T94 and held-out at
      κ ≤ 1e4; RT2: little or no gain below 3e2 (pinning); RT3: built 1.2 to 2 times worse alone, no worse with the
      selector; RT4: no divergence, D150 still met from 3e2 up with the selector. About 2 to 3 h locally.
    - **Cluster, night of 17 to 18 November:** Thomas's scancel came too late (the lr 1e-5 grid and P all finished: grid
      held-out 3.3453 to 3.3460, one model as predicted; P 3.329 on generator, 4.161 / 4.129 on the mix's realistic
      shapes against the table's 4.097 / 4.091, to be judged on T94, held-out and the validation family). WK0 done:
      held-out 2.81 / 2.89 (WK 2.12 / 2.77; S_random 3.26 / 2.74). Submitted now: (b) (6 jobs), D (2), and the
      follow-ups at all 6 μ in advance (M s8100, K s8000 and s8100; 18 jobs of about 22 min; head approved: μ still chosen
      on M s8000 alone, the others reported apart and not used).
    - Consequences for stage 3 (sent to Code): S_table is in effect stage 3 with a κ-only correction, so M must be
      judged against a κ-only arm trained the same way (head proposes arm K, 2 seeds), not only against the table; Code
      to split the trainer's held-out by component (generator / realistic shapes) for S_start and S_table, to see whether
      a validation pool from the mix can choose μ at all.
    Cluster: T105 (2 jobs), S_random and WK0 (4 jobs) running; S_table done and copied. Code is building stage 3,
    then D.
- **Evaluations of 16 November (Code; `step2_wk_seeds_depth.md`, `step2_next_inputs.md` "Results: arm P"):**
  - WK, 4 seeds: 4 of 4 usable, no divergence on any realistic matrix, every seed beats method 1 on all 15 T94 matrices
    at κ ≤ 1e4. Quality varies 2 to 3.5 times between seeds (held-out 2.12, 2.77, 2.12, 3.02). WK / method 1 with 4
    seeds: 0.33 (T94), 0.37 (held-out); the 2-seed numbers stand.
  - WK20 (T = 20): WK20 / WK about 0.5 (T94 0.54, held-out 0.51, built 0.42 to 0.52), nothing at κ = 1e2; WK20 / method
    1 0.19. Chebyshev keeps pace: products per learned product 0.50, 0.85, 1.10, 1.45, 1.60 at κ = 1e2 to 1e6 (WK:
    1.0 to 2.7). Precise coefficients (oracle about 10 times, interval table 2.5 times) are worth more than depth.
  - P, 2 seeds (1105532 done): usable (held-out 2.05, 1.73), no divergence; on T94 at κ ≤ 1e4 P / method 1 2.18, P / R
    0.78. Per-step Ritz values have not paid on realistic matrices in either configuration.
  - All in `job_summary/2026-11-15/methods_by_kappa.csv` (WK20, WKM, WKP, P both seeds, oracle). No cluster job is
    running.
- `ssh revol-24@gpu-gw.enst.fr`; repository `~/autospec_project/AutoSpec_2.0_log_function`; environment
  `~/.venvs/autospec`; logs `~/autospec_project/logs/`. Partition 3090, at most 4 jobs at once there; with `--partition=3090,P100`
  six ran at once on 17 November.
- Results come back with `scp` into `job_summary/<date>/` (git-ignored), each run folder with an `index.txt` in the form
  `<name>_plateau_model.pth <run dir>/plateau_model.pth`.

## Code map

- Step 2: `src/train_logm_step2.py`, `src/utils/logm_loss.py`, `src/model/logm_model.py` (QuadraticBackbone, exact
  state), `src/utils/logm_utils.py` (dense applier), `src/utils/plateau.py` (usability rule).
- Evaluation tools: `phase1_logm/tools/step2/` (`kappa_bands.py`, `fixed_accuracy.py`, `iss_ns.py`, `time_logm.py`,
  `real_matrices.py`, `realistic_dense.py`, `t_curve.py`); reports: `phase1_logm/tools/report_backbones.py`.
- Results: `phase1_logm/results/step2_*.md`. Map of what the logarithm reuses: `phase1_logm/CODE_MAP.md`.
