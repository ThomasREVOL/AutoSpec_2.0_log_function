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
- Phase 1 worklist: https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS. Next free labels: T100, Q25, F44, D155, A32 (v46, 16 November).
  F41: WKM, WKP, P (2 seeds); F42: WK's 4 seeds and WK20; F43: oracle check; D154: T95 done; D153: T94. Plan B:
  T96 (table), T97 (fine-tune WK), T98 (shape network), T99 (oracle at T = 15, 20 below κ = 1e2); Q23 (target below
  1e2), Q24 (may a table be part of the method).
- Phase 0 record: https://claude.ai/artifact/FDWSX7CJSGStZjFeczjrFx. Labels are never reused across pages.
- Michael's results slides (talk next week): https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj.
- Weekly deck (one running deck): https://claude.ai/artifact/2TH14b979vfXoqkomUngnL. 17 November meeting: slides 27
  to 49 (v150): 28 highlight with the classical comparison (Chebyshev products to match method 1, WK, oracle), every
  step 2 method against method 1, WK's 4 seeds (39), WK20 (44), oracle check (45), Oleg's target band by band (46),
  table (47), Plan B (48), questions (49; question 3, Michael's slide 3, waits on Thomas). Data
  `job_summary/2026-11-15/methods_by_kappa.md`.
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
  - Parts 1 and 2 final (16 November): built sample (366 spectra) oracle / WK 0.28 to 0.44 per band, so headroom is
    about 3 times in distribution and 10 times on realistic matrices. Below κ = 1e2 even the float64 oracle is worse
    than s_1024 on 56 of 60 built spectra (WK 60 of 60). From 3e2 up the oracle never fails. Oracle rows are in
    methods_by_kappa.csv. **Caveat (Code, 16 November evening):** the built-sample oracle used one joint L-BFGS over
    64 spectra, which stops 4 to 5 times short of separate fits, so the 3 times headroom and the "56 of 60" may be
    pessimistic. Do not say "out of reach below 1e2" until the side check (separate fits at T = 10, 15, 20) is in.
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
  - Stage 2 ready (16 November evening): `src/train_logm_step2ft.py`, `phase1_logm/slurm/step2ft.sbatch`; fine-tunes
    WK's plateau model (warm-up to 1e-5 over 20 epochs, cosine to 1e-7 at 400, batches of 2000, then full-batch
    L-BFGS 10 × 50 on 20,000 spectra). Four jobs of about 3 h: FT seeds 8000, 8100 and FTX (exact scaling, FT_EPS=0)
    seeds 8000, 8100. Smoke test reproduces WK's held-out 2.773056. Code's hypotheses: Adam alone 0.6 to 0.8 of WK
    on built κ = 1e3 to 1e4, with L-BFGS 0.4 to 0.6.
  - Stage 1: table of 123 rows (κ 1.26 to 1.6e6), both seed families, at most one island of seed 8000; fitting.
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
  `~/.venvs/autospec`; logs `~/autospec_project/logs/`. Partition 3090, at most 4 jobs at once.
- Results come back with `scp` into `job_summary/<date>/` (git-ignored), each run folder with an `index.txt` in the form
  `<name>_plateau_model.pth <run dir>/plateau_model.pth`.

## Code map

- Step 2: `src/train_logm_step2.py`, `src/utils/logm_loss.py`, `src/model/logm_model.py` (QuadraticBackbone, exact
  state), `src/utils/logm_utils.py` (dense applier), `src/utils/plateau.py` (usability rule).
- Evaluation tools: `phase1_logm/tools/step2/` (`kappa_bands.py`, `fixed_accuracy.py`, `iss_ns.py`, `time_logm.py`,
  `real_matrices.py`, `realistic_dense.py`, `t_curve.py`); reports: `phase1_logm/tools/report_backbones.py`.
- Results: `phase1_logm/results/step2_*.md`. Map of what the logarithm reuses: `phase1_logm/CODE_MAP.md`.
