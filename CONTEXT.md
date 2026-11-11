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
- Phase 1 worklist: https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS. Next free labels: T95, Q23, F38, D152, A32.
- Phase 0 record: https://claude.ai/artifact/FDWSX7CJSGStZjFeczjrFx. Labels are never reused across pages.
- Michael's results slides (talk next week): https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj.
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
