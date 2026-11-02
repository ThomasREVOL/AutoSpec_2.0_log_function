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
  https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS. Next free labels: T72, Q16, F23, D119, A29.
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
