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
  https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS. Next free labels: T67, Q15, F20, D107, A29.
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
   ignores the spectrum (Neumann-type; its exact form is to confirm with Oleg, T55); penalise the
   recurrence wherever it does worse than that baseline.
5. Cost: the number of matrix-matrix products. Baselines: inverse scaling and squaring with
   Newton-Schulz square roots, and Chebyshev on the probe's interval. `logm` is software, not
   a method: a reference for the error only.
6. Accuracy: train several models at different targets; does a looser target buy a shorter
   recurrence?

## Lessons from Phase 0 that apply here

- A trained model counts only if it passes the usability rule: backbone, the median of its last
  300 held-out evaluations within 0.5 of its best; embedding, the same on its last 100, at most
  1% of held-out samples failing at the end, `model.pth` written after the first tenth of
  training, at least 90% of epochs completed. Report reliability (seeds passing) and quality
  (the passing models' results) separately; never select a model on test results.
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
  (tools, tests, new modules, scripts) may be written directly.
- Git: Thomas runs every git command. No `Co-Authored-By` lines in commit messages.
- Never change code that a queued or running cluster job uses.
- Local shell is Windows PowerShell 5.1: no `&&`, use `;` or `if ($?) { ... }`.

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
  `src/train_linsolve_backbone.py` and `src/train_linsolve_embedding.py`. The code has no
  matrix-function task yet. A fuller map comes with T56.
- Layout: `src/` is AutoSpec, and the logarithm task goes there; `src/scripts/` holds the training
  and evaluation entry points; `tools/` holds utilities for both phases (`screen_models.py`,
  `plot_training_spectra.py`, `plot_training_curves.py`, `worklist/`); `phase0_cg/` is the Phase 0
  record. Phase 1's analyses go in `phase1_logm/tools/<question>/`, the same way.
