# AutoSpec 2.0: learning an algorithm for the matrix logarithm

Follow-up to AutoSpec (Zihang Liu et al., NeurIPS 2026). **Phase 1 (now):** learn an algorithm that computes log(A) for
a dense SPD matrix with matrix products only, and compare it with classical methods. **Deadline:** ICML paper about 20
January 2027; Thomas's internship ends mid-February 2027.

People: Thomas Revol (runs every git command and every cluster job; in California, the cluster clock shows Paris time),
Oleg Balabanov, Shenghao Yang, Michael Mahoney (supervisors), Zihang Liu (AutoSpec's author).

**History** (read only when a detail is needed): `sessions/history/CONTEXT_until_2026-11-11.md`,
`CONTEXT_2026-11-11_to_2026-11-20.md` (Plan B), `CONTEXT_2026-11-20_to_2026-11-24.md` (deck, timing, off-grid, pool
cases 1 and 2). The head keeps this file short.

## Records

- Worklist: https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS (v82). Weekly deck:
  https://claude.ai/artifact/2TH14b979vfXoqkomUngnL (v687; next meeting's section starts at slide 94). Thomas reviews
  slides himself. **Records is paused by Thomas: no deck or worklist change until he resumes.**
- Plan: https://claude.ai/artifact/6KmoHibPSvY2QXYSN6gZcH. Phase 0: https://claude.ai/artifact/FDWSX7CJSGStZjFeczjrFx.
- Transcripts and papers: `Doc/`. Meeting analyses: `sessions/tasks/2026-11-20_meeting_analysis.md`,
  `sessions/tasks/2026-11-24_meeting_analysis.md`.

## Standing decisions

- SPD only, trained on diagonal matrices; cost = matrix products; `logm` / eigendecomposition is the error reference.
  Never select on test results; state hypotheses before running.
- **Targets:** Oleg's (fewer than 0.1% worse than the 1024-term series per κ band); below κ = 1e2 not a priority;
  κ = 1e2 to 1e3 must be resolved.
- **Metric and baselines (Thomas):** relative error of log A, median per κ on the dataset matrices, on and between table
  rows; lines: method in focus, previous best, the series, Chebyshev-PS at 10 products, ISS at 10 products, float32
  eigh, ceilings. Cost = Chebyshev-PS products to match; reliability = share worse than the series. No ratios to
  method 1.
- **Terminology (Michael):** "dataset matrices" = T94, held-out, validation family (MNIST/CIFAR-10, toy, near low rank);
  "isolated-top spectra" = the realistic-shape generator; "original-generator spectra" = the original generator.
- **Paper (24 November):** "AutoSpec prime" (spectrum only, forward compatible); design choices justified by theory,
  negative results as ablations; pool framed as a mixture of experts; train/test mismatch ablation is a must-have.
- **Michael's meetings:** best methods against traditional baselines and next steps only.

## Where things stand (24 November)

- **Best fixed method:** the selector table with **nearest rows** (rows fitted on isolated-top and original-generator
  spectra, family chosen by φ1 from the trace). On the dataset matrices it beats Chebyshev-PS at 10 products by 8 to
  350 times at every κ, beats float32 eigh only up to κ ≈ 3e2 (level near 1.7e3, worse above). Interpolating between
  rows costs about 1.5 times; dataset matrices at exact rows flattered earlier results (corrected on slide 101).
- **Pool classifier** (`phase1_logm/results/step2_pool.md`): one row per tenth of a decade is enough; a learned
  selection over table rows, single-matrix fits and Chebyshev-PS (nine cheap eigenvalue inputs) beats the hand-set
  selector in distribution (0.60 to 1.00) and nearly reaches the pool's ceiling, but carries over to the dataset
  matrices only partly (validation family 1.09 between rows): the training spectra are the limit.
- **Coefficient precision:** about 1e-4 relative accuracy needed (0.1% costs 3 to 18 times; 52 to 372 at κ = 1e2 to
  1e3); step 2 is the most sensitive step.
- **Timing (RTX 3090, real matrices):** faster than GPU float32 eigh from n = 2000 even with a Lanczos estimate of the
  bounds; the estimate raises our error up to 2.4 times (Q22 open).
- **Closed:** trained networks (none reaches the table), stage 3 corrections, richer inputs to networks.

## Now

- **Code:** `sessions/tasks/2026-11-24_rmt_suite.md`: (1) random-matrix training suite (Marchenko-Pastur, spiked, HTMP,
  low rank plus noise, clustered, polynomial decay) and plots; (2) one flat pool per family plus the classifier on the
  suite, OOD across the heavy-tail parameter, dataset matrices on and between rows, mismatch ablation. Results
  `phase1_logm/results/step2_rmt.md`. Item 1 done (`job_summary/2026-11-25/rmt_suite/`): spiked and low rank plus noise
  sit close to the dataset matrices, Marchenko-Pastur and clustered far; the suite alone is 1.3 times farther than the
  isolated-top spectra. Item 2 adjustments: κ by each family's own parameter (not the power map), ranges set without
  T94 or held-out, isolated-top and original-generator spectra kept in training and pool.
- **Later:** Oleg's GPT-2 matrices (remind him); classifier on estimated inputs (Q22); pool pruning; Chebyshev
  capacity check; adaptive probe.

## Lessons that apply

- Give baselines the same spectral information as the method. Test between table rows, not only on them.
- The training spectra decide transfer; a pool drawn from the training mix cannot validate.
- Never average distinct coefficient sets; compare errors, not coefficients.

## Working rules

- Changes to existing files: exact before/after edits for Thomas. New files, and this file, may be written directly.
- Never change code a queued or running cluster job uses. Thomas runs git; no `Co-Authored-By` lines.
- Shell: PowerShell 5.1. Python: `& "$env:USERPROFILE\miniconda3\envs\autospec\python.exe"`.
- Supervisor messages: short, summary first, no em or en dashes.

## Sessions and cluster

- Roles: head, code, records (`sessions/*.md`); one writer per file or page; finished tasks at the top of
  `sessions/HANDOFF.md`; each session writes its current name in `sessions/ACTIVE.md` on start.
- Cluster: `ssh revol-24@gpu-gw.enst.fr`, repository `~/autospec_project/AutoSpec_2.0_log_function`, environment
  `~/.venvs/autospec`; `--partition=3090,P100`; at most 4 CPUs per GPU on 3090. Results come back by `scp` into
  `job_summary/<date>/`.
- Code map: trainers `src/train_logm_step2*.py`; model `src/model/logm_*.py`; loss `src/utils/logm_loss.py`; evaluation
  tools `phase1_logm/tools/step2/`; results `phase1_logm/results/step2_*.md`.
