# Phase 0: AutoSpec's CG preconditioners (closed 26 October 2026)

The scripts, SLURM jobs and result tables of Phase 0, kept as its record. What each script found is
on the Phase 0 worklist (https://claude.ai/artifact/FDWSX7CJSGStZjFeczjrFx), under the label given
below. Labels in the scripts' own docstrings are those of the time; the tables give the current one.

```text
phase0_cg/
├── tools/          the scripts, one folder per question, named after the worklist's Done groups
├── slurm/          the batch jobs as they ran
└── results/        the evaluation tables of September
```

## Running them

Run every script from the repository root, with its new path in place of the `tools/...` of its
docstring's usage lines: `python phase0_cg/tools/probe_robustness/check_long_probe.py`. Each script
finds the repository root and `src/` from its own location, and the five that import a script from
another folder add that folder themselves. Those that check models call `tools/screen_models.py`,
which stays in the top-level `tools/`.

`slurm/` documents what ran rather than running from here: the jobs `cd` into
`~/autospec_project/autospec_dev` (Phase 0's working copy) and call the scripts by their old paths.

## Index

**`reproduction/`**: reproducing the paper

| Script | Question | Worklist |
| --- | --- | --- |
| `check_shipsec5_shift.py` | Does Oleg's diagonal shift explain shipsec5? | D8 |
| `replay_matlab_sweep.py` | The authors' MATLAB solves replayed in Python, stage by stage | A19 |

**`scoreboard/`**: evaluation results, and measuring them fairly

| Script | Question | Worklist |
| --- | --- | --- |
| `collect_results.py`, `collect_metrics.py` | Evaluation directories and training logs, collected (called by the SLURM jobs) | September |
| `eval_ratio.py` | Paired-seed work ratios, non-converged runs reported (the shipsec5 episode) | September |

**`chebyshev_baseline/`**: the Chebyshev baseline, corrected

| Script | Question | Worklist |
| --- | --- | --- |
| `recount_b2_b8.py` | The two counted claims the Chebyshev coefficient fix invalidated | D22 |
| `summarize_t8.py` | The authors' Chebyshev against ours | D100 |

**`why_autospec_wins/`**: what AutoSpec's polynomial does

| Script | Question | Worklist |
| --- | --- | --- |
| `plot_residual_polynomial.py` | The paper's Figure 4, in Python | September |
| `quick_checks_batch1.py` | Five quick checks in one CPU run | D81, D82, D83, D84, D86 |
| `deflation_model_board.py` | Does the deflation model predict the whole board? | D87 |
| `locate_negative_p.py` | Where the learned polynomial goes negative | D93 |
| `check_exact_backbone_input.py` | The backbone given the exact extreme eigenvalues | D99 |
| `compare_fitted_polynomials.py` | Fitted polynomials given the probe's information | D101 |
| `compare_raised_chebyshev.py` | Chebyshev with its interval chosen from the probe | D103 |

**`probe_robustness/`**: robustness to the probe

| Script | Question | Worklist |
| --- | --- | --- |
| `probe_table.py` | Probe-budget evaluations, pivoted | September (the first probe sweep) |
| `diag_backbone_gain.py` | How far a wrong spectral summary sends each backbone (superseded by the next) | September |
| `diag_extremes_tolerance.py` | How much error in the probe's extremes each backbone absorbs | F10 |
| `summarize_sweeps.py` | Probe sweeps by tag, and the small-eigenvalue counts | D70, D72 |
| `check_long_probe.py` | The long-probe result checked | D91 |
| `plot_long_probe_polynomials.py` | What a longer probe does to each polynomial | D91, F18 |

**`training_reliability/`**: making training results trustworthy

| Script | Question | Worklist |
| --- | --- | --- |
| `check_true_failures.py` | The embedding's true failure rate, with the corrected count | early September, before the labels |

**`training_data/`**: spikes, clusters and a larger input

| Script | Question | Worklist |
| --- | --- | --- |
| `diag_spike_norm.py` | Why the spiked held-out evaluation saturates at exactly 2 | September |
| `check_spike_modes.py` | The cluster spike mode, checked before training | D11 |
| `count_small_eigs.py` | Small preconditioned eigenvalues left on the clustered problems | D72 |

**`structural_term/`**: the structural term, its cost, and when it pays

| Script | Question | Worklist |
| --- | --- | --- |
| `check_logcond.py` | The log-scale structural term, checked before training | F16 |
| `solve_exact_backbone_input.py` | The backbone given the exact eigenvalues, solved with PCG and GMRES | D102, step 1 |
| `search_cluster_spectra.py` | 800 spectra searched for where L_struct pays | D102, step 2 |
| `summarize_t50.py`, `summarize_t50_regimes.py` | The 800-spectrum search, summarised | D102 |

**`omega/`**: the ω objective and ω(P)

| Script | Question | Worklist |
| --- | --- | --- |
| `grad_balance.py` | How much each loss term pulls on the model (the ω objective's scale) | September |

**`test_problems/`**: test problems outside the training family

| Script | Question | Worklist |
| --- | --- | --- |
| `make_test_matrix.py` | A small SPD test matrix, SuiteSparse-style `.mat` | September |
| `make_decay_test_set.py` | Spectra with decay shapes inside and outside the training family | D71 |
| `make_cluster_test_set.py` | Problems whose own small eigenvalues are clustered | D72, D80 |
| `make_contrast_test_set.py` | High-contrast diffusion, hard after Jacobi scaling | D80 |
| `read_final_residuals.py` | Where the unconverged solves stopped | D90 |
| `check_contrast_failure.py` | Why Chebyshev fails on the high-contrast matrix | D90 |
