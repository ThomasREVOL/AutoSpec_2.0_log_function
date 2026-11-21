# AutoSpec 2.0: learning an algorithm for the matrix logarithm

Follow-up to AutoSpec (Zihang Liu et al., NeurIPS 2026), which learns polynomial preconditioners for CG from a spectral
probe. Phase 0 (closed 26 October): robustness of AutoSpec's CG preconditioners (`phase0_cg/`). **Phase 1 (now):** learn
an algorithm that computes log(A) for a dense SPD matrix with matrix products only, and compare it with classical
methods. **Deadline:** ICML paper about 20 January 2027; Thomas's internship ends mid-February 2027.

People: Thomas Revol (runs every git command and every cluster job; works in California, the cluster clock shows Paris
time), Oleg Balabanov, Shenghao Yang and Michael Mahoney (supervisors), Zihang Liu (AutoSpec's author).

**History.** Cut down on 11 and 20 November; keep it short (the head trims it regularly). Details: before 11 November
`sessions/history/CONTEXT_until_2026-11-11.md`; 11 to 20 November (every Plan B run, number and decision)
`sessions/history/CONTEXT_2026-11-11_to_2026-11-20.md`. Read them only when a detail is needed.

## Records

- Plan and decisions: https://claude.ai/artifact/6KmoHibPSvY2QXYSN6gZcH (Claude Docs).
- Phase 1 worklist: https://claude.ai/artifact/G69C6WhSNGXCuaqVJo3kmS. v75 (20 November). Next free labels: T116, Q26,
  F44, D168, A34. T109 Tuesday deck, T110 double checks, T111 the two tests, T112 to T115 step 3 items (1) to (4); Q23,
  Q24 answered (A32, A33); Q25 partly. Tuesday's structure: `sessions/tasks/2026-11-24_deck_structure.md` (Thomas
  reviews, then Code takes its section 6).
- Weekly deck: https://claude.ai/artifact/2TH14b979vfXoqkomUngnL, v179 (slides 53 to 59 drafted for 24 November; to be
  rebuilt to Thomas's structure). Thomas reviews slides himself; the head does not spot-check them.
- Phase 0 record: https://claude.ai/artifact/FDWSX7CJSGStZjFeczjrFx. Michael's results slides:
  https://claude.ai/artifact/4MYfK267XzHEPX1Lskxjgj. Labels are never reused across pages.
- Meeting transcripts and papers: `Doc/` (Higham, Polar Express, AutoSpec, transcripts of 3, 17, 20 November).

## Standing decisions

- **27 October:** SPD only, trained on diagonal matrices; A divided by twice a randomized norm estimate, log(cA) =
  log A + (log c) I; cost = matrix products; `logm` / eigendecomposition is the error reference.
- **Usability rule (D114, D145):** no collapse in the plateau; plateau median model kept; report reliability and
  quality separately; never select on test results.
- **Step 2 loss:** log r + 0.3 max(0, log r)², r = squared error over that of s_1024 (Mercator series, 1024 terms, 62
  products) floored at float32 precision. Trainers `src/train_logm_step2*.py`; T = 10 steps, 13 coefficients per step.
- **Oleg's target (D150):** fewer than 0.1% of matrices worse than s_1024 in every κ band. **Below κ = 1e2 is not a
  priority (Oleg, 20 November); κ = 1e2 to 1e3 must be resolved.**
- **Inputs (Thomas, 11 November):** AutoSpec's point is to use more than λmin and λmax.
- **20 November meeting** (analysis: `sessions/tasks/2026-11-20_meeting_analysis.md`): a table may be part of the
  method; Oleg's pool approach (pool of candidate recurrences, softmax backbone trained on the probability-weighted
  loss, argmax at inference, then the embedding layer on approximate spectra) is the main baseline to build; Thomas
  replied with the head's caveats (pool from group fits; realistic shapes; keep interpolation in κ).
- **Metric and baselines (Thomas, 20 November):** main measure = relative error of log A, median per κ on the real
  test matrices (T94, held-out; validation family alongside), one plot with numbers on the points; lines: method in
  focus, previous best, s_1024, Chebyshev-PS at 10 products (best traditional product-only method), product-only ISS
  at 10 products (secondary), float32 eigendecomposition (most used method, accuracy reference), per-matrix oracle and
  interval-only fit as ceilings. Cost = mean Chebyshev-PS products to match our 10 over κ = 1e2 to 1e6. Reliability =
  share of generated matrices with κ ≥ 1e2 worse than s_1024. Never ratios to method 1.
- **Michael's meetings:** results against traditional baselines and next steps, not every method tried; he leaves early.

## Where things stand (20 November)

- **Best methods** (all 10 products, interval input, A rescaled with the true λmax):
  - WK: best network (64 units, κ-matched realistic mix). Chebyshev-PS needs 10, 16, 20, 25, 26 products to match at
    κ = 1e2 to 1e6 on T94.
  - Coefficient table (123 rows, κ 1.26 to 1.6e6, fitted per κ in float64, linear in log κ): about 10 times better than
    WK on real matrices at κ ≤ 1e4; Chebyshev-PS needs 12, 19, 24, 30, 37 (mean 24); worse than s_1024 on 17.8% at κ =
    1e2 to 3e2, none above. Exactly a 64-unit ReLU network with weights set from it.
  - Selector table (rows refit on realistic shapes plus generator refit rows, chosen by φ1 from the trace): / table
    0.59 to 0.84 on the validation family from κ = 1e3, 0.76 to 0.97 on T94 and held-out, 0.27 to 0.74 on built spectra;
    11.5% worse than s_1024 at 1e2 to 3e2; reliability about 0.24% (table 0.37%). Results in
    `job_summary/2026-11-18/realistic_table/realistic_table.md`.
- **Closed:** wider and deeper networks, fine-tuning, spread switch points (no trained network reaches the table; best
  2.65 times); stage 3 (trained corrections on the table lose 4 to 18% on real matrices); richer inputs to networks
  (moments, quantiles, Ritz, per-step Ritz). Only the family label (realistic or generated) transfers as shape
  information. Per-matrix optimal coefficients are spectrum specific (across a barrier from the table).
- **Plan B record:** `phase1_logm/results/step2_plan_b.md`. Methods by κ: `job_summary/2026-11-15/methods_by_kappa.csv`.

## Next (20 November)

1. **Tuesday 24 November deck** (Thomas's structure in the meeting analysis, section 7): Records writes the detailed
   structure, Thomas reviews, Code produces plots, look-ups and two tests on the best methods only (timing against the
   eigendecomposition and `logm`; κ = 1e7, 1e8), Records fills the slides. End slides: every promised double check,
   the meeting's corrections (Chebyshev-PS is not quadratic), missing details, new results.
2. **Then, methods:** (1) Oleg's pool approach, starting from the selector table; (2) analytic check that the
   recurrence can represent Chebyshev; (3) sensitivity to an estimated κ (Q22), before the embedding layer, once the
   backbone structure is settled; (4) Oleg's adaptive probe last.
- Deck numbers done by Code (`phase1_logm/results/deck_2026-11-24.md`, `job_summary/2026-11-24/`, head checked): float32
  against float32, the selector table beats eigh at κ = 1e2, 1e3 and is 5 to 9 times worse above; locally our recurrence
  is 2 to 4.9 times slower than Chebyshev-PS at 10 products, faster than batched eigh. RTX 3090 timing done (job
  1116191): faster than GPU float32 eigh from n = 2048 (1.5 to 1.8 times) and in batches (2 to 20 times); 1.3 to 3.5
  times slower than Chebyshev-PS at 10 products but 25 to 37 times more accurate; 14 to 93 times faster than CPU float64
  eigh. Records fills the deck (new section after slide 54); Thomas reviews it.

## Lessons that apply

- Give the baselines the same spectral information as the method (hence Chebyshev-PS with the true interval).
- State each experiment's hypothesis before running it; never choose on the matrices you score on (validation family
  for choices; T94 and held-out are the final test).
- Check on realistic spectra, not only the generator's; the training mix's realistic shapes do not represent real
  matrices, so a pool drawn from it cannot validate.
- Coefficients must be very precise (0.1% off costs 2 to 5 times in error); compare errors, not coefficients; never
  average distinct coefficient sets.

## Working rules

- Changes to existing files: exact before/after edits for Thomas to apply. New files may be written directly, and so
  may this file.
- Do not stack edits. Never change code that a queued or running cluster job uses.
- Git: Thomas runs every git command. No `Co-Authored-By` lines in commit messages.
- Local shell: Windows PowerShell 5.1 (no `&&`). Python: `& "$env:USERPROFILE\miniconda3\envs\autospec\python.exe"`.
- Supervisor messages: short, summary first, no em or en dashes.

## Sessions

Roles: `sessions/head.md`, `sessions/code.md`, `sessions/records.md`. One writer per file or page. Finished tasks get an
entry at the top of `sessions/HANDOFF.md`. Every session, when it starts, runs `ListAgents` and writes its name on its
role's line in `sessions/ACTIVE.md` (names change on every restart; read the line before messaging).

## Cluster (Telecom Paris)

- `ssh revol-24@gpu-gw.enst.fr`; repository `~/autospec_project/AutoSpec_2.0_log_function`; environment
  `~/.venvs/autospec`; logs `~/autospec_project/logs/`. `--partition=3090,P100` (six jobs ran at once on 17 November). The 3090 partition allows at most 4 CPUs per GPU.
- Results come back with `scp` into `job_summary/<date>/` (git-ignored), each run folder with an `index.txt`.

## Code map

- Step 2: `src/train_logm_step2.py` and variants (`step2k`, `step2ft`, `step2n`, `stage3`), `src/utils/logm_loss.py`,
  `src/model/logm_model.py`, `src/model/logm_planb.py`, `src/utils/plateau.py`.
- Evaluation tools: `phase1_logm/tools/step2/` (`cheb_ps.py`, `fixed_accuracy.py`, `iss_ns.py`, `realistic_dense.py`,
  `valfam_dense.py`, `netarm_eval.py`, `stage3_eval.py`, `realistic_table.py`, `time_logm.py`).
