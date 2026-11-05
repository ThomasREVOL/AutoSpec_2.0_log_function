# Task for Code, 5 November: why the quadratic arm is weak at small κ

Written by the head on 5 November. Proposed; it waits on Thomas's go-ahead. Read first: CONTEXT.md, the
step 1 paragraphs from "Step 1's loss caps the accuracy" on, and the top head entries of HANDOFF.md.

## Where step 1 stands

The configuration is quadratic, `state_norm=exact`, loss `log_ratio_exp`, 1300 epochs
(`job_summary/2026-11-04/q1300_exact/`, seeds 8000 to 8300). Above κ = 3e4 these models beat every
composition at 10 products. Below κ = 1e3 they are weak, and they are worse than the 1024-term series
on 2 to 4% of Part A's held-out matrices (13 to 18% on the training sizes).

Oleg's per-matrix penalty (`log_ratio_exp_neu_1`, floor 2^-16, 8 seeds,
`job_summary/2026-11-05/q1300_neu1/`) refuted its hypothesis:
- 8 of 8 usable;
- failures 1.6 to 4.5%, against 1.9 to 4.4%;
- 15 to 31% lost in the κ = 3e4 to 1e5 band on 3 of the 4 paired seeds.
- Code's Part D on the training sizes: failures fall from 13 to 18% to 8 to 11%, all of it from κ = 1e2 to
  3e2. Below κ = 1e2 every matrix still fails, for all 12 models.
So more weight helps a little at the edge of the weak band and not at all inside it.

The key fact: from κ = 1e2 to 1e3, where float32 is not the limit, every model is below the degree-63
composition (2 x 6).
- On Part A's draw: 62 to 107 against 151 for κ from 1e2 to 3e2, and 120 to 214 against 229 from 3e2
  to 1e3.
- Under `exact` the step can express that composition exactly, with coefficients that depend only on
  λmin and λmax (hand-set check: 349.1, `phase1_logm/results/step1_exact_checks.md`).
- So training does not find a solution the architecture holds.

## The question and two arms

Each arm changes one thing against the exact runs. The 4 jobs fill the 4 slots.

**Arm 1: small κ only (2 seeds, 8000 and 8100).** The training spectra are restricted to κ < 1e3; nothing
else changes.
- H1, competition between bands: alone, the network reaches at least the 2 x 6 composition from κ = 1e2
  to 1e3. Then the failure comes from one network covering five decades of κ.
- H2, optimization: alone, it still stays well below 2 x 6. Then the training path from the linear start
  does not find the composition structure. The next test would be to start from the hand-set composition.

**Arm 2: a wider coefficient network on the full range (2 seeds, 8000 and 8100).** `hid_dim` 64 instead
of 16.
- If small κ improves with large κ kept, the capacity of the 16-wide network was the limit, which would
  explain H1.
- If nothing changes, capacity is not the cause.

Write these hypotheses, and yours, into a results file before the runs.

## What to build

These are edits to existing files, so they go to Thomas as exact before/after edits.
- **A κ filter for the training spectra.** For example `--max_kappa` (default: none, so nothing changes),
  applied as a rejection on the generated spectra.
  - It must appear in the checkpoint path, as `spike_tag` does at `src/train_logm_backbone.py` line
    136, so these runs never share a folder with the exact runs.
  - It must also appear in the training spectra cache's file name (line 268).
  - The held-out set stays the full range, so the arm can be compared with the others.
  - The launcher (`src/scripts/train_logm_backbone.sh`) passes it from an environment variable.
- **`hid_dim` from an environment variable** in the launcher (now hard-coded at 16, line 61). It is
  already in the checkpoint path.
- **`backbone_loss.sbatch`** exports both. Its DATA_DIR must tell the arms apart: add the κ filter and
  hid_dim to it, as STATE_NORM was added.

Checks: a filtered draw has no κ ≥ 1e3; with the defaults the trainer's paths and spectra are unchanged;
a short smoke run of each arm.

## Evaluation

Per κ band against the 2 x 6 and 5 x 5 x 5 compositions, on Part A's draw and on Part D's sets, which
have more small-κ matrices. Also the failures against the series floored at 2^-16, and the usability rule.
For arm 1, read only κ < 1e3.

## Also unfinished from the last Code session

The previous Code session closed before these reached the repository:
- **Parts E and F on the exact models.** Parts A, C and D were reported to the head but not written to the
  result files (headlines in CONTEXT.md).
- **Part D on the penalty models** (`q1300_neu1`), for the failure counts on 10,240 matrices and on the
  training sizes.

Run them with
`--models job_summary/2026-11-05/q1300_neu1 job_summary/2026-11-04/q1300_exact job_summary/2026-11-03/q1300_nocond job_summary/2026-11-02/inference_ckpts`.
Tool edits go to Thomas as before/after. They are a separate batch from the κ-filter edits, applied first.

## Runs (after Thomas applies the edits, commits, pushes and pulls)

Arm 1, with the variable name you choose:

    for BS in 8000 8100; do sbatch --time=12:00:00 --export=ALL,TRANSITION=quadratic,BACKBONE_SEED=$BS,BACKBONE_LOSS=log_ratio_exp,STATE_NORM=exact,MAX_KAPPA=1e3 phase1_logm/slurm/backbone_loss.sbatch; done

Arm 2:

    for BS in 8000 8100; do sbatch --time=12:00:00 --export=ALL,TRANSITION=quadratic,BACKBONE_SEED=$BS,BACKBONE_LOSS=log_ratio_exp,STATE_NORM=exact,HID_DIM=64 phase1_logm/slurm/backbone_loss.sbatch; done

Write a HANDOFF entry when done and tell the head.
