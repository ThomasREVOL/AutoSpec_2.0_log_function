# Step 2 trained on realistic spectrum shapes (arms A and B; task sessions/tasks/2026-11-11_realistic_training.md)

Code (autospec-2-0-log-function-43), 11 November. Written before the launch.

## Why

T94 (`step2_realistic_dense.md`) showed that the step 2 models, as trained, diverge on realistic dense matrices
(covariance, kernel, Shampoo; MNIST and CIFAR-10), even at κ = 1e2. The cause is that their input sees shapes that
training never showed:
- an isolated top: the 5th largest eigenvalue is 0.03 to 0.56 of λmax there, against about 0.94 in the generator;
- a bulk bunched at a ridge.
Feeding only λmax and λmin (the interval input, a post-hoc diagnostic) removes every divergence.

## What is new (new files only; no edit to an existing file)

- `src/utils/realistic_spectra.py` draws realistic shapes:
  - a power-law, exponential or low-rank decay;
  - with probability 1/2, the top 1 to 5 eigenvalues lifted 2 to 20 times;
  - a ridge setting κ log-uniform in [1e1, 1e6];
  - a 5% jitter.
  - At sizes 100 to 2000, λ5 / λmax is 0.01 to 0.93 (10% to 90%, median 0.1), and 21 to 100% of eigenvalues lie
    within 2 λmin (median 0.75 to 0.86).
  - No matrix of T94 is used or reproduced; they stay held out.
- `src/train_logm_step2r.py`, a copy of `train_logm_step2.py` with two options:
  - `--realistic_share 0.5`: in each training size, the last half of the kept batches is replaced by a fresh realistic
    batch for each of the 20 copies (its own generator, seed + 2);
  - `--input_mode extremes | interval`, in training and in evaluation.
  - The test set (usability rule, plateau) is the generator's, as in step 2. The log's first line keeps the step 2
    prefix, so `report_backbones.py` reads these runs.
- `src/scripts/train_logm_step2r.sh` and `phase1_logm/slurm/step2r.sbatch` (new launcher and job script).

The rest is step 2's configuration: T = 10, exact, log input, w = 0.3, 1300 epochs, seeds 8000 and 8100, paired with
`s2_first`.

- **Arm A:** realistic share 0.5, input extremes (the 5 largest and 5 smallest).
- **Arm B (the control):** the same spectra, interval input.
- **Arms C1 and C2, spectral moments** (Thomas, 11 November). The network also reads log(tr(Aᵏ)/n), k = 1 to 4, of the
  scaled matrix. At inference these can be estimated by Hutchinson's estimator with k matrix-vector products per probe;
  in training they come from the eigenvalues, with the padding mask.
  - The model is `src/model/logm_moments.py`, a subclass of `QuadraticBackbone` in a new file, so
    `logm_model.py` is unchanged. Option `--moments 4`.
  - **C1:** the usual training spectra (realistic share 0), 5 + 5 input plus the moments.
  - **C2:** the realistic mix (as A), the same input.
  - Caveat: the wider network consumes torch's random stream differently, so C1 and C2 are not paired with s2_first or
    with A (different starting network and training subset). The comparisons are between arms, over 2 seeds each.
  - Quantiles and Ritz values are kept for later.
- **Smoke test** (local, 2 epochs, 5,000 spectra per size). A, B and C1 all start and learn: held-out −10.8, −10.9 and
  −10.2 digits over s_1024 at epoch 0, then −1.25, −1.23 and −1.45 at epoch 1. No error.

## Hypotheses (before the launch)

1. **Training.** All 4 runs are usable and take off in the warm-up. Their score on the generator's held-out half is
   within 0.3 digits of s2_first's (1.9 to 2.2): half the training data changes, but the generator's half remains.
2. **A on T94's 25 realistic matrices** (as-trained input):
   - no divergence at κ ≤ 1e5;
   - median error within a factor of 2 of the interval variant of the s2_first models measured in T94.
   Training has now seen isolated tops.
3. **A against B.** The median error over the 25 matrices differs by less than 1.3 times.
   - The built-matrix check showed the s2_first network uses essentially only λmin and λmax.
   - The 4 extra extremes carry little about the bulk, which is where the shapes differ.
   - So the extra eigenvalues should buy little even after training on realistic shapes. If A beats B by more than 1.3
     times, they carry information once training shows shapes worth using.
4. **κ = 1e6.** Training on κ up to 1e6 at every size lowers the error at κ = 1e6 on the realistic matrices below the
   post-hoc variant's 0.1 to 0.13 (T = 10), to 0.07 or less.
5. **The built set.** On `kappa_bands.py`'s set, A and B are within 1.5 times of s2_first's error in every band.

6. **C1 against the usual model (s2_first) on built spectra:** within 20% in every band. On the generator's spectra the
   bulk sits near λmax, and λmin and λmax already fix it, so the moments add little. On the realistic matrices C1 still
   diverges like s2_first, since its 5 + 5 input still meets isolated tops it never saw.
7. **C2 against A on the 25 realistic matrices:** a modest gain, the median error 1 to 1.5 times lower. That is the scale of
   what the whole spectrum buys at a fixed degree: the least-squares optimum beats Chebyshev 36 by 0.35 to 0.55 digits,
   about 1.5 times in error. A larger gain would mean the moments do more than shape a fixed-degree fit.

## Launch (Thomas; commit and pull the new files first)

The new files are `src/utils/realistic_spectra.py`, `src/model/logm_moments.py`, `src/train_logm_step2r.py`,
`src/scripts/train_logm_step2r.sh` and `phase1_logm/slurm/step2r.sbatch`. No existing file changes, so no edit batch.
8 runs (4 arms × 2 seeds); with 4 at a time, about 8 hours in two rounds. A and B go first:

```bash
for S in 8000 8100; do
  sbatch --time=24:00:00 --export=ALL,STEP2_SEED=$S,INPUT_MODE=extremes phase1_logm/slurm/step2r.sbatch
  sbatch --time=24:00:00 --export=ALL,STEP2_SEED=$S,INPUT_MODE=interval phase1_logm/slurm/step2r.sbatch
done
for S in 8000 8100; do
  sbatch --time=24:00:00 --export=ALL,STEP2_SEED=$S,REALISTIC_SHARE=0,MOMENTS=4 phase1_logm/slurm/step2r.sbatch
  sbatch --time=24:00:00 --export=ALL,STEP2_SEED=$S,MOMENTS=4 phase1_logm/slurm/step2r.sbatch
done
```

First check, about 15 minutes after the start: each run's `stdout.log`, under
`checkpoints/randnla/logm_step2/quadratic_T10_exact_input_log/*/w_0.3_eps_0.5/real_*/`, should show "Training set:
(200, 500, 2003)", a take-off line of about −1.8 to −1.9, and an epoch 0 objective of about −10 to −11, rising after.

## Results

(To come.)
