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

## Results: arms C1 and C2 (moments), 12 November

- **Tables:** `job_summary/2026-11-12/step2r_eval.md`, with all arms. The A and B numbers below are unchanged.
- **Pairing:** C1 and C2 are not paired with s2_first or A (see above). Comparisons are between arms, over 2 seeds.

### Training

| run | plateau median, digits over s_1024 | take-off epoch | plateau range, max | evaluations above τ = 12 | largest training penalty |
|---|---|---|---|---|---|
| C1, seed 8000 | 2.29 | 16 | 3.5 | 17 (the last at epoch 458) | 947 (epoch 3) |
| C1, seed 8100 | 2.41 | 14 | 3.0 | 12 (up to epoch 13) | 1.2e3 (epoch 7) |
| C2, seed 8000 | 1.26 | 10 | 3.0 | 15 (the last at epoch 65) | 993 (epoch 2) |
| C2, seed 8100 | 1.35 | 12 | 4.5 | 22 (the last at epoch 30) | 1.1e3 (epoch 37) |

All usable, none collapsed. C1 scores higher on the generator's held-out half than any step 2 model at T = 10 so far
(s2_first: 1.92 and 2.09).

### Built set: median error per band (median over seeds)

| κ band | s2 | C1 | s2 / C1 | Chebyshev products for C1's error | C2 | A |
|---|---|---|---|---|---|---|
| below 1e2 | 2.4e-4 | 2.6e-4 | 0.9 | 7 | 4.7e-4 | 3.2e-4 |
| 1e2 to 3e2 | 3.3e-4 | 3.3e-4 | 1.0 | 10 | 9.8e-4 | 1.2e-3 |
| 3e2 to 1e3 | 7.9e-4 | 5.7e-4 | 1.4 | 14 | 3.1e-3 | 3.4e-3 |
| 1e3 to 1e4 | 5.4e-3 | 3.2e-3 | 1.7 | 16 | 1.3e-2 | 1.5e-2 |
| 1e4 to 3e4 | 1.8e-2 | 1.3e-2 | 1.4 | 18 | 3.2e-2 | 3.4e-2 |
| 3e4 to 1e5 | 3.0e-2 | 2.4e-2 | 1.25 | 20 | 4.7e-2 | 4.9e-2 |
| above 1e5 (6) | 4.2e-2 | 3.5e-2 | 1.2 | 20 | 5.8e-2 | 6.1e-2 |

- **C1 is the most accurate T = 10 model on the generator's spectra:**
  - 1.25 to 1.7 times lower error than s2_first from κ = 3e2 up;
  - 1.7% of matrices worse than s_1024 on both seeds, against 1.8%;
  - Chebyshev with the true extremes needs 16 to 20 products for its error from κ = 1e3 up (s2_first: 16 to 18).
- **C2 is no better than A**, and like A it is worse than s2_first from κ = 1e2 up.

### T94's 25 realistic matrices

| | divergences, κ ≤ 1e5 | κ = 1e6 | median error, κ = 1e2 / 1e3 / 1e4 / 1e5 / 1e6 |
|---|---|---|---|
| s2int | 0 of 40 | 0 of 10 | 2.0e-4 / 2.6e-3 / 1.9e-2 / 6.2e-2 / 0.12 |
| A | 0 of 40 | 0 of 10 | 1.8e-4 / 7.0e-3 / 3.1e-2 / 9.5e-2 / 0.16 |
| B | 0 of 40 | 0 of 10 | 2.3e-4 / 4.1e-3 / 2.0e-2 / 6.5e-2 / 0.16 |
| C1 | 27 of 40 | 10 of 10 | diverges |
| C2 | 0 of 40 | 0 of 10 | 1.9e-4 / 7.8e-3 / 3.2e-2 / 0.10 / 0.22 |

Per matrix at κ ≤ 1e5: C2 / A median 1.07 (0.66 to 3.74; above 1 on 13 of 20); C2 / B median 1.60 (above 1 on 17 of
20).

### Hypotheses 6 and 7

6. **C1 against s2_first on built spectra (within 20% in every band): refuted, in C1's favour.**
   - C1 is 1.25 to 1.7 times more accurate from κ = 3e2 up, and level below.
   - The second half holds, more strongly than predicted: C1 diverges on 37 of the 50 model-matrix pairs, more than s2_first
     as trained (28). Its moments, like the 5 + 5 extremes, meet values training never showed.
7. **C2 against A on the realistic matrices (1 to 1.5 times lower error): refuted.** The median ratio is 1.07 the wrong way.
   C2 is also 1.6 times worse than B.

### Reading, all four arms

- **The moments carry information the network can use, on the spectra it was trained on.** C1 is the first input that
  beats λmin and λmax on the generator's spectra: up to 1.7 times lower error at the same 10 products. Caveat: C1 is not
  paired with s2_first, so part of the gap could be the different starting network. The 2 seeds agree, both above
  s2_first's best seed.
- **On the realistic mix, nothing beats the interval input.** Every arm trained on the mix (A, B, C2, and Q, R in
  `step2_feature_inputs.md`) is worse than s2_first with the interval input, on the realistic matrices and on the built
  set.
  - Two candidate causes, tested in `step2_mix_and_width.md`:
    - the mix's κ distribution: 26 to 34% of its realistic spectra have κ below 1e2, where no model beats s_1024 (the
      generator: 0 to 12%);
    - the network's capacity. Its coefficient blocks are 11 wide (`relu_mlp_norm` ignores `hid_dim`; found 5 November).
- **For the slides:**
  - The method on realistic matrices is s2_first with the interval input: no divergence, and the best accuracy there.
  - If one line on richer inputs is wanted: moments of the spectrum cut the error up to 1.7 times on in-distribution
    matrices, but do not yet transfer to realistic shapes.

## Results: arms A and B

- **Tools:** `phase1_logm/tools/step2/step2r_eval.py` and `report_backbones.py`. Models copied to
  `job_summary/2026-11-12/s2r_A` and `s2r_B`. Tables: `job_summary/2026-11-12/step2r_eval_AB.md`.
- **Comparisons:** s2_first at the same seeds (8000, 8100), as trained ("s2") and with the interval input ("s2int",
  T94's post-hoc variant).
- **Check:** s2 and s2int reproduce T94's errors per seed to 2e-11.

### Training

| run | plateau median, digits over s_1024 | take-off epoch | plateau range, max (decades) | evaluations above τ = 12 | largest training penalty |
|---|---|---|---|---|---|
| A, seed 8000 | 1.07 | 9 | 3.2 | 12 (the last at epoch 79) | 326 (epoch 1) |
| A, seed 8100 | 1.46 | 11 | 3.2 | 9 (up to epoch 9) | 2.6e3 (epoch 6) |
| B, seed 8000 | 1.64 | 14 | 4.1 | 0 | 266 (epoch 7) |
| B, seed 8100 | 1.28 | 8 | 3.8 | 6 (up to epoch 6) | 3.4e3 (epoch 4) |
| s2_first, 8000 / 8100 | 1.92 / 2.09 | 8 / 14 | 3.6 / 3.3 | | |

All 4 runs are usable and took off; none collapsed.

### T94's 25 realistic dense matrices

Divergences (error above 1), model-matrix pairs:

| | κ ≤ 1e5 | κ = 1e6 |
|---|---|---|
| s2 (as trained) | 22 of 40 | 6 of 10 |
| s2int | 0 of 40 | 0 of 10 |
| A | 0 of 40 | 0 of 10 |
| B | 0 of 40 | 0 of 10 |

Median error over the 5 families, per κ (each family: the median over seeds):

| κ | s2int | A | B |
|---|---|---|---|
| 1e2 | 2.0e-4 | 1.8e-4 | 2.3e-4 |
| 1e3 | 2.6e-3 | 7.0e-3 | 4.1e-3 |
| 1e4 | 1.9e-2 | 3.1e-2 | 2.0e-2 |
| 1e5 | 6.2e-2 | 9.5e-2 | 6.5e-2 |
| 1e6 | 0.12 | 0.16 | 0.16 |

Per matrix at κ ≤ 1e5 (20 matrices):
- A / s2int: median 1.47 (0.13 to 6.25); above 2 on 9 matrices, below 1 on 3.
- A / B: median 1.56 (0.13 to 3.48); above 2 on 2 matrices, below 1 on 4.
- B / s2int: median 1.59 (0.60 to 2.47); above 2 on 3 matrices, below 1 on 8.

### Built set (10,240 spectra, dimension 1000), median error per band (median over seeds)

| κ band | s2 | A | B | A / s2 | B / s2 |
|---|---|---|---|---|---|
| below 1e2 | 2.4e-4 | 3.2e-4 | 1.9e-4 | 1.3 | 0.8 |
| 1e2 to 3e2 | 3.3e-4 | 1.2e-3 | 5.8e-4 | 3.6 | 1.8 |
| 3e2 to 1e3 | 7.9e-4 | 3.4e-3 | 1.5e-3 | 4.3 | 1.9 |
| 1e3 to 1e4 | 5.4e-3 | 1.5e-2 | 1.1e-2 | 2.8 | 2.0 |
| 1e4 to 3e4 | 1.8e-2 | 3.4e-2 | 3.5e-2 | 1.9 | 1.9 |
| 3e4 to 1e5 | 3.0e-2 | 4.9e-2 | 5.7e-2 | 1.6 | 1.9 |

Worse than s_1024 overall: A 2.9% and 2.3%, B 1.9% and 2.1%, s2 1.8%. The excess is all from κ = 1e2 to 1e3 (A seed 8000:
78.8% of the 1e2 to 3e2 band, against 33%).

### Hypotheses

1. **Training (within 0.3 digits of s2_first): refuted.** A is 0.86 and 0.64 digits lower, B 0.29 and 0.81. The
   generator's half of the training data is not enough to keep s2_first's accuracy on the generator's spectra.
2. **A on the realistic matrices: holds.**
   - There is no divergence, even at κ = 1e6.
   - The median error is 1.47 times s2int's (the line was 2). But it is above 2 on 9 of 20 matrices.
3. **A against B (within 1.3 times): refuted, in the opposite direction.** B, the interval input, is 1.56 times *more*
   accurate than A, the 5 + 5 input. Training on realistic shapes does not teach the network to use the extra
   eigenvalues; they cost accuracy.
4. **κ = 1e6 (0.07 or less): refuted.** A and B are at 0.16, worse than s2int's 0.12.
5. **Built set (within 1.5 times of s2_first in every band): refuted.** A is 1.6 to 4.3 times worse from κ = 1e2 up, B
   1.8 to 2.0 times.

### Reading (A and B)

- **Training on realistic shapes does remove the divergences**, which was the aim.
- **But it removes them no better than the post-hoc interval input on s2_first, and costs accuracy:**
  - s2int has no divergence either;
  - s2int is as accurate as or more accurate than A and B on the realistic matrices, and as accurate as s2 on the built
    set.
- **The extra eigenvalues do not help even when training shows shapes where they differ.** B beats A on both test sets.
  So with this input and this training, the 4 extra extremes carry nothing the network can use. They are only a way to
  meet an input it has not seen.
- For the slides: the method as it stands should be presented with the interval input, which does not diverge. Whether
  spectral information beyond λmin and λmax helps is the question for C1 and C2 (moments), and later for quantiles or
  Ritz values.
