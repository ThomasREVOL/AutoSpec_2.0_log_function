# Step 2: the first runs (hypotheses, written before the launch)

Code, 9 November, for the head and then Thomas. The design is `phase1_logm/DESIGN_STEP2.md` (section 8); the
measurements behind the numbers below are in `step2_floor_and_spread.md`.

## The runs

The settled configuration:
- **Configuration:** exact state with the true scale, log input, loss log r + 0.3 max(0, log r)² against s_1024 floored
  at δ_f = 2^-20, scaling ε = 0.5, 1300 epochs with the 130-epoch warm-up, range logged and the hinge off.
- **Rule:** a collapse is a plateau evaluation with more than 1% of the held-out matrices worse than s_11, and the
  take-off line is s_11.
- **Quadratic arm:** seeds 8000 to 8300, paired with `job_summary/2026-11-06/q1300_inlog` (the same spectra and starting
  network).
- **Linear arm:** seeds 6000 and 7000, paired with `job_summary/2026-11-06/l1300_inlog`.
- Same seed, same spectra and starting network: checked locally for seed 8100 (dimension 100 spectra and the network
  equal step 1's, bit for bit). The training subset follows from repeating step 1's random draws, which was not tested
  directly.

References on the held-out half (digits over s_1024). The test set depends on the seed, as in step 1 (it is drawn
after the training spectra), so each run prints its own; on seed 8000's (quadratic smoke run), and 6000's in brackets:

| reference | held-out objective |
|---|---|
| s_11 (the take-off line) | -1.82 (-1.90) |
| Chebyshev 11, exact interval | -0.63 (-0.70) |
| Chebyshev 36, exact interval | +0.89 (+0.87) |

## Hypotheses (section 8, with numbers)

1. **Both arms train.** All 6 runs are usable and take off; the take-off comes in the warm-up (the smoke run passed the
   line at epoch 1).
2. **Both beat s_11 clearly.**
   - The linear arm ends within 0.1 digits of Chebyshev 11 (held-out objective -0.73 to -0.53). Its optimum at that
     degree is Chebyshev 11 on the exact interval, as in step 1, where it reached 99% of it.
   - It is worse than s_1024 on more than 90% of the held-out matrices (Chebyshev 11: 639 of 640).
3. **The quadratic arm beats the linear arm by more than 1 digit**, most at large κ.
   - Its held-out objective is above 0 (better than s_1024 on average) and plausibly near or above Chebyshev 36 (+0.89).
   - It is worse than s_1024 on fewer than half of the held-out matrices.
4. **Failures against s_1024 concentrate at small κ.** More than 90% of the quadratic arm's lie below κ = 1e3, where the
   floored reference is 6 to 10 decades beyond any 10-product method (`step2_floor_and_spread.md`, section 2).
5. **No degeneration in the plateau.** No held-out matrix has a states range above 12 decades (10% quantile) in the
   plateau. Transient ones in the first epochs are possible (the smoke run had one at epoch 1).

What the runs can test: all five, with the usual limit of 4 and 2 seeds. They cannot test the 1-in-20 trap rate.

After the runs (Code): Part D's failures by κ band and size, the edge (spectra mapped to κ = 3e5 and 1e6), and the dense
grid between and beyond the eigenvalues, with tools adapted to the logarithm.

## Order

1. Thomas applies `sessions/tasks/2026-11-09_step2_edits.md` and runs the tests, commits (with the new files listed
   there and below), and pulls on the cluster.
2. **Cluster smoke run**: 20 epochs on each arm, the full data, to check the job script, the spectra cache, the memory
   and the time per epoch:

```bash
sbatch --time=01:00:00 --export=ALL,TRANSITION=quadratic,STEP2_SEED=8000,STEP2_EPOCHS=20 phase1_logm/slurm/step2.sbatch
sbatch --time=01:00:00 --export=ALL,TRANSITION=linear,STEP2_SEED=6000,STEP2_EPOCHS=20 phase1_logm/slurm/step2.sbatch
```

   Expected:
   - "Training set: (200, 500, 2003)" in each log;
   - an objective rising from about -10 (quadratic) at epoch 0;
   - a Plateau line;
   - report_backbones' check printing a take-off line of about -1.8.
   A 20-epoch run may be judged not usable (its plateau is short); that is not a failure of the smoke test.
3. **The 6 runs**, in two waves under the 4-job limit:

```bash
for S in 8000 8100 8200 8300; do sbatch --export=ALL,TRANSITION=quadratic,STEP2_SEED=$S phase1_logm/slurm/step2.sbatch; done
# when two of them have finished:
for S in 6000 7000; do sbatch --export=ALL,TRANSITION=linear,STEP2_SEED=$S phase1_logm/slurm/step2.sbatch; done
```

   `--time=12:00:00` is the job script's default. The time per epoch from the smoke run will tell whether it suffices.
   No `git pull` on the cluster until all 6 finish.

## Results

(To come.)
