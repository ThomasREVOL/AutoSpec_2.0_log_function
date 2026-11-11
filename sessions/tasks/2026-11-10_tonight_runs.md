# Tonight's runs, 10 November (head's proposal, for Thomas)

Two questions from today's meeting can be tested with the step 2 trainer as it is, plus one small edit.

## A. More and fewer steps (T = 6, 15, 20): the learned method's cost against accuracy

**Why.**
- Oleg asked for the comparison at fixed accuracy, and Code's part 1 shows the learned models exist only at 10
  products, so they appear as one point.
- At that point Chebyshev with true extremes (by Paterson-Stockmeyer) needs only 14 to 18 products.
- Models at other step counts give the learned method its own curve of products against accuracy. That answers Oleg
  directly, and it is decision 6 (accuracy against cost) and Oleg's "20 steps" remark of 9 November.

**Hypotheses (written before the runs).**
1. The error falls with T at every κ. The quadratic step can double the degree at each step, while Paterson-Stockmeyer
   reaches degree d in about 2√d products. So the learned advantage over Chebyshev should grow with T: at T = 20 the
   learned accuracy should need more than 2 times 20 products of Chebyshev from κ = 1e3 up.
   - Refuted if, at T = 20, Chebyshev reaches the learned accuracy in fewer than 30 products from κ = 1e3 up.
2. Failures against s_1024 (still the loss reference, unchanged so that the runs compare) fall below the 1.7 to 1.9%
   of T = 10 at T = 15 and 20, from κ = 1e2 to 1e3 first.
   - Below κ = 1e2 they fall less, since step 1 showed that this band is limited by how precisely the network sets the
     coefficients, not by depth.
3. T = 6 is worse than T = 10 in every band, and gives the low end of the curve.

**Risks.**
- Deeper recurrences may degenerate (F35: the states' range grows by squaring). The range is logged and the hinge stays
  off; any run with a plateau range above 12 is reported, not hidden.
- Start-up may be slower at T = 20.

**What the runs cannot test.** The 1-in-20 trap rate (2 seeds per T).

## B. Penalty weight 1 at T = 10 (Oleg: "look at the loss and add the penalty term")

**Why.** Oleg's objective is uniformity over κ, with fewer than 0.1% of matrices worse than s_1024 in every band
(worklist D150).

**Hypothesis (written before the runs).**
- The penalty already dominates the small-κ matrices. There log r is about +10, so with w = 0.3 the penalty is about 30
  per matrix, and its gradient is about 7 times that of a matrix beating the reference.
- So w = 1 should help from κ = 1e2 to 1e3 (failures in that band down by a third or more) and cost 10 to 30% at large
  κ, as w = 1 did in step 1.
- Below κ = 1e2 it should not change the 100% failures. If it does, weighting was the limit after all.

## The edit (Thomas applies it; the step 2 launcher fixes T at 10)

### 1. `src/scripts/train_logm_step2.sh`

Before:
```bash
    --T 10 \
```
After:
```bash
    --T "${STEP2_T:-10}" \
```

### 2. `phase1_logm/slurm/step2.sbatch`

Before:
```bash
# RANGE_QUANTILE (0.1), STOP_AFTER (empty; a number of epochs for a smoke run).
```
After:
```bash
# RANGE_QUANTILE (0.1), STOP_AFTER (empty; a number of epochs for a smoke run), STEP2_T (10, the number of steps).
```

Before:
```bash
export RANGE_TAU=${RANGE_TAU:-12} RANGE_QUANTILE=${RANGE_QUANTILE:-0.1} STOP_AFTER=${STOP_AFTER:-}
TAG="${TR}_in${INPUT_TRANSFORM}_w${PENALTY_WEIGHT}
```
After:
```bash
export RANGE_TAU=${RANGE_TAU:-12} RANGE_QUANTILE=${RANGE_QUANTILE:-0.1} STOP_AFTER=${STOP_AFTER:-} STEP2_T=${STEP2_T:-10}
TAG="${TR}_T${STEP2_T}_in${INPUT_TRANSFORM}_w${PENALTY_WEIGHT}
```
(Only the start of the TAG line changes; the rest of the line stays as it is.)

Before:
```bash
-path "*/${TR}_T10_exact_input_${INPUT_TRANSFORM}/*"
```
After:
```bash
-path "*/${TR}_T${STEP2_T}_exact_input_${INPUT_TRANSFORM}/*"
```

With STEP2_T unset, every run is exactly as before; only the spectra cache folder's name gains `_T10`.

## After applying

Locally, in the autospec environment:
```powershell
& "$env:USERPROFILE\miniconda3\envs\autospec\python.exe" -m unittest discover -s src/test -p "test_*.py"
```
Then commit the two files (with the new results files and tools of today if you like), push, and pull on the cluster.

## Launch (8 jobs; Slurm runs 4 at a time and queues the rest)

```bash
cd ~/autospec_project/AutoSpec_2.0_log_function
for S in 8000 8100; do sbatch --time=24:00:00 --export=ALL,TRANSITION=quadratic,STEP2_SEED=$S,STEP2_T=20 phase1_logm/slurm/step2.sbatch; done
for S in 8000 8100; do sbatch --time=24:00:00 --export=ALL,TRANSITION=quadratic,STEP2_SEED=$S,STEP2_T=15 phase1_logm/slurm/step2.sbatch; done
for S in 8000 8100; do sbatch --time=12:00:00 --export=ALL,TRANSITION=quadratic,STEP2_SEED=$S,PENALTY_WEIGHT=1 phase1_logm/slurm/step2.sbatch; done
for S in 8000 8100; do sbatch --time=12:00:00 --export=ALL,TRANSITION=quadratic,STEP2_SEED=$S,STEP2_T=6 phase1_logm/slurm/step2.sbatch; done
```
Expected durations at about 11 s per epoch for T = 10, scaling with T: T = 20 about 8 h, T = 15 about 6 h, T = 10 about
4 h, T = 6 about 2.5 h. Everything should finish by tomorrow midday. Seeds 8000 and 8100 pair with
`job_summary/2026-11-10/s2_first`.

Check after about 15 minutes, on the first T = 20 job:
```bash
tail -n 5 "$(find checkpoints/randnla/logm_step2 -path '*quadratic_T20*' -path '*seed_8000*' -name stdout.log)"
```
Expected: the "Training set" line, the references (s_11 about −1.85), the epoch 0 evaluation (an objective around −10),
then it rising. A traceback or NaN: cancel all with `scancel -u revol-24` and send the log.

No `git pull` on the cluster until all 8 finish.
