#!/bin/bash
#SBATCH --job-name=logm-step2
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1 
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_step2_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_step2_%j.err

# One step 2 run (phase1_logm/DESIGN_STEP2.md), judged at the end by the usability rule through
# phase1_logm/tools/report_backbones.py --check (which exits 1 for a run that is not usable, so Slurm then marks the
# job FAILED: that is a verdict, not a crash).
# Required: TRANSITION (quadratic or linear) and STEP2_SEED. Optional, with the settled defaults: STEP2_EPOCHS (1300),
# WARMUP (0.1), PENALTY_WEIGHT (0.3), SCALE_EPS (0.5), INPUT_TRANSFORM (log), RANGE_HINGE_WEIGHT (0), RANGE_TAU (12),
# RANGE_QUANTILE (0.1), STOP_AFTER (empty; a number of epochs for a smoke run), STEP2_T (10, the number of steps).
#   sbatch --export=ALL,TRANSITION=quadratic,STEP2_SEED=8000 phase1_logm/slurm/step2.sbatch
# The same seed as a step 1 run gives the same spectra and starting network (src/train_logm_step2.py).

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1

TR=${TRANSITION:?set TRANSITION}; SEED=${STEP2_SEED:?set STEP2_SEED}
export TRANSITION STEP2_SEED STEP2_EPOCHS=${STEP2_EPOCHS:-1300} WARMUP=${WARMUP:-0.1} PENALTY_WEIGHT=${PENALTY_WEIGHT:-0.3}
export SCALE_EPS=${SCALE_EPS:-0.5} INPUT_TRANSFORM=${INPUT_TRANSFORM:-log} RANGE_HINGE_WEIGHT=${RANGE_HINGE_WEIGHT:-0}
export RANGE_TAU=${RANGE_TAU:-12} RANGE_QUANTILE=${RANGE_QUANTILE:-0.1} STOP_AFTER=${STOP_AFTER:-} STEP2_T=${STEP2_T:-10}
TAG="${TR}_T${STEP2_T}_in${INPUT_TRANSFORM}_w${PENALTY_WEIGHT}_eps${SCALE_EPS}_wu${WARMUP}_rh${RANGE_HINGE_WEIGHT}_tau${RANGE_TAU}_q${RANGE_QUANTILE}_e${STEP2_EPOCHS}${STOP_AFTER:+_stop${STOP_AFTER}}_seed_${SEED}"
echo "########## step 2: ${TAG} ##########"

# its own spectra cache, with every option in the name: the cache file name has no seed, and several jobs run at once
export DATA_DIR=../data/logm_step2_runs/${TAG}
rm -rf "data/logm_step2_runs/${TAG}"

bash ./src/scripts/train_logm_step2.sh

# the run's folder (src/train_logm_step2.py, run_name); the numbers must be written as Python prints them (0.3, 0.5, 12)
SEG="w_${PENALTY_WEIGHT}_eps_${SCALE_EPS}"; [ "$RANGE_HINGE_WEIGHT" != 0 ] && SEG="${SEG}_rangehinge_${RANGE_HINGE_WEIGHT}_tau_${RANGE_TAU}"
RUN=$(dirname "$(find checkpoints/randnla/logm_step2 -path "*/${TR}_T${STEP2_T}_exact_input_${INPUT_TRANSFORM}/*" -path "*/${SEG}/*" -path "*_epochs_${STEP2_EPOCHS}/*" -path "*_warmup_${WARMUP}_wd_*" -path "*/seed_${SEED}/*" -name stdout.log | head -1)")
grep "^Plateau" "$RUN/stdout.log"
python phase1_logm/tools/report_backbones.py --check "$RUN"
