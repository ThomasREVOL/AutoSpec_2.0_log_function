#!/bin/bash
#SBATCH --job-name=logm-step2r
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_step2r_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_step2r_%j.err

# One step 2 run on realistic spectrum shapes (src/train_logm_step2r.py; sessions/tasks/2026-11-11_realistic_training.md),
# judged at the end by the usability rule through phase1_logm/tools/report_backbones.py --check (exit 1 for a run that is
# not usable, so Slurm marks the job FAILED: a verdict, not a crash).
# As step2.sbatch, plus REALISTIC_SHARE (0.5), INPUT_MODE (extremes or interval) and MOMENTS (0, or K > 0 for the
# moment input of src/model/logm_moments.py). Required: STEP2_SEED.
#   sbatch --export=ALL,STEP2_SEED=8000,INPUT_MODE=extremes phase1_logm/slurm/step2r.sbatch

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1

export TRANSITION=${TRANSITION:-quadratic}
TR=$TRANSITION; SEED=${STEP2_SEED:?set STEP2_SEED}
export STEP2_SEED STEP2_EPOCHS=${STEP2_EPOCHS:-1300} WARMUP=${WARMUP:-0.1} PENALTY_WEIGHT=${PENALTY_WEIGHT:-0.3}
export SCALE_EPS=${SCALE_EPS:-0.5} INPUT_TRANSFORM=${INPUT_TRANSFORM:-log} RANGE_HINGE_WEIGHT=${RANGE_HINGE_WEIGHT:-0}
export RANGE_TAU=${RANGE_TAU:-12} RANGE_QUANTILE=${RANGE_QUANTILE:-0.1} STOP_AFTER=${STOP_AFTER:-} STEP2_T=${STEP2_T:-10}
export REALISTIC_SHARE=${REALISTIC_SHARE:-0.5} INPUT_MODE=${INPUT_MODE:-extremes} MOMENTS=${MOMENTS:-0}
MOMSEG=""; [ "$MOMENTS" != 0 ] && MOMSEG="_mom${MOMENTS}"
TAG="${TR}_T${STEP2_T}_real${REALISTIC_SHARE}_${INPUT_MODE}${MOMSEG}_w${PENALTY_WEIGHT}_e${STEP2_EPOCHS}${STOP_AFTER:+_stop${STOP_AFTER}}_seed_${SEED}"
echo "########## step 2, realistic shapes: ${TAG} ##########"

# its own spectra cache (the generator's spectra; the realistic ones are drawn in memory)
export DATA_DIR=../data/logm_step2r_runs/${TAG}
rm -rf "data/logm_step2r_runs/${TAG}"

bash ./src/scripts/train_logm_step2r.sh

# the run's folder (src/train_logm_step2r.py, run_name)
RUN=$(dirname "$(find checkpoints/randnla/logm_step2 -path "*/${TR}_T${STEP2_T}_exact_input_${INPUT_TRANSFORM}/*" -path "*/real_${REALISTIC_SHARE}_in_${INPUT_MODE}${MOMSEG}/*" -path "*_epochs_${STEP2_EPOCHS}/*" -path "*/seed_${SEED}/*" -name stdout.log | head -1)")
grep "^Plateau" "$RUN/stdout.log"
python phase1_logm/tools/report_backbones.py --check "$RUN"
