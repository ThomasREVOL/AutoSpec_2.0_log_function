#!/bin/bash
#SBATCH --job-name=logm-backbone
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_backbone_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_backbone_%j.err

# One backbone run of the logarithm task, judged at the end by the Phase 1 usability rule
# (src/utils/plateau.py, through phase1_logm/tools/report_backbones.py --check).
# Variables: TRANSITION and BACKBONE_SEED (required), BACKBONE_EPOCHS (default 1300), STATE_NORM (default rms).
#   sbatch --time=02:00:00 --export=ALL,TRANSITION=quadratic,BACKBONE_SEED=8000,BACKBONE_EPOCHS=400 phase1_logm/slurm/backbone.sbatch
# Two jobs with the same seed see the same spectra and sketches and start from the same networks.

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1

TR=${TRANSITION:?set TRANSITION}; BS=${BACKBONE_SEED:?set BACKBONE_SEED}
export BACKBONE_EPOCHS=${BACKBONE_EPOCHS:-1300} STATE_NORM=${STATE_NORM:-rms}
export BACKBONE_LAYERS=10 BACKBONE_LR=0.0005 BACKBONE_LOSS=log_ratio_exp_cond_8
echo "########## ${TR} arm, seed ${BS}, ${BACKBONE_EPOCHS} epochs ##########"

# its own spectra cache: the cache file name has no seed, and several jobs run at once
export DATA_DIR=../data/logm_runs/${TR}_e${BACKBONE_EPOCHS}_seed_${BS}
rm -rf "data/logm_runs/${TR}_e${BACKBONE_EPOCHS}_seed_${BS}"

bash ./src/scripts/train_logm_backbone.sh

RUN=$(dirname "$(find checkpoints/randnla/logm_backbone -path "*iter_10_${TR}_${STATE_NORM}_*" -path "*_epochs_${BACKBONE_EPOCHS}/*" -path "*/seed_${BS}/*" -name stdout.log | head -1)")
grep "^Plateau" "$RUN/stdout.log"
python phase1_logm/tools/report_backbones.py --check "$RUN"
