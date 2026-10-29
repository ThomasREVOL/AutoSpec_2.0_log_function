#!/bin/bash
#SBATCH --job-name=logm-step1
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_step1_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_step1_%j.err

# Step 1 of Phase 1 (T59): does the quadratic transition train, with nothing else changed?
# One job per arm and seed:
#   sbatch --export=ALL,TRANSITION=quadratic,BACKBONE_SEED=6000 phase1_logm/slurm/step1_backbone.sbatch
# Two jobs with the same seed see the same spectra and sketches and start from the same networks,
# so the two arms differ only in the transition.

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1

TR=${TRANSITION:?set TRANSITION}; BS=${BACKBONE_SEED:?set BACKBONE_SEED}
echo "########## step 1: ${TR} arm, seed ${BS} ##########"

# its own spectra cache: the cache file name has no seed, and four jobs run at once
export DATA_DIR=../data/logm_step1/${TR}_seed_${BS}
rm -rf "data/logm_step1/${TR}_seed_${BS}"

export STATE_NORM=rms BACKBONE_LAYERS=10 BACKBONE_EPOCHS=1300 BACKBONE_LR=0.0005 BACKBONE_LOSS=log_ratio_exp_cond_8
bash ./src/scripts/train_logm_backbone.sh

RUN=$(dirname "$(find checkpoints/randnla/logm_backbone -path "*iter_10_${TR}_rms_*" -path "*/seed_${BS}/*" -name stdout.log | head -1)")
grep "^Last best save" "$RUN/stdout.log"
python tools/screen_models.py --check "$RUN"
