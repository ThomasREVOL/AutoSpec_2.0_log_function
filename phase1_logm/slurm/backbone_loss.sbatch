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

# backbone.sbatch with the loss as a variable: BACKBONE_LOSS (default log_ratio_exp_cond_8, the step 1
# loss, so that leaving it out gives backbone.sbatch's run). First use: log_ratio_exp, step 1's loss
# without the cond(P) penalty (phase1_logm/results/step1_loss_balance.md).
#   sbatch --time=04:00:00 --export=ALL,TRANSITION=quadratic,BACKBONE_SEED=8000,BACKBONE_LOSS=log_ratio_exp phase1_logm/slurm/backbone_loss.sbatch
# Same seed, same spectra and starting network as backbone.sbatch's run; the checkpoint folder differs by
# its loss_<name> level, and the spectra cache by its name.

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1

TR=${TRANSITION:?set TRANSITION}; BS=${BACKBONE_SEED:?set BACKBONE_SEED}
export BACKBONE_EPOCHS=${BACKBONE_EPOCHS:-1300} STATE_NORM=${STATE_NORM:-rms} BACKBONE_LOSS=${BACKBONE_LOSS:-log_ratio_exp_cond_8}
export BACKBONE_LAYERS=10 BACKBONE_LR=0.0005
# the small-kappa arms (sessions/tasks/2026-11-05_small_kappa.md): MAX_KAPPA filters the spectra, HID_DIM widens
# the coefficient network; both are empty or 16 by default, which leaves every name below as it was
export MAX_KAPPA=${MAX_KAPPA:-} HID_DIM=${HID_DIM:-16}
ARM=${MAX_KAPPA:+_k${MAX_KAPPA}}; [ "$HID_DIM" != 16 ] && ARM=${ARM}_h${HID_DIM}
# the composition start and the log input (sessions/tasks/2026-11-05_composition_start.md), none by default
export COEFF_BASE=${COEFF_BASE:-none} INPUT_TRANSFORM=${INPUT_TRANSFORM:-none}
[ "$COEFF_BASE" != none ] && ARM=${ARM}_${COEFF_BASE}; [ "$INPUT_TRANSFORM" != none ] && ARM=${ARM}_in${INPUT_TRANSFORM}
# the warm-up's share of the epochs, 0.1 by default; written as Python prints it (0.001, 0.0), since the run's folder
# name carries it (_warmup_<value>_wd_)
export WARMUP=${WARMUP:-0.1}
[ "$WARMUP" != 0.1 ] && ARM=${ARM}_w${WARMUP}
echo "########## ${TR} arm, seed ${BS}, ${BACKBONE_EPOCHS} epochs, loss ${BACKBONE_LOSS}, max kappa ${MAX_KAPPA:-none}, hid_dim ${HID_DIM}, coeff base ${COEFF_BASE}, input ${INPUT_TRANSFORM}, warmup ${WARMUP} ##########"

# its own spectra cache: the cache file name has no seed, and several jobs run at once
export DATA_DIR=../data/logm_runs/${TR}_${STATE_NORM}${ARM}_e${BACKBONE_EPOCHS}_${BACKBONE_LOSS}_seed_${BS}
rm -rf "data/logm_runs/${TR}_${STATE_NORM}${ARM}_e${BACKBONE_EPOCHS}_${BACKBONE_LOSS}_seed_${BS}"

bash ./src/scripts/train_logm_backbone.sh

SHIFT=shift_0.0${MAX_KAPPA:+_maxkappa_*}
[ "$COEFF_BASE" != none ] && SHIFT=${SHIFT}_base_${COEFF_BASE}; [ "$INPUT_TRANSFORM" != none ] && SHIFT=${SHIFT}_input_${INPUT_TRANSFORM}
RUN=$(dirname "$(find checkpoints/randnla/logm_backbone -path "*/${SHIFT}/*" -path "*iter_10_${TR}_${STATE_NORM}_*" -path "*_epochs_${BACKBONE_EPOCHS}/*" -path "*/loss_${BACKBONE_LOSS}/*" -path "*_warmup_${WARMUP}_wd_*" -path "*/hid_dim_${HID_DIM}/*" -path "*/seed_${BS}/*" -name stdout.log | head -1)")
grep "^Plateau" "$RUN/stdout.log"
python phase1_logm/tools/report_backbones.py --check "$RUN"
