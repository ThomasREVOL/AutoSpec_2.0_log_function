#!/bin/bash
#SBATCH --job-name=autospec-wobj-emb
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/wobj_emb_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/wobj_emb_%j.err

set -u
source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export SUITESPARSE="$HOME/suitesparse"; mkdir -p "$SUITESPARSE"

LOSS="${WOBJ_LOSS:-log_ratio_exp_wobj_neumann}"
bash ./src/scripts/slurm/preflight_wobj.sh "$LOSS" --skip-collision || exit 1

echo "=== embedding | loss=${LOSS} | seeds ${BB_SEED:-6000}/${HD_SEED:-42} ==="

# BACKBONE_LR, BACKBONE_EPOCHS, BACKBONE_LOSS and BACKBONE_SEED do NOT configure
# anything here -- together they reconstruct the backbone's checkpoint path
# (train_linsolve_embedding.py line 202) and must match the backbone run exactly.
# The head's own settings are the HEAD_* variables.
# One export per line: a trailing backslash followed by a blank line silently
# truncates the statement, and bash -n does not flag it.
export BACKBONE_LAYERS="${BB_LAYERS:-10}"
export BACKBONE_LR="0.0005"
export BACKBONE_EPOCHS="1300"
export BACKBONE_SEED="${BB_SEED:-6000}"
export BACKBONE_LOSS="${LOSS}"
export BACKBONE_CKPT="best"
export HEAD_SEED="${HD_SEED:-42}"
export HEAD_LR="0.001"
export HEAD_EPOCHS="500"
export HEAD_INPUT_DIM="20"
export HEAD_LOSS="${LOSS}"

# fail in one second with a clear message rather than nine with a stack trace
BB_DIR=$(find checkpoints/randnla -type d -path "*loss_${LOSS}/*" \
              -path "*epochs_${BACKBONE_EPOCHS}*" \
              -name "seed_${BACKBONE_SEED}" | head -1)
if [ -z "$BB_DIR" ]; then
  echo "ABORT: no backbone checkpoint for loss=${LOSS} seed=${BACKBONE_SEED}"
  echo "       run wobj_backbone.sbatch first, or check BB_SEED/BB_LAYERS"
  exit 1
fi
echo "backbone: ${BB_DIR}"

CUDA_VISIBLE_DEVICES=0 bash ./src/scripts/train_linsolve_embedding.sh
