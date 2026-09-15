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

# BACKBONE_LR and BACKBONE_EPOCHS do NOT configure the head here -- together
# with the loss and seed they reconstruct the backbone's checkpoint path
# (train_linsolve_embedding.py line 202). They must match the backbone run
# exactly. The head's own settings are HEAD_LR and HEAD_EPOCHS below.
export BACKBONE_LAYERS="${BB_LAYERS:-10}" \
       BACKBONE_LR="0.0005" \
       BACKBONE_EPOCHS="1300" \

       BACKBONE_SEED="${BB_SEED:-6000}" \
       BACKBONE_LOSS="${LOSS}" \
       BACKBONE_CKPT="best" \
       HEAD_SEED="${HD_SEED:-42}" \
       HEAD_LR="0.001" \
       HEAD_EPOCHS="500" \
       HEAD_INPUT_DIM="20" \
       HEAD_LOSS="${LOSS}"

CUDA_VISIBLE_DEVICES=0 bash ./src/scripts/train_linsolve_embedding.sh
