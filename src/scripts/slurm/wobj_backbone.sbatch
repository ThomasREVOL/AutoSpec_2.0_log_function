#!/bin/bash
#SBATCH --job-name=autospec-wobj-bb
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/wobj_bb_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/wobj_bb_%j.err

set -u
source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export SUITESPARSE="$HOME/suitesparse"; mkdir -p "$SUITESPARSE"

LOSS="${WOBJ_LOSS:-log_ratio_exp_wobj_neumann}"
bash ./src/scripts/slurm/preflight_wobj.sh "$LOSS" || exit 1

echo "=== backbone | loss=${LOSS} | seed=${BB_SEED:-6000} | layers=${BB_LAYERS:-10} ==="

export BACKBONE_LAYERS="${BB_LAYERS:-10}" \
       BACKBONE_LR="0.0005" \
       BACKBONE_EPOCHS="1300" \
       BACKBONE_SEED="${BB_SEED:-6000}" \
       BACKBONE_LOSS="${LOSS}"

CUDA_VISIBLE_DEVICES=0 bash ./src/scripts/train_linsolve_backbone.sh
