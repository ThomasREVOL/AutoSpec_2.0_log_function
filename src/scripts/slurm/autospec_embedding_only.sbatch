#!/bin/bash
#SBATCH --job-name=autospec-embed-only
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/embedonly_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/embedonly_%j.err

# Retrain ONLY the embedding on an existing frozen backbone.
#
# Why this exists: the embedding stage collapses on roughly one run in ten,
# independently of the block type and of the loss name. When it does, the
# backbone underneath is usually healthy, so repeating the full retrain throws
# away two and a half good hours. This repeats only the short half.
#
# The BACKBONE_* variables configure nothing here. Together they rebuild the
# backbone's checkpoint path, so each must match the backbone run exactly or a
# different model is frozen. train_linsolve_embedding.sh defaults to T=15,
# lr=0.0002, epochs=1500, loss=cond_16 -- none of which are our settings -- so
# every one is set below rather than relied upon.

set -u
source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1

LOSS="${LOSS:-log_ratio_exp_cond_8}"
export MLP_BLOCK="${MLP_BLOCK:-relu_mlp_norm}"
export BACKBONE_LAYERS="${BB_LAYERS:-10}"
export BACKBONE_LR="0.0005"
export BACKBONE_EPOCHS="1300"
export BACKBONE_SEED="${BB_SEED:?set BB_SEED}"
export BACKBONE_LOSS="${LOSS}"
export BACKBONE_CKPT="best"
export HEAD_SEED="${HD_SEED:?set HD_SEED}"
export HEAD_LR="0.001"
export HEAD_EPOCHS="500"
export HEAD_INPUT_DIM="20"
export HEAD_LOSS="${LOSS}"

# Fail in one second with a clear message rather than nine with a stack trace.
SHIFT_DIR="shift_0.0"
if [ -n "${SPIKE_RATIO:-}" ] && [ "${SPIKE_RATIO}" != "0.0" ]; then SHIFT_DIR="shift_0.0_spike_${SPIKE_RATIO}"; fi
if [ "$SHIFT_DIR" != "shift_0.0" ] && [ "${SPIKE_MODE:-gap}" != "gap" ]; then SHIFT_DIR="${SHIFT_DIR}_${SPIKE_MODE}"; fi
BB_DIR=$(find checkpoints/randnla -type d -path "*/${MLP_BLOCK}/*" \
              -path "*/${SHIFT_DIR}/*" -path "*/input_dim_${BACKBONE_INPUT_DIM:-5}/*" \
              -path "*loss_${LOSS}/*" -path "*epochs_${BACKBONE_EPOCHS}/*" \
              -path "*nlayers_${BACKBONE_LAYERS}/*" \
              -name "seed_${BACKBONE_SEED}")
if [ "$(echo "$BB_DIR" | grep -c .)" -ne 1 ]; then
  echo "ABORT: expected exactly 1 backbone for ${MLP_BLOCK} / loss_${LOSS} / seed_${BACKBONE_SEED}, got:"
  echo "$BB_DIR"
  exit 1
fi
echo "backbone : ${BB_DIR}"
[ -f "${BB_DIR}/curr_best_model.pth" ] \
  || { echo "ABORT: no curr_best_model.pth in the backbone directory"; exit 1; }

# Stage gate 1: training an embedding on a backbone that is not usable spends
# 1.5 h producing a model whose quality is chance. Refuse, unless the run is a
# deliberate diagnostic of such a backbone, in which case set
# ALLOW_UNUSABLE_BACKBONE=1 and the result is still checked below.
if ! python tools/screen_models.py --check "$BB_DIR"; then
  if [ "${ALLOW_UNUSABLE_BACKBONE:-0}" = "1" ]; then
    echo "===== backbone not usable, continuing because ALLOW_UNUSABLE_BACKBONE=1 ====="
  else
    echo "===== backbone not usable: embedding not trained ====="; exit 1
  fi
fi

echo "===== embedding | loss=${LOSS} | block=${MLP_BLOCK} | seeds ${BACKBONE_SEED}/${HEAD_SEED} ====="
bash ./src/scripts/train_linsolve_embedding.sh || exit 1

# Stage gate 2: is the embedding usable? The project's rule, applied by the
# same code as tools/screen_models.py so the two can never disagree: the median
# of its last 100 held-out evaluations within 0.5 of the best, at most 1% of
# held-out samples failing at the end, model.pth written after the first tenth
# of training, and at least 90% of its epochs completed. This replaces the
# min(loss_reg) and log-improvement > 8 test, which rejected good runs.
WU_TAG=""
if [ "${HEAD_WARMUP_EPOCHS:-0}" != "0" ]; then WU_TAG="_wu${HEAD_WARMUP_EPOCHS}"; fi
HEAD_SHIFT="*/head_shift_0.0${WU_TAG}/*"
if [ "$SHIFT_DIR" != "shift_0.0" ]; then HEAD_SHIFT="*"; fi
HD_DIR=$(find "${BB_DIR}/embedding" -type d -name "seed_${HEAD_SEED}" \
              -path "*/embedding/loss_${HEAD_LOSS}/*" -path "*head_epochs_${HEAD_EPOCHS}/*" -path "$HEAD_SHIFT")
if [ "$(echo "$HD_DIR" | grep -c .)" -ne 1 ]; then
  echo "ABORT: expected exactly 1 embedding directory, got:"; echo "$HD_DIR"; exit 1
fi
echo "embedding: ${HD_DIR}"
python tools/screen_models.py --check "$HD_DIR" \
  || { echo '===== embedding not usable: do not evaluate ====='; exit 1; }

