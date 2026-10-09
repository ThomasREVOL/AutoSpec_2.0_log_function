#!/bin/bash
#SBATCH --job-name=autospec-M30-full-retrain
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/M30_full_retrain_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/M30_full_retrain_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1

# Concurrent runs must not each clear the shared cache: the second job's rm
# deletes what the first is still generating. The first run of a batch clears
# and regenerates; the rest are launched with SKIP_DATA_CLEAR=1 once the five
# .pt files are on disk, and reuse them. The data is seeded, so every job in
# the batch trains on identical spectra -- which is what a seed comparison
# requires anyway.
if [ "${SKIP_DATA_CLEAR:-0}" = "1" ]; then
  echo "===== Reusing existing data cache (SKIP_DATA_CLEAR=1) ====="
else
  echo "===== Clearing stale data caches (both stages) ====="
  rm -rf data/randnla/linsolve_train_datasets/train
  rm -rf data/randnla/linsolve_train_datasets/finetune
fi
find data/randnla/linsolve_train_datasets -name "*.pt" | head

echo "===== Backbone training (M30) ====="
# The loss can be overridden at launch (BACKBONE_LOSS=...); the default is the
# paper's structural term, which is what this launcher has always trained.
export BACKBONE_LAYERS="10" BACKBONE_LR="0.0005" BACKBONE_EPOCHS="1300" BACKBONE_LOSS="${BACKBONE_LOSS:-log_ratio_exp_cond_8}"
bash ./src/scripts/train_linsolve_backbone.sh

# Stage gate 1: is the backbone usable? The embedding loads the backbone's best
# checkpoint, and on a run that never settled that checkpoint is only the
# highest peak the selector happened to catch. tools/screen_models.py --check
# applies the project's rule (median of the last 300 held-out evaluations within
# 0.5 of the best) and exits non-zero if the backbone is not usable. The 1.5 h
# embedding stage and the evaluation are then skipped, and the job is reported
# FAILED instead of COMPLETED.
# The directory is resolved from the seeds this job was given, never with
# head -1: on 25 September a head -1 lookup made a job evaluate a different
# model from the one it had trained. The shift filter keeps a clean run from
# matching the spiked runs trained at the same seed.
SHIFT_DIR="shift_0.0"
if [ -n "${SPIKE_RATIO:-}" ] && [ "${SPIKE_RATIO}" != "0.0" ]; then SHIFT_DIR="shift_0.0_spike_${SPIKE_RATIO}"; fi
# A non-default spike mode is a suffix on the same directory, exactly as the
# trainers compose it. The -path filter below needs the slash after it, so a
# gap-mode lookup can never match a cluster-mode directory or the reverse.
if [ "$SHIFT_DIR" != "shift_0.0" ] && [ "${SPIKE_MODE:-gap}" != "gap" ]; then SHIFT_DIR="${SHIFT_DIR}_${SPIKE_MODE}"; fi
BB_DIR=$(find checkpoints/randnla -type d -name "seed_${BACKBONE_SEED:-6000}" \
     -path "*/${MLP_BLOCK:-relu_mlp_norm}/*" -path "*/${SHIFT_DIR}/*" \
     -path "*/loss_${BACKBONE_LOSS}/*" -path "*epochs_${BACKBONE_EPOCHS}/*" \
     -path "*nlayers_${BACKBONE_LAYERS}/*" -path "*/input_dim_${BACKBONE_INPUT_DIM:-5}/*")
if [ "$(echo "$BB_DIR" | grep -c .)" -ne 1 ]; then
  echo "ABORT: expected exactly 1 backbone directory, got:"; echo "$BB_DIR"; exit 1
fi
python tools/screen_models.py --check "$BB_DIR" \
  || { echo "===== backbone not usable: embedding and evaluation skipped ====="; exit 1; }

echo "===== Embedding training (M30) ====="
export HEAD_LR="0.001" HEAD_EPOCHS="500" HEAD_LOSS="${HEAD_LOSS:-$BACKBONE_LOSS}" HEAD_INPUT_DIM="20"
bash ./src/scripts/train_linsolve_embedding.sh

# Stage gate 2: is the embedding usable? The same rule on its own last 100
# held-out evaluations, plus at most 1% of held-out samples failing at the end,
# model.pth written after the first tenth of training, and at least 90% of its
# epochs completed. Its directory is resolved inside the backbone just checked,
# so the evaluation below grades exactly the model this job trained.
WU_TAG=""
if [ "${HEAD_WARMUP_EPOCHS:-0}" != "0" ]; then WU_TAG="_wu${HEAD_WARMUP_EPOCHS}"; fi
HEAD_SHIFT="*/head_shift_0.0${WU_TAG}/*"
if [ "$SHIFT_DIR" != "shift_0.0" ]; then HEAD_SHIFT="*"; fi
EMB_DIR=$(find "$BB_DIR/embedding" -type d -name "seed_${HEAD_SEED:-42}" \
     -path "*/embedding/loss_${HEAD_LOSS}/*" -path "*head_epochs_${HEAD_EPOCHS}/*" -path "$HEAD_SHIFT")
if [ "$(echo "$EMB_DIR" | grep -c .)" -ne 1 ]; then
  echo "ABORT: expected exactly 1 embedding directory, got:"; echo "$EMB_DIR"; exit 1
fi
python tools/screen_models.py --check "$EMB_DIR" \
  || { echo "===== embedding not usable: evaluation skipped ====="; exit 1; }

# The sweep below evaluates one right-hand side without the restart the published
# setup uses, so its numbers are never the ones reported; evaluations that count
# go through autospec_eval_only.sbatch. SKIP_TRAILING_EVAL=1 ends the job here,
# after both gates have passed, and saves about an hour per run.
if [ "${SKIP_TRAILING_EVAL:-0}" = "1" ]; then
  echo "===== both gates passed; trailing evaluation skipped (SKIP_TRAILING_EVAL=1) ====="
  exit 0
fi

echo "===== SuiteSparse evaluation sweep ====="
EMBEDDING_CKPT="$EMB_DIR/model.pth"
echo "Evaluating checkpoint: $EMBEDDING_CKPT"
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="$HOME/autospec_project/autospec_dev/$EMBEDDING_CKPT"

bash ./src/scripts/eval_autospec.sh Schmid/thermal2 jacobi 200 2000 42
bash ./src/scripts/eval_autospec.sh Schmid/thermal1 jacobi 200 2000 42
bash ./src/scripts/eval_autospec.sh UTEP/Dubcova2 jacobi 200 2000 42
bash ./src/scripts/eval_autospec.sh Wissgott/parabolic_fem jacobi 200 2000 42
bash ./src/scripts/eval_autospec.sh AMD/G2_circuit jacobi 200 2000 42

python tools/collect_results.py --csv "$HOME/autospec_eval_results_M30_$(date +%Y%m%d).csv"
