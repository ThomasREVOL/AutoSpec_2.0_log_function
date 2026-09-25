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
export BACKBONE_LAYERS="10" BACKBONE_LR="0.0005" BACKBONE_EPOCHS="1300" BACKBONE_LOSS="log_ratio_exp_cond_8"
bash ./src/scripts/train_linsolve_backbone.sh

echo "===== Embedding training (M30) ====="
export HEAD_LR="0.001" HEAD_EPOCHS="500" HEAD_LOSS="log_ratio_exp_cond_8" HEAD_INPUT_DIM="20"
bash ./src/scripts/train_linsolve_embedding.sh

echo "===== SuiteSparse evaluation sweep ====="
# Build the path from the seeds this job was given rather than taking whatever
# the filesystem lists first. On 25 September the head -1 version trained the
# MLP at seed 6100 and then evaluated the linear seed-6000 checkpoint, writing
# a CSV that looked entirely healthy. Resolve uniquely or abort.
EMBEDDING_CKPT=$(find checkpoints/randnla -type f -name model.pth \
     -path "*/${MLP_BLOCK:-relu_mlp_norm}/*" \
     -path "*loss_${BACKBONE_LOSS}/*" \
     -path "*seed_${BACKBONE_SEED:-6000}/embedding/*" \
     -path "*head_epochs_${HEAD_EPOCHS}/*" \
     -path "*seed_${HEAD_SEED:-42}/*")
if [ "$(echo "$EMBEDDING_CKPT" | grep -c .)" -ne 1 ]; then
  echo "ABORT: expected exactly 1 embedding checkpoint, got:"; echo "$EMBEDDING_CKPT"; exit 1
fi
echo "Evaluating checkpoint: $EMBEDDING_CKPT"
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="$HOME/autospec_project/autospec_dev/$EMBEDDING_CKPT"

bash ./src/scripts/eval_autospec.sh Schmid/thermal2 jacobi 200 2000 42
bash ./src/scripts/eval_autospec.sh Schmid/thermal1 jacobi 200 2000 42
bash ./src/scripts/eval_autospec.sh UTEP/Dubcova2 jacobi 200 2000 42
bash ./src/scripts/eval_autospec.sh Wissgott/parabolic_fem jacobi 200 2000 42
bash ./src/scripts/eval_autospec.sh AMD/G2_circuit jacobi 200 2000 42

python tools/collect_results.py --csv "$HOME/autospec_eval_results_M30_$(date +%Y%m%d).csv"
