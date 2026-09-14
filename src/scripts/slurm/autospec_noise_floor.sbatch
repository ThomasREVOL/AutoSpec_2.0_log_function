#!/bin/bash
#SBATCH --job-name=autospec-noise-floor
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/noise_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/noise_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1

echo "===== seeds: backbone=${BACKBONE_SEED} head=${HEAD_SEED} ====="

# train cache only -- eval/ is the frozen yardstick, never touch it
rm -rf data/randnla/linsolve_train_datasets/train
ls data/randnla/linsolve_train_datasets/eval/dtype_single/shift_0.0/ || echo "WARNING: eval cache missing"

export BACKBONE_LAYERS="10" BACKBONE_LR="0.0005" BACKBONE_EPOCHS="1300" BACKBONE_LOSS="log_ratio_exp_cond_8"
bash ./src/scripts/train_linsolve_backbone.sh

export HEAD_LR="0.001" HEAD_EPOCHS="500" HEAD_LOSS="log_ratio_exp_cond_8" HEAD_INPUT_DIM="20"
bash ./src/scripts/train_linsolve_embedding.sh

EMBEDDING_CKPT=$(find checkpoints/randnla -path "*seed_${BACKBONE_SEED}/*" -path "*head_epochs_500/*" -path "*seed_${HEAD_SEED}/*" -name model.pth | head -1)
echo "Evaluating checkpoint: $EMBEDDING_CKPT"
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="$HOME/autospec_project/autospec_dev/$EMBEDDING_CKPT"

for M in Schmid/thermal2 Schmid/thermal1 UTEP/Dubcova2 Wissgott/parabolic_fem AMD/G2_circuit; do
  bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 2000 42
done

EVAL_DIR=$(ls -dt checkpoints/suitesparse_eval_* | grep -v "_M[0-9]" | grep -v "_seed" | head -1)
mv "$EVAL_DIR" "${EVAL_DIR}_seed${BACKBONE_SEED}_${HEAD_SEED}"
python tools/collect_results.py "${EVAL_DIR}_seed${BACKBONE_SEED}_${HEAD_SEED}" | tee "$HOME/noise_floor_${BACKBONE_SEED}_${HEAD_SEED}.txt"
