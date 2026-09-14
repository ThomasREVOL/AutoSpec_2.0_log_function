#!/bin/bash
#SBATCH --job-name=autospec-reeval
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/reeval_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/reeval_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

for PAIR in "6000 42" "7000 43" "8000 44"; do
  set -- $PAIR
  BS=$1; HS=$2
  CKPT=$(find checkpoints/randnla -path "*seed_${BS}/*" -path "*head_epochs_500/*" \
              -path "*seed_${HS}/*" -name model.pth | head -1)
  [ -z "$CKPT" ] && { echo "MISSING checkpoint for seed ${BS}/${HS}"; continue; }
  echo "===== seed ${BS}/${HS} -> $CKPT ====="

  # eval_autospec.sh ALWAYS writes here; clear it so nothing stale survives
  rm -rf checkpoints/suitesparse_eval

  export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"
  for M in Schmid/thermal2 Schmid/thermal1 UTEP/Dubcova2 Wissgott/parabolic_fem AMD/G2_circuit; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 2000 42
  done

  DEST="checkpoints/suitesparse_eval_SEED_${BS}_${HS}"
  rm -rf "$DEST"
  mv checkpoints/suitesparse_eval "$DEST"
  echo "----- seed ${BS}/${HS} -----"
  python tools/collect_results.py "$DEST" | tee "$HOME/reeval_${BS}_${HS}.txt"
done
