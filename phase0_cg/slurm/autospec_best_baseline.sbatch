#!/bin/bash
#SBATCH --job-name=autospec-best-baseline
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/bestbase_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/bestbase_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

for PAIR in "6000 42" "7000 43"; do
  set -- $PAIR; BS=$1; HS=$2
  echo "########## seed ${BS}/${HS} with BEST backbone ##########"

  EM=$(find checkpoints/randnla -path "*seed_${BS}/*" -path "*head_epochs_500/*" \
            -path "*seed_${HS}/*" -name stdout.log | head -1)
  [ -n "$EM" ] && [ ! -d "$(dirname "$EM")_FINALCKPT" ] && cp -r "$(dirname "$EM")" "$(dirname "$EM")_FINALCKPT"

  export BACKBONE_SEED=$BS HEAD_SEED=$HS BACKBONE_CKPT=best
  export BACKBONE_LAYERS=10 BACKBONE_LR=0.0005 BACKBONE_EPOCHS=1300 BACKBONE_LOSS=log_ratio_exp_cond_8
  export HEAD_LR=0.001 HEAD_EPOCHS=500 HEAD_LOSS=log_ratio_exp_cond_8 HEAD_INPUT_DIM=20
  bash ./src/scripts/train_linsolve_embedding.sh

  CKPT=$(find checkpoints/randnla -path "*seed_${BS}/*" -path "*head_epochs_500/*" \
              -path "*seed_${HS}/*" -name model.pth | head -1)
  echo "Evaluating: $CKPT"
  export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"

  rm -rf checkpoints/suitesparse_eval
  for M in Schmid/thermal2 Schmid/thermal1 UTEP/Dubcova2 Wissgott/parabolic_fem AMD/G2_circuit; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 2000 42
  done
  DEST="checkpoints/suitesparse_eval_SEED_${BS}_${HS}_BEST"
  rm -rf "$DEST"; mv checkpoints/suitesparse_eval "$DEST"
  python tools/collect_results.py "$DEST" | tee "$HOME/recover_${BS}_${HS}_best.txt"
done
