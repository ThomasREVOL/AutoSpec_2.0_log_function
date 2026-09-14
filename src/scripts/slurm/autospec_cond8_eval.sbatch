#!/bin/bash
#SBATCH --job-name=autospec-cond8-eval
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/cond8eval_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/cond8eval_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

grep -q $'\r' src/scripts/eval_autospec.sh && { echo "CRLF -- aborting"; exit 1; }

BS=${BACKBONE_SEED:?}; HS=${HEAD_SEED:?}
LOSS=log_ratio_exp_cond_8
echo "########## paper L_struct (cond_8), EVALUATION ONLY -- seed ${BS}/${HS} ##########"
echo "NOTE: these checkpoints predate M30, so any difference against the omega and"
echo "      nostruct runs confounds the loss term with the data-generator fix."

# No training: the checkpoints already exist. The M30 guard is deliberately absent
# for the same reason -- this run is knowingly on pre-M30 models.
CKPT=$(find checkpoints/randnla -path "*relu_mlp_norm*" -path "*epochs_1300*" \
            -path "*loss_${LOSS}/*" -path "*seed_${BS}/*" \
            -path "*head_epochs_500/*" -path "*seed_${HS}/*" -name model.pth | head -1)
[ -z "$CKPT" ] && { echo "NO CHECKPOINT"; exit 1; }
echo "CKPT = ${CKPT}"
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"
export EVAL_CG_RESTART=1e-8 EVAL_RHS=b_randn

for RHS_SEED in 42 43 44 45 46; do
  DEST="${ROOT}/checkpoints/suitesparse_eval_COND8_${BS}_${HS}_rhs${RHS_SEED}"
  rm -rf "$DEST"; export AUTOSPEC_EVAL_OUT="$DEST"
  for M in Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 6000 "$RHS_SEED" \
      || { echo "EVAL FAILED: $M seed $RHS_SEED"; exit 1; }
  done
done

echo "===== done ====="
