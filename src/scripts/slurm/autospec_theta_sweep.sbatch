#!/bin/bash
#SBATCH --job-name=autospec-theta-sweep
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/theta_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/theta_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

grep -q $'\r' src/scripts/eval_autospec.sh \
  && { echo "CRLF in eval_autospec.sh -- aborting"; exit 1; }
bash -n src/scripts/eval_autospec.sh \
  || { echo "eval_autospec.sh does not parse -- aborting"; exit 1; }
[ $(( ${EVAL_CHEB_DEGREE:-11} % 2 )) -eq 1 ] \
  || { echo "EVAL_CHEB_DEGREE=${EVAL_CHEB_DEGREE} is even -- aborting"; exit 1; }
grep -q 'rhos\[1\]' src/evaluation/evaluation_python/precond/Chebyshev.py \
  || { echo "Chebyshev coefficient fix not applied -- aborting"; exit 1; }
grep -q 'CHEB_THETA_SCALE' src/evaluation/evaluation_python/run_suitesparse_evaluation.py \
  || { echo "theta hook not applied -- aborting"; exit 1; }

BS=${BACKBONE_SEED:?}; HS=${HEAD_SEED:?}; TAG=${TAG:?}; LOSS=${LOSS:-paper}
SCALES="${SCALES:-1.0 1.005 1.01 1.02 1.05}"
RHS_SEEDS="${RHS_SEEDS:-42 43 44 45 46}"

CKPT=$(find checkpoints/randnla -path "*relu_mlp_norm*" \
            -path "*nlayers_${EVAL_MODEL_DEGREE:-10}/*" -path "*epochs_1300*" \
            -path "*loss_${LOSS}/*" -path "*/seed_${BS}/embedding/*" \
            -path "*head_epochs_500/*" -path "*/seed_${HS}/*" -name model.pth)
[ -z "$CKPT" ] && { echo "NO CHECKPOINT"; exit 1; }
[ "$(echo "$CKPT" | wc -l)" -eq 1 ] || { echo "AMBIGUOUS CHECKPOINT:"; echo "$CKPT"; exit 1; }

echo "CKPT    = ${CKPT}"
echo "SCALES  = ${SCALES}"
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"
export EVAL_CG_RESTART=1e-8 EVAL_RHS=b_randn

for S in ${SCALES}; do
  LBL=$(echo "$S" | tr -d '.')
  export CHEB_THETA_SCALE="$S"
  echo "########## CHEB_THETA_SCALE=${S} ##########"
  for RHS_SEED in ${RHS_SEEDS}; do
    DEST="${ROOT}/checkpoints/suitesparse_eval_${TAG}_THETA${LBL}_${BS}_${HS}_rhs${RHS_SEED}"
    rm -rf "$DEST"; export AUTOSPEC_EVAL_OUT="$DEST"
    for M in ${MATRICES:-Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem}; do
      bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 6000 "$RHS_SEED" \
        || { echo "EVAL FAILED: $M theta $S seed $RHS_SEED"; exit 1; }
    done
  done
done
echo "===== done ====="
