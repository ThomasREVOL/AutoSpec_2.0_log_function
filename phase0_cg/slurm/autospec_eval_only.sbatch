#!/bin/bash
#SBATCH --job-name=autospec-eval-only
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/evalonly_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/evalonly_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

# --- guards: each of these has caught a real failure at least once ---
grep -q $'\r' src/scripts/eval_autospec.sh \
  && { echo "CRLF in eval_autospec.sh -- aborting"; exit 1; }
bash -n src/scripts/eval_autospec.sh \
  || { echo "eval_autospec.sh does not parse -- aborting"; exit 1; }
[ "$(grep -c '^chebyshev_degree=' src/scripts/eval_autospec.sh)" -eq 1 ] \
  || { echo "more than one chebyshev_degree assignment -- aborting"; exit 1; }
[ $(( ${EVAL_CHEB_DEGREE:-11} % 2 )) -eq 1 ] \
  || { echo "EVAL_CHEB_DEGREE=${EVAL_CHEB_DEGREE} is even: the Chebyshev"; \
       echo "preconditioner is indefinite above the probe interval. Aborting."; exit 1; }

BS=${BACKBONE_SEED:?}; HS=${HEAD_SEED:?}; TAG=${TAG:?}; LOSS=${LOSS:-paper}
echo "########## eval only -- ${TAG}, seed ${BS}/${HS}, loss ${LOSS} ##########"

if [ -n "${CKPT_PATH}" ]; then
  CKPT="${CKPT_PATH}"
else
  # The layer filter is required, not optional: several models now share a loss
  # name and seed pair and differ only in recurrence length. Without it the
  # search returns whichever the filesystem lists first, and the evaluator then
  # refuses a checkpoint whose degree does not match EVAL_MODEL_DEGREE.
  CKPT=$(find checkpoints/randnla -path "*relu_mlp_norm*" \
              -path "*nlayers_${EVAL_MODEL_DEGREE:-10}/*" -path "*epochs_1300*" \
              -path "*loss_${LOSS}/*" -path "*seed_${BS}/*" \
              -path "*head_epochs_500/*" -path "*seed_${HS}/*" -name model.pth)
fi
[ -z "$CKPT" ] && { echo "NO CHECKPOINT"; exit 1; }
[ "$(echo "$CKPT" | wc -l)" -eq 1 ] || { echo "AMBIGUOUS CHECKPOINT:"; echo "$CKPT"; exit 1; }


echo "CKPT         = ${CKPT}"
echo "PROBE_ITERS  = ${PROBE_ITERS:-200}"
echo "CHEB_DEGREE  = ${EVAL_CHEB_DEGREE:-default (model degree + 1)}"
echo "MATRICES     = ${MATRICES:-Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem}"
echo "RHS_SEEDS    = ${RHS_SEEDS:-42 43 44 45 46}"

export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"
export EVAL_CG_RESTART=1e-8 EVAL_RHS=b_randn

for RHS_SEED in ${RHS_SEEDS:-42 43 44 45 46}; do
  DEST="${ROOT}/checkpoints/suitesparse_eval_${TAG}_${BS}_${HS}_rhs${RHS_SEED}"
  rm -rf "$DEST"; export AUTOSPEC_EVAL_OUT="$DEST"
  for M in ${MATRICES:-Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem}; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi "${PROBE_ITERS:-200}" 6000 "$RHS_SEED" \
      || { echo "EVAL FAILED: $M seed $RHS_SEED"; exit 1; }
  done
done

echo "===== done ====="

