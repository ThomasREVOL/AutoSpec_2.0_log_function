#!/bin/bash
#SBATCH --job-name=autospec-nostruct
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=07:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/nostruct_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/nostruct_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

grep -q $'\r' src/scripts/eval_autospec.sh && { echo "CRLF -- aborting"; exit 1; }
grep -q "_SOBOL_ENGINE" src/utils/generate_eigenspectrum.py || { echo "M30 missing"; exit 1; }
grep -q -- "--spike_ratio" src/scripts/train_linsolve_backbone.sh \
  || { echo "spike flag missing from backbone wrapper -- aborting"; exit 1; }
grep -q -- "--spike_ratio" src/scripts/train_linsolve_embedding.sh \
  || { echo "spike flag missing from embedding wrapper -- aborting"; exit 1; }

BS=${BACKBONE_SEED:?}; HS=${HEAD_SEED:?}
LOSS="${LOSS:-log_ratio_exp}"
export SPIKE_RATIO="${SPIKE_RATIO:-0.0}"
# The checkpoint path gains a _spike_ component only when spikes are on, so the
# searches below must know which of the two to look for. Note that "*shift_0.0/*"
# does NOT match "shift_0.0_spike_0.9" -- the slash has to follow -- so the
# unspiked default disambiguates itself.
SHIFT_TAG="shift_0.0"
[ "$SPIKE_RATIO" != "0.0" ] && SHIFT_TAG="shift_0.0_spike_${SPIKE_RATIO}"
echo "########## seed ${BS}/${HS}, loss ${LOSS}, spike_ratio ${SPIKE_RATIO} ##########"
echo "########## path component: ${SHIFT_TAG} ##########"

# scoped to this run's own cache -- deleting the whole train/ tree races when
# several jobs run concurrently with different cache keys
# No cache deletion here. The cache key now includes the spike ratio, so reuse
# is correct and desirable -- two jobs at the same ratio share one generation.
# Delete by hand when the generator itself changes.


echo "===== backbone ====="

export BACKBONE_SEED=$BS HEAD_SEED=$HS
export BACKBONE_LAYERS="${LAYERS:-10}" BACKBONE_LR=0.0005 BACKBONE_EPOCHS=1300 BACKBONE_LOSS="$LOSS"
# the evaluation must read the same layer count, or it loads a model whose
# recurrence length differs from the one it thinks it is running
export EVAL_MODEL_DEGREE="${LAYERS:-10}"
export HEAD_LR=0.001 HEAD_EPOCHS=500 HEAD_LOSS="$LOSS" HEAD_INPUT_DIM=20

echo "===== backbone ====="
bash ./src/scripts/train_linsolve_backbone.sh
BB=$(find checkpoints/randnla -path "*/${SHIFT_TAG}/*" \
          -path "*nlayers_${LAYERS:-10}/*" -path "*loss_${LOSS}/*" \
          -path "*seed_${BS}/*" -path "*epochs_1300*" -name stdout.log ! -path "*embedding*")
[ "$(echo "$BB" | wc -l)" -eq 1 ] || { echo "AMBIGUOUS BACKBONE:"; echo "$BB"; exit 1; }

echo "===== embedding ====="
bash ./src/scripts/train_linsolve_embedding.sh

echo "===== evaluation ====="
CKPT=$(find checkpoints/randnla -path "*/${SHIFT_TAG}/*" \
            -path "*nlayers_${LAYERS:-10}/*" -path "*loss_${LOSS}/*" \
            -path "*seed_${BS}/*" -path "*head_epochs_500/*" -path "*seed_${HS}/*" -name model.pth)
[ -z "$CKPT" ] && { echo "NO CHECKPOINT"; exit 1; }
[ "$(echo "$CKPT" | wc -l)" -eq 1 ] || { echo "AMBIGUOUS CHECKPOINT:"; echo "$CKPT"; exit 1; }
[ -z "$CKPT" ] && { echo "NO CHECKPOINT"; exit 1; }
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"
export EVAL_CG_RESTART=1e-8 EVAL_RHS=b_randn

for RHS_SEED in 42 43 44 45 46; do
  DEST="${ROOT}/checkpoints/suitesparse_eval_${TAG:-NOSTRUCT}_${BS}_${HS}_rhs${RHS_SEED}"
  rm -rf "$DEST"; export AUTOSPEC_EVAL_OUT="$DEST"
  for M in Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 6000 "$RHS_SEED" \
      || { echo "EVAL FAILED: $M seed $RHS_SEED"; exit 1; }
  done
done

echo "===== convergence ====="
python tools/collect_metrics.py --train-log "$BB"
