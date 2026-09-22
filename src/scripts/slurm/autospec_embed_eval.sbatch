#!/bin/bash
#SBATCH --job-name=autospec-embed-eval
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/embedeval_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/embedeval_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

grep -q $'\r' src/scripts/eval_autospec.sh && { echo "CRLF -- aborting"; exit 1; }
grep -q "test_dataset.view(-1, args.eval_dim)" src/train_linsolve_embedding.py \
  || { echo "flattening line missing from embedding trainer -- aborting"; exit 1; }
[ "$(grep -c "generate_linsolve(num_batches=80" src/train_linsolve_embedding.py)" -eq 1 ] \
  || { echo "duplicate test-set generation -- aborting"; exit 1; }

BS=${BACKBONE_SEED:?}; HS=${HEAD_SEED:?}; TAG=${TAG:?}
LOSS="${LOSS:-log_ratio_exp}"
export SPIKE_RATIO="${SPIKE_RATIO:-0.0}"
SHIFT_TAG="shift_0.0"
[ "$SPIKE_RATIO" != "0.0" ] && SHIFT_TAG="shift_0.0_spike_${SPIKE_RATIO}"
echo "########## ${TAG} | loss ${LOSS} | ${SHIFT_TAG} | seed ${BS}/${HS} ##########"

# the backbone must already exist -- this launcher never trains one
BB=$(find checkpoints/randnla -path "*/${SHIFT_TAG}/*" -path "*nlayers_${LAYERS:-10}/*" \
          -path "*loss_${LOSS}/*" -path "*/seed_${BS}/*" -path "*epochs_1300*" \
          -name final_model.pth ! -path "*embedding*")
[ "$(echo "$BB" | grep -c .)" -eq 1 ] || { echo "BACKBONE NOT UNIQUE:"; echo "$BB"; exit 1; }
echo "backbone = ${BB}"

export BACKBONE_SEED=$BS HEAD_SEED=$HS
export BACKBONE_LAYERS="${LAYERS:-10}" BACKBONE_LR=0.0005 BACKBONE_EPOCHS=1300 BACKBONE_LOSS="$LOSS"
export EVAL_MODEL_DEGREE="${LAYERS:-10}"
export HEAD_LR=0.001 HEAD_EPOCHS="${HEAD_EPOCHS:-500}" HEAD_LOSS="$LOSS" HEAD_INPUT_DIM=20
export HEAD_SPIKE_RATIO="${HEAD_SPIKE_RATIO:-$SPIKE_RATIO}"
export HEAD_WARMUP_EPOCHS="${HEAD_WARMUP_EPOCHS:-20}"
# Order matters. HEAD_TAG must be initialised before anything is appended, and
# the suffixes must compose exactly as the trainer composes head_spike_tag.
# Getting this wrong sent nine evaluations looking in a directory that did not
# exist, and made the tenth silently match an older checkpoint instead.
HEAD_TAG=""
[ "$HEAD_SPIKE_RATIO" != "0.0" ] && HEAD_TAG="_spike_${HEAD_SPIKE_RATIO}"
[ "$HEAD_WARMUP_EPOCHS" != "0" ] && HEAD_TAG="${HEAD_TAG}_wu${HEAD_WARMUP_EPOCHS}"
echo "head: spike ${HEAD_SPIKE_RATIO} | warmup ${HEAD_WARMUP_EPOCHS} | path head_shift_0.0${HEAD_TAG}"

echo "===== embedding ====="
bash ./src/scripts/train_linsolve_embedding.sh || { echo "EMBEDDING FAILED"; exit 1; }

echo "===== evaluation ====="
CKPT=$(find checkpoints/randnla -path "*/${SHIFT_TAG}/*" -path "*nlayers_${LAYERS:-10}/*" \
            -path "*loss_${LOSS}/*" -path "*/seed_${BS}/*" \
            -path "*head_epochs_${HEAD_EPOCHS:-500}/*" -path "*head_shift_0.0${HEAD_TAG}/*" \
            -path "*/seed_${HS}/*" -name model.pth)
_n=$(echo "$CKPT" | grep -c .)
[ "$_n" -eq 1 ] || { echo "CHECKPOINT SEARCH FOUND ${_n} MATCH(ES), want 1, under head_shift_0.0${HEAD_TAG}:"; echo "$CKPT"; exit 1; }
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"
export EVAL_CG_RESTART=1e-8 EVAL_RHS=b_randn

for RHS_SEED in 42 43 44 45 46; do
  DEST="${ROOT}/checkpoints/suitesparse_eval_${TAG}_${BS}_${HS}_rhs${RHS_SEED}"
  rm -rf "$DEST"; export AUTOSPEC_EVAL_OUT="$DEST"
  for M in Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 6000 "$RHS_SEED" \
      || { echo "EVAL FAILED: $M seed $RHS_SEED"; exit 1; }
  done
done
echo "===== done ====="
