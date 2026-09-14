#!/bin/bash
#SBATCH --job-name=autospec-p0-mlp
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=07:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/p0mlp_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/p0mlp_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

BS=${BACKBONE_SEED:?set BACKBONE_SEED}
HS=${HEAD_SEED:?set HEAD_SEED}
echo "########## Phase 0 MLP -- seed ${BS}/${HS} ##########"
grep -n "^mlp_block" src/scripts/train_linsolve_backbone.sh src/scripts/train_linsolve_embedding.sh

# the train cache has no seed in its filename, so it must be cleared between seeds
rm -rf data/randnla/linsolve_train_datasets/train

export BACKBONE_LAYERS=10 BACKBONE_LR=0.0005 BACKBONE_EPOCHS=1300 BACKBONE_LOSS=log_ratio_exp_cond_8
export HEAD_LR=0.001 HEAD_EPOCHS=500 HEAD_LOSS=log_ratio_exp_cond_8 HEAD_INPUT_DIM=20

echo "===== backbone ====="
bash ./src/scripts/train_linsolve_backbone.sh

# ---- convergence gate ----
BB=$(find checkpoints/randnla -path "*relu_mlp_norm*" -path "*seed_${BS}/*" \
          -name stdout.log ! -path "*embedding*" | head -1)
echo "===== convergence check (backbone) ====="
if [ -n "$BB" ]; then
  grep "^Evaluation:" "$BB" \
    | sed -E 's/^Evaluation: Epoch +([0-9]+).*objective\): +(-?[0-9.]+).*/\1 \2/' > /tmp/p0traj_${BS}.txt
  echo -n "  epochs: "; wc -l < /tmp/p0traj_${BS}.txt
  echo -n "  best:   "; LC_ALL=C sort -k2 -g /tmp/p0traj_${BS}.txt | tail -1
  echo -n "  final:  "; tail -1 /tmp/p0traj_${BS}.txt
  tail -300 /tmp/p0traj_${BS}.txt | awk '{s+=$2; if(NR==1){mx=$2;mn=$2}
       if($2>mx)mx=$2; if($2<mn)mn=$2}
       END{printf "  last 300: mean=%.2f min=%.2f max=%.2f RANGE=%.2f\n", s/NR, mn, mx, mx-mn}'
  echo "  (range < ~1 = converged; large = did not converge, not a valid data point)"
else
  echo "  WARNING: no relu_mlp_norm backbone log found"
fi

echo "===== embedding ====="
bash ./src/scripts/train_linsolve_embedding.sh

echo "===== evaluation ====="
CKPT=$(find checkpoints/randnla -path "*relu_mlp_norm*" -path "*seed_${BS}/*" \
            -path "*head_epochs_500/*" -path "*seed_${HS}/*" -name model.pth | head -1)
echo "Evaluating: $CKPT"
[ -z "$CKPT" ] && { echo "NO CHECKPOINT -- aborting eval"; exit 1; }
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"

DEST="${ROOT}/checkpoints/suitesparse_eval_MLP_${BS}_${HS}"
rm -rf "$DEST"
export AUTOSPEC_EVAL_OUT="$DEST"
for M in Schmid/thermal2 Schmid/thermal1 UTEP/Dubcova2 Wissgott/parabolic_fem AMD/G2_circuit; do
  bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 2000 42
done
python tools/collect_results.py "$DEST" | tee "$HOME/phase0_mlp_${BS}_${HS}.txt"
