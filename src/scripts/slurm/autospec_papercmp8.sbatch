#!/bin/bash
#SBATCH --job-name=autospec-papercmp8
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/papercmp8_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/papercmp8_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

grep -q $'\r' src/scripts/eval_autospec.sh && { echo "CRLF -- aborting"; exit 1; }

CKPT=$(find checkpoints/randnla -path "*loss_log_ratio_exp_omega_8*" -path "*seed_6000/*" \
            -path "*head_epochs_500/*" -path "*seed_42/*" -name model.pth | head -1)
[ -z "$CKPT" ] && { echo "NO CHECKPOINT"; exit 1; }
echo "Checkpoint: $CKPT"
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"

# the setting that reproduces the paper's baseline on 3 of 4 matrices
export EVAL_CG_RESTART=1e-8
export EVAL_RHS=b_randn

for RHS_SEED in 42 43 44 45 46; do
  echo "########## RHS seed ${RHS_SEED}  (cg_restart=${EVAL_CG_RESTART}) ##########"
  DEST="${ROOT}/checkpoints/suitesparse_eval_PAPERCMP8_${RHS_SEED}"
  rm -rf "$DEST"
  export AUTOSPEC_EVAL_OUT="$DEST"
  for M in Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 6000 "$RHS_SEED" \
      || { echo "FAILED: $M seed $RHS_SEED"; exit 1; }
  done
done
echo "papercmp8 done"
