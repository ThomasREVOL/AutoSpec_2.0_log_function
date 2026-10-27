#!/bin/bash
#SBATCH --job-name=autospec-papercmp
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/papercmp_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/papercmp_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

CKPT=$(find checkpoints/randnla -path "*loss_log_ratio_exp_omega_8*" -path "*seed_6000/*" \
            -path "*head_epochs_500/*" -path "*seed_42/*" -name model.pth | head -1)
[ -z "$CKPT" ] && { echo "NO CHECKPOINT"; exit 1; }
echo "Checkpoint: $CKPT"
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"
grep -q $'\r' src/scripts/eval_autospec.sh && { echo "eval_autospec.sh has CRLF -- aborting"; exit 1; }

# only the four matrices that appear in the paper's linear-systems table.
# thermal2 is in their eigenproblem table, so there is nothing to compare against,
# and an unaccelerated 6000-iteration solve on 1.2M rows is not worth the time.
for RHS_SEED in 42 43 44 45 46; do
  echo "########## RHS seed ${RHS_SEED} ##########"
  DEST="${ROOT}/checkpoints/suitesparse_eval_PAPERCMP_${RHS_SEED}"
  rm -rf "$DEST"
  export AUTOSPEC_EVAL_OUT="$DEST"
  for M in Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 6000 "$RHS_SEED" \
      || { echo "EVAL FAILED for $M seed $RHS_SEED"; exit 1; }
  done
done
echo "done"
