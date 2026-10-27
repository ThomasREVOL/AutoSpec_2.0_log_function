#!/bin/bash
#SBATCH --job-name=autospec-sweep
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/sweep_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/sweep_%j.err

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

grep -q $'\r' src/scripts/eval_autospec.sh && { echo "CRLF -- aborting"; exit 1; }

CKPT=$(find checkpoints/randnla -path "*loss_log_ratio_exp_omega_8*" -path "*seed_6000/*" \
            -path "*head_epochs_500/*" -path "*seed_42/*" -name model.pth | head -1)
[ -z "$CKPT" ] && { echo "NO CHECKPOINT"; exit 1; }
export AUTOSPEC_INFERENCE_CHECKPOINT_PATH="${ROOT}/${CKPT}"

for CFG in "none b_randn" "1e-9 b_randn" "1e-8 b_randn" "none x_randn"; do
  set -- $CFG; CR=$1; RH=$2
  echo "########## cg_restart=${CR}  rhs=${RH} ##########"
  DEST="${ROOT}/checkpoints/suitesparse_eval_SWEEP_${CR}_${RH}"
  rm -rf "$DEST"
  export AUTOSPEC_EVAL_OUT="$DEST" EVAL_CG_RESTART=1e-8 EVAL_RHS="$RH"
  for M in Schmid/thermal1 UTEP/Dubcova2 AMD/G2_circuit Wissgott/parabolic_fem; do
    bash ./src/scripts/eval_autospec.sh "$M" jacobi 200 6000 42 \
      || { echo "FAILED: $M  cg_restart=$CR rhs=$RH"; exit 1; }
  done
done
echo "sweep done"
