#!/bin/bash
#SBATCH --job-name=t8-cheb
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/t8_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/t8_%j.err

# Worklist T8: the authors' Chebyshev against ours, inside our evaluation, so that only the
# polynomial differs (same probe, model, right-hand sides, no CG restart). One job per variant:
#   odd11   our recurrence, residual degree 11 (10 matrix-vector products): the baseline everywhere else
#   even12  our recurrence, residual degree 12 (11 products): isolates the even degree
#   matlab  the authors' recurrence at degree 11 (11 products, residual degree 12, shifted rho;
#           precond/ChebyshevMATLAB.py): adds their off-by-one to the even degree
# The paper's checkpoint (the eval_autospec.sh default), probes 200 and 50, ten right-hand sides; the
# probe is seeded with the right-hand side's seed, so these are ten probes as well, which is what a
# spread across seeds (Q12) needs. Summarise with tools/summarize_t8.py.
#
# This launcher exists because autospec_probe_sweep.sbatch refuses an even Chebyshev degree, on
# purpose; even12 is the one place an even degree is wanted.
#
# Usage: for V in odd11 even12 matlab; do VARIANT=$V sbatch src/scripts/slurm/t8_chebyshev_variants.sbatch; done

set -u
source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/autospec_dev"
export PYTHONUNBUFFERED=1
ROOT="$HOME/autospec_project/autospec_dev"

grep -q $'\r' src/scripts/eval_autospec.sh && { echo "CRLF in eval_autospec.sh -- aborting"; exit 1; }
[ -f src/evaluation/evaluation_python/precond/ChebyshevMATLAB.py ] || { echo "ChebyshevMATLAB.py missing -- aborting"; exit 1; }
grep -q "CHEB_VARIANT" src/evaluation/evaluation_python/run_suitesparse_evaluation.py \
  || { echo "run_suitesparse_evaluation.py does not read CHEB_VARIANT -- aborting"; exit 1; }

VARIANT="${VARIANT:?set VARIANT to odd11, even12 or matlab}"
case "$VARIANT" in
  odd11)  export EVAL_CHEB_DEGREE=11 CHEB_VARIANT=true ;;
  even12) export EVAL_CHEB_DEGREE=12 CHEB_VARIANT=true ;;
  matlab) export EVAL_CHEB_DEGREE=11 CHEB_VARIANT=matlab ;;
  *) echo "unknown VARIANT ${VARIANT}"; exit 1 ;;
esac
export EVAL_CG_RESTART=none EVAL_RHS=b_randn
PROBES="${PROBES:-200 50}"
RHS_SEEDS="${RHS_SEEDS:-42 43 44 45 46 47 48 49 50 51}"
MATRICES="${MATRICES:-Oleg/thermal_cookie Wissgott/parabolic_fem Schmid/thermal1 AMD/G2_circuit}"

echo "########## T8 | variant ${VARIANT} | chebyshev_degree ${EVAL_CHEB_DEGREE} | recurrence ${CHEB_VARIANT} ##########"
echo "PROBES    = ${PROBES}"
echo "RHS_SEEDS = ${RHS_SEEDS}"
echo "MATRICES  = ${MATRICES}"

for P in ${PROBES}; do
  for S in ${RHS_SEEDS}; do
    DEST="${ROOT}/checkpoints/suitesparse_eval_T8_${VARIANT}_PROBE${P}_0_0_rhs${S}"
    rm -rf "$DEST"; export AUTOSPEC_EVAL_OUT="$DEST"
    for M in ${MATRICES}; do
      bash ./src/scripts/eval_autospec.sh "$M" jacobi "$P" 6000 "$S" \
        || { echo "EVAL FAILED: $M probe $P seed $S"; exit 1; }
    done
  done
done
echo "===== done ====="
