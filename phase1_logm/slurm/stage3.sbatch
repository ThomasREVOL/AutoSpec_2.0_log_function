#!/bin/bash
#SBATCH --job-name=logm-stage3
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_stage3_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_stage3_%j.err

# Plan B stage 3 (sessions/tasks/2026-11-17_stage3.md; phase1_logm/results/step2_plan_b.md, "Stage 3"): the table plus a
# correction network (src/train_logm_stage3.py), one run, judged at the end by the usability rule (report_backbones.py
# --check; exit 1 for a run that is not usable). Required: STEP2_SEED (a WK seed: its training spectra and test set),
# FEATURES (M: moments; P: per-step Ritz values; K: log kappa only, the control), MU (the distance weight; 0 is one arm).
# Options: S3_EPOCHS [400], S3_LR [1e-5], S3_LBFGS_ROUNDS [10], STOP_AFTER [empty; smoke runs].
#   sbatch --export=ALL,STEP2_SEED=8000,FEATURES=M,MU=0 phase1_logm/slurm/stage3.sbatch
# Outputs under checkpoints/randnla/logm_step2_planb/stage3/.

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
SEED=${STEP2_SEED:?set STEP2_SEED}; FEAT=${FEATURES:?set FEATURES (M, P or K)}; MU=${MU:?set MU}
ROOT=checkpoints/randnla/logm_step2_planb
WKDATA=data/logm_step2k_runs/quadratic_T10_hid64_real0.5_interval_kmatch_w0.3_e1300_seed_${SEED}
echo "########## Plan B stage 3: features ${FEAT}, mu ${MU}, seed ${SEED} ##########"
[ -d "$WKDATA/train" ] || echo "WARNING: WK's spectra cache $WKDATA is missing: the trainer will draw new spectra"
MUG=$(python -c "import sys; print(format(float(sys.argv[1]), 'g'))" "$MU")      # as the run name writes it

cd src
CKPT_SRC_DIR=$PWD/../$ROOT python ./train_logm_stage3.py --seed "$SEED" --features "$FEAT" --mu "$MU" \
    --epochs "${S3_EPOCHS:-400}" --bs 2000 --lr "${S3_LR:-1e-5}" --lr_min 1e-7 --warmup_epochs 20 --weight_decay 0 \
    --lbfgs_rounds "${S3_LBFGS_ROUNDS:-10}" --lbfgs_iters 50 --lbfgs_spectra 20000 ${STOP_AFTER:+--stop_after ${STOP_AFTER}}
cd ..

RUN=$(dirname "$(find "$ROOT/stage3/${FEAT}_mu_${MUG}_hid_64" -path "*_epochs_${S3_EPOCHS:-400}*" -path "*/seed_${SEED}/*" -name stdout.log | head -1)")
grep "^The table\|^Initial evaluation\|^Plateau\|^Gain over the table\|^L-BFGS: " "$RUN/stdout.log"
python phase1_logm/tools/report_backbones.py --check "$RUN"
