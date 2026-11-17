#!/bin/bash
#SBATCH --job-name=logm-step2ft
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_step2ft_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_step2ft_%j.err

# Plan B, stage 2 (sessions/tasks/2026-11-16_plan_b.md; phase1_logm/results/step2_plan_b.md): fine-tune one finished step 2
# run (src/train_logm_step2ft.py), judged at the end by the usability rule (report_backbones.py --check; exit 1 for a run
# that is not usable). Required: FT_SEED (the WK seed to start from, 8000 or 8100). Options (defaults in brackets):
#   FT_EPOCHS [400], FT_BS [2000], FT_LR [1e-5], FT_LR_MIN [1e-7], FT_WARMUP [20 epochs], FT_WD [0], FT_DTYPE [single], FT_EPS [0.5; 0 = exact
#   scaling], FT_LBFGS_ROUNDS [10], FT_LBFGS_ITERS [50], FT_LBFGS_SPECTRA [20000], FT_STOP_AFTER [empty; smoke runs].
#   sbatch --export=ALL,FT_SEED=8000 phase1_logm/slurm/step2ft.sbatch
# The init run is WK's: its folder (stdout.log, plateau_model.pth) and its spectra cache (DATA_DIR of step2k.sbatch),
# both still on the cluster from the runs of 12 November (jobs 1103436/1103437 and their pair).

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
SEED=${FT_SEED:?set FT_SEED}
INIT=$(dirname "$(find checkpoints/randnla/logm_step2 -path "*/quadratic_T10_exact_input_log/*" -path "*_hid_64/*" \
    -path "*/real_0.5_in_interval_kmatch/*" -path "*_epochs_1300/*" -path "*/seed_${SEED}/*" -name stdout.log | head -1)")
[ -f "$INIT/plateau_model.pth" ] || { echo "no WK run for seed ${SEED} (looked for its stdout.log)"; exit 2; }
echo "########## step 2 fine-tuning from ${INIT} ##########"
export CKPT_SRC_DIR=$PWD/checkpoints/randnla/logm_step2

cd src
python ./train_logm_step2ft.py --init_dir "../${INIT}" \
    --epochs "${FT_EPOCHS:-400}" --bs "${FT_BS:-2000}" --lr "${FT_LR:-1e-5}" --lr_min "${FT_LR_MIN:-1e-7}" --warmup_epochs "${FT_WARMUP:-20}" \
    --weight_decay "${FT_WD:-0}" --dtype "${FT_DTYPE:-single}" --scale_eps "${FT_EPS:-0.5}" \
    --lbfgs_rounds "${FT_LBFGS_ROUNDS:-10}" --lbfgs_iters "${FT_LBFGS_ITERS:-50}" --lbfgs_spectra "${FT_LBFGS_SPECTRA:-20000}" \
    ${FT_STOP_AFTER:+--stop_after ${FT_STOP_AFTER}}
cd ..

RUN=$(dirname "$(find checkpoints/randnla/logm_step2/finetune -path "*seed_${SEED}/*" -path "*_epochs_${FT_EPOCHS:-400}/*" \
    -path "*/eps_${FT_EPS:-0.5}_dtype_${FT_DTYPE:-single}*" -name stdout.log -newer "$INIT/stdout.log" | head -1)")
grep "^Plateau\|^Fine-tuning gain\|^L-BFGS: " "$RUN/stdout.log"
python phase1_logm/tools/report_backbones.py --check "$RUN"
