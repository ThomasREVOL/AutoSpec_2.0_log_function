#!/bin/bash
#SBATCH --job-name=logm-step2n
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_step2n_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_step2n_%j.err

# Plan B network arms (sessions/tasks/2026-11-17_network_arms.md; phase1_logm/results/step2_plan_b.md, "Network arms"),
# one run, judged at the end by the usability rule (report_backbones.py --check; exit 1 for a run that is not usable).
# Required: ARM and STEP2_SEED.
#   ARM=S_table   the table at 64 knots as a network (src/build_logm_spread_init.py), fine-tuned by train_logm_step2ft.py
#                 in FTX's regime (exact scaling, 400 epochs, batches 2000, lr 1e-5 to 1e-7, L-BFGS 10 x 50 on 20,000);
#                 on WK's training spectra of that seed (WK's cache, data/logm_step2k_runs/..._hid64_..._seed_<seed>).
#   ARM=S_random  WK's recipe (step2k: kappa-matched mix, lr 5e-4, 1300 epochs) with the spread first layer and exact scaling.
#   ARM=WK0       the control: WK's recipe with exact scaling and the usual random first layer.
#   ARM=D         two hidden layers of HID_DIM [64] and HID2 [64] units, WK's recipe (usual scaling, eps 0.5).
# Options: STEP2_LR [5e-4; S_random, WK0, D], STOP_AFTER [empty; smoke runs].
# Outputs under checkpoints/randnla/logm_step2_planb/ (not logm_step2/: S_table's fine-tuning folder name would be FTX's).
#   sbatch --export=ALL,ARM=S_table,STEP2_SEED=8000 phase1_logm/slurm/step2n.sbatch
# step2k.sbatch is not used: its run tag has no eps and it deletes data/logm_step2k_runs/<tag> first, WK's cache for WK0.

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
ARM=${ARM:?set ARM (S_table, S_random, WK0 or D)}; SEED=${STEP2_SEED:?set STEP2_SEED}
ROOT=checkpoints/randnla/logm_step2_planb
echo "########## Plan B network arm ${ARM}, seed ${SEED} ##########"

if [ "$ARM" = S_table ]; then
    INIT=$ROOT/S_table_init/seed_${SEED}
    WKDATA=data/logm_step2k_runs/quadratic_T10_hid64_real0.5_interval_kmatch_w0.3_e1300_seed_${SEED}
    [ -d "$WKDATA/train" ] || echo "WARNING: WK's spectra cache $WKDATA is missing: the trainer will draw new spectra"
    cd src
    python ./build_logm_spread_init.py --seed "$SEED" --out "../$INIT" || exit 2
    CKPT_SRC_DIR=$PWD/../$ROOT/S_table python ./train_logm_step2ft.py --init_dir "../$INIT" --scale_eps 0 \
        --epochs 400 --bs 2000 --lr 1e-5 --lr_min 1e-7 --warmup_epochs 20 --weight_decay 0 --dtype single \
        --lbfgs_rounds 10 --lbfgs_iters 50 --lbfgs_spectra 20000 ${STOP_AFTER:+--stop_after ${STOP_AFTER}}
    cd ..
    RUN=$(dirname "$(find $ROOT/S_table -path "*seed_${SEED}/*" -name stdout.log -newer "$INIT/stdout.log" | head -1)")
    grep "^Initial evaluation\|^Plateau\|^Fine-tuning gain\|^L-BFGS: " "$RUN/stdout.log"
else
    case "$ARM" in
        S_random) EXTRA="--spread"; HID=64; BLOCK=relu_mlp_norm_hid; EPS=0; SEG="_hid_64_spread" ;;
        WK0)      EXTRA="";         HID=64; BLOCK=relu_mlp_norm_hid; EPS=0; SEG="_hid_64" ;;
        D)        HID=${HID_DIM:-64}; EXTRA="--hid2 ${HID2:-64}"; BLOCK=relu_mlp2_hid; EPS=0.5; SEG="_hid_${HID}x${HID2:-64}" ;;
        *) echo "unknown ARM $ARM"; exit 2 ;;
    esac
    TAG=${ARM}_lr${STEP2_LR:-0.0005}${STOP_AFTER:+_stop${STOP_AFTER}}_seed_${SEED}
    rm -rf "data/logm_step2n_runs/${TAG}"                   # its own spectra cache (drawn as WK's for the seed)
    cd src
    CKPT_SRC_DIR=$PWD/../$ROOT python ./train_logm_step2n.py $EXTRA --kappa_match \
        --transition quadratic --seed "$SEED" --epochs 1300 --warmup 0.1 --lr "${STEP2_LR:-0.0005}" --weight_decay 0.01 \
        --dataset_size 10000 --bs 500 --eval_dim 1000 --T 10 --hid_dim "$HID" --input_dim 5 --mlp_block "$BLOCK" \
        --input_transform log --penalty_weight 0.3 --scale_eps "$EPS" --range_hinge_weight 0 --range_tau 12 \
        --range_quantile 0.1 --collapse_share 0.01 --dtype single --data_dir "../data/logm_step2n_runs/${TAG}" \
        --realistic_share 0.5 --input_mode interval --moments 0 ${STOP_AFTER:+--stop_after ${STOP_AFTER}}
    cd ..
    RUN=$(dirname "$(find $ROOT/quadratic_T10_exact_input_log -path "*${SEG}/*" -path "*/w_0.3_eps_${EPS}/*" \
        -path "*/lr_${STEP2_LR:-0.0005}_*" -path "*/seed_${SEED}/*" -name stdout.log | head -1)")
    grep "^Plateau" "$RUN/stdout.log"
fi
python phase1_logm/tools/report_backbones.py --check "$RUN"
