#!/bin/bash
#SBATCH --job-name=logm-timing-real
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_timing_real_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_timing_real_%j.err

# Tuesday deck: timing and accuracy on the real test matrices (phase1_logm/tools/step2/deck_timing_real.py). Needs the
# bundle copied first to ~/autospec_project/timing_bundle (matrices' bases, tables, WK's models: git-ignored locally).
# Writes job_summary/2026-11-24/timing_real_3090.csv.
#   sbatch phase1_logm/slurm/deck_timing_real.sbatch

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
python phase1_logm/tools/step2/deck_timing_real.py --run "$HOME/autospec_project/timing_bundle" --tag 3090
