#!/bin/bash
#SBATCH --job-name=logm-timing-est
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_timing_est_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_timing_est_%j.err

# Step 4 of phase1_logm/results/step2_estimated.md: end-to-end timing of the learned selector on estimated inputs
# (phase1_logm/tools/step2/timing_estimated.py). Needs two bundles (git-ignored, copied by scp):
#   ~/autospec_project/timing_bundle       24 November's (matrices' bases, tables), already on the cluster
#   ~/autospec_project/timing_bundle_est   the selectors (job_summary/2026-11-25/estimated/timing_bundle)
# Writes job_summary/2026-11-25/estimated/timing_est_3090.csv.
#   sbatch phase1_logm/slurm/timing_estimated.sbatch

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
python phase1_logm/tools/step2/timing_estimated.py --run "$HOME/autospec_project/timing_bundle" "$HOME/autospec_project/timing_bundle_est" --tag 3090
