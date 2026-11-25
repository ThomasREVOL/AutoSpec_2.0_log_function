#!/bin/bash
#SBATCH --job-name=logm-rmt-rows
#SBATCH --account=students
#SBATCH --partition=3090,P100
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_rmt_rows_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_rmt_rows_%j.err

# Random-matrix suite, item 2: the rows of the given subfamilies (phase1_logm/tools/step2/rmt_pool.py --stage rows;
# resumable, a rerun skips the rows already in rows_<s>.json). The argument is a comma-separated list of subfamilies:
# 0 Marchenko-Pastur, 1 spiked, 2 HTMP ν < 4, 3 HTMP ν ≥ 4, 4 low rank plus noise, 5 clustered, 6 polynomial decay.
# Needs job_summary/2026-11-16/plan_b/table.json and job_summary/2026-11-18/realistic_table/{table_R,table_G,threshold}.json
# (git-ignored: copied by scp). Writes job_summary/2026-11-25/rmt_pool/rows_<s>.json.
#   sbatch phase1_logm/slurm/rmt_rows.sbatch 0,1,4

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv
python phase1_logm/tools/step2/rmt_pool.py --stage rows --subs "$1"
