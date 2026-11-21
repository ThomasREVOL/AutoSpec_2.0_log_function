#!/bin/bash
#SBATCH --job-name=logm-timing
#SBATCH --account=students
#SBATCH --partition=3090
#SBATCH --qos=qos-student
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/home/infres/revol-24/autospec_project/logs/logm_timing_%j.out
#SBATCH --error=/home/infres/revol-24/autospec_project/logs/logm_timing_%j.err

# Tuesday deck, test 1 (phase1_logm/tools/step2/deck_timing.py): wall time and accuracy of log A on an RTX 3090 and the
# node's CPU, n = 256 to 8192, batches of 1, 16, 64 at n <= 1024, float32 / float16 / bfloat16. Reads
# phase1_logm/plan_b/deck_timing_coeffs.json (committed); writes job_summary/2026-11-24/timing_3090.csv.
#   sbatch phase1_logm/slurm/deck_timing.sbatch

source "$HOME/.venvs/autospec/bin/activate"
cd "$HOME/autospec_project/AutoSpec_2.0_log_function"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
nvidia-smi --query-gpu=name,memory.total --format=csv
python phase1_logm/tools/step2/deck_timing.py --max_n 8192 --tag 3090
