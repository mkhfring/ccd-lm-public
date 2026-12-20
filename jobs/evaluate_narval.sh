#!/bin/bash
#SBATCH --account=ACCOUNT_C
#SBATCH --job-name=evaluate
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err

# Runs audit/evaluate.py (reads vllm_runs/test_*.jsonl, writes eval/{metrics,contrasts,prevalence}.csv).
# Usage: sbatch jobs/evaluate_narval.sh   (NOT submitted automatically)
set -euo pipefail
module load StdEnv/2023 gcc python/3.11.5
module load arrow/15.0.1
source /path/to/workspace/tuningenv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # keep BLAS to the 1 CPU we asked for
cd /path/to/workspace/ccd-lm
echo "commit=$(git rev-parse --short HEAD) files=$(ls vllm_runs/test_*.jsonl | wc -l)"
python audit/evaluate.py
ls -l eval
