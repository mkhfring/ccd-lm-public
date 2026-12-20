#!/bin/bash
#SBATCH --account=ACCOUNT_C
#SBATCH --job-name=pr_auc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err

# Runs audit/pr_auc.py.
# Usage: sbatch jobs/pr_auc_narval.sh
set -euo pipefail
module load StdEnv/2023 gcc python/3.11.5
module load arrow/15.0.1
source /path/to/workspace/tuningenv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # keep BLAS to the 1 CPU we asked for
cd /path/to/workspace/ccd-lm
echo "commit=$(git rev-parse --short HEAD) files=$(ls vllm_runs/test_*.jsonl | wc -l)"
python audit/pr_auc.py
ls -l eval
