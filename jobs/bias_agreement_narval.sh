#!/bin/bash
#SBATCH --account=ACCOUNT_C
#SBATCH --job-name=bias-agreement
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# Q4 positive bias and Q3 rule agreement. CPU only.
set -euo pipefail
module load StdEnv/2023 gcc python/3.11.5
module load arrow/15.0.1
source /path/to/workspace/tuningenv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /path/to/workspace/ccd-lm
echo "commit=$(git rev-parse --short HEAD)"
python audit/bias_agreement.py
