#!/bin/bash
#SBATCH --account=ACCOUNT_C
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# Runs one CPU audit script. Usage: sbatch -J <name> jobs/audit_cpu.sh audit/<script>.py
set -euo pipefail
module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1
source /path/to/workspace/tuningenv/bin/activate
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
cd /path/to/workspace/ccd-lm
echo "commit=$(git rev-parse --short HEAD) script=$1"
python "$1"
