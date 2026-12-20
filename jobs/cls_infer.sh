#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# R19/R20: score files with a trained CLS model. Usage: submit_twin.sh <name> -- cls_infer.sh --seed 42 --data f1 f2 ...
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
cd /path/to/workspace
module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1
source tuningenv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd ccd-lm
echo "git commit: $(git rev-parse --short HEAD)"
python cls_infer.py "$@"
