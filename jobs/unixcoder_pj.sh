#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --job-name=unixcoder-pj
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# UniXcoder pair-classifier baseline (R2-2): trained on the KD-pj Python-Java pairs with gold labels,
# evaluated on all 8 test files. See unixcoder_baseline.py.
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
cd /path/to/workspace
module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1  # full version: the short python/3.11 alias does not load on Narval
source tuningenv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd ccd-lm
echo "git commit: $(git rev-parse --short HEAD)"
python unixcoder_baseline.py "$@"
