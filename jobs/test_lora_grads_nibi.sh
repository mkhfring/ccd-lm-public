#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --job-name=test-lora-grads
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# Smoke test of the LoRA gradient fix. One backward pass per setting.
set -euo pipefail
module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1
source /path/to/workspace/tuningenv/bin/activate
cd /path/to/workspace/ccd-lm
python audit/test_lora_grads.py
