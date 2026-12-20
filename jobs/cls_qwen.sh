#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# R15: CLS baseline, Qwen2.5-Coder-3B + LoRA + classification head, matched to SFT-r-AO.
# Trains, checks every layer lora_B, then scores the three CT test files. Usage: submit_twin.sh cls-sNN -- cls_qwen.sh --seed NN
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
cd /path/to/workspace
module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1
source tuningenv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cd ccd-lm
echo "git commit: $(git rev-parse --short HEAD)"
python train_cls.py "$@"
