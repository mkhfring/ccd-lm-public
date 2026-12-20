#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --job-name=sft-r-pj-phi
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=60G
#SBATCH --time=08:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# SFT-r-pj: label-only twin of KD-pj (same rows, split, recipe).
# Run from the parent directory so outputs land next to the KD-pj checkpoints (../results/ or ccd-lm/results/).
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
cd /path/to/workspace
module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1  # full version: the short python/3.11 alias does not load on Narval
source tuningenv/bin/activate
echo "git commit: $(git -C ccd-lm rev-parse --short HEAD)"
python ccd-lm/fine-tuning-llm.py -d sft_r -m mini -o mini-sft-r-pj

# Merge the LoRA adapter into a standalone fp16 model for vLLM (same way the KD-pj models were merged).
LORA="$(ls -d /path/to/workspace/results/mini-sft-r-pj/checkpoint-* | sort -V | tail -1)"
echo "merging $LORA"
python merge_lora.py --base models/Phi-3-mini-128k-instruct --lora "$LORA" --out models/mini-sft-r-pj-merged
