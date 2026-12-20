#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --job-name=kd-pj-qwen-ao
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# KD-pj Qwen answer-only: matched partner of SFT-r-pj Qwen answer-only. Same script, rows (v2), split, recipe; only the target differs (teacher reasoning).
# Run from the parent directory so outputs land next to the KD-pj checkpoints (../results/ or ccd-lm/results/).
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
cd /path/to/workspace
module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1  # full version: the short python/3.11 alias does not load on Narval
source tuningenv/bin/activate
echo "git commit: $(git -C ccd-lm rev-parse --short HEAD)"
python ccd-lm/fine-tune-llm-all-models-v2.py -d v2 -m qcode -o qwen-kd-pj-answer-only --answer-only-loss

# Merge the LoRA adapter into a standalone fp16 model for vLLM (same way the KD-pj models were merged).
LORA="/path/to/workspace/ccd-lm/results/qwen-kd-pj-answer-only/final"
echo "merging $LORA"
python merge_lora.py --base models/qwen2.5-Coder-3B-Instruct --lora "$LORA" --out models/qwen-kd-pj-answer-only-merged
