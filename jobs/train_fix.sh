#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# Retrain one condition after the LoRA gradient fix.
# Same script, data, split and recipe as the original run; the only change is model.enable_input_require_grads().
# Usage: submit_twin.sh <name> -- train_fix.sh <train script> <data key> <model key> <output name> <base folder> [extra args]
#   e.g. train_fix.sh fine-tune-llm-all-models-v2.py sft_r qcode qwen-sft-r-pj-fix qwen2.5-Coder-3B-Instruct --answer-only-loss
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
SCRIPT="$1"; DATA="$2"; MKEY="$3"; OUTNAME="$4"; BASE="$5"; shift 5
cd /path/to/workspace
module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1
source tuningenv/bin/activate
echo "git commit: $(git -C ccd-lm rev-parse --short HEAD)  fix: $(grep -c enable_input_require_grads ccd-lm/$SCRIPT)"
grep -q enable_input_require_grads "ccd-lm/$SCRIPT" || { echo "fix missing in $SCRIPT"; exit 1; }
python "ccd-lm/$SCRIPT" -d "$DATA" -m "$MKEY" -o "$OUTNAME" "$@"
# fine-tuning-llm.py writes to ./results/<out>/checkpoint-*; fine-tune-llm-all-models-v2.py to ccd-lm/results/<out>/final
if [ -d "ccd-lm/results/$OUTNAME/final" ]; then LORA="ccd-lm/results/$OUTNAME/final";
else LORA="$(ls -d results/$OUTNAME/checkpoint-* | sort -V | tail -1)"; fi
echo "adapter: $LORA"
# The adapter must have non-zero LoRA B matrices inside the layers, otherwise stop before merging.
python - "$LORA" <<'PY'
import sys
from safetensors import safe_open
with safe_open(sys.argv[1] + "/adapter_model.safetensors", "pt") as f:
    b = [(k, float(f.get_tensor(k).float().abs().sum())) for k in f.keys() if "lora_B" in k and "lm_head" not in k]
nz = sum(v > 0 for _, v in b)
print(f"layer lora_B non-zero: {nz}/{len(b)}")
sys.exit(0 if b and nz == len(b) else 1)
PY
python merge_lora.py --base "models/$BASE" --lora "$LORA" --out "models/$OUTNAME-merged"
echo "merged -> models/$OUTNAME-merged"
