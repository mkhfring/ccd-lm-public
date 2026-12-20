#!/bin/bash
# R6 (training seeds 43, 44 for the primary pairs) and R7 (SFT-a-pj).
# Same scripts, data, split and recipe as the fixed seed-42 runs (sacct SubmitLine of jobs
# [local job IDs omitted]
# Merged models go to scratch (the ACCOUNT_A project space is nearly full) and are linked into
# ../models under the usual names. Inference is queued with afterany on both training twins.
set -euo pipefail
cd /path/to/workspace/ccd-lm/jobs
export CC_CLUSTER=narval
SCR=/path/to/scratch/ccd-lm-models
MOD=/path/to/workspace/models
PHI_EXTRA="--per-device-batch 4 --grad-accum 16"
mkdir -p "$SCR"

# key | train script | data | model key | output name | base folder | extra args | inference modes/args
RUNS=(
  "kd-pj-phi-s43|fine-tuning-llm.py|v2|mini|mini-kd-pj-fix-s43|Phi-3-mini-128k-instruct|$PHI_EXTRA --seed 43|kd"
  "kd-pj-phi-s44|fine-tuning-llm.py|v2|mini|mini-kd-pj-fix-s44|Phi-3-mini-128k-instruct|$PHI_EXTRA --seed 44|kd"
  "sft-r-pj-phi-s43|fine-tuning-llm.py|sft_r|mini|mini-sft-r-pj-fix-s43|Phi-3-mini-128k-instruct|$PHI_EXTRA --seed 43|sft"
  "sft-r-pj-phi-s44|fine-tuning-llm.py|sft_r|mini|mini-sft-r-pj-fix-s44|Phi-3-mini-128k-instruct|$PHI_EXTRA --seed 44|sft"
  "kd-pj-qwen-ao-s43|fine-tune-llm-all-models-v2.py|v2|qcode|qwen-kd-pj-answer-only-fix-s43|qwen2.5-Coder-3B-Instruct|--answer-only-loss --seed 43|kd"
  "kd-pj-qwen-ao-s44|fine-tune-llm-all-models-v2.py|v2|qcode|qwen-kd-pj-answer-only-fix-s44|qwen2.5-Coder-3B-Instruct|--answer-only-loss --seed 44|kd"
  "sft-r-pj-qwen-ao-s43|fine-tune-llm-all-models-v2.py|sft_r|qcode|qwen-sft-r-pj-answer-only-fix-s43|qwen2.5-Coder-3B-Instruct|--answer-only-loss --seed 43|sft"
  "sft-r-pj-qwen-ao-s44|fine-tune-llm-all-models-v2.py|sft_r|qcode|qwen-sft-r-pj-answer-only-fix-s44|qwen2.5-Coder-3B-Instruct|--answer-only-loss --seed 44|sft"
  "sft-a-pj-phi|fine-tuning-llm.py|sft_a|mini|mini-sft-a-pj|Phi-3-mini-128k-instruct|$PHI_EXTRA --seed 42|sft"
  "sft-a-pj-qwen-ao|fine-tune-llm-all-models-v2.py|sft_a|qcode|qwen-sft-a-pj-answer-only|qwen2.5-Coder-3B-Instruct|--answer-only-loss --seed 42|sft"
)

for row in "${RUNS[@]}"; do
  IFS="|" read -r KEY SCRIPT DATA MKEY OUT BASE EXTRA KIND <<< "$row"
  # ONLY="key1 key2": resubmit a subset (24 Nov: 8 runs failed on the project disk quota; outputs now on scratch)
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $KEY "* ]]; then continue; fi
  [ -e "$MOD/$OUT-merged" ] || { mkdir -p "$SCR/$OUT-merged"; ln -s "$SCR/$OUT-merged" "$MOD/$OUT-merged"; }
  # shellcheck disable=SC2086
  T=$(./submit_twin.sh "train-$KEY" -- train_fix.sh "$SCRIPT" "$DATA" "$MKEY" "$OUT" "$BASE" $EXTRA | grep TWIN)
  echo "$(date -Iseconds)	$T" >> submitted_jobs.tsv
  read -r _ _ A B <<< "$T"
  if [ "$KIND" = kd ]; then   # natural format: paper prompt, forced conclusion; KD runs use the 4,096-token cap
    G=$([ "${MKEY}" = mini ] && echo 4 || echo 2)
    I=$(./submit_twin.sh "inf-$KEY" --gres=gpu:a100:$G --time=06:00:00 --dependency=afterany:$A:$B -- \
        infer_vllm.sh "$KEY" "gen force direct" --max-new-tokens 4096 | grep TWIN)
  else                        # natural format: training prompt, lenient parse (+ direct)
    I=$(./submit_twin.sh "tp-$KEY" --gres=gpu:a100:2 --time=03:00:00 --dependency=afterany:$A:$B -- \
        infer_vllm.sh "$KEY" "gen force direct" --prompt-style train | grep TWIN)
  fi
  echo "$(date -Iseconds)	$I" >> submitted_jobs.tsv
  echo "$KEY  train $A/$B  ->  $(echo "$I" | awk '{print $3"/"$4}')"
done
