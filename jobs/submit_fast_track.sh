#!/bin/bash
# Submit the fast-track runs as twin-guarded jobs (ACCOUNT_A + ACCOUNT_B).
# Training (1 GPU each, matched to the KD-pj recipe) and multi-GPU vLLM inference; SFT-r inference
# waits for its training pair. Every submission is appended to submitted_jobs.tsv.
# Usage: ./submit_fast_track.sh [--with-qwen-ao]
set -euo pipefail
cd "$(dirname "$0")"
LOG=submitted_jobs.tsv
twin() { local out; out=$(./submit_twin.sh "$@"); echo "$out"; echo -e "$(date -Is)\t$out" | tr ' ' '\t' >> "$LOG"; echo "$out" | awk '{print $3":"$4}'; }

# training
T_PHI=$(twin sft-r-pj-phi -- sft_r_phi.sh | tail -1)
T_QWEN=$(twin sft-r-pj-qwen -- sft_r_qwen.sh | tail -1)
[ "${1:-}" = "--with-qwen-ao" ] && T_QAO=$(twin sft-r-pj-qwen-ao -- sft_r_qwen_answer_only.sh | tail -1)

# inference (vLLM, 2 GPUs each)
twin inf-base-phi   -- infer_vllm.sh base-phi   "gen force direct"
twin inf-base-qwen  -- infer_vllm.sh base-qwen  "gen force direct"
twin inf-kd-pj-phi  -- infer_vllm.sh kd-pj-phi  "gen force direct"
twin inf-kd-pj-qwen -- infer_vllm.sh kd-pj-qwen "gen force direct"
twin inf-sft-r-pj-phi  --dependency=afterany:$T_PHI  -- infer_vllm.sh sft-r-pj-phi  "gen direct"
twin inf-sft-r-pj-qwen --dependency=afterany:$T_QWEN -- infer_vllm.sh sft-r-pj-qwen "gen direct"
[ -n "${T_QAO:-}" ] && twin inf-sft-r-pj-qwen-ao --dependency=afterany:$T_QAO -- infer_vllm.sh sft-r-pj-qwen-ao "gen direct"
true
