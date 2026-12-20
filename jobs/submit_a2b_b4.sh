#!/bin/bash
# A2b and B4.
#   A2b  Output-only penalty for the trace-first arm: seed-42 KD-pj Phi-3 and KD-pj-AO Qwen on the three
#        CodeNet files, frequency penalty 0.1 (fixed before the runs; vLLM counts only generated tokens),
#        otherwise as A2 (paper prompt, greedy, 4,096 tokens). Written to vllm_runs_fp010/.
#   B4   Label-first KD for Phi-3, seed 42: train on kd_lf with the Phi-3 KD-pj recipe (fine-tuning-llm.py,
#        prompt-masked loss, batch 4 x 16, fp16; KD-pj took 9 h 22 min on one A100), then the three CodeNet
#        files and the 594 validation rows in the label-first natural format (training prompt, 4,096 tokens,
#        direct score after "Answer:"), as for Qwen KD-lf.
# Every job is submitted under three accounts with one guard lock (twin_guard.sh): the first copy to start
# cancels the other two. Jobs that wait for training depend on all three training copies (afterany).
# Usage:  DRY_RUN=1 jobs/submit_a2b_b4.sh   print every submission, submit nothing
#         jobs/submit_a2b_b4.sh             submit
set -euo pipefail
cd /path/to/workspace/ccd-lm/jobs
unset DATA
ACCOUNTS=(ACCOUNT_C ACCOUNT_A ACCOUNT_B)
SCR=/path/to/scratch/ccd-lm-models
MOD=/path/to/workspace/models
VAL=extended-experiments/test_file_feeds/val_Java_Python.jsonl
DRY="${DRY_RUN:-0}"

grep -q -- '--frequency-penalty' ../vllm_inference.py || { echo "vllm_inference.py has no --frequency-penalty"; exit 1; }
grep -q '"kd-pj-phi-lf"' ../vllm_inference.py || { echo "vllm_inference.py has no kd-pj-phi-lf"; exit 1; }
grep -q '"kd_lf"' ../fine-tuning-llm.py || { echo "fine-tuning-llm.py has no kd_lf data key"; exit 1; }
[ -f ../results/kd_lf_pj.jsonl ] && [ -f "../$VAL" ] || { echo "missing input"; exit 1; }

# three <name> [sbatch options] -- <job script> [args]; prints the three job ids separated by ":"
three() {
  local NAME="$1"; shift
  local OPTS=(); while [ "$1" != "--" ]; do OPTS+=("$1"); shift; done; shift
  local TAG="${NAME}-$(date +%m%d%H%M%S)-$RANDOM" ids=() id
  for ACC in "${ACCOUNTS[@]}"; do
    if [ "$DRY" = 1 ]; then
      echo "DRY  DATA=${DATA:-<3 CodeNet files>}  sbatch --account=$ACC --job-name=$TAG ${OPTS[*]} $*" >&2; id=0
    else
      id=$(sbatch --parsable --account="$ACC" --job-name="$TAG" --export=ALL,TWIN_LOCK="$PWD/locks/$TAG" "${OPTS[@]}" "$@")
      id="${id%%;*}"
    fi
    ids+=("$id")
  done
  [ "$DRY" = 1 ] || echo "$(date -Iseconds)	TRIPLE $TAG ${ids[*]}" >> submitted_jobs.tsv
  echo "submitted $TAG ${ids[*]}" >&2
  local IFS=:; echo "${ids[*]}"
}

# A2b: output-only penalty
FP=(--max-new-tokens 4096 --frequency-penalty 0.1 --out-dir vllm_runs_fp010)
three fp-kd-phi --gres=gpu:a100:4 --time=06:00:00 -- infer_vllm.sh kd-pj-phi-fix "gen force direct" "${FP[@]}" > /dev/null
three fp-kd-qwen-ao --gres=gpu:a100:2 --time=06:00:00 -- infer_vllm.sh kd-pj-qwen-ao-fix "gen force direct" "${FP[@]}" > /dev/null

# B4: label-first KD for Phi-3, seed 42; merged model on scratch (the project space is nearly full), linked into models/
OUT=mini-kd-pj-lf
if [ "$DRY" != 1 ] && [ ! -e "$MOD/$OUT-merged" ]; then
  mkdir -p "$SCR/$OUT-merged"; ln -s "$SCR/$OUT-merged" "$MOD/$OUT-merged"
fi
T=$(three train-kd-lf-phi --gres=gpu:a100:1 --time=12:00:00 -- \
    train_fix.sh fine-tuning-llm.py kd_lf mini "$OUT" Phi-3-mini-128k-instruct --per-device-batch 4 --grad-accum 16 --seed 42)
LF=(--prompt-style train --max-new-tokens 4096 --direct-prefix Answer:)
three tp-kd-lf-phi --gres=gpu:a100:4 --time=06:00:00 --dependency=afterany:$T -- \
    infer_vllm.sh kd-pj-phi-lf "gen force direct" "${LF[@]}" > /dev/null
export DATA=$VAL
three val-kd-lf-phi --gres=gpu:a100:4 --time=06:00:00 --dependency=afterany:$T -- \
    infer_vllm.sh kd-pj-phi-lf "gen force direct" "${LF[@]}" > /dev/null
unset DATA
