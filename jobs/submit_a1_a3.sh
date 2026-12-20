#!/bin/bash
# Seed and decoding experiments.
#   A1  Label-first KD (KD-lf, Qwen, answer-only loss) at training seeds 43 and 44: train, then run the
#       three CodeNet test files and the 594 validation rows. Also run the validation rows for the
#       seed-matched SFT-r-AO models, so both sides of each contrast get a threshold tuned per seed.
#   A2  Decoding control: the seed-42 trace-first models (Phi-3 KD-pj, Qwen KD-pj-AO) with repetition
#       penalty 1.1, fixed in advance, on the three CodeNet test files. Written to vllm_runs_rp110/,
#       so nothing in vllm_runs/ is touched.
#   A3  XLCoST Java-Python for the primary Qwen pair (KD-pj-AO, SFT-r-AO) at seeds 43 and 44.
# Same scripts, data, split and recipes as the 25 Nov jobs (sacct SubmitLine of [local job IDs omitted]
# [local job IDs omitted]
# Inference skips any output file that already exists, so resubmitting is safe.
#
# Usage:  DRY_RUN=1 jobs/submit_a1_a3.sh      print every submission, submit nothing
#         jobs/submit_a1_a3.sh                submit all three groups
#         ONLY="a1 a3" jobs/submit_a1_a3.sh   submit some groups (a1, a2, a3)
set -euo pipefail
cd /path/to/workspace/ccd-lm/jobs
export CC_CLUSTER=narval
unset DATA
SCR=/path/to/scratch/ccd-lm-models
MOD=/path/to/workspace/models
FEEDS=extended-experiments/test_file_feeds
VAL=$FEEDS/val_Java_Python.jsonl
XL=$FEEDS/test_xlcost_Java_Python.jsonl
DRY="${DRY_RUN:-0}"

grep -q -- '--repetition-penalty' ../vllm_inference.py || { echo "vllm_inference.py has no --repetition-penalty"; exit 1; }
grep -q '"kd-pj-qwen-lf-ao-s44"' ../vllm_inference.py || { echo "vllm_inference.py has no KD-lf seed models"; exit 1; }
for f in "../$VAL" "../$XL"; do [ -f "$f" ] || { echo "missing input $f"; exit 1; }; done

want() { [ -z "${ONLY:-}" ] || [[ " $ONLY " == *" $1 "* ]]; }

# twin <name> [sbatch options] -- <job script> [args]
# Prints "TWIN <tag> <id1> <id2>" on stdout and a one-line summary on stderr. DATA is passed to the job
# through sbatch --export=ALL (unset = the three CodeNet test files).
twin() {
  local T
  if [ "$DRY" = 1 ]; then
    echo "DRY  DATA=${DATA:-<3 CodeNet test files>}  submit_twin.sh $*" >&2
    T="TWIN $1-dry 0 0"
  else
    T=$(./submit_twin.sh "$@" | grep TWIN)
    echo "$(date -Iseconds)	$T" >> submitted_jobs.tsv
    echo "submitted $T" >&2
  fi
  echo "$T"
}

if want a1; then
  LF=(--prompt-style train --max-new-tokens 4096 --direct-prefix Answer:)
  for S in 43 44; do
    KEY=kd-pj-qwen-lf-ao-s$S
    OUT=qwen-kd-pj-lf-answer-only-s$S
    # merged models go to scratch (the project space is nearly full), linked into ../models as before
    if [ "$DRY" != 1 ] && [ ! -e "$MOD/$OUT-merged" ]; then
      mkdir -p "$SCR/$OUT-merged"; ln -s "$SCR/$OUT-merged" "$MOD/$OUT-merged"
    fi
    read -r _ _ A B <<< "$(twin "train-kd-lf-s$S" --gres=gpu:a100:1 -- \
        train_fix.sh fine-tune-llm-all-models-v2.py kd_lf qcode "$OUT" qwen2.5-Coder-3B-Instruct --answer-only-loss --seed "$S")"
    twin "tp-kd-lf-s$S" --gres=gpu:a100:2 --time=06:00:00 --dependency=afterany:$A:$B -- \
        infer_vllm.sh "$KEY" "gen force direct" "${LF[@]}" > /dev/null
    export DATA=$VAL
    twin "val-kd-lf-s$S" --gres=gpu:a100:2 --time=06:00:00 --dependency=afterany:$A:$B -- \
        infer_vllm.sh "$KEY" "gen force direct" "${LF[@]}" > /dev/null
    twin "val-sft-r-qwen-ao-s$S" --gres=gpu:a100:2 --time=02:00:00 -- \
        infer_vllm.sh "sft-r-pj-qwen-ao-s$S" "gen force direct" --prompt-style train > /dev/null
    unset DATA
  done
fi

if want a2; then
  RP=(--max-new-tokens 4096 --repetition-penalty 1.1 --out-dir vllm_runs_rp110)
  twin rp-kd-phi --gres=gpu:a100:4 --time=06:00:00 -- infer_vllm.sh kd-pj-phi-fix "gen force direct" "${RP[@]}" > /dev/null
  twin rp-kd-qwen-ao --gres=gpu:a100:2 --time=06:00:00 -- infer_vllm.sh kd-pj-qwen-ao-fix "gen force direct" "${RP[@]}" > /dev/null
fi

if want a3; then
  export DATA=$XL
  for S in 43 44; do
    twin "xl-kd-qwen-ao-s$S" --gres=gpu:a100:2 --time=04:00:00 -- \
        infer_vllm.sh "kd-pj-qwen-ao-s$S" "gen force direct" --max-new-tokens 4096 > /dev/null
    twin "xl-sft-r-qwen-ao-s$S" --gres=gpu:a100:2 --time=02:00:00 -- \
        infer_vllm.sh "sft-r-pj-qwen-ao-s$S" "gen force direct" --prompt-style train > /dev/null
  done
  unset DATA
fi
