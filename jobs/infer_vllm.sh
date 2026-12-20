#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --job-name=vllm-infer
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# Batched multi-GPU inference with vLLM (data parallel: one model copy per GPU).
# Usage: sbatch --job-name=<name> infer_vllm.sh <model> "<modes>" [extra args for vllm_inference.py]
#   e.g. sbatch --job-name=kd-pj-qwen infer_vllm.sh kd-pj-qwen "gen force direct"
# Test files default to the fast-track panel CT-fast; override with DATA="file1 file2" in the environment.
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
MODEL="$1"; MODES="$2"; shift 2
DATA="${DATA:-extended-experiments/test_file_feeds/test_same_Java_Python.jsonl extended-experiments/test_file_feeds/test_different_Java_Python.jsonl extended-experiments/test_file_feeds/test_different_Rust_Ruby.jsonl}"

module load StdEnv/2023 python/3.13.2 opencv/4.13.0 cuda/13.2
export CUDA_HOME="$EBROOTCUDA"   # FlashInfer JIT needs nvcc; vLLM wheels are built with cuda/13.2
virtualenv --no-download -q "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --no-index -q --upgrade pip
REQ=/path/to/workspace/ccd-lm/jobs/vllm-requirements.txt
if [ -f "$REQ" ]; then pip install --no-index -q -r "$REQ"; else pip install --no-index -q vllm==0.25.0; fi
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_USE_FLASHINFER_SAMPLER=0   # greedy decoding; avoids compiling FlashInfer sampling kernels
cd /path/to/workspace/ccd-lm
echo "model=$MODEL modes=$MODES gpus=$SLURM_GPUS_ON_NODE commit=$(git rev-parse --short HEAD)"
python vllm_inference.py --model "$MODEL" --modes $MODES --gpus "$SLURM_GPUS_ON_NODE" --data $DATA "$@"
