#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --job-name=vllm-smoke
#SBATCH --ntasks=1
#SBATCH --gres=gpu:h100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# Smoke test: 2 GPUs, 4 samples per GPU, both model families, all modes, a short and a long (Rust) file.
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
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
for M in sft-r-pj-phi sft-r-pj-qwen; do
  python vllm_inference.py --model $M --modes gen force direct --gpus 2 --limit 4 --out-dir vllm_runs/smoke \
    --prompt-style train --data vllm_runs/smoke_input/rust_ruby_long8.jsonl
done
