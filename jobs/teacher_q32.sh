#!/bin/bash
#SBATCH --account=ACCOUNT_A
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --output=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.out
#SBATCH --error=/path/to/workspace/ccd-lm/jobs/logs/%x_%j.err
# R11: Qwen3-32B teacher on the KD-pj pairs, vLLM tensor parallel over 4 GPUs.
# Usage: submit_twin.sh <name> [--time=..] -- teacher_q32.sh [--limit 50 --out ...]
set -euo pipefail
source /path/to/workspace/ccd-lm/jobs/twin_guard.sh
module load StdEnv/2023 python/3.13.2 opencv/4.13.0 cuda/13.2
export CUDA_HOME="$EBROOTCUDA"
virtualenv --no-download -q "$SLURM_TMPDIR/env"
source "$SLURM_TMPDIR/env/bin/activate"
pip install --no-index -q --upgrade pip
REQ=/path/to/workspace/ccd-lm/jobs/vllm-requirements.txt
if [ -f "$REQ" ]; then pip install --no-index -q -r "$REQ"; else pip install --no-index -q vllm==0.25.0; fi
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_USE_FLASHINFER_SAMPLER=0
cd /path/to/workspace/ccd-lm
echo "commit=$(git rev-parse --short HEAD) model_rev=9216db5781bf21249d130ec9da846c4624c16137"
python teacher_q32.py "$@"
