# ccd-lm-public

Code for *Standing on the Shoulders of Giants? Reasoning Distillation versus Label-Only Fine-Tuning for Cross-Language Code Clone Detection*.

The study compares compact students (Phi-3-mini, Qwen2.5-Coder-3B) fine-tuned on DeepSeek-R1 reasoning (KD-pj) with label-only controls trained on the same retained Java–Python pairs (SFT-r), plus prompted base models and a UniXcoder encoder. Evaluation uses three test files: Java–Python SD, Java–Python DD, and Rust–Ruby DD.

See the [JSS aggregate data and source index](jss-data/README.md) for the revised results. Supplementary table numbers below refer to the earlier IST draft.

## Layout

| Path | Content |
|---|---|
| `fine-tuning-llm.py` | Phi-3 LoRA fine-tuning (`-d v2` = KD-pj, `-d sft_r` = SFT-r) |
| `fine-tune-llm-all-models-v2.py` | Qwen LoRA fine-tuning (same data keys; `--answer-only-loss` for the -AO variants) |
| `merge_lora.py` | Merges a LoRA adapter into its base model |
| `unixcoder_baseline.py` | UniXcoder Siamese pair classifier |
| `vllm_inference.py` | Batched vLLM inference: `gen`, `force`, `direct` modes; `--prompt-style paper\|train` |
| `audit/evaluate.py` | Metrics, cluster-bootstrap contrasts, prevalence → `eval/*.csv` |
| `audit/*.py` | Data audits (KD counts, teacher agreement, train/test overlap, SFT-r data, preprocessing test) |
| `paper/make_tables.py` | LaTeX tables of the paper from `eval/*.csv` |
| `jobs/` | Slurm scripts (Digital Research Alliance of Canada) |
| `paper/make_figures.py` | Figures from the evaluation exports |

For data availability and model links, see [Data](#data).

## Environment

Use the directory name `ccd-lm` under your workspace for the cluster scripts. Replace `/path/to/workspace`, `/path/to/scratch` and the account placeholders in the scripts before submission. The inference requirements specify the direct dependency only. The cluster wheelhouse must supply its dependencies.

- Training and evaluation: Python 3.11, `transformers`, `peft`, `datasets`, `numpy`. On Alliance clusters: `module load StdEnv/2023 gcc python/3.11.5 arrow/15.0.1` and a virtualenv built from the wheelhouse.
- Inference: vLLM 0.25.0 (`jobs/vllm-requirements.txt`); `jobs/infer_vllm.sh` builds the environment per job.
- Models are read from `../models/<folder>` (mapping in `vllm_inference.py`, `MODELS`).

## Reproducing the study

### 1. Training data
- KD-pj: `results/finetuning_data_add_full_response_v2.jsonl` (5,939 Java–Python rows, RRC format).
- SFT-r: `python audit/build_sft_r_data.py` → `results/sft_r_pj_label_only.jsonl` (same rows; target = the teacher's conclusion).

### 2. Fine-tuning (one GPU each)
```bash
python fine-tuning-llm.py -d sft_r -m mini -o mini-sft-r-pj                                   # SFT-r Phi-3
python fine-tune-llm-all-models-v2.py -d sft_r -m qcode -o qwen-sft-r-pj                       # SFT-r Qwen
python fine-tune-llm-all-models-v2.py -d sft_r -m qcode -o qwen-sft-r-pj-answer-only --answer-only-loss
python fine-tune-llm-all-models-v2.py -d v2    -m qcode -o qwen-kd-pj-answer-only  --answer-only-loss
python merge_lora.py --base <base model> --lora <adapter> --out ../models/<name>-merged
```
The KD-pj Phi-3 and Qwen checkpoints were trained earlier with the same scripts and `-d v2`. Slurm versions: `jobs/sft_r_*.sh`, `jobs/kd_pj_qwen_answer_only.sh`.

### 3. Inference
```bash
sbatch --job-name=<name> jobs/infer_vllm.sh <model> "gen force direct"                       # paper prompt
sbatch --job-name=<name> jobs/infer_vllm.sh <model> "gen force direct" --prompt-style train  # training prompt
sbatch jobs/unixcoder_pj.sh --split problem --name unixcoder-pj-ps                            # encoder
```
`<model>` is one of `base-phi`, `base-qwen`, `kd-pj-phi`, `kd-pj-qwen`, `kd-pj-qwen-ao`, `sft-r-pj-phi`, `sft-r-pj-qwen`, `sft-r-pj-qwen-ao`. Outputs go to `vllm_runs/<test>__<model>__<modes>[__trainprompt].jsonl`. Greedy decoding, bf16, 1,500 new tokens.

### 4. Evaluation and tables
```bash
python audit/evaluate.py         # eval/metrics.csv, eval/contrasts.csv, eval/prevalence.csv (CPU, < 1 min)
python paper/make_tables.py      # paper/tables.tex
```

| Paper table | Label | Source |
|---|---|---|
| Fine-tuning data and language exposure | `tab:exposure` | static (audit) |
| All models in their natural format | `tab:main` | `eval/metrics.csv` |
| Primary contrast KD-pj − SFT-r | `tab:primary` | `eval/contrasts.csv`, family `1 ` |
| Decision rules | `tab:rules` | `eval/metrics.csv` |
| KD-pj − base, best LLM − encoder | `tab:secondary` | `eval/contrasts.csv`, families `3`, `4` |
| Precision at prevalence | `tab:prevalence` | `eval/prevalence.csv` |

Each table is produced by `python paper/make_tables.py`. The lenient-parser sensitivity row (`1l`) and the token-based cost columns (`gen_tokens_mean`, `gen_capped_share`) are in `eval/contrasts.csv` and `eval/metrics.csv`.

#### Analyses added on 26 November 2026

| Paper item | Script | Result files |
|---|---|---|
| Repetition penalty 1.1 (Table S15) | `audit/a2_a3.py` | `eval/a2_rp110_runs.csv`, `eval/a2_rp110_contrasts.csv` |
| XLCoST at seeds 42-44 (XLCoST table) | `audit/a2_a3.py` | `eval/a3_xlcost_seeds.csv`, `eval/a3_xlcost_seed_contrasts.csv` |
| Label-first KD at seeds 42-44 (Table S16, `tab:lf_tuned_seeds`) | `audit/a1_a2b.py` | `eval/a1_lf_seeds.csv`, `eval/a1_lf_seed_means.csv` |
| Output-only frequency penalty 0.1 (Table S17) | `audit/a1_a2b.py` | `eval/a2b_fp010_runs.csv`, `eval/a2b_fp010_contrasts.csv` |

Both scripts are CPU-only and read the run outputs in `vllm_runs/`, `vllm_runs_rp110/` and `vllm_runs_fp010/`.

For Tables S16 and S17, `audit/a1_a2b.py` reproduces every point estimate printed in the earlier IST draft. The ends of the bootstrap intervals can differ from the printed ones by up to 0.007, because the same random seed is used but the draws are consumed in a different order. No interval changes whether it includes zero.

## Data

This repository includes aggregate results in [jss-data](jss-data/) and the underlying evaluation exports in [eval](eval/). The project repository is public. The aggregate package excludes third-party source code, individual predictions and raw teacher responses. Training and inference require additional inputs.

The [public Hugging Face collection](https://huggingface.co/mkhfring/lm-xccd/tree/797ba388904fed2643af9c889a7fd25211490fe6) provides model files. The correspondence between these files and individual revised runs has not been verified.
