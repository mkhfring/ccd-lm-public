"""
R15: CLS baseline. Qwen2.5-Coder-3B-Instruct with LoRA and a
2-way sequence-classification head (last-token pooling), trained and evaluated in one job.

Matched to the SFT-r Qwen answer-only runs, so that the only difference is the output layer
(a classification head read at the answer position instead of generating "Yes"/"No"):
  data    results/sft_r_pj_label_only.jsonl (5,939 rows), same 90/10 split (seed 42),
          same labels (the teacher's conclusion, as in SFT-r)
  input   the training prompt of the Qwen fine-tunes (system + user turn, ending at the start of
          the assistant answer), rebuilt from the seed code with vllm_inference.train_prompt
  LoRA    r=16, alpha=32, dropout 0.05, all linear layers; the score head is fully trained
  recipe  5 epochs, lr 1e-4, batch 2 x accumulation 4, warmup 0.1, linear schedule, bf16,
          gradient checkpointing with input gradients enabled, seed from --seed
  length  training prompts cut inside the code to 4,096 tokens; test prompts cut inside the code to
          the budget of the generation runs (31,260 tokens), with vllm_inference.fit_prompt
Every LoRA B matrix inside the layers must be non-zero after training (A15), otherwise the job stops.
Writes vllm_runs/<test>__cls-qwen-pj-s<seed>__cls__trainprompt.jsonl with a "cls" field
({pred, p_yes, p_no}) that audit/evaluate.py and audit/pr_auc.py read.
"""
import argparse, json, logging, os, pathlib, sys, time

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments, set_seed

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vllm_inference as vi  # noqa: E402  (prompt and truncation helpers only; vLLM is not imported)

vi.PROMPT_STYLE = "train"
MODEL_DIR = HERE.parent / "models" / "qwen2.5-Coder-3B-Instruct"
DATA = HERE / "results" / "sft_r_pj_label_only.jsonl"
SEEDS = HERE / "python_java_clones.jsonl"
TESTS = ["test_same_Java_Python", "test_different_Java_Python", "test_different_Rust_Ruby"]
TRAIN_MAX = 4096
TEST_BUDGET = vi.CTX_LONG - 1500 - 8   # same prompt budget as the base / SFT-r generation runs
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def lora_targets(model):
    names = set()
    for n, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and "score" not in n:
            names.add(n.split(".")[-1])
    return sorted(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(HERE / "vllm_runs"))
    ap.add_argument("--dry-run", action="store_true", help="prepare the data and stop (CPU check)")
    args = ap.parse_args()
    set_seed(args.seed)
    name = f"cls-qwen-pj-s{args.seed}"
    run_dir = HERE / "results" / name
    run_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    seeds = {str(d["index"]): d for d in map(json.loads, open(SEEDS))}
    ds = load_dataset("json", data_files=str(DATA))["train"].train_test_split(test_size=0.1, seed=42)

    def prep(ex):
        s = seeds[str(ex["idx"])]
        # the stored row must be exactly the training template of these two snippets (checked by --dry-run)
        if ex["text"].split("<|assistant|>")[0] != vi.TRAIN_USER.format(code1=s["code1"], code2=s["code2"]):
            raise ValueError(f"template mismatch for idx {ex['idx']}")
        ids, cut = vi.fit_prompt(tok, s["code1"], s["code2"], TRAIN_MAX)
        lab = vi.parse_yes_no(ex["text"].split("<|assistant|>", 1)[1])
        return {"input_ids": ids, "labels": 1 if lab == "yes" else 0, "cut": cut}

    train = ds["train"].map(prep, remove_columns=ds["train"].column_names)
    val = ds["test"].map(prep, remove_columns=ds["test"].column_names)
    logging.info("train %d (cut %d, clones %d), val %d", len(train), sum(train["cut"]), sum(train["labels"]), len(val))
    if args.dry_run:
        print(f"dry run ok: train {len(train)} rows, {sum(train['labels'])} clones, {sum(train['cut'])} cut, "
              f"max len {max(len(x) for x in train['input_ids'])}; val {len(val)}")
        return
    train, val = train.remove_columns("cut"), val.remove_columns("cut")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, num_labels=2, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2",
        local_files_only=True, trust_remote_code=True)
    model.config.pad_token_id = tok.pad_token_id
    model.config.use_cache = False
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type=TaskType.SEQ_CLS,
                     target_modules=lora_targets(model), modules_to_save=["score"])
    model = get_peft_model(model, cfg)
    model.enable_input_require_grads()   # same fix as the generative fine-tunes (LoRA inside checkpointed layers)
    model.print_trainable_parameters()

    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for k, b in enumerate(batch):
            ids[k, :len(b["input_ids"])] = torch.tensor(b["input_ids"])
            att[k, :len(b["input_ids"])] = 1
        return {"input_ids": ids, "attention_mask": att, "labels": torch.tensor([b["labels"] for b in batch])}

    targs = TrainingArguments(
        output_dir=str(run_dir), overwrite_output_dir=True, num_train_epochs=5,
        per_device_train_batch_size=2, per_device_eval_batch_size=2, gradient_accumulation_steps=4,
        learning_rate=1e-4, warmup_ratio=0.1, lr_scheduler_type="linear", logging_steps=10,
        evaluation_strategy="epoch", save_strategy="epoch", save_total_limit=1, bf16=True,
        gradient_checkpointing=True, seed=args.seed, report_to="none", remove_unused_columns=False)
    Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val, data_collator=collate).train()
    model.save_pretrained(run_dir / "final")

    # A15: every LoRA B inside the layers must have been updated
    bs = [(n, float(p.detach().float().abs().sum())) for n, p in model.named_parameters() if "lora_B" in n]
    nz = sum(v > 0 for _, v in bs)
    print(f"layer lora_B non-zero: {nz}/{len(bs)}", flush=True)
    if not bs or nz != len(bs):
        sys.exit("LoRA check failed: some lora_B matrices are zero")

    model.eval()
    model.config.use_cache = False
    out_dir = pathlib.Path(args.out_dir)
    for test in TESTS:
        rows = [json.loads(l) for l in open(HERE / "extended-experiments" / "test_file_feeds" / f"{test}.jsonl")]
        recs = []
        for r in rows:
            ids, cut = vi.fit_prompt(tok, r["code1"], r["code2"], TEST_BUDGET)
            t0 = time.time()
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([ids], device=model.device)).logits[0].float()
            p = torch.softmax(logits, -1).tolist()
            recs.append({"index": r["index"], "label": str(r["label"]), "pair_type": r.get("pair_type"),
                         "problem_number": r.get("problem_number"), "model": name,
                         "n_prompt_tokens": len(ids), "truncated": cut,
                         "cls": {"pred": "yes" if p[1] >= p[0] else "no", "p_yes": p[1], "p_no": p[0]},
                         "seconds": {"cls": time.time() - t0}})
        path = out_dir / f"{test}__{name}__cls__trainprompt.jsonl"
        with open(path, "w") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        acc = sum((rec["cls"]["pred"] == "yes") == (rec["label"] == "1") for rec in recs) / len(recs)
        print(f"{test}: {len(recs)} pairs, truncated {sum(r['truncated'] for r in recs)}, accuracy {acc:.3f} -> {path.name}", flush=True)


if __name__ == "__main__":
    main()
