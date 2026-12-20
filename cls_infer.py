"""
R19/R20: score new test files with a trained CLS model (train_cls.py),
with the same prompt and truncation as in train_cls.py. Writes vllm_runs/<stem>__cls-qwen-pj-s<seed>__cls__trainprompt.jsonl.
Usage: python cls_infer.py --seed 42 --data file1.jsonl [file2.jsonl ...]
"""
import argparse, json, pathlib, sys, time

import torch
from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vllm_inference as vi  # noqa: E402

vi.PROMPT_STYLE = "train"
MODEL_DIR = HERE.parent / "models" / "qwen2.5-Coder-3B-Instruct"
TEST_BUDGET = vi.CTX_LONG - 1500 - 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", nargs="+", required=True)
    args = ap.parse_args()
    name = f"cls-qwen-pj-s{args.seed}"
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, num_labels=2, torch_dtype=torch.bfloat16,
                                                              attn_implementation="flash_attention_2", local_files_only=True)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, str(HERE / "results" / name / "final")).cuda().eval()
    for data in args.data:
        p = pathlib.Path(data) if pathlib.Path(data).is_absolute() else HERE / data
        recs = []
        for line in open(p):
            r = json.loads(line)
            ids, cut = vi.fit_prompt(tok, r["code1"], r["code2"], TEST_BUDGET)
            t0 = time.time()
            with torch.no_grad():
                pr = torch.softmax(model(input_ids=torch.tensor([ids], device="cuda")).logits[0].float(), -1).tolist()
            recs.append({"index": r["index"], "label": str(r["label"]), "pair_type": r.get("pair_type"),
                         "problem_number": r.get("problem_number"), "model": name, "n_prompt_tokens": len(ids), "truncated": cut,
                         "cls": {"pred": "yes" if pr[1] >= pr[0] else "no", "p_yes": pr[1], "p_no": pr[0]},
                         "seconds": {"cls": time.time() - t0}})
        out = HERE / "vllm_runs" / f"{p.stem}__{name}__cls__trainprompt.jsonl"
        with open(out, "w") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        print(f"{p.stem}: {len(recs)} pairs -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
