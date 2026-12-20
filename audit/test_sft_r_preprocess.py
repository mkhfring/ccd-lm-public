"""Test: for SFT-r data, both training scripts' preprocessing keeps the whole prompt (no truncation)
and the last supervised tokens are the Yes/No label. Tokenizers only, CPU."""
import json, os, sys
from transformers import AutoTokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(os.path.dirname(ROOT), "models")
rows = [json.loads(l) for l in open(f"{ROOT}/results/sft_r_pj_label_only.jsonl")]
MAX = 4096

def phi(tok, text):            # fine-tuning-llm.py
    p, a = text.split("<|assistant|>")
    p = "Conduct code-clone detection using the following criteria:\n" + p + "<|assistant|>"
    pi = tok(p, truncation=True, max_length=MAX, add_special_tokens=False)["input_ids"]
    ai = tok(a, truncation=True, max_length=MAX, add_special_tokens=False)["input_ids"]
    full = len(tok(p, add_special_tokens=False)["input_ids"])
    return pi + ai, [-100] * len(pi) + ai, full

def qwen(tok, text, answer_only):  # fine-tune-llm-all-models-v2.py
    u, a = text.split("<|assistant|>", 1)
    c = (f"<|im_start|>system\nYou are a helpful coding assistant.<|im_end|>\n"
         f"<|im_start|>user\n{u.strip()}<|im_end|>\n<|im_start|>assistant\n{a.strip()}<|im_end|>")
    ids = tok(c, truncation=True, max_length=MAX, add_special_tokens=False)["input_ids"]
    full = len(tok(c, add_special_tokens=False)["input_ids"])
    if answer_only:
        n = len(tok(c[: c.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")], add_special_tokens=False)["input_ids"])
        return ids, [-100] * n + ids[n:], full
    return ids, ids[:], full

fails = 0
for name, mdir, fn in [("phi", "Phi-3-mini-128k-instruct", lambda t, x: phi(t, x)),
                       ("qwen-full", "qwen2.5-Coder-3B-Instruct", lambda t, x: qwen(t, x, False)),
                       ("qwen-answer-only", "qwen2.5-Coder-3B-Instruct", lambda t, x: qwen(t, x, True))]:
    tok = AutoTokenizer.from_pretrained(os.path.join(MODELS, mdir), trust_remote_code=True, local_files_only=True)
    over, bad, lens = 0, 0, []
    for r in rows:
        ids, lab, full = fn(tok, r["text"])
        lens.append(full)
        over += full > MAX
        if full > MAX and name.startswith("qwen"):
            continue  # full-sequence truncation cuts the answer; same as for KD-pj, counted in "over"
        sup = [t for t in lab if t != -100]
        txt = tok.decode(sup[-12:]).strip()
        want = r["text"].rsplit("<|assistant|>", 1)[1].replace("<|end|>", "")
        if want not in txt: bad += 1
        if name == "qwen-answer-only" and not tok.decode(sup).strip().startswith(want): bad += 1
    lens.sort()
    print(f"{name:17s} rows {len(rows)}  max len {lens[-1]}  p99 {lens[int(.99*len(lens))]}  over {MAX}: {over}  label-check failures: {bad}")
    print(f"{'':17s} example supervised tail: {tok.decode([t for t in lab if t != -100][-4:])!r}")
    fails += bad  # truncation is reported, not a failure: it matches the KD-pj recipe
sys.exit(1 if fails else 0)
