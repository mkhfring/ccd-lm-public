"""
R13: what training-time truncation at 4,096 tokens removes, per
training file and recipe, replaying the exact preprocessing of the two training scripts.

  phi       fine-tuning-llm.py: prompt and answer are truncated separately (each <= 4,096), so a
            long prompt loses the end of the code and the <|assistant|> marker, while the answer
            (and its Yes/No) is kept unless the answer itself exceeds 4,096 tokens.
  qwen      fine-tune-llm-all-models-v2.py (full-sequence and --answer-only-loss): the whole
            ChatML sequence is truncated from the right, so a long row loses the end of the answer,
            i.e. the final conclusion, and possibly every answer token.
Counts every row of each file (training uses the 90% split of these rows).
Writes eval/train_truncation.csv.
"""
import csv, json, os, pathlib, re

from transformers import AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent.parent
MODELS = HERE.parent / "models"
MAX = 4096
SYSTEM_PROMPT = "You are a helpful coding assistant."   # fine-tune-llm-all-models-v2.py, line 70
DATA = {"kd_v2": "results/finetuning_data_add_full_response_v2.jsonl",
        "sft_r": "results/sft_r_pj_label_only.jsonl",
        "sft_a": "results/sft_a_pj_label_only.jsonl"}


def phi(tok, text):
    p, a = text.split("<|assistant|>")
    p = "Conduct code-clone detection using the following criteria:\n" + p + "<|assistant|>"
    lp, la = len(tok(p, add_special_tokens=False)["input_ids"]), len(tok(a, add_special_tokens=False)["input_ids"])
    return {"len": lp + la, "prompt_cut": lp > MAX, "answer_tokens_lost": max(0, la - MAX),
            "answer_all_lost": False, "conclusion_lost": la > MAX}


def qwen(tok, text):
    u, a = text.split("<|assistant|>", 1)
    c = (f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
         f"<|im_start|>user\n{u.strip()}<|im_end|>\n<|im_start|>assistant\n{a.strip()}<|im_end|>")
    full = len(tok(c, add_special_tokens=False)["input_ids"])
    n_prompt = len(tok(c[: c.rindex("<|im_start|>assistant\n") + len("<|im_start|>assistant\n")],
                       add_special_tokens=False)["input_ids"])
    n_ans = full - n_prompt
    lost = max(0, full - MAX)
    # the conclusion is the last token(s) before the final <|im_end|>; losing more than that token removes it
    return {"len": full, "prompt_cut": n_prompt > MAX, "answer_tokens_lost": min(lost, n_ans),
            "answer_all_lost": n_prompt >= MAX, "conclusion_lost": lost > 1}


def main():
    toks = {"phi": AutoTokenizer.from_pretrained(MODELS / "Phi-3-mini-128k-instruct", trust_remote_code=True, local_files_only=True),
            "qwen": AutoTokenizer.from_pretrained(MODELS / "qwen2.5-Coder-3B-Instruct", trust_remote_code=True, local_files_only=True)}
    rows = []
    for dname, path in DATA.items():
        recs = [json.loads(l) for l in open(HERE / path)]
        for recipe, fn in (("phi", phi), ("qwen", qwen)):
            res = [fn(toks[recipe], r["text"]) for r in recs]
            lens = sorted(x["len"] for x in res)
            over = sum(x["len"] > MAX for x in res)
            rows.append({"data": dname, "recipe": recipe, "rows": len(recs), "over_4096": over,
                         "over_share": round(over / len(recs), 4),
                         "prompt_cut": sum(x["prompt_cut"] for x in res),
                         "conclusion_lost": sum(x["conclusion_lost"] for x in res),
                         "answer_all_lost": sum(x["answer_all_lost"] for x in res),
                         "answer_tokens_lost_total": sum(x["answer_tokens_lost"] for x in res),
                         "len_median": lens[len(lens) // 2], "len_p99": lens[int(0.99 * len(lens))], "len_max": lens[-1]})
            print(rows[-1])
    out = HERE / "eval" / "train_truncation.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
