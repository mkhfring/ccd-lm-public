"""R17: label-first KD-pj training file.

Same rows, order and prompts as the KD-pj v2 file; the answer is the teacher's conclusion as an
"Answer: Yes/No" line, then the unchanged teacher answer (reasoning and final verdict). The label is
the same teacher conclusion that SFT-r learns (a2_teacher_agreement.teacher), so KD-lf, KD-pj and
SFT-r share the decision targets. Checks: every row's label equals the SFT-r row's target, and the
Qwen tokenizer splits "Answer: Yes" as "Answer:" + " Yes" (the direct-scoring prefix rule).
Prints counts only."""
import collections, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a2_teacher_agreement import teacher  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{ROOT}/results/finetuning_data_add_full_response_v2.jsonl"
SFT = f"{ROOT}/results/sft_r_pj_label_only.jsonl"
DST = f"{ROOT}/results/kd_lf_pj.jsonl"

c = collections.Counter()
with open(SRC) as f, open(SFT) as g, open(DST, "w") as out:
    for line, sline in zip(f, g):
        d, s = json.loads(line), json.loads(sline)
        assert d["idx"] == s["idx"], (d["idx"], s["idx"])
        user, answer = d["text"].split("<|assistant|>", 1)
        t = teacher(answer)
        assert t in ("Yes", "No") and s["text"].endswith(f"<|assistant|>{t}<|end|>"), d["idx"]
        c[t] += 1
        out.write(json.dumps({"idx": d["idx"], "text": f"{user}<|assistant|>Answer: {t}\n\n{answer}"}) + "\n")
print("written", sum(c.values()), "rows to", os.path.relpath(DST, ROOT), dict(c))

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(os.path.join(os.path.dirname(ROOT), "models", "qwen2.5-Coder-3B-Instruct"),
                                    local_files_only=True)
for w in ("Yes", "No"):
    joint = tok(f"Answer: {w}\n\nWe", add_special_tokens=False)["input_ids"]
    split = tok("Answer:", add_special_tokens=False)["input_ids"] + tok(f" {w}", add_special_tokens=False)["input_ids"]
    print(f"tokenization 'Answer: {w}': prefix+word matches joint start: {joint[:len(split)] == split}; word tokens {len(split) - len(tok('Answer:', add_special_tokens=False)['input_ids'])}")
