"""R11: KD and SFT-r training files from the Qwen3-32B teacher.

Rows follow the DeepSeek KD-pj v2 file exactly: same order (including its 62 duplicated rows) and the
same user part; the assistant part is built like v2 (extended-experiments/make_verson_2.py):
  KD    reasoning.strip() + "\\n" + '"' + conclusion + '"' + "<|end|>"
  SFT-r teacher label ("Yes"/"No") + "<|end|>"
Retention (pre-specified): a non-empty reasoning trace and a Yes/No conclusion; no correctness filter.
Rows whose pair has no valid teacher answer are dropped from both files. Prints counts only.
"""
import collections, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{ROOT}/results/finetuning_data_add_full_response_v2.jsonl"
TEACH = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/results/q32_teacher/qwen3_32b_pj.jsonl"
KD, SFT = f"{ROOT}/results/kd_q32_pj.jsonl", f"{ROOT}/results/sft_r_q32_pj.jsonl"
sys.path.insert(0, os.path.join(ROOT, "audit"))
from a2_teacher_agreement import teacher as ds_teacher  # noqa: E402

t = {}
for line in open(TEACH):
    d = json.loads(line)
    if d["idx"] not in t or (t[d["idx"]]["teacher"] is None and d["teacher"] is not None):
        t[d["idx"]] = d
c = collections.Counter()
with open(SRC) as f, open(KD, "w") as kd, open(SFT, "w") as sft:
    for line in f:
        d = json.loads(line)
        i = str(d["idx"])
        user, ds_answer = d["text"].split("<|assistant|>", 1)
        q = t.get(i)
        if q is None:
            c["missing_from_teacher_file"] += 1
            continue
        if not q["reasoning"] or q["teacher"] not in ("Yes", "No"):
            c[f"dropped_{q.get('finish_reason')}"] += 1
            continue
        c["kept_rows"] += 1
        c[f"gold_{q['gold']}_teacher_{q['teacher']}"] += 1
        c[f"agree_with_deepseek_{ds_teacher(ds_answer) == q['teacher']}"] += 1
        kd.write(json.dumps({"idx": d["idx"], "text": f"{user}<|assistant|>{q['reasoning'].strip()}\n\"{q['conclusion']}\"<|end|>"}) + "\n")
        sft.write(json.dumps({"idx": d["idx"], "text": f"{user}<|assistant|>{q['teacher']}<|end|>"}) + "\n")
for k, v in sorted(c.items()):
    print(f"{k:40s} {v}")
