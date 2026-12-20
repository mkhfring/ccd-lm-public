"""Build the SFT-r-pj training file: same rows, order and prompts as the KD-pj v2 file.
The answer is only the teacher's final conclusion ("Yes"/"No"), so SFT-r and KD-pj have the
same decision targets and differ only in the rationale. 170 rows (gold Yes, teacher No) carry
the teacher's wrong label in both. Prints counts only."""
import json, os, re, collections, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a2_teacher_agreement import teacher
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{ROOT}/results/finetuning_data_add_full_response_v2.jsonl"
DST = f"{ROOT}/results/sft_r_pj_label_only.jsonl"
seeds = {str(d["index"]): d for d in map(json.loads, open(f"{ROOT}/python_java_clones.jsonl"))}

c = collections.Counter()
with open(SRC) as f, open(DST, "w") as out:
    for line in f:
        d = json.loads(line)
        user, answer = d["text"].split("<|assistant|>", 1)
        gold = "Yes" if str(seeds[str(d["idx"])]["label"]) == "1" else "No"
        t = teacher(answer)
        assert t in ("Yes", "No"), d["idx"]
        c[(gold, t)] += 1
        out.write(json.dumps({"idx": d["idx"], "text": user + "<|assistant|>" + t + "<|end|>"}) + "\n")
print("written", sum(c.values()), "rows to", os.path.relpath(DST, ROOT))
print("(gold, target) counts:", dict(c))
