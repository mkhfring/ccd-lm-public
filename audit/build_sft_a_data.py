"""Build the SFT-a-pj training file: label-only targets for ALL 10,000
Java-Python seed pairs, with the gold label, in exactly the prompt format of the KD-pj (v2) and
SFT-r-pj files. SFT-a vs SFT-r tests whether teacher filtering (and teacher labels) bias the
label-only student.

Checks before writing (prints counts only):
  1. the prompt template reproduces the user part of every v2 row from its seed pair exactly;
  2. problem overlap between the seeds and the three CT-fast test files (DD files must share none).
"""
import collections, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from vllm_inference import TRAIN_USER  # noqa: E402  (the training-format user turn, Phi markup)

SEEDS = f"{ROOT}/python_java_clones.jsonl"
V2 = f"{ROOT}/results/finetuning_data_add_full_response_v2.jsonl"
DST = f"{ROOT}/results/sft_a_pj_label_only.jsonl"
TESTS = ["test_same_Java_Python", "test_different_Java_Python", "test_different_Rust_Ruby"]


def problems(pn):
    return set(str(pn).split("|"))


seeds = [json.loads(l) for l in open(SEEDS)]
by_idx = {str(d["index"]): d for d in seeds}

# 1. template check against every v2 row
ok = bad = 0
for line in open(V2):
    d = json.loads(line)
    user = d["text"].split("<|assistant|>", 1)[0]
    s = by_idx[str(d["idx"])]
    if user == TRAIN_USER.format(code1=s["code1"], code2=s["code2"]):
        ok += 1
    else:
        bad += 1
print(f"template check: {ok} v2 rows reproduced exactly, {bad} differ")
if bad:
    sys.exit("template does not reproduce the v2 prompts; not writing SFT-a data")

# 2. overlap with the test files
seed_probs = set().union(*(problems(d["problem_number"]) for d in seeds))
for t in TESTS:
    rows = [json.loads(l) for l in open(f"{ROOT}/extended-experiments/test_file_feeds/{t}.jsonl")]
    tp = set().union(*(problems(r.get("problem_number")) for r in rows))
    print(f"{t}: {len(tp & seed_probs)} shared problems with the 10,000 seeds")

# 3. write
c = collections.Counter()
with open(DST, "w") as out:
    for s in seeds:
        y = "Yes" if str(s["label"]) == "1" else "No"
        c[y] += 1
        text = TRAIN_USER.format(code1=s["code1"], code2=s["code2"]) + "<|assistant|>" + y + "<|end|>"
        out.write(json.dumps({"idx": s["index"], "text": text}) + "\n")
pairs = collections.Counter((s["code1"], s["code2"]) for s in seeds)
print(f"written {sum(c.values())} rows to {os.path.relpath(DST, ROOT)}; labels {dict(c)}; "
      f"duplicate pairs {sum(v - 1 for v in pairs.values())}")
