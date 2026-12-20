"""A2: does the teacher's final conclusion in each KD row agree with the gold label? Counts only."""
import json, re, os, collections, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _seeds():
    return {str(d["index"]): d for d in map(json.loads, open(f"{ROOT}/extended-experiments/train-test-data/train_data_clones.jsonl"))}
EXT = {"py": "Python", "java": "Java", "rs": "Rust", "rb": "Ruby"}
def pair(d): return "-".join(sorted(EXT[d[k].rsplit(".",1)[-1]] for k in ("first_code_file_name","second_code_file_name")))
def teacher(ans):
    a = ans.replace("<|end|>", "").strip()
    m = re.search(r'"?\s*(yes|no)\b[^"\n]*"?\s*$', a, re.I)        # final line starts with Yes/No
    if m: return m.group(1).capitalize()
    m = re.search(r'"conclusion"\s*:\s*"\s*(yes|no)', a, re.I)    # JSON form
    if m: return m.group(1).capitalize()
    last = a.splitlines()[-1].lower() if a else ""
    if re.search(r"\bnot (code )?clones?\b|\bno\b", last): return "No"
    if re.search(r"\byes\b|\bare (code )?clones\b", last): return "Yes"
    return "?"
if __name__ == "__main__":
    seeds = _seeds()
    for name, path in [("KD-pj v2", "results/finetuning_data_add_full_response_v2.jsonl"),
                       ("KD-all", "extended-experiments/train-test-data/new_finetuning_data_v2_old_reconstructed.jsonl")]:
        c = collections.Counter()
        for l in open(f"{ROOT}/{path}"):
            d = json.loads(l); s = seeds[str(d["idx"])]
            gold = "Yes" if str(s["label"]) == "1" else "No"
            c[(pair(s), gold, teacher(d["text"].split("<|assistant|>", 1)[1]))] += 1
        print(f"\n{name}: pair, gold, teacher -> n")
        for k, v in sorted(c.items()): print("  ", k, v)
