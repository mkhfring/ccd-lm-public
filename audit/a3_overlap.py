"""A3 (fast track): problem / submission / pair overlap between training sets and test files. Prints counts only."""
import json, os, collections
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TD = f"{ROOT}/extended-experiments/train-test-data"
TF = f"{ROOT}/extended-experiments/test_file_feeds"

def recs(path):
    with open(path) as f:
        return [json.loads(l) for l in f]

def sub(name):  # submission id without extension
    return name.rsplit(".", 1)[0]

seeds = {str(d["index"]): d for d in recs(f"{TD}/train_data_clones.jsonl")}
kd_pj = [seeds[str(json.loads(l)["idx"])] for l in open(f"{ROOT}/results/finetuning_data_add_full_response_v2.jsonl")]
kd_all = [seeds[str(json.loads(l)["idx"])] for l in open(f"{TD}/new_finetuning_data_v2_old_reconstructed.jsonl")]
train_sets = {"KD-pj (v2)": kd_pj, "KD-all": kd_all, "all seeds": list(seeds.values())}

def keys(rs):
    probs = {d["problem_number"] for d in rs}
    subs = {sub(d[k]) for d in rs for k in ("first_code_file_name", "second_code_file_name")}
    pairs = {frozenset((sub(d["first_code_file_name"]), sub(d["second_code_file_name"]))) for d in rs}
    return probs, subs, pairs

tk = {n: keys(r) for n, r in train_sets.items()}
print(f"{'test file':34s} {'train set':12s} {'N':>5s} {'prob∩':>6s} {'pairs w/ shared prob':>20s} {'pairs w/ shared sub':>19s} {'same pair':>9s}")
for fn in sorted(os.listdir(TF)):
    t = recs(f"{TF}/{fn}")
    for n, (P, S, PR) in tk.items():
        tp = {d["problem_number"] for d in t}
        sp = sum(d["problem_number"] in P for d in t)
        ss = sum(sub(d["first_code_file_name"]) in S or sub(d["second_code_file_name"]) in S for d in t)
        same = sum(frozenset((sub(d["first_code_file_name"]), sub(d["second_code_file_name"]))) in PR for d in t)
        print(f"{fn:34s} {n:12s} {len(t):5d} {len(tp & P):6d} {sp:20d} {ss:19d} {same:9d}")
    lab = collections.Counter(str(d["label"]) for d in t)
    print(f"{'':34s} labels {dict(lab)}, unique problems {len({d['problem_number'] for d in t})}")
