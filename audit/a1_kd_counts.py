"""A1/A2 (fast track): language-pair x label counts for seeds and KD sets. Prints counts only."""
import json, collections, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = {"py": "Python", "java": "Java", "rs": "Rust", "rb": "Ruby"}

def load(path, key):
    out = {}
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            out[str(d[key])] = d
    return out

def pair(d):
    a = EXT.get(d["first_code_file_name"].rsplit(".", 1)[-1], "?")
    b = EXT.get(d["second_code_file_name"].rsplit(".", 1)[-1], "?")
    return "-".join(sorted([a, b]))

def count(name, recs):
    c = collections.Counter((pair(d), str(d["label"])) for d in recs)
    print(f"\n{name}: {sum(c.values())}")
    for (p, l), n in sorted(c.items()):
        print(f"  {p:14s} label={l}  {n}")

seeds_all = load(f"{ROOT}/extended-experiments/train-test-data/train_data_clones.jsonl", "index")
seeds_pj = load(f"{ROOT}/python_java_clones.jsonl", "index") if True else {}
count("seeds all-pairs (train_data_clones)", seeds_all.values())
count("seeds python_java_clones", seeds_pj.values())

kd_all = [str(json.loads(l)["idx"]) for l in open(f"{ROOT}/extended-experiments/train-test-data/new_finetuning_data_v2_old_reconstructed.jsonl")]
kd_v2 = [str(json.loads(l)["idx"]) for l in open(f"{ROOT}/results/finetuning_data_add_full_response_v2.jsonl")]
print(f"\nKD all-pairs rows {len(kd_all)}, unique idx {len(set(kd_all))}, missing in seeds {sum(i not in seeds_all for i in kd_all)}")
count("KD all-pairs retained", [seeds_all[i] for i in kd_all if i in seeds_all])
print(f"\nKD v2 (PJ) rows {len(kd_v2)}, unique idx {len(set(kd_v2))}, missing in PJ seeds {sum(i not in seeds_pj for i in kd_v2)}")
count("KD v2 retained (mapped to python_java_clones)", [seeds_pj[i] for i in kd_v2 if i in seeds_pj])

# Are PJ seeds the same pairs as the PJ part of all-pairs seeds?
same = sum(1 for i, d in seeds_pj.items() if i in seeds_all and seeds_all[i]["first_code_file_name"] == d["first_code_file_name"] and seeds_all[i]["second_code_file_name"] == d["second_code_file_name"])
print(f"\nPJ seed idx that match the same submission pair in all-pairs seeds: {same} / {len(seeds_pj)}")
pj_in_all = {i for i in kd_all if i in seeds_all and pair(seeds_all[i]) == "Java-Python"}
print(f"KD v2 idx also in KD all-pairs PJ subset: {len(set(kd_v2) & pj_in_all)} / {len(set(kd_v2))}")
