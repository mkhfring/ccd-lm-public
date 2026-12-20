"""
R12: does KD lose to SFT-r only because of its looping answers?

For each matched KD-pj / SFT-r pair (natural formats: KD paper prompt with force or gen_lenient,
SFT-r training prompt with gen_lenient), keep only the test pairs on which the KD answer did NOT
reach the generation limit (finish_reason != "length"), and compare strict F1 on that subset with
the same paired cluster bootstrap as evaluate.py (problem clusters, 10,000 resamples).
The subset is chosen by KD's own behaviour, so it favours KD; SFT-r staying ahead on it means the
gap is not explained by the loops alone.
Writes eval/kd_noloop.csv.
"""
import csv, glob, json, pathlib, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
import evaluate as ev  # noqa: E402

RUNS, OUT = HERE / "vllm_runs", HERE / "eval"
PAIRS = [("phi", "kd-pj-phi", "sft-r-pj-phi"), ("qwen-ao", "kd-pj-qwen-ao", "sft-r-pj-qwen-ao"),
         ("qwen-full", "kd-pj-qwen", "sft-r-pj-qwen")]
SEEDS = ["", "-s43", "-s44"]


def find(test, model, train_prompt):
    for f in sorted(glob.glob(str(RUNS / f"{test}__{model}__*.jsonl"))):
        if f.endswith("__trainprompt.jsonl") == train_prompt and not f.endswith("__gpprompt.jsonl"):
            return f
    return None


def capped_ids(path):
    out = set()
    for line in open(path):
        d = json.loads(line)
        if d.get("gen", {}).get("finish_reason") == "length":
            out.add(d["index"])
    return out


def restrict(run, rule, keep):
    return {"pred": {i: p for i, p in run["preds"][rule].items() if i in keep},
            "gold": {i: g for i, g in run["gold"].items() if i in keep},
            "cluster": {i: c for i, c in run["cluster"].items() if i in keep}}


def main():
    tests = sorted({pathlib.Path(f).name.split("__")[0] for f in glob.glob(str(RUNS / "test_*__kd-pj-*.jsonl"))})
    rng = np.random.default_rng(42)
    rows = []
    for test in tests:
        for student, kd0, sft0 in PAIRS:
            for s in SEEDS:
                kd_f, sft_f = find(test, kd0 + s, False), find(test, sft0 + s, True)
                if not kd_f or not sft_f:
                    continue
                _, kd = ev.load(kd_f)
                _, sft = ev.load(sft_f)
                cap = capped_ids(kd_f)
                keep = set(kd["gold"]) - cap
                for rule in ("force", "gen_lenient"):
                    if rule not in kd["preds"]:
                        continue
                    full_kd = ev.metrics(kd["preds"][rule], kd["gold"])["f1_strict"]
                    full_sft = ev.metrics(sft["preds"]["gen_lenient"], sft["gold"])["f1_strict"]
                    a, b = restrict(kd, rule, keep), restrict(sft, "gen_lenient", keep)
                    r = ev.boot_diff(a, b, None, rng)
                    rows.append({"test": test, "student": student, "seed": s.lstrip("-") or "s42",
                                 "kd_rule": rule, "N": len(kd["gold"]), "kd_capped": len(cap),
                                 "n_subset": r["n_items"], "pos_subset": sum(a["gold"].values()),
                                 "clusters_subset": r["n_clusters"],
                                 "f1_kd_all": round(full_kd, 4), "f1_sft_all": round(full_sft, 4),
                                 "f1_kd_noloop": round(r["f1_a"], 4), "f1_sft_noloop": round(r["f1_b"], 4),
                                 "d_f1_noloop": round(r["d_f1"], 4), "d_lo": round(r["d_f1_lo"], 4),
                                 "d_hi": round(r["d_f1_hi"], 4), "mcnemar_p": round(r["mcnemar_p"], 4)})
    OUT.mkdir(exist_ok=True)
    with open(OUT / "kd_noloop.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> eval/kd_noloop.csv")


if __name__ == "__main__":
    main()
