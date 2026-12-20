"""
R6/R7/R15 summary.

Per test file, natural formats (KD-pj: paper prompt + force; SFT-r / SFT-a: training prompt +
gen_lenient for F1 and direct for PR-AUC; CLS: training prompt + cls):
  eval/seeds.csv           per model and seed: strict F1, precision, recall, PR-AUC; plus mean and SD
                           over seeds 42-44 for KD-pj and SFT-r (both students) and CLS
  eval/seed_contrasts.csv  paired differences with 95% cluster-bootstrap intervals (problem clusters):
                             G-seed   KD-pj - SFT-r, seed by seed (strict F1 and PR-AUC)
                             G-filter SFT-a - SFT-r (seed 42; and against each SFT-r seed)
                             CLS      CLS - SFT-r-AO, seed by seed
F1 differences use evaluate.boot_diff (10,000 resamples); PR-AUC differences use pr_auc.ap_auc with
2,000 weighted cluster resamples, as in the paper.
"""
import csv, glob, pathlib, statistics as st, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
import evaluate as ev  # noqa: E402
import pr_auc as pa  # noqa: E402

RUNS, OUT = HERE / "vllm_runs", HERE / "eval"
TESTS = ["test_same_Java_Python", "test_different_Java_Python", "test_different_Rust_Ruby"]
SEED = {"s42": "", "s43": "-s43", "s44": "-s44"}
# family -> (model key template, prompt style, F1 rule, score)
FAM = {
    "KD-pj Phi": ("kd-pj-phi{s}", "paper", "force", "force"),
    "SFT-r Phi": ("sft-r-pj-phi{s}", "train", "gen_lenient", "direct"),
    "KD-pj-AO Qwen": ("kd-pj-qwen-ao{s}", "paper", "force", "force"),
    "SFT-r-AO Qwen": ("sft-r-pj-qwen-ao{s}", "train", "gen_lenient", "direct"),
    "CLS Qwen": ("cls-qwen-pj-s{n}", "train", "cls", "cls"),
    "SFT-a Phi": ("sft-a-pj-phi", "train", "gen_lenient", "direct"),
    "SFT-a-AO Qwen": ("sft-a-pj-qwen-ao", "train", "gen_lenient", "direct"),
}


def key(fam, seed):
    tpl = FAM[fam][0]
    if "{n}" in tpl:
        return tpl.format(n=seed[1:])
    if "{s}" in tpl:
        return tpl.format(s=SEED[seed])
    return tpl if seed == "s42" else None


def path(test, model, style):
    for f in glob.glob(str(RUNS / f"{test}__{model}__*.jsonl")):
        if (style == "train") == f.endswith("__trainprompt.jsonl") and not f.endswith("__gpprompt.jsonl"):
            return f
    return None


def main():
    rng = np.random.default_rng(42)
    cache, rows = {}, []

    def get(test, fam, seed):
        m = key(fam, seed)
        if m is None:
            return None
        k = (test, m)
        if k not in cache:
            f = path(test, m, FAM[fam][1])
            cache[k] = (ev.load(f)[1], pa.load(f)[1]) if f else None
        return cache[k]

    W = {}
    for test in TESTS:
        r0 = get(test, "SFT-r-AO Qwen", "s42")
        W[test] = pa.weights(r0[1]["cluster"], np.random.default_rng(7))
        for fam, (_, _, rule, score) in FAM.items():
            vals = []
            for seed in SEED:
                r = get(test, fam, seed)
                if not r:
                    continue
                e, p = r
                mt = ev.metrics(e["preds"][rule], e["gold"])
                ap, _ = pa.ap_auc(p["scores"][score], p["gold"], W[test][:1])
                vals.append((mt["f1_strict"], float(ap[0])))
                rows.append({"test": test, "family": fam, "seed": seed, "f1_strict": round(mt["f1_strict"], 4),
                             "precision": round(mt["precision_valid"], 4), "recall": round(mt["recall_valid"], 4),
                             "coverage": round(mt["coverage"], 4), "pr_auc": round(float(ap[0]), 4)})
            if len(vals) > 1:
                f1s, aps = [v[0] for v in vals], [v[1] for v in vals]
                rows.append({"test": test, "family": fam, "seed": f"mean±sd (n={len(vals)})",
                             "f1_strict": f"{st.mean(f1s):.4f}±{st.stdev(f1s):.4f}", "precision": "", "recall": "",
                             "coverage": "", "pr_auc": f"{st.mean(aps):.4f}±{st.stdev(aps):.4f}"})
    OUT.mkdir(exist_ok=True)
    with open(OUT / "seeds.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)

    pairs = []
    for seed in SEED:
        pairs += [("G-seed KD-pj - SFT-r", "KD-pj Phi", seed, "SFT-r Phi", seed),
                  ("G-seed KD-pj - SFT-r", "KD-pj-AO Qwen", seed, "SFT-r-AO Qwen", seed),
                  ("CLS - SFT-r-AO", "CLS Qwen", seed, "SFT-r-AO Qwen", seed),
                  ("G-filter SFT-a - SFT-r", "SFT-a Phi", "s42", "SFT-r Phi", seed),
                  ("G-filter SFT-a - SFT-r", "SFT-a-AO Qwen", "s42", "SFT-r-AO Qwen", seed)]
    out = []
    for test in TESTS:
        for name, fa, sa, fb, sb in pairs:
            ra, rb = get(test, fa, sa), get(test, fb, sb)
            if not ra or not rb:
                continue
            (ea, pa_), (eb, pb) = ra, rb
            d = ev.boot_diff({"pred": ea["preds"][FAM[fa][2]], "gold": ea["gold"], "cluster": ea["cluster"]},
                             {"pred": eb["preds"][FAM[fb][2]], "gold": eb["gold"], "cluster": eb["cluster"]}, None, rng)
            apa, _ = pa.ap_auc(pa_["scores"][FAM[fa][3]], pa_["gold"], W[test])
            apb, _ = pa.ap_auc(pb["scores"][FAM[fb][3]], pb["gold"], W[test])
            dd = apa - apb
            out.append({"family": name, "test": test, "a": f"{fa} {sa}", "b": f"{fb} {sb}",
                        "f1_a": round(d["f1_a"], 4), "f1_b": round(d["f1_b"], 4), "d_f1": round(d["d_f1"], 4),
                        "d_f1_lo": round(d["d_f1_lo"], 4), "d_f1_hi": round(d["d_f1_hi"], 4),
                        "mcnemar_p": round(d["mcnemar_p"], 4),
                        "pr_auc_a": round(float(apa[0]), 4), "pr_auc_b": round(float(apb[0]), 4),
                        "d_pr_auc": round(float(dd[0]), 4), "d_pr_auc_lo": round(pa.ci(dd[1:])[0], 4),
                        "d_pr_auc_hi": round(pa.ci(dd[1:])[1], 4)})
    with open(OUT / "seed_contrasts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
    print(f"{len(rows)} rows -> eval/seeds.csv, {len(out)} contrasts -> eval/seed_contrasts.csv")


if __name__ == "__main__":
    main()
