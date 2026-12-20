"""
R3: threshold-free accuracy. Average precision (PR-AUC) and ROC-AUC from each
model's clone score, with 95% cluster-bootstrap intervals (problem clusters, 2,000 resamples).

Scores (s = P(yes) / (P(yes) + P(no)), so every pair gets a score, also when the label mass is small):
  force   base and KD-pj models, second stage of forced conclusion
  direct  label-only (SFT-r) models, first answer token
  cls     UniXcoder, classifier probability
Writes
  eval/pr_auc.csv           one row per (test, model, prompt, score)
  eval/pr_auc_contrasts.csv paired differences KD-pj - SFT-r (natural formats), KD-pj - base, SFT-r - base
"""
import csv, glob, json, pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
RUNS, OUT = HERE / "vllm_runs", HERE / "eval"
B = 2000
SCORES = ("force", "direct", "cls")


def load(path):
    name = pathlib.Path(path).stem
    test, model = name.split("__")[:2]
    prompt = ("train" if name.endswith("__trainprompt") else "gp" if name.endswith("__gpprompt")
              else "-" if model.startswith("unixcoder") else "paper")
    ids, gold, clus, sc = [], [], [], {k: [] for k in SCORES}
    for line in open(path):
        d = json.loads(line)
        ids.append(d["index"]); gold.append(int(d["label"])); clus.append(str(d.get("problem_number")))
        for k in SCORES:
            if k in d:
                py, pn = d[k]["p_yes"], d[k].get("p_no", 1.0 - d[k]["p_yes"])
                sc[k].append(py / (py + pn) if py + pn > 0 else 0.5)
    order = np.argsort(ids)
    pick = lambda a: np.asarray(a)[order]
    return (test, model, prompt), {"ids": pick(ids), "gold": pick(gold), "cluster": pick(clus),
                                   "scores": {k: pick(v) for k, v in sc.items() if v}}


def ap_auc(score, y, W):
    """Weighted average precision and ROC-AUC for each row of W (weights per item). Ties share a threshold."""
    o = np.argsort(-score, kind="mergesort")
    s, y, W = score[o], y[o], W[:, o]
    last = np.r_[s[1:] != s[:-1], True]          # end of each block of tied scores
    tp = np.cumsum(W * y, axis=1)[:, last]
    fp = np.cumsum(W * (1 - y), axis=1)[:, last]
    P, N = tp[:, -1:], fp[:, -1:]
    rec = tp / np.maximum(P, 1e-12)
    prec = tp / np.maximum(tp + fp, 1e-12)
    ap = np.sum(np.diff(np.c_[np.zeros(len(W)), rec], axis=1) * prec, axis=1)
    tpr = np.c_[np.zeros(len(W)), rec]
    fpr = np.c_[np.zeros(len(W)), fp / np.maximum(N, 1e-12)]
    auc = np.sum(np.diff(fpr, axis=1) * (tpr[:, 1:] + tpr[:, :-1]) / 2, axis=1)
    return ap, auc


def weights(cluster, rng):
    uniq, cidx = np.unique(cluster, return_inverse=True)
    K = len(uniq)
    cw = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(float)
    return np.vstack([np.ones(len(cluster)), cw[:, cidx]])   # row 0 = point estimate


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def main():
    runs = dict(load(f) for f in sorted(glob.glob(str(RUNS / "test_*.jsonl"))) if "xlcost" not in f and "__qwen3-" not in f)  # R18 in audit/xlcost.py
    rng = np.random.default_rng(42)
    W = {}
    rows = []
    for (test, model, prompt), r in sorted(runs.items()):
        if test not in W:
            W[test] = (r["ids"], weights(r["cluster"], rng))
        assert np.array_equal(W[test][0], r["ids"]), (test, model)
        for k, s in r["scores"].items():
            ap, auc = ap_auc(s, r["gold"], W[test][1])
            rows.append({"test": test, "model": model, "prompt": prompt, "score": k,
                         "pr_auc": round(ap[0], 4), "pr_auc_lo": round(ci(ap[1:])[0], 4), "pr_auc_hi": round(ci(ap[1:])[1], 4),
                         "roc_auc": round(auc[0], 4), "roc_auc_lo": round(ci(auc[1:])[0], 4), "roc_auc_hi": round(ci(auc[1:])[1], 4)})
    OUT.mkdir(exist_ok=True)
    with open(OUT / "pr_auc.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)

    nat = {"base-phi": ("paper", "force"), "base-qwen": ("paper", "force"), "kd-pj-phi": ("paper", "force"),
           "kd-pj-qwen": ("paper", "force"), "kd-pj-qwen-ao": ("paper", "force"), "sft-r-pj-phi": ("train", "direct"),
           "sft-r-pj-qwen": ("train", "direct"), "sft-r-pj-qwen-ao": ("train", "direct"),
           "unixcoder-pj-ps": ("-", "cls")}
    pairs = [("KD-pj - SFT-r", "kd-pj-phi", "sft-r-pj-phi"), ("KD-pj - SFT-r", "kd-pj-qwen", "sft-r-pj-qwen"),
             ("KD-pj - SFT-r", "kd-pj-qwen-ao", "sft-r-pj-qwen-ao"),
             ("KD-pj - base", "kd-pj-phi", "base-phi"), ("KD-pj - base", "kd-pj-qwen", "base-qwen"),
             ("KD-pj - base", "kd-pj-qwen-ao", "base-qwen"),
             ("SFT-r - base", "sft-r-pj-phi", "base-phi"), ("SFT-r - base", "sft-r-pj-qwen", "base-qwen"),
             ("SFT-r - base", "sft-r-pj-qwen-ao", "base-qwen"),
             ("SFT-r - encoder", "sft-r-pj-phi", "unixcoder-pj-ps"), ("SFT-r - encoder", "sft-r-pj-qwen-ao", "unixcoder-pj-ps")]
    out = []
    for test in sorted(W):
        for fam, a, b in pairs:
            ra, rb = runs.get((test, a, nat[a][0])), runs.get((test, b, nat[b][0]))
            if not ra or not rb:
                continue
            apa, auca = ap_auc(ra["scores"][nat[a][1]], ra["gold"], W[test][1])
            apb, aucb = ap_auc(rb["scores"][nat[b][1]], rb["gold"], W[test][1])
            d, da = apa - apb, auca - aucb
            out.append({"family": fam, "test": test, "a": f"{a}/{'/'.join(nat[a])}", "b": f"{b}/{'/'.join(nat[b])}",
                        "pr_auc_a": round(apa[0], 4), "pr_auc_b": round(apb[0], 4), "d_pr_auc": round(d[0], 4),
                        "d_pr_auc_lo": round(ci(d[1:])[0], 4), "d_pr_auc_hi": round(ci(d[1:])[1], 4),
                        "roc_auc_a": round(auca[0], 4), "roc_auc_b": round(aucb[0], 4), "d_roc_auc": round(da[0], 4),
                        "d_roc_auc_lo": round(ci(da[1:])[0], 4), "d_roc_auc_hi": round(ci(da[1:])[1], 4)})
    # R4 (added 24 Nov): guided prompt (gp) on the base models, forced-conclusion score
    gp = [("GP base - paper base", ("base-phi", "gp", "force"), ("base-phi", "paper", "force")),
          ("GP base - paper base", ("base-qwen", "gp", "force"), ("base-qwen", "paper", "force")),
          ("SFT-r - GP base", ("sft-r-pj-phi", "train", "direct"), ("base-phi", "gp", "force")),
          ("SFT-r - GP base", ("sft-r-pj-qwen-ao", "train", "direct"), ("base-qwen", "gp", "force"))]
    for test in sorted(W):
        for fam, a, b in gp:
            ra, rb = runs.get((test, a[0], a[1])), runs.get((test, b[0], b[1]))
            if not ra or not rb or a[2] not in ra["scores"] or b[2] not in rb["scores"]:
                continue
            apa, auca = ap_auc(ra["scores"][a[2]], ra["gold"], W[test][1])
            apb, aucb = ap_auc(rb["scores"][b[2]], rb["gold"], W[test][1])
            d, da = apa - apb, auca - aucb
            out.append({"family": fam, "test": test, "a": "/".join(a), "b": "/".join(b),
                        "pr_auc_a": round(apa[0], 4), "pr_auc_b": round(apb[0], 4), "d_pr_auc": round(d[0], 4),
                        "d_pr_auc_lo": round(ci(d[1:])[0], 4), "d_pr_auc_hi": round(ci(d[1:])[1], 4),
                        "roc_auc_a": round(auca[0], 4), "roc_auc_b": round(aucb[0], 4), "d_roc_auc": round(da[0], 4),
                        "d_roc_auc_lo": round(ci(da[1:])[0], 4), "d_roc_auc_hi": round(ci(da[1:])[1], 4)})
    with open(OUT / "pr_auc_contrasts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
    print(f"{len(rows)} rows -> pr_auc.csv, {len(out)} contrasts -> pr_auc_contrasts.csv")


if __name__ == "__main__":
    main()
