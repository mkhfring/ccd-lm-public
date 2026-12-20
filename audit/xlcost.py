"""
R18: evaluation on the external XLCoST Java--Python test set.

Natural formats as on CodeNet (pre-specified): base and KD-pj-AO Qwen: paper prompt, forced conclusion
(score: force); SFT-r-AO Qwen: training prompt, lenient parse (score: direct). Seed-42 models.
Writes
  eval/xlcost_metrics.csv    every model x decision rule: coverage, precision, recall, strict F1, FPR,
                             PR-AUC / ROC-AUC of the natural score, precision at 1% prevalence
  eval/xlcost_contrasts.csv  KD-pj-AO - SFT-r-AO (primary), each fine-tuned model - base: paired strict-F1
                             difference (cluster bootstrap by problem, 10,000) and PR-AUC difference (2,000)
"""
import csv, glob, pathlib, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
import evaluate as ev  # noqa: E402
import pr_auc as pa  # noqa: E402

RUNS, OUT = HERE / "vllm_runs", HERE / "eval"
TEST = "test_xlcost_Java_Python"
NAT = {"base-qwen": ("paper", "force", "force"), "kd-pj-qwen-ao": ("paper", "force", "force"),
       "sft-r-pj-qwen-ao": ("train", "gen_lenient", "direct")}


def path(model, style):
    for f in glob.glob(str(RUNS / f"{TEST}__{model}__*.jsonl")):
        if (style == "train") == f.endswith("__trainprompt.jsonl"):
            return f


def main():
    runs = {m: (ev.load(path(m, s))[1], pa.load(path(m, s))[1]) for m, (s, _, _) in NAT.items() if path(m, s)}
    W = pa.weights(next(iter(runs.values()))[1]["cluster"], np.random.default_rng(7))
    rows = []
    for m, (e, p) in runs.items():
        style, rule0, score = NAT[m]
        ap, auc = pa.ap_auc(p["scores"][score], p["gold"], W[:1])
        for rule, pred in e["preds"].items():
            mt = ev.metrics(pred, e["gold"])
            tpr, fpr = mt["tpr_strict"], mt["fpr_strict"]
            p01 = 0.01 * tpr / (0.01 * tpr + 0.99 * fpr) if (tpr or fpr) else 0.0
            rows.append({"model": m, "prompt": style, "rule": rule, "natural": rule == rule0, "N": mt["N"],
                         "coverage": round(mt["coverage"], 4), "precision": round(mt["precision_valid"], 4),
                         "recall": round(mt["recall_valid"], 4), "f1_strict": round(mt["f1_strict"], 4),
                         "fpr": round(fpr, 4), "prec_at_1pct": round(p01, 4),
                         "pr_auc": round(float(ap[0]), 4) if rule == rule0 else "",
                         "roc_auc": round(float(auc[0]), 4) if rule == rule0 else "",
                         "gen_capped_share": e["cost"]["gen_capped_share"], "gen_tokens_median": e["cost"]["gen_tokens_median"]})
    OUT.mkdir(exist_ok=True)
    with open(OUT / "xlcost_metrics.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)

    rng = np.random.default_rng(42)
    out = []
    for name, a, b in [("KD-pj-AO - SFT-r-AO (primary)", "kd-pj-qwen-ao", "sft-r-pj-qwen-ao"),
                       ("KD-pj-AO - base", "kd-pj-qwen-ao", "base-qwen"), ("SFT-r-AO - base", "sft-r-pj-qwen-ao", "base-qwen")]:
        (ea, pa_), (eb, pb) = runs[a], runs[b]
        d = ev.boot_diff({"pred": ea["preds"][NAT[a][1]], "gold": ea["gold"], "cluster": ea["cluster"]},
                         {"pred": eb["preds"][NAT[b][1]], "gold": eb["gold"], "cluster": eb["cluster"]}, None, rng)
        apa, _ = pa.ap_auc(pa_["scores"][NAT[a][2]], pa_["gold"], W)
        apb, _ = pa.ap_auc(pb["scores"][NAT[b][2]], pb["gold"], W)
        dd = apa - apb
        out.append({"contrast": name, "f1_a": round(d["f1_a"], 4), "f1_b": round(d["f1_b"], 4), "d_f1": round(d["d_f1"], 4),
                    "d_f1_lo": round(d["d_f1_lo"], 4), "d_f1_hi": round(d["d_f1_hi"], 4), "mcnemar_p": round(d["mcnemar_p"], 4),
                    "n_clusters": d["n_clusters"], "pr_auc_a": round(float(apa[0]), 4), "pr_auc_b": round(float(apb[0]), 4),
                    "d_pr_auc": round(float(dd[0]), 4), "d_pr_auc_lo": round(pa.ci(dd[1:])[0], 4), "d_pr_auc_hi": round(pa.ci(dd[1:])[1], 4)})
    with open(OUT / "xlcost_contrasts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
    for r in rows:
        if r["natural"]:
            print(f"{r['model']:18s} {r['rule']:12s} F1 {r['f1_strict']:.3f} cov {r['coverage']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} "
                  f"FPR {r['fpr']:.3f} P@1% {r['prec_at_1pct']:.3f} PR-AUC {r['pr_auc']} capped {r['gen_capped_share']} medtok {r['gen_tokens_median']}")
    for r in out:
        print(f"{r['contrast']:32s} dF1 {r['d_f1']:+.3f} [{r['d_f1_lo']:+.3f}, {r['d_f1_hi']:+.3f}]  dPR-AUC {r['d_pr_auc']:+.3f} "
              f"[{r['d_pr_auc_lo']:+.3f}, {r['d_pr_auc_hi']:+.3f}]  clusters {r['n_clusters']}")


if __name__ == "__main__":
    main()
