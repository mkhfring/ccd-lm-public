"""
R22: the filtering control with three SFT-a seeds (Qwen, answer-only).
Natural format as for SFT-r (training prompt, lenient parse for F1, direct score for PR-AUC).
Kept separate from audit/seeds.py so that the published seed contrasts keep their bootstrap draws.
Writes
  eval/r22_seeds.csv      SFT-a and SFT-r Qwen per seed, with mean and SD over seeds 42-44
  eval/r22_contrasts.csv  every SFT-a seed against every SFT-r seed (9 pairs per test file):
                          paired strict-F1 (10,000 resamples) and PR-AUC (2,000) cluster-bootstrap intervals
"""
import csv, pathlib, statistics as st, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
import evaluate as ev  # noqa: E402
import pr_auc as pa  # noqa: E402
import seeds as sd  # noqa: E402

OUT = HERE / "eval"
SUF = {"s42": "", "s43": "-s43", "s44": "-s44"}
KEY = {"SFT-a": "sft-a-pj-qwen-ao", "SFT-r": "sft-r-pj-qwen-ao"}


def main():
    rng = np.random.default_rng(42)
    rows, out = [], []
    for test in sd.TESTS:
        runs = {}
        for fam, k in KEY.items():
            for s, suf in SUF.items():
                f = sd.path(test, k + suf, "train")
                if not f:
                    sys.exit(f"missing output: {test} {k + suf}")
                runs[(fam, s)] = (ev.load(f)[1], pa.load(f)[1])
        W = pa.weights(runs[("SFT-r", "s42")][1]["cluster"], np.random.default_rng(7))
        for fam in KEY:
            vals = []
            for s in SUF:
                e, p = runs[(fam, s)]
                m = ev.metrics(e["preds"]["gen_lenient"], e["gold"])
                ap = float(pa.ap_auc(p["scores"]["direct"], p["gold"], W[:1])[0][0])
                vals.append((m["f1_strict"], m["precision_valid"], m["recall_valid"], ap, m["fpr_strict"]))
                rows.append({"test": test, "family": fam, "seed": s, "f1_strict": round(m["f1_strict"], 4),
                             "precision": round(m["precision_valid"], 4), "recall": round(m["recall_valid"], 4),
                             "fpr": round(m["fpr_strict"], 4), "pr_auc": round(ap, 4)})
            cols = list(zip(*vals))
            ms = lambda c: f"{st.mean(c):.4f}±{st.stdev(c):.4f}"
            rows.append({"test": test, "family": fam, "seed": "mean±sd", "f1_strict": ms(cols[0]), "precision": ms(cols[1]),
                         "recall": ms(cols[2]), "fpr": ms(cols[4]), "pr_auc": ms(cols[3])})
        for sa in SUF:
            for sb in SUF:
                (ea, qa), (eb, qb) = runs[("SFT-a", sa)], runs[("SFT-r", sb)]
                d = ev.boot_diff({"pred": ea["preds"]["gen_lenient"], "gold": ea["gold"], "cluster": ea["cluster"]},
                                 {"pred": eb["preds"]["gen_lenient"], "gold": eb["gold"], "cluster": eb["cluster"]}, None, rng)
                apa = pa.ap_auc(qa["scores"]["direct"], qa["gold"], W)[0]
                apb = pa.ap_auc(qb["scores"]["direct"], qb["gold"], W)[0]
                dd = apa - apb
                out.append({"test": test, "sft_a_seed": sa, "sft_r_seed": sb, "f1_a": round(d["f1_a"], 4), "f1_r": round(d["f1_b"], 4),
                            "d_f1": round(d["d_f1"], 4), "d_f1_lo": round(d["d_f1_lo"], 4), "d_f1_hi": round(d["d_f1_hi"], 4),
                            "d_pr_auc": round(float(dd[0]), 4), "d_pr_auc_lo": round(pa.ci(dd[1:])[0], 4),
                            "d_pr_auc_hi": round(pa.ci(dd[1:])[1], 4)})
    for name, data in (("r22_seeds.csv", rows), ("r22_contrasts.csv", out)):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(data[0])); w.writeheader(); w.writerows(data)
    for r in rows:
        print(f"{r['test'][5:]:22s} {r['family']:6s} {r['seed']:8s} F1 {r['f1_strict']!s:>16} P {r['precision']!s:>16} "
              f"R {r['recall']!s:>16} FPR {r['fpr']!s:>16} AP {r['pr_auc']!s:>16}")
    for test in sd.TESTS:
        x = [r for r in out if r["test"] == test]
        d = [r["d_f1"] for r in x]; a = [r["d_pr_auc"] for r in x]
        pos = sum(r["d_f1_lo"] > 0 for r in x); neg = sum(r["d_f1_hi"] < 0 for r in x)
        apos = sum(r["d_pr_auc_lo"] > 0 for r in x); aneg = sum(r["d_pr_auc_hi"] < 0 for r in x)
        print(f"{test[5:]:22s} dF1 {min(d):+.3f}..{max(d):+.3f}  point>0 {sum(v > 0 for v in d)}/9, sig+ {pos} sig- {neg} | "
              f"dAP {min(a):+.3f}..{max(a):+.3f} sig+ {apos} sig- {aneg}")


if __name__ == "__main__":
    main()
