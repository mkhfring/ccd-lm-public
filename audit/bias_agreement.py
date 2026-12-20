"""
Q4 positive bias and Q3 decision-rule agreement. Counts only.

Writes
  eval/bias.csv            per test file x model (natural format): positive-prediction rate among valid
                           outputs, precision, recall, FPR, FNR, coverage (gold positive rate is 0.5)
  eval/rule_agreement.csv  per test file x model: agreement between two rules read from the same run
                             paper prompt (base, KD-pj): gen_lenient vs force
                             training prompt (SFT-r):    gen_lenient vs direct
                           with Cohen's kappa on items where both rules are valid, the accuracy of each rule
                           on the disagreements, and the median probability mass on the two label tokens
"""
import csv
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
from evaluate import load, metrics, RUNS, OUT  # noqa: E402

TESTS = ["test_same_Java_Python", "test_different_Java_Python", "test_different_Rust_Ruby"]
NATURAL = [("base-phi", "paper", "force"), ("base-qwen", "paper", "force"),
           ("kd-pj-phi", "paper", "force"), ("kd-pj-qwen", "paper", "force"), ("kd-pj-qwen-ao", "paper", "force"),
           ("sft-r-pj-phi", "train", "gen_lenient"), ("sft-r-pj-qwen", "train", "gen_lenient"),
           ("sft-r-pj-qwen-ao", "train", "gen_lenient"), ("unixcoder-pj-ps", "-", "cls")]
PAIRS = [("base-phi", "paper", "gen_lenient", "force"), ("base-qwen", "paper", "gen_lenient", "force"),
         ("kd-pj-phi", "paper", "gen_lenient", "force"), ("kd-pj-qwen", "paper", "gen_lenient", "force"),
         ("kd-pj-qwen-ao", "paper", "gen_lenient", "force"),
         ("sft-r-pj-phi", "train", "gen_lenient", "direct"), ("sft-r-pj-qwen", "train", "gen_lenient", "direct"),
         ("sft-r-pj-qwen-ao", "train", "gen_lenient", "direct")]


def path(test, model, style):
    hits = [h for h in sorted(RUNS.glob(f"{test}__{model}__*.jsonl"))
            if h.stem.endswith("__trainprompt") == (style == "train")
            and h.stem.endswith("__gpprompt") == (style == "gp")]
    return hits[0] if len(hits) == 1 else None


def mass(p, key):
    m = []
    for line in open(p):
        d = json.loads(line).get(key)
        if d and "p_yes" in d:
            m.append(d["p_yes"] + d["p_no"])
    return float(np.median(m)) if m else float("nan")


def kappa(a, b):
    a, b = np.array(a), np.array(b)
    po = float(np.mean(a == b))
    pe = float(np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b)))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    bias = []
    for test in TESTS:
        for model, style, rule in NATURAL:
            p = path(test, model, style)
            if p is None:
                continue
            r = load(str(p))[1]
            if rule not in r["preds"]:
                continue
            m = metrics(r["preds"][rule], r["gold"])
            pos, neg = m["TP"] + m["FN"], m["TN"] + m["FP"]
            bias.append({"test": test, "model": model, "prompt": style, "rule": rule,
                         "coverage": round(m["coverage"], 4), "pos_pred_rate_valid": round(m["pos_pred_rate_valid"], 4),
                         "precision_valid": round(m["precision_valid"], 4), "recall_valid": round(m["recall_valid"], 4),
                         "fpr_valid": round(m["FP"] / neg, 4) if neg else "", "fnr_valid": round(m["FN"] / pos, 4) if pos else "",
                         "f1_strict": round(m["f1_strict"], 4)})
    with open(OUT / "bias.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(bias[0])); w.writeheader(); w.writerows(bias)

    agree = []
    for test in TESTS:
        for model, style, ra, rb in PAIRS:
            p = path(test, model, style)
            if p is None:
                continue
            r = load(str(p))[1]
            if ra not in r["preds"] or rb not in r["preds"]:
                continue
            A, Bp, gold = r["preds"][ra], r["preds"][rb], r["gold"]
            both = [i for i in gold if A.get(i) is not None and Bp.get(i) is not None]
            dis = [i for i in both if A[i] != Bp[i]]
            agree.append({"test": test, "model": model, "prompt": style, "rule_a": ra, "rule_b": rb, "N": len(gold),
                          "both_valid": len(both), "agreement": round(1 - len(dis) / len(both), 4) if both else "",
                          "kappa": round(kappa([A[i] for i in both], [Bp[i] for i in both]), 4) if both else "",
                          "n_disagree": len(dis),
                          "acc_a_on_disagree": round(float(np.mean([A[i] == gold[i] for i in dis])), 4) if dis else "",
                          "acc_b_on_disagree": round(float(np.mean([Bp[i] == gold[i] for i in dis])), 4) if dis else "",
                          "median_label_mass_b": round(mass(p, rb), 6)})
    with open(OUT / "rule_agreement.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(agree[0])); w.writeheader(); w.writerows(agree)

    for b in bias:
        print(f"{b['test'][5:]:22s} {b['model']:17s} ppr {b['pos_pred_rate_valid']:.3f} P {b['precision_valid']:.3f} "
              f"R {b['recall_valid']:.3f} FPR {b['fpr_valid']} cov {b['coverage']}")
    for a in agree:
        print(f"{a['test'][5:]:22s} {a['model']:17s} {a['rule_a']} vs {a['rule_b']}: agree {a['agreement']} "
              f"kappa {a['kappa']} dis {a['n_disagree']} acc_on_dis {a['acc_a_on_disagree']}/{a['acc_b_on_disagree']} "
              f"mass {a['median_label_mass_b']}")
    print(f"bias rows {len(bias)}, agreement rows {len(agree)} -> {OUT}")


if __name__ == "__main__":
    main()
