"""
R17 and R11: evaluation with the pre-specified rules, seed 42, CodeNet test files.

R17 label-first KD (kd-pj-qwen-lf-ao): training prompt; decision gen_first ("Answer: Yes/No" at the start of the
     generation); score = direct after the prefix "Answer:". Sensitivity: force, gen_lenient.
R11 Qwen3-32B teacher: kd-pj-qwen-q32-ao (paper prompt, force) and sft-r-pj-qwen-q32-ao (training prompt,
     gen_lenient; score direct), i.e. the natural formats of the DeepSeek pair.
Writes eval/r17_r11_metrics.csv and eval/r17_r11_contrasts.csv (paired strict-F1 difference, cluster bootstrap
by problem with 10,000 resamples; PR-AUC difference with 2,000 resamples).
"""
import csv, glob, pathlib, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
import evaluate as ev  # noqa: E402
import pr_auc as pa  # noqa: E402

RUNS, OUT = HERE / "vllm_runs", HERE / "eval"
TESTS = ["test_same_Java_Python", "test_different_Java_Python", "test_different_Rust_Ruby"]
# key -> (prompt style, decision rule, score)
NAT = {"kd-pj-qwen-lf-ao": ("train", "gen_first", "direct"),
       "kd-pj-qwen-ao": ("paper", "force", "force"),
       "sft-r-pj-qwen-ao": ("train", "gen_lenient", "direct"),
       "kd-pj-qwen-q32-ao": ("paper", "force", "force"),
       "sft-r-pj-qwen-q32-ao": ("train", "gen_lenient", "direct")}
CONTRASTS = [("R17 KD-lf - SFT-r-AO", "kd-pj-qwen-lf-ao", "sft-r-pj-qwen-ao"),
             ("R17 KD-lf - KD-pj-AO", "kd-pj-qwen-lf-ao", "kd-pj-qwen-ao"),
             ("R11 KD-q32 - SFT-r-q32 (primary)", "kd-pj-qwen-q32-ao", "sft-r-pj-qwen-q32-ao"),
             ("R11 KD-q32 - KD-pj-AO (DeepSeek)", "kd-pj-qwen-q32-ao", "kd-pj-qwen-ao"),
             ("R11 SFT-r-q32 - SFT-r-AO (DeepSeek)", "sft-r-pj-qwen-q32-ao", "sft-r-pj-qwen-ao")]


def path(test, model, style):
    for f in glob.glob(str(RUNS / f"{test}__{model}__*.jsonl")):
        if (style == "train") == f.endswith("__trainprompt.jsonl") and not f.endswith("__gpprompt.jsonl"):
            return f


def main():
    rng = np.random.default_rng(42)
    rows, out = [], []
    for test in TESTS:
        runs = {}
        for m, (style, _, _) in NAT.items():
            f = path(test, m, style)
            if f:
                runs[m] = (ev.load(f)[1], pa.load(f)[1])
        W = pa.weights(runs["sft-r-pj-qwen-ao"][1]["cluster"], np.random.default_rng(7))
        for m, (e, p) in runs.items():
            style, rule0, score = NAT[m]
            ap, auc = pa.ap_auc(p["scores"][score], p["gold"], W[:1])
            for rule, pred in e["preds"].items():
                mt = ev.metrics(pred, e["gold"])
                rows.append({"test": test, "model": m, "prompt": style, "rule": rule, "natural": rule == rule0,
                             "coverage": round(mt["coverage"], 4), "precision": round(mt["precision_valid"], 4),
                             "recall": round(mt["recall_valid"], 4), "f1_strict": round(mt["f1_strict"], 4),
                             "fpr": round(mt["fpr_strict"], 4),
                             "pr_auc": round(float(ap[0]), 4) if rule == rule0 else "",
                             "roc_auc": round(float(auc[0]), 4) if rule == rule0 else "",
                             "gen_capped_share": e["cost"]["gen_capped_share"], "gen_tokens_median": e["cost"]["gen_tokens_median"]})
        for name, a, b in CONTRASTS:
            if a not in runs or b not in runs:
                continue
            (ea, pa_), (eb, pb) = runs[a], runs[b]
            d = ev.boot_diff({"pred": ea["preds"][NAT[a][1]], "gold": ea["gold"], "cluster": ea["cluster"]},
                             {"pred": eb["preds"][NAT[b][1]], "gold": eb["gold"], "cluster": eb["cluster"]}, None, rng)
            apa, _ = pa.ap_auc(pa_["scores"][NAT[a][2]], pa_["gold"], W)
            apb, _ = pa.ap_auc(pb["scores"][NAT[b][2]], pb["gold"], W)
            dd = apa - apb
            out.append({"contrast": name, "test": test, "f1_a": round(d["f1_a"], 4), "f1_b": round(d["f1_b"], 4),
                        "d_f1": round(d["d_f1"], 4), "d_f1_lo": round(d["d_f1_lo"], 4), "d_f1_hi": round(d["d_f1_hi"], 4),
                        "mcnemar_p": round(d["mcnemar_p"], 4), "pr_auc_a": round(float(apa[0]), 4), "pr_auc_b": round(float(apb[0]), 4),
                        "d_pr_auc": round(float(dd[0]), 4), "d_pr_auc_lo": round(pa.ci(dd[1:])[0], 4), "d_pr_auc_hi": round(pa.ci(dd[1:])[1], 4)})
    OUT.mkdir(exist_ok=True)
    for name, data in (("r17_r11_metrics.csv", rows), ("r17_r11_contrasts.csv", out)):
        with open(OUT / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, list(data[0])); w.writeheader(); w.writerows(data)
    for r in rows:
        if r["natural"] or r["model"] == "kd-pj-qwen-lf-ao":
            print(f"{r['test'][5:]:22s} {r['model']:21s} {r['rule']:11s} F1 {r['f1_strict']:.3f} cov {r['coverage']:.3f} "
                  f"P {r['precision']:.3f} R {r['recall']:.3f} AP {r['pr_auc']} cap {r['gen_capped_share']} med {r['gen_tokens_median']}")
    for r in out:
        print(f"{r['contrast']:36s} {r['test'][5:]:22s} dF1 {r['d_f1']:+.3f} [{r['d_f1_lo']:+.3f}, {r['d_f1_hi']:+.3f}] "
              f"dAP {r['d_pr_auc']:+.3f} [{r['d_pr_auc_lo']:+.3f}, {r['d_pr_auc_hi']:+.3f}]")


if __name__ == "__main__":
    main()
