"""
Fast-track evaluation. Counts and metrics only.

Reads every prediction file in vllm_runs/ (vLLM runs and the UniXcoder baseline) and writes
  eval/metrics.csv     one row per (test file, model, prompt style, decision rule)
  eval/contrasts.csv   paired differences with 95% cluster-bootstrap intervals + McNemar (Holm)
  eval/prevalence.csv  precision and false alarms per 1,000 pairs at prevalence 0.5 / 0.1 / 0.01

Decision rules (a prediction is 1 = clone, 0 = not clone, None = invalid):
  gen_paper    the paper's parser (analyse_reasoning_new.py: extract_llm_result), reproduced exactly
  gen_lenient  vllm_inference.parse_yes_no (JSON "conclusion", else the last Yes/No)
  force        P(" yes") vs P(" no") after the forced-conclusion prompt
  direct       P("Yes") vs P("No") as the first answer token; invalid when P(Yes)+P(No) < 0.5
               (then the model is not answering Yes/No at that position, e.g. it starts a JSON "{")
  cls          UniXcoder classifier, p >= 0.5
Strict metrics count an invalid output as wrong (positive -> FN, negative -> FP).
Bootstrap: resample problem-ID clusters (the `problem_number` string; a negative pair has its
own "pA|pB" cluster), 10,000 resamples, both systems scored on the same resample.
"""
import collections, csv, glob, json, math, os, pathlib, re, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from vllm_inference import parse_yes_no  # noqa: E402

RUNS = HERE / "vllm_runs"
OUT = HERE / "eval"
B = 10_000
DIRECT_MIN_MASS = 0.5
RULES = ["gen_paper", "gen_lenient", "force", "direct", "cls", "gen_first"]
# gen_first (R17, label-first KD models only): the "Answer: Yes/No" line that starts the generation
FIRST = re.compile(r"\s*Answer:\s*(yes|no)\b", re.I)


def paper_parse(raw):
    """analyse_reasoning_new.extract_llm_result, same control flow (applied to '|assistant|\\n' + output)."""
    text = ("|assistant|\n" + raw).split("|assistant|")[1].lower()
    keys = ["functionality_", "conclusion"]
    idx, idx2 = text.rfind(keys[0]), text.rfind(keys[1])
    if idx == -1 and idx2 == -1:
        return None
    if idx or idx2:
        parts = text.split(keys[0]) if idx else text.split(keys[1])
        if len(parts) < 2:
            return None
        tail = parts[1][:100]
        no, yes = bool(re.search(r"\bno\b", tail)), bool(re.search(r"\byes\b", tail))
        if yes and not no:
            return 1
        if no and not yes:
            return 0
    return None


YN = {"yes": 1, "no": 0, None: None}


def load(path):
    name = pathlib.Path(path).stem
    parts = name.split("__")
    test, model = parts[0], parts[1]
    style = ("train" if name.endswith("__trainprompt") else "gp" if name.endswith("__gpprompt")
             else "-" if model.startswith("unixcoder") else "paper")
    preds = {r: {} for r in RULES}
    gold, cluster, secs = {}, {}, []
    new_tok, capped, prompt_tok = [], [], []  # hardware-independent cost
    for line in open(path):
        d = json.loads(line)
        i = d["index"]
        gold[i] = int(d["label"])
        cluster[i] = str(d.get("problem_number"))
        if "n_prompt_tokens" in d:
            prompt_tok.append(d["n_prompt_tokens"])
        if "gen" in d:
            raw = d["gen"]["raw_output"]
            preds["gen_paper"][i] = paper_parse(raw)
            preds["gen_lenient"][i] = YN[parse_yes_no(raw)]
            if "-lf" in model:
                m = FIRST.match(raw)
                preds["gen_first"][i] = YN[m.group(1).lower()] if m else None
            if "n_new_tokens" in d["gen"]:
                new_tok.append(d["gen"]["n_new_tokens"])
                capped.append(d["gen"].get("finish_reason") == "length")
        if "force" in d:
            preds["force"][i] = YN[d["force"]["pred"]]
        if "direct" in d:
            dd = d["direct"]
            preds["direct"][i] = YN[dd["pred"]] if dd["p_yes"] + dd["p_no"] >= DIRECT_MIN_MASS else None
        if "cls" in d:
            preds["cls"][i] = YN[d["cls"]["pred"]]
        secs.append(sum(d.get("seconds", {}).values()))
    return (test, model, style), {"preds": {k: v for k, v in preds.items() if v}, "gold": gold,
                                  "cluster": cluster, "sec": float(np.mean(secs)) if secs else 0.0,
                                  "cost": {"prompt_tokens_mean": float(np.mean(prompt_tok)) if prompt_tok else "",
                                           "gen_tokens_mean": float(np.mean(new_tok)) if new_tok else "",
                                           "gen_tokens_median": float(np.median(new_tok)) if new_tok else "",
                                           "gen_capped_share": float(np.mean(capped)) if capped else ""}}


def counts(pred, gold):
    """TP, FP, TN, FN among valid; invalid positives / negatives."""
    c = collections.Counter()
    for i, y in gold.items():
        p = pred.get(i)
        if p is None:
            c["inv_pos" if y else "inv_neg"] += 1
        else:
            c[("TP" if p else "FN") if y else ("FP" if p else "TN")] += 1
    return c


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def metrics(pred, gold):
    c = counts(pred, gold)
    n = len(gold)
    valid = c["TP"] + c["FP"] + c["TN"] + c["FN"]
    sfp, sfn = c["FP"] + c["inv_neg"], c["FN"] + c["inv_pos"]
    pos, neg = sum(gold.values()), n - sum(gold.values())
    return {"N": n, "valid": valid, "coverage": valid / n, "TP": c["TP"], "FP": c["FP"], "TN": c["TN"], "FN": c["FN"],
            "invalid_pos": c["inv_pos"], "invalid_neg": c["inv_neg"],
            "precision_valid": c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else 0.0,
            "recall_valid": c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else 0.0,
            "f1_valid": f1(c["TP"], c["FP"], c["FN"]), "f1_strict": f1(c["TP"], sfp, sfn),
            "correct_over_N": (c["TP"] + c["TN"]) / n,
            "pos_pred_rate_valid": (c["TP"] + c["FP"]) / valid if valid else 0.0,
            "tpr_strict": c["TP"] / pos if pos else 0.0, "fpr_strict": sfp / neg if neg else 0.0,
            "gold_pos": pos}


def per_item(pred, gold, ids):
    """Arrays over ids: tp, fp, fn (strict), correct."""
    y = np.array([gold[i] for i in ids])
    p = np.array([-1 if pred.get(i) is None else pred[i] for i in ids])
    tp = (y == 1) & (p == 1)
    fn = (y == 1) & (p != 1)
    fp = (y == 0) & (p != 0)
    return np.stack([tp, fp, fn, p == y]).astype(float)


def boot_diff(a, b, clusters, rng):
    """a, b: dicts with preds/gold for the same test file. Paired strict-F1 and correct/N differences."""
    ids = sorted(set(a["gold"]))
    cl = [a["cluster"][i] for i in ids]
    uniq = {c: k for k, c in enumerate(sorted(set(cl)))}
    cidx = np.array([uniq[c] for c in cl])
    K = len(uniq)
    A, Bm = per_item(a["pred"], a["gold"], ids), per_item(b["pred"], a["gold"], ids)
    agg = lambda M: np.stack([np.bincount(cidx, weights=row, minlength=K) for row in M])  # 4 x K
    CA, CB = agg(A), agg(Bm)
    nper = np.bincount(cidx, minlength=K).astype(float)
    W = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(float)  # B x K
    def stat(C):
        tp, fp, fn, cor = (W @ C[k] for k in range(4))
        return 2 * tp / np.maximum(1e-9, 2 * tp + fp + fn), cor / (W @ nper)
    fa, ca = stat(CA)
    fb, cb = stat(CB)
    point = lambda C: (2 * C[0].sum() / max(1e-9, 2 * C[0].sum() + C[1].sum() + C[2].sum()), C[3].sum() / len(ids))
    (pfa, pca), (pfb, pcb) = point(CA), point(CB)
    ci = lambda x: (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))
    # McNemar (exact, two-sided) on per-item strict correctness
    ra, rb = A[3].astype(bool), Bm[3].astype(bool)
    n01, n10 = int((~ra & rb).sum()), int((ra & ~rb).sum())
    n = n01 + n10
    pval = min(1.0, 2 * sum(math.comb(n, k) for k in range(0, min(n01, n10) + 1)) / 2 ** n) if n else 1.0
    return {"n_items": len(ids), "n_clusters": K,
            "f1_a": pfa, "f1_b": pfb, "d_f1": pfa - pfb, "d_f1_lo": ci(fa - fb)[0], "d_f1_hi": ci(fa - fb)[1],
            "acc_a": pca, "acc_b": pcb, "d_acc": pca - pcb, "d_acc_lo": ci(ca - cb)[0], "d_acc_hi": ci(ca - cb)[1],
            "mcnemar_a_only": n10, "mcnemar_b_only": n01, "mcnemar_p": pval}


def main():
    OUT.mkdir(exist_ok=True)
    runs = {}
    # External benchmarks (R18, XLCoST) are scored by audit/xlcost.py, so that adding them does not change the
    # bootstrap draws of the CodeNet contrasts reported in the paper.
    for f in sorted(f for f in glob.glob(str(RUNS / "test_*.jsonl")) if "xlcost" not in f and "__qwen3-" not in f):
        key, val = load(f)
        runs[key] = val
    rows = []
    for (test, model, style), r in sorted(runs.items()):
        for rule, pred in r["preds"].items():
            m = metrics(pred, r["gold"])
            rows.append({"test": test, "model": model, "prompt": style, "rule": rule, **m,
                         "sec_per_sample": r["sec"] if rule != "cls" else 0.0,
                         # cost per rule: gen_* = generation; force = generation + 1 prefill; direct = 1 prefill
                         **(r["cost"] if rule not in ("direct", "cls") else
                            {k: (0.0 if k.startswith("gen_") else v) for k, v in r["cost"].items()} if rule == "direct"
                            else {k: "" for k in r["cost"]})})
    cols = list(rows[0])
    with open(OUT / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)

    with open(OUT / "prevalence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test", "model", "prompt", "rule", "tpr", "fpr", "pi", "precision", "false_alarms_per_1000"])
        for m in rows:
            for pi in (0.5, 0.1, 0.01):
                tpr, fpr = m["tpr_strict"], m["fpr_strict"]
                prec = pi * tpr / (pi * tpr + (1 - pi) * fpr) if (pi * tpr + (1 - pi) * fpr) else 0.0
                w.writerow([m["test"], m["model"], m["prompt"], m["rule"], f"{tpr:.4f}", f"{fpr:.4f}", pi,
                            f"{prec:.4f}", f"{1000 * (1 - pi) * fpr:.1f}"])

    # contrasts: (family, a, b) with a = (model, prompt, rule).
    # "Natural" format: base and KD-pj with the paper prompt (what they were built for), SFT-r with
    # its training prompt. Primary = family 1 (KD-pj paper/force vs SFT-r train/gen_lenient).
    NAT = {"base": ("paper", "force"), "kd-pj": ("paper", "force"), "sft-r-pj": ("train", "gen_lenient"),
           "sft-r-pj-ao": ("train", "gen_lenient")}
    C = []
    for s in ("phi", "qwen"):
        kd, sft, base = f"kd-pj-{s}", f"sft-r-pj-{s}", f"base-{s}"
        C.append(("1 KD-pj - SFT-r (natural formats)", (kd, *NAT["kd-pj"]), (sft, *NAT["sft-r-pj"])))
        C.append(("1s KD-pj - SFT-r (KD gen_lenient, SFT-r direct)", (kd, "paper", "gen_lenient"), (sft, "train", "direct")))
        for rule in ("gen_lenient", "force"):
            C.append(("1p KD-pj - SFT-r (both paper prompt)", (kd, "paper", rule), (sft, "paper", "gen_lenient")))
            C.append(("1t KD-pj - SFT-r (both training prompt)", (kd, "train", rule), (sft, "train", "gen_lenient")))
        for rule in ("gen_lenient", "force"):
            C.append(("3 KD-pj - base (paper prompt)", (kd, "paper", rule), (base, "paper", rule)))
        C.append(("2 direct - gen_lenient (SFT-r, training prompt)", (sft, "train", "direct"), (sft, "train", "gen_lenient")))
        C.append(("2 force - gen_lenient (KD-pj, paper prompt)", (kd, "paper", "force"), (kd, "paper", "gen_lenient")))
    # Qwen answer-only pair (Scope lock primary row once kd-pj-qwen-ao exists)
    C.append(("1 KD-pj-AO - SFT-r-AO (qwen, natural formats)", ("kd-pj-qwen-ao", *NAT["kd-pj"]), ("sft-r-pj-qwen-ao", *NAT["sft-r-pj-ao"])))
    C.append(("1t KD-pj-AO - SFT-r-AO (qwen, both training prompt)", ("kd-pj-qwen-ao", "train", "force"), ("sft-r-pj-qwen-ao", "train", "gen_lenient")))
    C.append(("1x KD-pj (full-seq) - SFT-r-AO (qwen, natural formats)", ("kd-pj-qwen", *NAT["kd-pj"]), ("sft-r-pj-qwen-ao", *NAT["sft-r-pj-ao"])))
    C.append(("1y KD-pj-AO - KD-pj full-seq (qwen, paper prompt)", ("kd-pj-qwen-ao", "paper", "force"), ("kd-pj-qwen", "paper", "force")))
    for model, (pr, rule) in [("base-phi", NAT["base"]), ("base-qwen", NAT["base"]), ("kd-pj-phi", NAT["kd-pj"]),
                              ("kd-pj-qwen", NAT["kd-pj"]), ("kd-pj-qwen-ao", NAT["kd-pj"]), ("sft-r-pj-phi", NAT["sft-r-pj"]),
                              ("sft-r-pj-qwen", NAT["sft-r-pj"]), ("sft-r-pj-qwen-ao", NAT["sft-r-pj-ao"])]:
        C.append(("4 LLM - encoder (problem-held-out validation)", (model, pr, rule), ("unixcoder-pj-ps", "-", "cls")))
        C.append(("4r LLM - encoder (random validation, appendix)", (model, pr, rule), ("unixcoder-pj", "-", "cls")))
    # sensitivity (added 22 Nov, appended last so earlier rows keep their bootstrap draws): KD-AO read with the lenient parser
    C.append(("1l KD-pj-AO (gen_lenient) - SFT-r-AO (qwen, sensitivity)", ("kd-pj-qwen-ao", "paper", "gen_lenient"),
              ("sft-r-pj-qwen-ao", *NAT["sft-r-pj-ao"])))
    # force puts < 1% of the mass on " yes"/" no" for every model, so read KD with the lenient parser as well
    for s in ("phi", "qwen"):
        C.append((f"1l KD-pj (gen_lenient) - SFT-r ({s}, sensitivity)", (f"kd-pj-{s}", "paper", "gen_lenient"),
                  (f"sft-r-pj-{s}", *NAT["sft-r-pj"])))
    # fine-tuned - base in natural formats (added 24 Nov 2026 after the LoRA fix; appended last so earlier rows keep their draws)
    for ft, base, nat in [("sft-r-pj-phi", "base-phi", "sft-r-pj"), ("sft-r-pj-qwen", "base-qwen", "sft-r-pj"),
                          ("sft-r-pj-qwen-ao", "base-qwen", "sft-r-pj-ao"), ("kd-pj-qwen-ao", "base-qwen", "kd-pj")]:
        C.append(("3s fine-tuned - base (natural formats)", (ft, *NAT[nat]), (base, *NAT["base"])))
    # R4 guided prompt on the base models (added 24 Nov 2026; appended last so earlier rows keep their draws)
    for s in ("phi", "qwen"):
        for rule in ("force", "gen_lenient"):
            C.append(("3g GP base - paper base", (f"base-{s}", "gp", rule), (f"base-{s}", "paper", rule)))
    for ft, base, nat in [("sft-r-pj-phi", "base-phi", "sft-r-pj"), ("sft-r-pj-qwen-ao", "base-qwen", "sft-r-pj-ao")]:
        C.append(("3h SFT-r - GP base", (ft, *NAT[nat]), (base, "gp", "force")))
    rng = np.random.default_rng(42)
    out = []
    tests = sorted({k[0] for k in runs})
    for fam, a, b in C:
        for test in tests:
            ra, rb = runs.get((test, a[0], a[1])), runs.get((test, b[0], b[1]))
            if not ra or not rb or a[2] not in ra["preds"] or b[2] not in rb["preds"]:
                continue
            if set(ra["gold"]) != set(rb["gold"]):
                print(f"skip {fam} {test}: index sets differ"); continue
            res = boot_diff({"pred": ra["preds"][a[2]], "gold": ra["gold"], "cluster": ra["cluster"]},
                            {"pred": rb["preds"][b[2]], "gold": rb["gold"]}, None, rng)
            out.append({"family": fam, "test": test, "a": "/".join(a), "b": "/".join(b), **res})
    # Holm over the primary family (1, natural formats), per McNemar
    prim = sorted([o for o in out if o["family"].startswith("1 ")], key=lambda o: o["mcnemar_p"])
    m = len(prim); run_max = 0.0
    for k, o in enumerate(prim):
        run_max = max(run_max, min(1.0, (m - k) * o["mcnemar_p"])); o["holm_p"] = run_max
    cols = list(out[0]) + ([] if "holm_p" in out[0] else ["holm_p"])
    with open(OUT / "contrasts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, restval=""); w.writeheader(); w.writerows(out)
    print(f"metrics rows {len(rows)}, contrasts {len(out)} -> {OUT}")


if __name__ == "__main__":
    main()
