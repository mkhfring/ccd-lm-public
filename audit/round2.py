"""
R19-R21: hard negatives, validation-tuned thresholds, Qwen3-4B.
Seed-42 models in their natural formats (rules fixed in the plan before the runs). Writes eval/round2_*.csv.

R19  FPR (strict: no valid answer = false alarm) on the hard negatives vs the original negatives of the same
     language pair (Java-Python: SD + DD files pooled; Rust-Ruby: DD file), 95% cluster-bootstrap intervals by
     problem pair (2,000 resamples, independent for the two sets); precision at 1% prevalence with the TPR of
     the original positives; paired FPR differences between models on the hard negatives.
R20  threshold that maximises F1 on the 594 validation rows (natural score), applied to the three test files;
     KD - label-only differences at the tuned thresholds (paired cluster bootstrap, evaluate.boot_diff).
R21  Qwen3-4B (thinking): lenient parse of the text after </think>, force as sensitivity; paired contrasts with
     base Qwen, SFT-r-AO and KD-pj-AO on the test files; FPR on the hard negatives.
"""
import csv, glob, json, pathlib, re, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "audit"))
from vllm_inference import parse_yes_no  # noqa: E402
import evaluate as ev  # noqa: E402

RUNS, OUT = HERE / "vllm_runs", HERE / "eval"
NAT = {"base-phi": ("paper", "force", "force"), "base-qwen": ("paper", "force", "force"),
       "kd-pj-phi": ("paper", "force", "force"), "kd-pj-qwen-ao": ("paper", "force", "force"),
       "sft-r-pj-phi": ("train", "gen_lenient", "direct"), "sft-r-pj-qwen-ao": ("train", "gen_lenient", "direct"),
       "sft-a-pj-phi": ("train", "gen_lenient", "direct"), "sft-a-pj-qwen-ao": ("train", "gen_lenient", "direct"),
       "cls-qwen-pj-s42": ("train", "cls", "cls"), "kd-pj-qwen-lf-ao": ("train", "gen_first", "direct"),
       "kd-pj-qwen-q32-ao": ("paper", "force", "force"), "sft-r-pj-qwen-q32-ao": ("train", "gen_lenient", "direct"),
       "qwen3-4b": ("paper", "gen_think", "force")}
YN = {"yes": 1, "no": 0, None: None}
FIRST = re.compile(r"\s*Answer:\s*(yes|no)\b", re.I)
B = 2000


def path(stem, model):
    style = NAT[model][0]
    for f in glob.glob(str(RUNS / f"{stem}__{model}__*.jsonl")):
        if (style == "train") == f.endswith("__trainprompt.jsonl") and not f.endswith("__gpprompt.jsonl"):
            return f


def load(stem, model):
    f = path(stem, model)
    if not f:
        return None
    rule, sc = NAT[model][1], NAT[model][2]
    out = {"gold": {}, "cluster": {}, "pred": {}, "score": {}, "capped": 0, "n": 0}
    for line in open(f):
        d = json.loads(line)
        i = d["index"]; out["n"] += 1
        out["gold"][i] = int(d["label"]); out["cluster"][i] = str(d.get("problem_number"))
        raw = d.get("gen", {}).get("raw_output", "")
        if d.get("gen", {}).get("finish_reason") == "length":
            out["capped"] += 1
        if rule == "force":
            p = YN[d["force"]["pred"]]
        elif rule == "gen_lenient":
            p = YN[parse_yes_no(raw)]
        elif rule == "gen_think":
            p = YN[parse_yes_no(raw.split("</think>")[-1])] if "</think>" in raw else None
        elif rule == "gen_first":
            m = FIRST.match(raw); p = YN[m.group(1).lower()] if m else None
        else:
            p = YN[d["cls"]["pred"]]
        out["pred"][i] = p
        s = d[sc]; out["score"][i] = s["p_yes"] / (s["p_yes"] + s["p_no"]) if s["p_yes"] + s["p_no"] > 0 else 0.5
    return out


def boot_rate(ids, x, clusters, rng):
    """Cluster-bootstrap distribution of the mean of x (one value per item)."""
    cl = [clusters[i] for i in ids]
    u = {c: k for k, c in enumerate(sorted(set(cl)))}
    idx = np.array([u[c] for c in cl]); K = len(u)
    num = np.bincount(idx, weights=np.array([x[i] for i in ids], float), minlength=K)
    den = np.bincount(idx, minlength=K).astype(float)
    W = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(float)
    return (W @ num) / np.maximum(W @ den, 1e-9)


def ci(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def merged(stems, model):
    parts = [load(s, model) for s in stems]
    if any(p is None for p in parts):
        return None
    m = {"gold": {}, "cluster": {}, "pred": {}, "score": {}, "capped": 0, "n": 0}
    for s, p in zip(stems, parts):
        for k in ("gold", "cluster", "pred", "score"):
            m[k].update({(s, i): v for i, v in p[k].items()})
        m["capped"] += p["capped"]; m["n"] += p["n"]
    return m


def main():
    rng = np.random.default_rng(42)
    OUT.mkdir(exist_ok=True)
    # ---------------- R19
    sets = {"Java-Python": (["test_same_Java_Python", "test_different_Java_Python"], "hardneg_Java_Python"),
            "Rust-Ruby": (["test_different_Rust_Ruby"], "hardneg_Rust_Ruby")}
    rows, hn_fa = [], {}
    for lp, (orig_stems, hn_stem) in sets.items():
        for m in NAT:
            o, h = merged(orig_stems, m), load(hn_stem, m)
            if not o or not h:
                continue
            neg = [i for i, g in o["gold"].items() if g == 0]; pos = [i for i, g in o["gold"].items() if g == 1]
            fa_o = {i: float(o["pred"][i] != 0) for i in neg}; fa_h = {i: float(h["pred"][i] != 0) for i in h["gold"]}
            tpr = np.mean([o["pred"][i] == 1 for i in pos])
            bo, bh = boot_rate(neg, fa_o, o["cluster"], rng), boot_rate(list(fa_h), fa_h, h["cluster"], rng)
            fo, fh = np.mean(list(fa_o.values())), np.mean(list(fa_h.values()))
            p01 = lambda f: 0.01 * tpr / (0.01 * tpr + 0.99 * f) if (tpr or f) else 0.0
            hn_fa[(lp, m)] = (fa_h, h["cluster"])
            rows.append({"pair": lp, "model": m, "rule": NAT[m][1], "tpr_orig": round(tpr, 4),
                         "fpr_orig": round(fo, 4), "fpr_orig_lo": round(ci(bo)[0], 4), "fpr_orig_hi": round(ci(bo)[1], 4),
                         "fpr_hard": round(fh, 4), "fpr_hard_lo": round(ci(bh)[0], 4), "fpr_hard_hi": round(ci(bh)[1], 4),
                         "d_fpr": round(fh - fo, 4), "d_fpr_lo": round(ci(bh - bo)[0], 4), "d_fpr_hi": round(ci(bh - bo)[1], 4),
                         "prec1_orig": round(p01(fo), 4), "prec1_hard": round(p01(fh), 4),
                         "fa_per_1000_hard_at_1pct": round(1000 * 0.99 * fh, 1), "hard_capped": h["capped"]})
    with open(OUT / "round2_hardneg.csv", "w", newline="") as fh_:
        w = csv.DictWriter(fh_, list(rows[0])); w.writeheader(); w.writerows(rows)
    print("R19 hard negatives: FPR original -> hard [95% CI], precision@1% original -> hard")
    for r in rows:
        print(f"  {r['pair']:11s} {r['model']:21s} FPR {r['fpr_orig']:.3f} -> {r['fpr_hard']:.3f} [{r['fpr_hard_lo']:.3f}, {r['fpr_hard_hi']:.3f}]  "
              f"d {r['d_fpr']:+.3f} [{r['d_fpr_lo']:+.3f}, {r['d_fpr_hi']:+.3f}]  P@1% {r['prec1_orig']:.3f} -> {r['prec1_hard']:.3f}  TPR {r['tpr_orig']:.3f}")
    comp = []
    for lp in sets:
        for a, b in [("kd-pj-phi", "sft-r-pj-phi"), ("kd-pj-qwen-ao", "sft-r-pj-qwen-ao"), ("kd-pj-qwen-lf-ao", "sft-r-pj-qwen-ao"),
                     ("kd-pj-qwen-q32-ao", "sft-r-pj-qwen-q32-ao"), ("sft-a-pj-qwen-ao", "sft-r-pj-qwen-ao"), ("sft-a-pj-phi", "sft-r-pj-phi"),
                     ("cls-qwen-pj-s42", "sft-r-pj-qwen-ao"), ("base-qwen", "sft-r-pj-qwen-ao"), ("base-phi", "sft-r-pj-phi"),
                     ("qwen3-4b", "sft-r-pj-qwen-ao")]:
            if (lp, a) not in hn_fa or (lp, b) not in hn_fa:
                continue
            fa, cl = hn_fa[(lp, a)]; fb, _ = hn_fa[(lp, b)]
            ids = list(fa); d = {i: fa[i] - fb[i] for i in ids}
            bd = boot_rate(ids, d, cl, rng)
            comp.append({"pair": lp, "a": a, "b": b, "d_fpr_hard": round(np.mean(list(d.values())), 4),
                         "lo": round(ci(bd)[0], 4), "hi": round(ci(bd)[1], 4)})
    with open(OUT / "round2_hardneg_pairs.csv", "w", newline="") as fh_:
        w = csv.DictWriter(fh_, list(comp[0])); w.writeheader(); w.writerows(comp)
    print("R19 paired FPR differences on hard negatives (a - b)")
    for r in comp:
        print(f"  {r['pair']:11s} {r['a']:21s} - {r['b']:21s} {r['d_fpr_hard']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")

    # ---------------- R20
    tests = ["test_same_Java_Python", "test_different_Java_Python", "test_different_Rust_Ruby"]
    thr, trow = {}, []
    for m in NAT:
        if m.startswith("sft-a") or m == "qwen3-4b":
            continue
        v = load("val_Java_Python", m)
        if not v:
            continue
        ids = list(v["gold"]); s = np.array([v["score"][i] for i in ids]); y = np.array([v["gold"][i] for i in ids])
        best = (-1, 0.5)
        for t in np.unique(s):
            p = s >= t; tp = (p & (y == 1)).sum(); f1 = 2 * tp / max(1, p.sum() + y.sum())
            if f1 > best[0]:
                best = (f1, float(t))
        thr[m] = best[1]
        r = {"model": m, "threshold": round(best[1], 6), "val_f1": round(best[0], 4)}
        for t in tests:
            d = load(t, m)
            if d:
                pt = {i: int(d["score"][i] >= best[1]) for i in d["gold"]}
                r[f"{t[5:]}_f1_natural"] = round(ev.metrics(d["pred"], d["gold"])["f1_strict"], 4)
                r[f"{t[5:]}_f1_tuned"] = round(ev.metrics(pt, d["gold"])["f1_strict"], 4)
                r[f"{t[5:]}_recall_tuned"] = round(ev.metrics(pt, d["gold"])["recall_valid"], 4)
        trow.append(r)
    with open(OUT / "round2_thresholds.csv", "w", newline="") as fh_:
        w = csv.DictWriter(fh_, list(trow[0])); w.writeheader(); w.writerows(trow)
    print("R20 validation-tuned thresholds: strict F1 natural -> tuned (SD / DD / Rust-Ruby)")
    for r in trow:
        print(f"  {r['model']:21s} t={r['threshold']:.4f} valF1 {r['val_f1']:.3f}  " +
              "  ".join(f"{r.get(t[5:] + '_f1_natural', float('nan')):.3f}->{r.get(t[5:] + '_f1_tuned', float('nan')):.3f}" for t in tests))
    tc = []
    for a, b in [("kd-pj-phi", "sft-r-pj-phi"), ("kd-pj-qwen-ao", "sft-r-pj-qwen-ao"), ("kd-pj-qwen-lf-ao", "sft-r-pj-qwen-ao"),
                 ("kd-pj-qwen-q32-ao", "sft-r-pj-qwen-q32-ao")]:
        for t in tests:
            da, db = load(t, a), load(t, b)
            pa = {i: int(da["score"][i] >= thr[a]) for i in da["gold"]}; pb = {i: int(db["score"][i] >= thr[b]) for i in db["gold"]}
            r = ev.boot_diff({"pred": pa, "gold": da["gold"], "cluster": da["cluster"]},
                             {"pred": pb, "gold": db["gold"], "cluster": db["cluster"]}, None, rng)
            tc.append({"a": a, "b": b, "test": t, "f1_a": round(r["f1_a"], 4), "f1_b": round(r["f1_b"], 4),
                       "d_f1": round(r["d_f1"], 4), "lo": round(r["d_f1_lo"], 4), "hi": round(r["d_f1_hi"], 4)})
    with open(OUT / "round2_threshold_contrasts.csv", "w", newline="") as fh_:
        w = csv.DictWriter(fh_, list(tc[0])); w.writeheader(); w.writerows(tc)
    print("R20 KD - label-only at tuned thresholds")
    for r in tc:
        print(f"  {r['a']:21s} - {r['b']:21s} {r['test'][5:]:22s} {r['f1_a']:.3f} vs {r['f1_b']:.3f}  d {r['d_f1']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")

    # ---------------- R21
    xr = []
    for t in tests:
        q = load(t, "qwen3-4b")
        if not q:
            continue
        mt = ev.metrics(q["pred"], q["gold"])
        xr.append({"test": t, "f1_strict": round(mt["f1_strict"], 4), "coverage": round(mt["coverage"], 4),
                   "precision": round(mt["precision_valid"], 4), "recall": round(mt["recall_valid"], 4),
                   "fpr": round(mt["fpr_strict"], 4), "capped": q["capped"]})
        for b in ("base-qwen", "sft-r-pj-qwen-ao", "kd-pj-qwen-ao"):
            db = load(t, b)
            r = ev.boot_diff({"pred": q["pred"], "gold": q["gold"], "cluster": q["cluster"]},
                             {"pred": db["pred"], "gold": db["gold"], "cluster": db["cluster"]}, None, rng)
            xr[-1][f"d_vs_{b}"] = f"{r['d_f1']:+.3f} [{r['d_f1_lo']:+.3f}, {r['d_f1_hi']:+.3f}]"
    with open(OUT / "round2_qwen3_4b.csv", "w", newline="") as fh_:
        w = csv.DictWriter(fh_, list(xr[0])); w.writeheader(); w.writerows(xr)
    print("R21 Qwen3-4B (thinking), lenient parse after </think>")
    for r in xr:
        print(f"  {r['test'][5:]:22s} F1 {r['f1_strict']:.3f} cov {r['coverage']:.3f} P {r['precision']:.3f} R {r['recall']:.3f} FPR {r['fpr']:.3f} capped {r['capped']} | "
              f"vs base {r['d_vs_base-qwen']} | vs SFT-r {r['d_vs_sft-r-pj-qwen-ao']} | vs KD {r['d_vs_kd-pj-qwen-ao']}")


if __name__ == "__main__":
    main()
