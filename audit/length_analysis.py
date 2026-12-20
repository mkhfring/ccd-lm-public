"""
E2 length-controlled analysis. Counts and metrics only.

Question: is the drop on Rust-Ruby DD a language effect or an input-length effect?

Length of a pair = prompt tokens of the base Qwen run with the paper prompt (same pairs for every model,
so one length per pair and test file).

Writes
  eval/length_buckets.csv  strict F1 and coverage per test file x model x length bucket
  eval/length_matched.csv  Rust-Ruby DD vs Java-Python DD, raw and length-matched, with a 95% interval
                           on the gap (independent cluster bootstrap per file, 10,000 resamples)

Matching: pooled deciles of length define 10 bins. Cells (bin x label) with fewer than MIN_CELL pairs in
either file are dropped from both files. In the kept cells, Java-Python pairs are reweighted so that their
(bin x label) distribution equals Rust-Ruby's. Weights are fixed before the bootstrap.
"""
import csv
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
from evaluate import load, per_item, RUNS, OUT  # noqa: E402

B = 10_000
MIN_CELL = 5
JP, RR = "test_different_Java_Python", "test_different_Rust_Ruby"
TESTS = ["test_same_Java_Python", JP, RR]
BUCKETS = [0, 400, 800, 1600, 3200, 10 ** 9]
# natural formats, as in evaluate.py
MODELS = [("base-phi", "paper", "force"), ("base-qwen", "paper", "force"),
          ("kd-pj-phi", "paper", "force"), ("kd-pj-qwen", "paper", "force"), ("kd-pj-qwen-ao", "paper", "force"),
          ("sft-r-pj-phi", "train", "gen_lenient"), ("sft-r-pj-qwen", "train", "gen_lenient"),
          ("sft-r-pj-qwen-ao", "train", "gen_lenient"), ("unixcoder-pj-ps", "-", "cls")]


def lengths(test):
    path = RUNS / f"{test}__base-qwen__direct-force-gen.jsonl"
    return {json.loads(l)["index"]: json.loads(l)["n_prompt_tokens"] for l in open(path)}


def run(test, model, style):
    suffix = "__trainprompt" if style == "train" else ""
    hits = sorted(RUNS.glob(f"{test}__{model}__*{suffix}.jsonl"))
    hits = [h for h in hits if h.stem.endswith("__trainprompt") == (style == "train")
            and h.stem.endswith("__gpprompt") == (style == "gp")]
    if len(hits) != 1:
        return None
    return load(str(hits[0]))[1]


def f1(tp, fp, fn):
    return 2 * tp / np.maximum(1e-9, 2 * tp + fp + fn)


def cluster_arrays(r, rule, ids, w):
    """Per-cluster weighted sums of strict tp, fp, fn (3 x K) for the given ids and item weights."""
    M = per_item(r["preds"][rule], r["gold"], ids)[:3] * w
    cl = [r["cluster"][i] for i in ids]
    uniq = {c: k for k, c in enumerate(sorted(set(cl)))}
    cidx = np.array([uniq[c] for c in cl])
    return np.stack([np.bincount(cidx, weights=row, minlength=len(uniq)) for row in M])


def boot_f1(C, rng):
    K = C.shape[1]
    W = rng.multinomial(K, np.full(K, 1.0 / K), size=B).astype(float)
    tp, fp, fn = (W @ C[k] for k in range(3))
    return f1(tp, fp, fn)


def main():
    rng = np.random.default_rng(42)
    L = {t: lengths(t) for t in TESTS}

    # 1. buckets
    rows = []
    for test in TESTS:
        for model, style, rule in MODELS:
            r = run(test, model, style)
            if r is None or rule not in r["preds"]:
                continue
            for lo, hi in zip(BUCKETS, BUCKETS[1:]):
                ids = [i for i in sorted(r["gold"]) if lo <= L[test][i] < hi]
                if not ids:
                    continue
                tp, fp, fn, cor = per_item(r["preds"][rule], r["gold"], ids).sum(axis=1)
                valid = sum(r["preds"][rule].get(i) is not None for i in ids)
                rows.append({"test": test, "model": model, "prompt": style, "rule": rule,
                             "bucket": f"{lo}-{hi if hi < 10 ** 9 else 'inf'}", "n": len(ids),
                             "n_pos": sum(r["gold"][i] for i in ids), "coverage": round(valid / len(ids), 4),
                             "f1_strict": round(float(f1(tp, fp, fn)), 4), "acc": round(float(cor / len(ids)), 4)})
    with open(OUT / "length_buckets.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)

    # 2. matching cells, shared by all models (same pairs in every run)
    gold = {t: run(t, "base-qwen", "paper")["gold"] for t in (JP, RR)}
    pooled = np.array(list(L[JP].values()) + list(L[RR].values()))
    edges = np.quantile(pooled, np.linspace(0, 1, 11)[1:-1])
    cell = {t: {i: (int(np.searchsorted(edges, L[t][i], side="right")), gold[t][i]) for i in gold[t]} for t in (JP, RR)}
    cnt = {t: {} for t in (JP, RR)}
    for t in (JP, RR):
        for c in cell[t].values():
            cnt[t][c] = cnt[t].get(c, 0) + 1
    keep = {c for c in cnt[RR] if cnt[RR][c] >= MIN_CELL and cnt[JP].get(c, 0) >= MIN_CELL}
    ids = {t: [i for i in sorted(gold[t]) if cell[t][i] in keep] for t in (JP, RR)}
    w_rr = np.ones(len(ids[RR]))
    w_jp = np.array([cnt[RR][cell[JP][i]] / cnt[JP][cell[JP][i]] for i in ids[JP]])
    share = {t: len(ids[t]) / len(gold[t]) for t in (JP, RR)}
    med = {t: float(np.median([L[t][i] for i in ids[t]])) for t in (JP, RR)}
    print(f"kept cells {len(keep)}/{len(cnt[RR])}; share kept JP {share[JP]:.3f} RR {share[RR]:.3f}; "
          f"median length kept JP {med[JP]:.0f} RR {med[RR]:.0f}")

    out = []
    for model, style, rule in MODELS:
        rj, rr = run(JP, model, style), run(RR, model, style)
        if rj is None or rr is None or rule not in rj["preds"] or rule not in rr["preds"]:
            continue
        raw = {}
        for t, r in ((JP, rj), (RR, rr)):
            a = sorted(r["gold"])
            tp, fp, fn = per_item(r["preds"][rule], r["gold"], a)[:3].sum(axis=1)
            raw[t] = float(f1(tp, fp, fn))
        Cj = cluster_arrays(rj, rule, ids[JP], w_jp)
        Cr = cluster_arrays(rr, rule, ids[RR], w_rr)
        mj, mr = float(f1(*Cj.sum(axis=1))), float(f1(*Cr.sum(axis=1)))
        gap = boot_f1(Cr, rng) - boot_f1(Cj, rng)
        out.append({"model": model, "prompt": style, "rule": rule,
                    "f1_jp_raw": round(raw[JP], 4), "f1_rr_raw": round(raw[RR], 4), "gap_raw": round(raw[RR] - raw[JP], 4),
                    "f1_jp_matched": round(mj, 4), "f1_rr_matched": round(mr, 4), "gap_matched": round(mr - mj, 4),
                    "gap_lo": round(float(np.percentile(gap, 2.5)), 4), "gap_hi": round(float(np.percentile(gap, 97.5)), 4),
                    "share_jp_kept": round(share[JP], 3), "share_rr_kept": round(share[RR], 3),
                    "median_len_jp_kept": med[JP], "median_len_rr_kept": med[RR]})
    with open(OUT / "length_matched.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
    for o in out:
        print(f"{o['model']:18s} raw gap {o['gap_raw']:+.3f}  matched gap {o['gap_matched']:+.3f} "
              f"[{o['gap_lo']:+.3f}, {o['gap_hi']:+.3f}]")
    print(f"bucket rows {len(rows)}, matched rows {len(out)} -> {OUT}")


if __name__ == "__main__":
    main()
