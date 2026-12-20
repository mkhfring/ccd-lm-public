"""
A2 and A3. Scoring only, with the paper's own functions
(evaluate.load / metrics / boot_diff, pr_auc.load / ap_auc / weights / ci, kd_capped.looping), the same
natural formats and the same bootstrap settings (F1: 10,000 cluster resamples, rng 42; PR-AUC: 2,000
weighted cluster resamples, rng 7). Existing eval/*.csv files are not touched.

A2  Decoding control. Seed-42 trace-first models (KD-pj Phi-3, KD-pj-AO Qwen), 4,096-token limit,
    greedy, repetition penalty 1.1 (vllm_runs_rp110/) against the same models without penalty
    (vllm_runs/, same limit) and against SFT-r of the same student (training prompt; F1 from
    gen_lenient, PR-AUC from direct).
      eval/a2_rp110_runs.csv       per run: capped share, looping share, median tokens, parser coverage,
                                   strict F1 (paper parser, lenient parser, forced conclusion), PR-AUC
      eval/a2_rp110_contrasts.csv  paired differences: penalty - SFT-r, penalty - no penalty
A3  XLCoST Java-Python at seeds 42-44, primary Qwen pair: KD-pj-AO (paper prompt, force) against SFT-r-AO
    (training prompt, gen_lenient for F1, direct for PR-AUC), as in audit/xlcost.py.
      eval/a3_xlcost_seeds.csv           per model and seed, plus mean and SD over seeds
      eval/a3_xlcost_seed_contrasts.csv  KD-pj-AO - SFT-r-AO, seed by seed
Seed 42 is recomputed as a check: point estimates must equal eval/xlcost_contrasts.csv and
eval/seed_contrasts.csv (intervals can differ slightly because the bootstrap draws are consumed in a
different order).
"""
import csv, json, pathlib, statistics as st, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import pr_auc as pa  # noqa: E402
from kd_capped import looping  # noqa: E402

RUNS, RP, OUT = HERE / "vllm_runs", HERE / "vllm_runs_rp110", HERE / "eval"
TESTS = ["test_same_Java_Python", "test_different_Java_Python", "test_different_Rust_Ruby"]
r4 = lambda x: round(float(x), 4)


def gen_stats(path):
    n = cap = loop = 0
    toks = []
    for line in open(path):
        g = json.loads(line)["gen"]
        n += 1
        c = g.get("finish_reason") == "length"
        cap += c
        loop += c and looping(g["raw_output"])
        toks.append(g.get("n_new_tokens", 0))
    return {"capped_share": r4(cap / n), "looping_share": r4(loop / n), "looping_share_of_capped": r4(loop / cap) if cap else "",
            "gen_tokens_median": float(np.median(toks))}


def both(path):
    return ev.load(str(path))[1], pa.load(str(path))[1]


def contrast(rng, W, a, ra, b, rb):
    """a, b = (label, F1 rule, score); ra, rb = (evaluate run, pr_auc run)."""
    (ea, pa_), (eb, pb) = ra, rb
    d = ev.boot_diff({"pred": ea["preds"][a[1]], "gold": ea["gold"], "cluster": ea["cluster"]},
                     {"pred": eb["preds"][b[1]], "gold": eb["gold"], "cluster": eb["cluster"]}, None, rng)
    apa, _ = pa.ap_auc(pa_["scores"][a[2]], pa_["gold"], W)
    apb, _ = pa.ap_auc(pb["scores"][b[2]], pb["gold"], W)
    dd = apa - apb
    lo, hi = pa.ci(dd[1:])
    return {"a": f"{a[0]} ({a[1]})", "b": f"{b[0]} ({b[1]})", "f1_a": r4(d["f1_a"]), "f1_b": r4(d["f1_b"]),
            "d_f1": r4(d["d_f1"]), "d_f1_lo": r4(d["d_f1_lo"]), "d_f1_hi": r4(d["d_f1_hi"]),
            "mcnemar_p": r4(d["mcnemar_p"]), "n_clusters": d["n_clusters"],
            "pr_auc_a": r4(apa[0]), "pr_auc_b": r4(apb[0]), "d_pr_auc": r4(dd[0]), "d_pr_auc_lo": r4(lo), "d_pr_auc_hi": r4(hi)}


def write(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]), restval=""); w.writeheader(); w.writerows(rows)


def a2():
    rng = np.random.default_rng(42)
    runs, cons = [], []
    for test in TESTS:
        sft_qwen = both(RUNS / f"{test}__sft-r-pj-qwen-ao__direct-force-gen__trainprompt.jsonl")
        W = pa.weights(sft_qwen[1]["cluster"], np.random.default_rng(7))
        for student, kd, sft in [("Phi-3", "kd-pj-phi", "sft-r-pj-phi"), ("Qwen", "kd-pj-qwen-ao", "sft-r-pj-qwen-ao")]:
            files = {"no penalty": RUNS / f"{test}__{kd}__direct-force-gen.jsonl",
                     "penalty 1.1": RP / f"{test}__{kd}-fix__direct-force-gen.jsonl"}
            for f in files.values():
                m = json.load(open(str(f)[:-6] + ".meta.json"))
                assert m["max_new_tokens"] == 4096 and m["model"] == f"{kd}-fix", f
            r = {k: both(f) for k, f in files.items()}
            rs = both(RUNS / f"{test}__{sft}__direct-force-gen__trainprompt.jsonl")
            for k, f in files.items():
                e, p = r[k]
                ap, _ = pa.ap_auc(p["scores"]["force"], p["gold"], W[:1])
                mt = {rule: ev.metrics(e["preds"][rule], e["gold"]) for rule in ("gen_paper", "gen_lenient", "force")}
                runs.append({"test": test, "student": student, "model": f"KD-pj {student} s42", "decoding": k, **gen_stats(f),
                             "cov_paper_parser": r4(mt["gen_paper"]["coverage"]), "cov_lenient": r4(mt["gen_lenient"]["coverage"]),
                             "f1_paper_parser": r4(mt["gen_paper"]["f1_strict"]), "f1_lenient": r4(mt["gen_lenient"]["f1_strict"]),
                             "f1_force": r4(mt["force"]["f1_strict"]), "precision_force": r4(mt["force"]["precision_valid"]),
                             "recall_force": r4(mt["force"]["recall_valid"]), "fpr_force": r4(mt["force"]["fpr_strict"]),
                             "pr_auc": r4(ap[0]), "pr_auc_score": "force"})
            es, ps = rs
            mts = ev.metrics(es["preds"]["gen_lenient"], es["gold"])
            aps, _ = pa.ap_auc(ps["scores"]["direct"], ps["gold"], W[:1])
            runs.append({"test": test, "student": student, "model": f"SFT-r {student} s42", "decoding": "no penalty", **gen_stats(
                RUNS / f"{test}__{sft}__direct-force-gen__trainprompt.jsonl"), "cov_lenient": r4(mts["coverage"]),
                "f1_lenient": r4(mts["f1_strict"]), "pr_auc": r4(aps[0]), "pr_auc_score": "direct"})
            S = (f"SFT-r {student}", "gen_lenient", "direct")
            for kd_dec, rule in [("penalty 1.1", "force"), ("penalty 1.1", "gen_lenient"), ("no penalty", "force")]:
                cons.append({"test": test, "student": student, "family": "KD-pj - SFT-r",
                             **contrast(rng, W, (f"KD-pj {student} {kd_dec}", rule, "force"), r[kd_dec], S, rs)})
            for rule in ("force", "gen_lenient"):
                cons.append({"test": test, "student": student, "family": "penalty - no penalty (same KD-pj model)",
                             **contrast(rng, W, (f"KD-pj {student} penalty 1.1", rule, "force"), r["penalty 1.1"],
                                        (f"KD-pj {student} no penalty", rule, "force"), r["no penalty"])})
    write("a2_rp110_runs.csv", runs)
    write("a2_rp110_contrasts.csv", cons)
    return runs, cons


def a3():
    rng = np.random.default_rng(42)
    T = "test_xlcost_Java_Python"
    rows, cons = [], []
    W = None
    vals = {"KD-pj-AO Qwen": [], "SFT-r-AO Qwen": []}
    for s, suf in [("s42", ""), ("s43", "-s43"), ("s44", "-s44")]:
        fk = RUNS / f"{T}__kd-pj-qwen-ao{suf}__direct-force-gen.jsonl"
        fs = RUNS / f"{T}__sft-r-pj-qwen-ao{suf}__direct-force-gen__trainprompt.jsonl"
        rk, rs = both(fk), both(fs)
        if W is None:
            W = pa.weights(rk[1]["cluster"], np.random.default_rng(7))
        for fam, (e, p), f, rule, score in [("KD-pj-AO Qwen", rk, fk, "force", "force"), ("SFT-r-AO Qwen", rs, fs, "gen_lenient", "direct")]:
            mt = ev.metrics(e["preds"][rule], e["gold"])
            ap, _ = pa.ap_auc(p["scores"][score], p["gold"], W[:1])
            vals[fam].append((mt["f1_strict"], float(ap[0])))
            rows.append({"family": fam, "seed": s, "rule": rule, "N": mt["N"], "coverage": r4(mt["coverage"]),
                         "precision": r4(mt["precision_valid"]), "recall": r4(mt["recall_valid"]),
                         "f1_strict": r4(mt["f1_strict"]), "fpr": r4(mt["fpr_strict"]), "pr_auc": r4(ap[0]), **gen_stats(f)})
        cons.append({"seed": s, **contrast(rng, W, ("KD-pj-AO Qwen " + s, "force", "force"), rk,
                                           ("SFT-r-AO Qwen " + s, "gen_lenient", "direct"), rs)})
    for fam, v in vals.items():
        rows.append({"family": fam, "seed": "mean±sd (n=3)", "f1_strict": f"{st.mean(x[0] for x in v):.4f}±{st.stdev(x[0] for x in v):.4f}",
                     "pr_auc": f"{st.mean(x[1] for x in v):.4f}±{st.stdev(x[1] for x in v):.4f}"})
    write("a3_xlcost_seeds.csv", rows)
    write("a3_xlcost_seed_contrasts.csv", cons)
    return rows, cons


def main():
    runs, c2 = a2()
    print("A2 runs")
    for r in runs:
        print(f"  {r['test'][5:]:22s} {r['model']:16s} {r['decoding']:11s} capped {r['capped_share']:<6} loop {r['looping_share']:<6} "
              f"medtok {r['gen_tokens_median']:<6} cov_len {r.get('cov_lenient','')!s:<6} F1 len {r.get('f1_lenient','')!s:<6} "
              f"F1 force {r.get('f1_force','')!s:<6} PR-AUC {r['pr_auc']} ({r['pr_auc_score']})")
    print("A2 contrasts")
    for c in c2:
        print(f"  {c['test'][5:]:22s} {c['a']:36s} - {c['b']:36s} dF1 {c['d_f1']:+.3f} [{c['d_f1_lo']:+.3f}, {c['d_f1_hi']:+.3f}] "
              f"dPR-AUC {c['d_pr_auc']:+.3f} [{c['d_pr_auc_lo']:+.3f}, {c['d_pr_auc_hi']:+.3f}]")
    rows, c3 = a3()
    print("A3 XLCoST")
    for r in rows:
        print(f"  {r['family']:14s} {r['seed']:14s} F1 {r['f1_strict']} P {r.get('precision','')} R {r.get('recall','')} "
              f"FPR {r.get('fpr','')} PR-AUC {r['pr_auc']} capped {r.get('capped_share','')} medtok {r.get('gen_tokens_median','')}")
    for c in c3:
        print(f"  {c['seed']} dF1 {c['d_f1']:+.3f} [{c['d_f1_lo']:+.3f}, {c['d_f1_hi']:+.3f}] McNemar p {c['mcnemar_p']} "
              f"dPR-AUC {c['d_pr_auc']:+.3f} [{c['d_pr_auc_lo']:+.3f}, {c['d_pr_auc_hi']:+.3f}] clusters {c['n_clusters']}")


if __name__ == "__main__":
    main()
