"""
A1 and A2b. Scoring only, with the paper's own
functions and settings; existing eval/*.csv files are not touched. These files regenerate Table S16, the
label-first table in the main text (tab:lf_tuned_seeds) and Table S17 of the paper.

A1  Label-first KD for Qwen (KD-lf, answer-only loss) against SFT-r-AO at training seeds 42, 43 and 44 on the
    three CodeNet test files. Loading, natural rules and threshold tuning are those of audit/round2.py (R20):
      natural F1   KD-lf: gen_first ("Answer: Yes/No" at the start of the generation); SFT-r-AO: gen_lenient
      tuned        score = direct (after "Answer:" for KD-lf); the threshold that maximises F1 on the 594
                   validation rows, chosen separately for each model and seed, applied unchanged to each file
      differences  KD-lf - SFT-r-AO: paired strict F1 at the tuned thresholds (evaluate.boot_diff, cluster
                   bootstrap by problem, rng 42) and PR-AUC of the direct score (pr_auc, 2,000 weighted cluster
                   resamples, rng 7)
      eval/a1_lf_seeds.csv        one row per test file and seed
      eval/a1_lf_seed_means.csv   means over the three seeds (the main-text table)
    Check: the seed-42 thresholds and tuned F1 must equal eval/round2_thresholds.csv; the seed-42 intervals can
    differ slightly from eval/round2_threshold_contrasts.csv because the bootstrap draws are consumed in a
    different order.
A2b Output-only frequency penalty 0.1 for the seed-42 trace-first models (KD-pj Phi-3, KD-pj-AO Qwen),
    4,096-token limit, greedy, paper prompt, forced conclusion (vllm_runs_fp010/), against the same models
    without a penalty (vllm_runs/) and against SFT-r of the same student in its natural format. Same functions
    as audit/a2_a3.py (A2).
      eval/a2b_fp010_runs.csv       per run: capped share, looping share, median tokens, strict F1, PR-AUC
      eval/a2b_fp010_contrasts.csv  paired differences: penalty - no penalty, penalty - SFT-r
"""
import csv, json, pathlib, statistics as st, sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "audit"))
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402
import pr_auc as pa  # noqa: E402
import round2 as r2  # noqa: E402
import a2_a3 as a2  # noqa: E402

RUNS, FP, OUT = HERE / "vllm_runs", HERE / "vllm_runs_fp010", HERE / "eval"
TESTS = ["test_same_Java_Python", "test_different_Java_Python", "test_different_Rust_Ruby"]
SEEDS = [("42", ""), ("43", "-s43"), ("44", "-s44")]
LF, SFT = "kd-pj-qwen-lf-ao", "sft-r-pj-qwen-ao"
r4 = lambda x: round(float(x), 4)


def tune(model):
    """Threshold on the direct score that maximises F1 on the validation rows (as in round2.py, R20)."""
    v = r2.load("val_Java_Python", model)
    assert v and v["n"] == 594, (model, v and v["n"])
    ids = list(v["gold"]); s = np.array([v["score"][i] for i in ids]); y = np.array([v["gold"][i] for i in ids])
    best = (-1, 0.5)
    for t in np.unique(s):
        p = s >= t; tp = (p & (y == 1)).sum(); f1 = 2 * tp / max(1, p.sum() + y.sum())
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1], float(best[0])


def tuned(d, t):
    pred = {i: int(d["score"][i] >= t) for i in d["gold"]}
    m = ev.metrics(pred, d["gold"])
    acc = np.mean([pred[i] == d["gold"][i] for i in d["gold"]])
    return pred, {"f1": m["f1_strict"], "recall": m["recall_valid"], "fpr": m["fpr_strict"], "accuracy": float(acc)}


def a1():
    rng = np.random.default_rng(42)
    for _, suf in SEEDS:  # the seed-43/44 runs use the natural formats of the seed-42 models
        r2.NAT[LF + suf], r2.NAT[SFT + suf] = r2.NAT[LF], r2.NAT[SFT]
    thr = {m + suf: tune(m + suf) for _, suf in SEEDS for m in (LF, SFT)}
    rows = []
    for test in TESTS:
        W = None
        for seed, suf in SEEDS:
            da, db = r2.load(test, LF + suf), r2.load(test, SFT + suf)
            assert da and db and da["n"] == db["n"] == 1000, (test, seed)
            (ta, va), (tb, vb) = thr[LF + suf], thr[SFT + suf]
            pa_, ma = tuned(da, ta); pb, mb = tuned(db, tb)
            d = ev.boot_diff({"pred": pa_, "gold": da["gold"], "cluster": da["cluster"]},
                             {"pred": pb, "gold": db["gold"], "cluster": db["cluster"]}, None, rng)
            qa, qb = pa.load(r2.path(test, LF + suf))[1], pa.load(r2.path(test, SFT + suf))[1]
            if W is None:
                W = pa.weights(qb["cluster"], np.random.default_rng(7))
            apa, _ = pa.ap_auc(qa["scores"]["direct"], qa["gold"], W)
            apb, _ = pa.ap_auc(qb["scores"]["direct"], qb["gold"], W)
            dd = apa - apb
            lo, hi = pa.ci(dd[1:])
            row = {"test": test, "seed": seed,
                   "f1_natural_lf": r4(ev.metrics(da["pred"], da["gold"])["f1_strict"]),
                   "f1_natural_sft": r4(ev.metrics(db["pred"], db["gold"])["f1_strict"]),
                   "threshold_lf": round(ta, 6), "threshold_sft": round(tb, 6), "val_f1_lf": r4(va), "val_f1_sft": r4(vb)}
            for k in ("f1", "recall", "fpr", "accuracy"):
                row[f"{k}_tuned_lf"], row[f"{k}_tuned_sft"] = r4(ma[k]), r4(mb[k])
            row.update({"d_f1_tuned": r4(d["d_f1"]), "d_f1_lo": r4(d["d_f1_lo"]), "d_f1_hi": r4(d["d_f1_hi"]),
                        "n_clusters": d["n_clusters"], "pr_auc_lf": r4(apa[0]), "pr_auc_sft": r4(apb[0]),
                        "d_pr_auc": r4(dd[0]), "d_pr_auc_lo": r4(lo), "d_pr_auc_hi": r4(hi)})
            rows.append(row)
    means = []
    for test in TESTS:
        sub = [r for r in rows if r["test"] == test]
        m = {"test": test, "n_seeds": len(sub)}
        for k in ("f1_natural", "f1_tuned", "recall_tuned", "fpr_tuned", "accuracy_tuned", "pr_auc"):
            for who in ("lf", "sft"):
                key = f"{k}_{who}" if k != "pr_auc" else f"pr_auc_{who}"
                m[key] = r4(st.mean(r[key] for r in sub))
        means.append(m)
    a2.write("a1_lf_seeds.csv", rows)
    a2.write("a1_lf_seed_means.csv", means)
    return rows, means


def a2b():
    rng = np.random.default_rng(42)
    runs, cons = [], []
    for test in TESTS:
        sft_qwen = a2.both(RUNS / f"{test}__{SFT}__direct-force-gen__trainprompt.jsonl")
        W = pa.weights(sft_qwen[1]["cluster"], np.random.default_rng(7))
        for student, kd, sft in [("Phi-3", "kd-pj-phi", "sft-r-pj-phi"), ("Qwen", "kd-pj-qwen-ao", SFT)]:
            files = {"no penalty": RUNS / f"{test}__{kd}__direct-force-gen.jsonl",
                     "frequency penalty 0.1": FP / f"{test}__{kd}-fix__direct-force-gen.jsonl"}
            for k, f in files.items():
                m = json.load(open(str(f)[:-6] + ".meta.json"))
                assert m["max_new_tokens"] == 4096 and m["model"] == f"{kd}-fix", f
                assert m.get("frequency_penalty", 0.0) == (0.1 if k != "no penalty" else 0.0), (f, m.get("frequency_penalty"))
                assert m.get("repetition_penalty", 1.0) == 1.0, f
            r = {k: a2.both(f) for k, f in files.items()}
            rs = a2.both(RUNS / f"{test}__{sft}__direct-force-gen__trainprompt.jsonl")
            for k, f in files.items():
                e, p = r[k]
                ap, _ = pa.ap_auc(p["scores"]["force"], p["gold"], W[:1])
                mt = {rule: ev.metrics(e["preds"][rule], e["gold"]) for rule in ("gen_lenient", "force")}
                runs.append({"test": test, "student": student, "model": f"KD-pj {student} s42", "decoding": k, **a2.gen_stats(f),
                             "cov_lenient": r4(mt["gen_lenient"]["coverage"]), "f1_lenient": r4(mt["gen_lenient"]["f1_strict"]),
                             "f1_force": r4(mt["force"]["f1_strict"]), "precision_force": r4(mt["force"]["precision_valid"]),
                             "recall_force": r4(mt["force"]["recall_valid"]), "fpr_force": r4(mt["force"]["fpr_strict"]),
                             "pr_auc_force": r4(ap[0])})
            F = (f"KD-pj {student} frequency penalty 0.1", "force", "force")
            cons.append({"test": test, "student": student, "family": "penalty - no penalty (same KD-pj model)",
                         **a2.contrast(rng, W, F, r["frequency penalty 0.1"], (f"KD-pj {student} no penalty", "force", "force"), r["no penalty"])})
            cons.append({"test": test, "student": student, "family": "KD-pj with penalty - SFT-r",
                         **a2.contrast(rng, W, F, r["frequency penalty 0.1"], (f"SFT-r {student}", "gen_lenient", "direct"), rs)})
    a2.write("a2b_fp010_runs.csv", runs)
    a2.write("a2b_fp010_contrasts.csv", cons)
    return runs, cons


def main():
    rows, means = a1()
    print("A1 label-first (KD-lf / SFT-r-AO), thresholds tuned on validation, per seed")
    for r in rows:
        print(f"  {r['test'][5:]:22s} s{r['seed']} nat {r['f1_natural_lf']:.3f}/{r['f1_natural_sft']:.3f}  tuned {r['f1_tuned_lf']:.3f}/{r['f1_tuned_sft']:.3f}  "
              f"R {r['recall_tuned_lf']:.3f}/{r['recall_tuned_sft']:.3f}  FPR {r['fpr_tuned_lf']:.3f}/{r['fpr_tuned_sft']:.3f}  "
              f"acc {r['accuracy_tuned_lf']:.3f}/{r['accuracy_tuned_sft']:.3f}  dF1 {r['d_f1_tuned']:+.3f} [{r['d_f1_lo']:+.3f}, {r['d_f1_hi']:+.3f}]  "
              f"dPR-AUC {r['d_pr_auc']:+.3f} [{r['d_pr_auc_lo']:+.3f}, {r['d_pr_auc_hi']:+.3f}]  thr {r['threshold_lf']}/{r['threshold_sft']}")
    print("A1 means over seeds")
    for m in means:
        print(f"  {m['test'][5:]:22s} F1 {m['f1_tuned_lf']:.3f}/{m['f1_tuned_sft']:.3f}  R {m['recall_tuned_lf']:.3f}/{m['recall_tuned_sft']:.3f}  "
              f"FPR {m['fpr_tuned_lf']:.3f}/{m['fpr_tuned_sft']:.3f}  acc {m['accuracy_tuned_lf']:.3f}/{m['accuracy_tuned_sft']:.3f}")
    runs, cons = a2b()
    print("A2b runs")
    for r in runs:
        print(f"  {r['test'][5:]:22s} {r['model']:16s} {r['decoding']:22s} capped {r['capped_share']:<6} loop {r['looping_share']:<6} "
              f"medtok {r['gen_tokens_median']:<6} F1 force {r['f1_force']:<6} R {r['recall_force']:<6} PR-AUC {r['pr_auc_force']}")
    print("A2b contrasts")
    for c in cons:
        print(f"  {c['test'][5:]:22s} {c['student']:5s} {c['family']:40s} dF1 {c['d_f1']:+.3f} [{c['d_f1_lo']:+.3f}, {c['d_f1_hi']:+.3f}]  "
              f"dPR-AUC {c['d_pr_auc']:+.3f} [{c['d_pr_auc_lo']:+.3f}, {c['d_pr_auc_hi']:+.3f}]")


if __name__ == "__main__":
    main()
