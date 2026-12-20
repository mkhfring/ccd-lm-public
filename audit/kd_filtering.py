"""
R14: teacher filtering of the Java-Python KD data,
by stage and by gold label. Counts only; no teacher text is printed.

Stages (each a set of PJ seed indices; python_java_clones.jsonl and the all-pairs seeds share the
index space, see a1_kd_counts.txt):
  seeds          the 10,000 Java-Python seeds
  requested      indices listed in results/python_java_request_ids.txt
  answered       an answer text in python_java_results_deepseek{,_main,_async_bak}.jsonl
  reasoning      a reasoning trace in python_java_results_deepseek_reasoning{,_main,_async}.jsonl
  parsed         the answer text gives a Yes/No (vllm_inference.parse_yes_no)
  teacher_ok     parsed and equal to the gold label
  correct_index  listed in python_java_deepseek_correct_index.txt
  missing_index  listed in python_java_deepseek_missing_index.txt
  kd_all_pj      Java-Python rows of the all-pairs KD file (the 6,603 "retained" pairs)
  kd_v2          unique indices of the 5,939-row training file
Writes eval/kd_filtering.csv (stage x label) and eval/kd_filtering_gaps.csv (where the
kd_all_pj pairs that are not in kd_v2 stand, and the status of the kd_v2 rows).
"""
import collections, csv, json, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from vllm_inference import parse_yes_no  # noqa: E402

R = HERE / "results"
EXT = {"py": "Python", "java": "Java", "rs": "Rust", "rb": "Ruby"}


def ids_txt(path):
    return {m for line in open(path) for m in re.findall(r"\d+", line)[:1]}


def jsonl(paths, field):
    out = {}
    for p in paths:
        if not (R / p).exists():
            continue
        for line in open(R / p):
            d = json.loads(line)
            i = str(d["idx"])
            if i not in out and d.get(field):
                out[i] = d[field]
    return out


def pair(d):
    return "-".join(sorted(EXT.get(d[k].rsplit(".", 1)[-1], "?") for k in ("first_code_file_name", "second_code_file_name")))


def main():
    seeds = {str(d["index"]): int(d["label"]) for d in map(json.loads, open(HERE / "python_java_clones.jsonl"))}
    seeds_all = {str(d["index"]): d for d in map(json.loads, open(HERE / "extended-experiments/train-test-data/train_data_clones.jsonl"))}
    text = jsonl(["python_java_results_deepseek_main.jsonl", "python_java_results_deepseek.jsonl",
                  "python_java_results_deepseek_async_bak.jsonl"], "text")
    reas = jsonl(["python_java_results_deepseek_reasoning_main.jsonl", "python_java_results_deepseek_reasoning.jsonl",
                  "python_java_results_deepseek_reasoning_async.jsonl"], "reasoning")
    concl = {i: parse_yes_no(t) for i, t in text.items()}
    kd_all = [str(json.loads(l)["idx"]) for l in open(HERE / "extended-experiments/train-test-data/new_finetuning_data_v2_old_reconstructed.jsonl")]
    kd_all_pj = {i for i in kd_all if i in seeds_all and pair(seeds_all[i]) == "Java-Python"}
    kd_v2_rows = [json.loads(l) for l in open(R / "finetuning_data_add_full_response_v2.jsonl")]
    kd_v2 = {str(d["idx"]) for d in kd_v2_rows}
    yn = {"yes": 1, "no": 0}
    stages = {
        "seeds": set(seeds),
        "requested": ids_txt(R / "python_java_request_ids.txt") & set(seeds),
        "answered": set(text) & set(seeds),
        "reasoning": set(reas) & set(seeds),
        "answered_and_reasoning": set(text) & set(reas) & set(seeds),
        "parsed": {i for i, c in concl.items() if c is not None} & set(seeds),
        "teacher_ok": {i for i, c in concl.items() if c is not None and yn[c] == seeds.get(i)} & set(seeds),
        "correct_index": ids_txt(R / "python_java_deepseek_correct_index.txt") & set(seeds),
        "missing_index": ids_txt(R / "python_java_deepseek_missing_index.txt") & set(seeds),
        "kd_all_pj": kd_all_pj & set(seeds),
        "kd_v2": kd_v2 & set(seeds),
    }
    rows = []
    for name, s in stages.items():
        n1 = sum(seeds[i] for i in s)
        rows.append({"stage": name, "total": len(s), "clones": n1, "non_clones": len(s) - n1,
                     "share_of_seeds": round(len(s) / len(seeds), 4)})
        print(f"{name:24s} {len(s):6d}  clones {n1:5d}  non-clones {len(s) - n1:5d}")
    out = HERE / "eval"
    with open(out / "kd_filtering.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)

    def status(i):
        c = concl.get(i)
        return ("answered" if i in text else "no_answer", "reasoning" if i in reas else "no_reasoning",
                "parsed" if c is not None else "unparsed",
                ("teacher_ok" if c is not None and yn[c] == seeds[i] else "teacher_wrong") if c is not None else "-",
                "in_correct_index" if i in stages["correct_index"] else "not_in_correct_index",
                "clone" if seeds[i] else "non_clone")
    gaps = collections.Counter(("kd_all_pj_not_in_v2",) + status(i) for i in kd_all_pj - kd_v2 if i in seeds)
    gaps.update(("kd_v2",) + status(i) for i in kd_v2 if i in seeds)
    gaps.update(("teacher_ok_not_in_v2",) + status(i) for i in stages["teacher_ok"] - kd_v2)
    grows = [{"group": k[0], "answer": k[1], "reasoning": k[2], "parse": k[3], "teacher": k[4],
              "correct_index": k[5], "label": k[6], "n": n} for k, n in sorted(gaps.items())]
    with open(out / "kd_filtering_gaps.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(grows[0])); w.writeheader(); w.writerows(grows)
    for g in grows:
        print(g)


if __name__ == "__main__":
    main()
