"""
R2: what happens to the KD-pj answers that run into the generation limit.

For every KD-pj run (paper and training prompt) in vllm_runs/, writes eval/kd_capped.csv with
  capped           answers that stopped at the token limit (finish_reason == "length")
  looping          capped answers whose final 600 characters start with a 200-character passage
                   that already appeared earlier in the answer (a repetition loop)
  len_invalid      answers without an explicit Yes/No for the lenient parser, and how many are capped
  disagree         pairs where force and gen_lenient both give a label but differ, and how many are capped
  acc_force_*      forced-conclusion accuracy on capped and on uncapped answers
  pos_share_*      share of clone pairs among capped and uncapped answers (do clones loop more?)
Counts only; no bootstrap.
"""
import csv, glob, json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from vllm_inference import parse_yes_no  # noqa: E402

RUNS, OUT = HERE / "vllm_runs", HERE / "eval"
YN = {"yes": 1, "no": 0, None: None}


def looping(text, tail=600, chunk=200):
    if len(text) < tail + chunk:
        return False
    piece = text[-tail:][:chunk]
    return text.find(piece) < len(text) - tail


def share(num, den):
    return round(num / den, 4) if den else ""


def main():
    rows = []
    for f in sorted(glob.glob(str(RUNS / "test_*__kd-pj-*__*.jsonl"))):
        name = pathlib.Path(f).stem
        test, model = name.split("__")[:2]
        prompt = "train" if name.endswith("__trainprompt") else "paper"
        n = cap = loop = inval = inval_cap = dis = dis_cap = 0
        acc = {True: [0, 0], False: [0, 0]}   # capped -> [correct force, n]
        pos = {True: 0, False: 0}
        for line in open(f):
            d = json.loads(line)
            n += 1
            y = int(d["label"])
            raw = d["gen"]["raw_output"]
            c = d["gen"].get("finish_reason") == "length"
            lp, fp = YN[parse_yes_no(raw)], YN[d["force"]["pred"]]
            cap += c
            loop += c and looping(raw)
            if lp is None:
                inval += 1
                inval_cap += c
            elif fp is not None and lp != fp:
                dis += 1
                dis_cap += c
            acc[c][0] += int(fp == y)
            acc[c][1] += 1
            pos[c] += y
        rows.append({"test": test, "model": model, "prompt": prompt, "N": n,
                     "capped": cap, "capped_share": share(cap, n),
                     "looping": loop, "looping_share_of_capped": share(loop, cap),
                     "len_invalid": inval, "len_invalid_capped": inval_cap,
                     "len_invalid_capped_share": share(inval_cap, inval),
                     "disagree": dis, "disagree_capped": dis_cap,
                     "acc_force_capped": share(*acc[True]), "acc_force_uncapped": share(*acc[False]),
                     "pos_share_capped": share(pos[True], acc[True][1]),
                     "pos_share_uncapped": share(pos[False], acc[False][1])})
    OUT.mkdir(exist_ok=True)
    with open(OUT / "kd_capped.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} runs -> {OUT / 'kd_capped.csv'}")


if __name__ == "__main__":
    main()
