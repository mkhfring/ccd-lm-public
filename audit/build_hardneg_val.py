"""
R19 and R20: hard-negative test files and the validation file.

R19 hard negatives (pre-specified). Pools: the code of the SD and DD test files of a language pair
(Java-Python; Rust-Ruby), each snippet with its problem. Similarity: TF-IDF cosine over identifier
sub-tokens (camelCase/snake_case split, lower case, length >= 2) and numeric literals, with language
keywords and common built-ins removed; no evaluated model is involved. Every (code1, code2) pair from
different problems is a candidate; candidates are taken in order of similarity, each snippet at most
once, at most 50 pairs per problem pair, pairs already in a test file excluded, until 500 pairs.
Output hardneg_<pair>.jsonl (label 0), same fields as the test files plus "hn_sim".
The file names do not start with "test_", so evaluate.py and pr_auc.py do not read them.

R20 validation file. The 594 validation rows of the SFT-r split (datasets train_test_split, test_size
0.1, seed 42, the split every Qwen/Phi fine-tune uses), rebuilt from the seed code with gold labels:
val_Java_Python.jsonl. Prints counts only.
"""
import collections, json, math, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent.parent
FEEDS = HERE / "extended-experiments" / "test_file_feeds"
STOP = set("""abstract and as assert async await begin bool boolean break byte case catch char class const continue def
default defined del do double elif else elsif end ensure enum except extends false final finally float fn for from
func function global if impl implements import in include instanceof int integer is lambda let long loop main
match mod module mut new next nil none nonlocal not null of or package pass println print printf private protected
pub public puts raise redo ref require rescue retry return self short static str string struct super switch
synchronized then this throw throws trait true try type unless until usize isize u64 i64 u32 i32 f64 use var void
volatile when where while with yield system out in args scanner bufferedreader inputstreamreader stdin stdout input
read readline readlines split strip map list len range append gets chomp to_i to_s each times std io println
unwrap parse collect vec iter line lines next_line exception ioexception string_builder stringbuilder tostring
valueof parseint nextint nextline hasnext util java lang math max min abs sort sorted sum join format arrays""".split())


def tokens(code):
    out = []
    for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", code):
        if w.isdigit():
            out.append("#" + w)
            continue
        for p in re.split(r"_|(?<=[a-z0-9])(?=[A-Z])", w):
            p = p.lower()
            if len(p) >= 2 and p not in STOP:
                out.append(p)
    return out


def tfidf(docs):
    df = collections.Counter(t for d in docs for t in set(d))
    n = len(docs)
    vecs = []
    for d in docs:
        tf = collections.Counter(d)
        v = {t: (1 + math.log(c)) * math.log((1 + n) / (1 + df[t])) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: x / norm for t, x in v.items()})
    return vecs


def hardneg(pair, files):
    rows = [json.loads(l) for f in files for l in open(FEEDS / f"{f}.jsonl")]
    seen = {(r["code1"], r["code2"]) for r in rows}
    a, b = {}, {}
    for r in rows:
        pa, pb = (r["problem_number"].split("|") + [r["problem_number"]])[:2] if "|" in r["problem_number"] else (r["problem_number"],) * 2
        a.setdefault(r["code1"], (pa, r["first_code_file_name"]))
        b.setdefault(r["code2"], (pb, r["second_code_file_name"]))
    A, B = list(a), list(b)
    vec = tfidf([tokens(c) for c in A + B])
    va, vb = vec[: len(A)], vec[len(A):]
    inv = collections.defaultdict(list)
    for j, v in enumerate(vb):
        for t, x in v.items():
            inv[t].append((j, x))
    cand = []
    for i, v in enumerate(va):
        s = collections.defaultdict(float)
        for t, x in v.items():
            for j, y in inv[t]:
                s[j] += x * y
        for j, sim in s.items():
            if a[A[i]][0] != b[B[j]][0] and (A[i], B[j]) not in seen:
                cand.append((sim, i, j))
    cand.sort(reverse=True)
    used_a, used_b, per_pp, out = set(), set(), collections.Counter(), []
    for sim, i, j in cand:
        pp = (a[A[i]][0], b[B[j]][0])
        if i in used_a or j in used_b or per_pp[pp] >= 50:
            continue
        used_a.add(i); used_b.add(j); per_pp[pp] += 1
        out.append({"index": len(out), "label": 0, "code1": A[i], "code2": B[j], "problem_number": f"{pp[0]}|{pp[1]}",
                    "pair_type": pair, "first_code_file_name": a[A[i]][1], "second_code_file_name": b[B[j]][1],
                    "hn_sim": round(sim, 4)})
        if len(out) == 500:
            break
    with open(FEEDS / f"hardneg_{pair.replace('-', '_')}.jsonl", "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    sims = [r["hn_sim"] for r in out]
    # similarity of the original negatives, for comparison
    orig = [r for r in rows if str(r["label"]) == "0"]
    ov = tfidf([tokens(c) for r in orig for c in (r["code1"], r["code2"])])
    osim = sorted(sum(x * ov[2 * k + 1].get(t, 0.0) for t, x in ov[2 * k].items()) for k in range(len(orig)))
    print(f"{pair}: pool {len(A)} x {len(B)} snippets, {len({p for p, _ in a.values()} | {p for p, _ in b.values()})} problems; "
          f"{len(out)} hard negatives over {len(per_pp)} problem pairs (max {max(per_pp.values())}); "
          f"cosine median {sorted(sims)[len(sims) // 2]:.3f} (min {min(sims):.3f}) vs original negatives median {osim[len(osim) // 2]:.3f}")


def val_file():
    from datasets import load_dataset
    ds = load_dataset("json", data_files=str(HERE / "results" / "sft_r_pj_label_only.jsonl"))["train"].train_test_split(test_size=0.1, seed=42)
    seeds = {str(d["index"]): d for d in map(json.loads, open(HERE / "python_java_clones.jsonl"))}
    n = collections.Counter()
    with open(FEEDS / "val_Java_Python.jsonl", "w") as f:
        for k, r in enumerate(ds["test"]):
            s = seeds[str(r["idx"])]
            lab = int(s["label"])
            n[lab] += 1
            f.write(json.dumps({"index": k, "label": lab, "code1": s["code1"], "code2": s["code2"],
                                "problem_number": str(s.get("problem_number")), "pair_type": "Java-Python",
                                "first_code_file_name": s.get("first_code_file_name"), "second_code_file_name": s.get("second_code_file_name"),
                                "seed_idx": r["idx"]}) + "\n")
    print(f"validation: {sum(n.values())} rows (gold clones {n[1]}, non-clones {n[0]}) -> val_Java_Python.jsonl")


if __name__ == "__main__":
    hardneg("Java-Python", ["test_same_Java_Python", "test_different_Java_Python"])
    hardneg("Rust-Ruby", ["test_same_Rust_Ruby", "test_different_Rust_Ruby"])
    val_file()
