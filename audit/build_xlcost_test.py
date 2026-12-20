"""R18: external test set from XLCoST.

Source: the XLCoST Java subset of Moumoula et al. (FSE 2025, "The Struggles of LLMs in Cross-lingual
Code Clone Detection"), replication repository CLCCD (github.com/TruX-DTF/CLCCD), file data/java_xl.json,
read from the copy in the SCB project (read only). We keep its Java--Python pairs unchanged:
600 clones (the same XLCoST problem in Java and Python, one problem per pair) and 600 non-clones
(each problem paired with its most dissimilar other problem by description embedding, per their
data_selection/xl_data_selection.py).

Output follows our CodeNet test files: code1 = Java, code2 = Python, label 1/0, problem_number = the
problem id for clones and "idA|idB" for non-clones (cluster unit of the bootstrap), pair_type Java-Python.
Prints counts only.
"""
import collections, json, pathlib

SRC = pathlib.Path("/path/to/workspace/rstar-xccd-remote/CLCCD/data/java_xl.json")
HERE = pathlib.Path(__file__).resolve().parent.parent
DST = HERE / "extended-experiments" / "test_file_feeds" / "test_xlcost_Java_Python.jsonl"

d = json.load(open(SRC))
rows = [x for x in d if x["ll1"] == "Java" and x["ll2"] == "Python"]
c = collections.Counter()
with open(DST, "w") as f:
    for k, x in enumerate(rows):
        clone = x["type"] == "clone"
        assert clone == (x["problem_id_1"] == x["problem_id_2"])
        pa, pb = str(x["problem_id_1"]), str(x["problem_id_2"])
        f.write(json.dumps({"index": k, "label": 1 if clone else 0, "code1": x["codeA"], "code2": x["codeB"],
                            "problem_number": pa if clone else f"{pa}|{pb}", "pair_type": "Java-Python",
                            "first_code_file_name": f"xlcost_{pa}.java", "second_code_file_name": f"xlcost_{pb}.py",
                            "source": "XLCoST via Moumoula et al. 2025 (CLCCD data/java_xl.json)"}) + "\n")
        c["clone" if clone else "nonclone"] += 1
print("written", sum(c.values()), "pairs to", DST.relative_to(HERE), dict(c))
print("distinct clone problems", len({x["problem_id_1"] for x in rows if x["type"] == "clone"}),
      "distinct problems overall", len({x["problem_id_1"] for x in rows} | {x["problem_id_2"] for x in rows}))
