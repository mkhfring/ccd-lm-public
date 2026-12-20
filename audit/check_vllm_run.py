"""Structural check of vLLM run files: counts and timing only (no outputs printed)."""
import json, sys, glob, collections
for path in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    rows = [json.loads(l) for l in open(path)]
    meta = json.load(open(path[:-6] + ".meta.json"))
    c = collections.Counter()
    for r in rows:
        c["truncated"] += r["truncated"]
        for m in ("gen", "force", "direct"):
            if m in r:
                c[f"{m}:present"] += 1
                c[f"{m}:pred_none"] += r[m]["pred"] is None
        if "gen" in r:
            c["gen:hit_max_tokens"] += r["gen"]["finish_reason"] == "length"
    print(path.split("/")[-1], f"n={len(rows)} wall={meta['wall_seconds']}s workers={meta['workers']}", dict(c))
