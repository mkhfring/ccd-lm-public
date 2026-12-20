"""
UniXcoder pair classifier: encoder baseline for the fast-track revision (R2-2).

Training data: the same Python-Java pairs as KD-pj / SFT-r-pj (unique `idx` of
results/finetuning_data_add_full_response_v2.jsonl), with GOLD labels from the seed file
(a supervised encoder baseline learns from gold labels, not teacher conclusions).
90/10 train/validation split, seed 42; best epoch picked by validation F1.

Model: microsoft/unixcoder-base (local copy, pinned revision in ../models/unixcoder-base/REVISION).
Each snippet is encoded separately ("<s><encoder-only></s> code </s>", up to --max-len tokens,
mean pooling); features [u, v, |u-v|, u*v] -> linear layer -> clone / not clone.
Snippets longer than --max-len are cut (keeping the beginning); the share is reported per file.

Output per test file: vllm_runs/<stem>__unixcoder-pj__cls.jsonl, one record per pair with
index, label, pair_type, problem_number, truncated, cls{p_yes, pred}; plus a .meta.json.
"""
import argparse, json, os, pathlib, random, subprocess, time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "models" / "unixcoder-base"
SEEDS = HERE / "extended-experiments/train-test-data/train_data_clones.jsonl"
KD_PJ = HERE / "results/finetuning_data_add_full_response_v2.jsonl"
TEST_DIR = HERE / "extended-experiments/test_file_feeds"


class PairClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(str(MODEL_DIR))
        self.enc.gradient_checkpointing_enable()  # fits a 40 GB MIG slice at 1,024 tokens
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(4 * h, 2)

    def embed(self, ids, mask):
        out = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(out.dtype)
        return (out * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, ids1, m1, ids2, m2):
        u, v = self.embed(ids1, m1), self.embed(ids2, m2)
        return self.head(self.drop(torch.cat([u, v, (u - v).abs(), u * v], -1)))


def encode(tok, code, max_len):
    prefix = tok.convert_tokens_to_ids([tok.cls_token, "<encoder-only>", tok.sep_token])
    body = tok(code, add_special_tokens=False)["input_ids"]
    room = max_len - len(prefix) - 1
    return prefix + body[:room] + [tok.sep_token_id], len(body) > room


def batches(items, bs, pad_id, device, shuffle=False, rng=None):
    order = list(range(len(items)))
    if shuffle:
        rng.shuffle(order)
    for s in range(0, len(order), bs):
        chunk = [items[i] for i in order[s:s + bs]]
        out = []
        for k in (0, 1):
            L = max(len(c[k]) for c in chunk)
            ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(chunk), L), dtype=torch.long)
            for j, c in enumerate(chunk):
                ids[j, :len(c[k])] = torch.tensor(c[k])
                mask[j, :len(c[k])] = 1
            out += [ids.to(device), mask.to(device)]
        y = torch.tensor([c[2] for c in chunk], device=device)
        yield out, y


@torch.no_grad()
def predict(model, items, bs, pad_id, device):
    model.eval()
    probs = []
    for x, _ in batches(items, bs, pad_id, device):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(*x)
        probs += F.softmax(logits.float(), -1)[:, 1].tolist()
    return probs


def f1(probs, items):
    tp = sum(p >= 0.5 and c[2] == 1 for p, c in zip(probs, items))
    fp = sum(p >= 0.5 and c[2] == 0 for p, c in zip(probs, items))
    fn = sum(p < 0.5 and c[2] == 1 for p, c in zip(probs, items))
    return 2 * tp / max(1, 2 * tp + fp + fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16, help="effective batch size")
    ap.add_argument("--micro-bs", type=int, default=4, help="pairs per forward pass (gradient accumulation)")
    ap.add_argument("--max-len", type=int, default=1024, help="tokens per snippet (UniXcoder limit 1,024)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="problem", choices=["problem", "random"], help="validation split")
    ap.add_argument("--name", default="unixcoder-pj", help="model name in output files")
    ap.add_argument("--test", nargs="+", default=sorted(str(p) for p in TEST_DIR.glob("test_*.jsonl")))
    ap.add_argument("--out-dir", default="vllm_runs")
    ap.add_argument("--ckpt", default="results/unixcoder-pj/best.pt")
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    seeds = {str(d["index"]): d for d in map(json.loads, open(SEEDS))}
    idx = sorted({str(json.loads(l)["idx"]) for l in open(KD_PJ)}, key=int)
    rng = random.Random(args.seed)
    if args.split == "problem":
        # hold out whole problems (~10% of pairs): the test sets use unseen problems, so a random
        # split rewards memorizing problems and picks the most overfit epoch
        comp = {i: set(seeds[i]["problem_number"].split("|")) for i in idx}  # negatives: "pA|pB"
        size = {}
        for i in idx:
            for pr in comp[i]:
                size[pr] = size.get(pr, 0) + 1
        # positives come from only 9 problems (63% from one), so pick validation problems by hand:
        # every positive-bearing problem except the three largest, then negative-only problems
        # (shuffled, each <= 5% of pairs) until validation reaches ~10% of the pairs
        pos = {}
        for i in idx:
            if int(seeds[i]["label"]) == 1:
                for pr in comp[i]:
                    pos[pr] = pos.get(pr, 0) + 1
        val_p = set(sorted(pos, key=lambda pr: -pos[pr])[3:])
        rest = sorted(pr for pr in size if pr not in pos)
        rng.shuffle(rest)
        for pr in rest:
            if sum(bool(comp[i] & val_p) for i in idx) >= len(idx) // 10:
                break
            if size[pr] <= len(idx) // 20:
                val_p.add(pr)
        # every pair touching a held-out problem is validation; training never sees those problems
        split = {"val": [i for i in idx if comp[i] & val_p],
                 "train": [i for i in idx if not (comp[i] & val_p)]}
    else:
        rng.shuffle(idx)
        n_val = len(idx) // 10
        split = {"val": idx[:n_val], "train": idx[n_val:]}

    def items_of(rows):
        its, trunc = [], 0
        for d in rows:
            a, t1 = encode(tok, d["code1"], args.max_len)
            b, t2 = encode(tok, d["code2"], args.max_len)
            its.append((a, b, int(d["label"])))
            trunc += t1 or t2
        return its, trunc

    train, tr_trunc = items_of(seeds[i] for i in split["train"])
    val, va_trunc = items_of(seeds[i] for i in split["val"])
    print(f"train {len(train)} (pos {sum(c[2] for c in train)}, truncated {tr_trunc}); "
          f"val {len(val)} (pos {sum(c[2] for c in val)}, truncated {va_trunc})", flush=True)

    model = PairClassifier().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(train) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / (0.1 * steps), max(0.0, (steps - s) / (0.9 * steps))))
    ckpt = HERE / args.ckpt
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        acc = args.bs // args.micro_bs
        mb = list(batches(train, args.micro_bs, tok.pad_token_id, "cpu", shuffle=True, rng=rng))
        for s in range(0, len(mb), acc):
            group = mb[s:s + acc]
            n = sum(len(y) for _, y in group)
            opt.zero_grad()
            for x, y in group:
                x, y = [t.to(device) for t in x], y.to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(*x).float(), y, reduction="sum") / n
                loss.backward()
                tot += loss.item() * n
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        vf1 = f1(predict(model, val, 16, tok.pad_token_id, device), val)
        history.append({"epoch": ep, "train_loss": tot / len(train), "val_f1": vf1})
        print(history[-1], flush=True)
        if vf1 > best:
            best = vf1
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    best_ep = max(history, key=lambda h: h["val_f1"])["epoch"]

    out_dir = HERE / args.out_dir
    for tf in args.test:
        tf = pathlib.Path(tf)
        rows = [json.loads(l) for l in open(tf)]
        its, trunc_flags = [], []
        for d in rows:
            a, t1 = encode(tok, d["code1"], args.max_len)
            b, t2 = encode(tok, d["code2"], args.max_len)
            its.append((a, b, int(d["label"]))); trunc_flags.append(t1 or t2)
        probs = predict(model, its, 16, tok.pad_token_id, device)
        final = out_dir / f"{tf.stem}__{args.name}__cls.jsonl"
        with open(final, "w") as f:
            for d, p, t in zip(rows, probs, trunc_flags):
                f.write(json.dumps({"index": d["index"], "label": str(d["label"]), "pair_type": d.get("pair_type"),
                                    "problem_number": d.get("problem_number"), "model": args.name,
                                    "truncated": t, "cls": {"p_yes": p, "pred": "yes" if p >= 0.5 else "no"}}) + "\n")
        meta = {"model": args.name, "val_split": args.split, "base": "microsoft/unixcoder-base",
                "revision": (MODEL_DIR / "REVISION").read_text().strip(), "data": str(tf), "n": len(rows),
                "truncated": sum(trunc_flags), "max_len_per_snippet": args.max_len,
                "train_pairs": len(train), "val_pairs": len(val), "train_labels": "gold (seed file)",
                "epochs": args.epochs, "best_epoch": best_ep, "history": history, "lr": args.lr, "bs": args.bs,
                "seed": args.seed, "wall_seconds_total": round(time.time() - t0, 1),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "git_commit": subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                                             capture_output=True, text=True).stdout.strip()}
        json.dump(meta, open(final.with_suffix(".meta.json"), "w"), indent=1)
        print(f"{final.name}: {len(rows)} pairs, truncated {sum(trunc_flags)}", flush=True)


if __name__ == "__main__":
    main()
