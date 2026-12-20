"""
vLLM inference for cross-language clone detection (fast-track revision).

Replaces the one-sample-at-a-time Hugging Face loop in
offline_inference_fine_tuned_model_extended_experiments_with_force_conclusion.py
with batched vLLM inference, data-parallel over several GPUs.

Prompts are kept identical to the original script (same system prompt, same user prompt,
same chat template, same forced-conclusion prompt, greedy decoding, 1,500 new tokens).
Differences from the original, by design:
  * bf16 weights instead of 4-bit NF4 quantization;
  * prompts that do not fit the context are truncated inside the code snippets
    (never the instructions or the chat template), and flagged with "truncated": true.

Modes (one or more with --modes):
  gen     generate the analysis; parse Yes/No from the text
  force   gen, then the original second prompt; compare P(" yes") vs P(" no") as next token
  direct  no generation; compare P("Yes") vs P("No") as the first answer token

Multi-GPU: --gpus N starts N worker processes, each with one GPU and one full model copy,
on interleaved shards of the data (data parallel; best for 3-4B models). --tp K instead
splits one model over K GPUs (tensor parallel; only needed for large models).

Example:
  python vllm_inference.py --model kd-pj-qwen \
      --data extended-experiments/test_file_feeds/test_different_Rust_Ruby.jsonl \
      --modes gen force direct --gpus 4 --out-dir vllm_runs
"""
import argparse, json, os, pathlib, re, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
MODEL_ROOT = HERE.parent / "models"

MODELS = {  # name -> folder under ../models
    "base-phi": "Phi-3-mini-128k-instruct",
    "base-qwen": "qwen2.5-Coder-3B-Instruct",
    "kd-pj-phi": "mini-v2-fine-tuned-python-java-merged",
    "kd-pj-qwen": "qwen-coder-pyjava-merged",
    "sft-r-pj-phi": "mini-sft-r-pj-merged",
    "sft-r-pj-qwen": "qwen-sft-r-pj-merged",
    "sft-r-pj-qwen-ao": "qwen-sft-r-pj-answer-only-merged",
    "kd-pj-qwen-ao": "qwen-kd-pj-answer-only-merged",
    "kd-all-phi": "mini-v2-fine-tuned-allpairs-merged",
    # Retrained 24 Nov 2026 after the LoRA gradient fix (all layers trained; R0)
    "kd-pj-phi-fix": "mini-kd-pj-fix-merged",
    "sft-r-pj-phi-fix": "mini-sft-r-pj-fix-merged",
    "kd-pj-qwen-fix": "qwen-kd-pj-fix-merged",
    "sft-r-pj-qwen-fix": "qwen-sft-r-pj-fix-merged",
    "kd-pj-qwen-ao-fix": "qwen-kd-pj-answer-only-fix-merged",
    "sft-r-pj-qwen-ao-fix": "qwen-sft-r-pj-answer-only-fix-merged",
    # R6 training seeds and R7 SFT-a (24 Nov 2026)
    "kd-pj-phi-s43": "mini-kd-pj-fix-s43-merged",
    "sft-r-pj-phi-s43": "mini-sft-r-pj-fix-s43-merged",
    "kd-pj-qwen-ao-s43": "qwen-kd-pj-answer-only-fix-s43-merged",
    "sft-r-pj-qwen-ao-s43": "qwen-sft-r-pj-answer-only-fix-s43-merged",
    "kd-pj-phi-s44": "mini-kd-pj-fix-s44-merged",
    "sft-r-pj-phi-s44": "mini-sft-r-pj-fix-s44-merged",
    "kd-pj-qwen-ao-s44": "qwen-kd-pj-answer-only-fix-s44-merged",
    "sft-r-pj-qwen-ao-s44": "qwen-sft-r-pj-answer-only-fix-s44-merged",
    "sft-a-pj-phi": "mini-sft-a-pj-merged",
    # R17 (25 Nov 2026): label-first KD target, Qwen answer-only, seed 42
    "kd-pj-qwen-lf-ao": "qwen-kd-pj-lf-answer-only-merged",
    # A1 (26 Nov 2026): label-first KD at training seeds 43 and 44
    "kd-pj-qwen-lf-ao-s43": "qwen-kd-pj-lf-answer-only-s43-merged",
    "kd-pj-qwen-lf-ao-s44": "qwen-kd-pj-lf-answer-only-s44-merged",
    # B4 (26 Nov 2026, minimal plan addendum 2): label-first KD for Phi-3, seed 42
    "kd-pj-phi-lf": "mini-kd-pj-lf-merged",
    # R21 (25 Nov 2026): off-the-shelf small reasoning model (link to the SCB copy, read only); R22: SFT-a Qwen seeds
    "qwen3-4b": "Qwen3-4B",
    "sft-a-pj-qwen-ao-s43": "qwen-sft-a-pj-answer-only-s43-merged",
    "sft-a-pj-qwen-ao-s44": "qwen-sft-a-pj-answer-only-s44-merged",
    # R11 (25 Nov 2026): Qwen3-32B teacher, Qwen students with answer-only loss, seed 42
    "kd-pj-qwen-q32-ao": "qwen-kd-pj-q32-answer-only-merged",
    "sft-r-pj-qwen-q32-ao": "qwen-sft-r-pj-q32-answer-only-merged",
    "sft-a-pj-qwen-ao": "qwen-sft-a-pj-answer-only-merged",
}

# --- prompts: copied verbatim from the original inference script -------------------------
SYSTEM_PROMPT = (
    "You are a code analysis assistant for cross-language clone detection. "
    "Analyze the user's code snippets and respond *only* in JSON format."
)


def user_prompt(code1, code2):
    return (
        "Conduct code-clone detection using the following criteria:\n"
        "Compare the following two code snippets with regard to:\n"
        "1. Functionality comparison\n"
        "2. Mathematical logic comparison\n"
        "3. Structural differences\n"
        "4. Similarity analysis\n"
        "5. Conclusion on clone status (codes may be in different languages).\n\n"
        "In the conclusion, clearly state Yes for code clones and No for non-clones\n"
        "Do not include any explanation outside the JSON.\n\n"
        f"Code1:\n{code1}\n\nCode2:\n{code2}"
    )


def force_prompt(analysis):
    return (
        "Based on the following analysis, determine the final clone conclusion.\n"
        "You must decide whether the two codes are clones.\n"
        "Do not repeat the analysis. Just think internally and decide.\n"
        "We will infer your answer from the probabilities of the next token.\n\n"
        f"{analysis}\n\n"
        "Final Answer (Yes or No):"
    )


# --- training-format prompts ("--prompt-style train") -----------------------------------
# Exactly what the fine-tuned models saw in training (one template for all 5,939 PJ rows,
# checked in the data audit). Phi: fine-tuning-llm.py, raw text, no chat template.
# Qwen: fine-tune-llm-all-models-v2.py, ChatML with its own system prompt around the stripped
# Phi-style user part.
TRAIN_USER = (
    "<|user|>\nCompare the following two code snippets with regard to:\n"
    "1. Functionality comparison\n"
    "2. Mathematical logic comparison\n"
    "3. Structural differences\n"
    "4. Similarity analysis\n"
    "5. Conclusion on clone status (codes may be in different languages).\n\n"
    "In the conclusion, clearly state Yes for code clones and No for non-clones "
    "Code1:\n{code1}\n\nCode2:\n{code2}<|end|>\n"
)
TRAIN_QWEN_SYSTEM = "You are a helpful coding assistant."

# --- guided prompt from the literature ("--prompt-style gp"; R4) --------
# "Improved simple prompt", Moumoula et al., The Struggles of LLMs in Cross-Lingual Code Clone
# Detection, FSE 2025, Table 1(b), verbatim (typographic quotes replaced by straight quotes).
# The paper reports it as the best prompt for all LLMs it tested. Single user turn, no system prompt;
# the two snippets follow the instruction in the same layout as our other prompts.
GP_INSTRUCTION = (
    "Consider the overall structure and logic of the following two codes and determine if the two "
    "code snippets perform a similar task. Respond with 'yes' if the two codes perform similar tasks "
    "or 'no' otherwise."
)


def gp_prompt(code1, code2):
    return f"{GP_INSTRUCTION}\n\nCode1:\n{code1}\n\nCode2:\n{code2}"


PROMPT_STYLE = "paper"  # set from --prompt-style
STYLE_SUFFIX = {"paper": "", "train": "__trainprompt", "gp": "__gpprompt"}


def train_prompt(model, code1, code2):
    user = TRAIN_USER.format(code1=code1, code2=code2)
    if "qwen" in model:
        return (f"<|im_start|>system\n{TRAIN_QWEN_SYSTEM}<|im_end|>\n"
                f"<|im_start|>user\n{user.strip()}<|im_end|>\n<|im_start|>assistant\n")
    return "Conduct code-clone detection using the following criteria:\n" + user + "<|assistant|>"


# --- parsing ------------------------------------------------------------------------------
def parse_yes_no(text):
    """Return 'yes', 'no' or None. Prefers a JSON 'conclusion' field, then the last Yes/No."""
    t = text.strip()
    m = re.search(r'"conclusion[^"]*"\s*:\s*"?\s*(yes|no)\b', t, re.I)
    if m:
        return m.group(1).lower()
    hits = re.findall(r"\b(yes|no)\b", t[-400:], re.I)
    if hits:
        return hits[-1].lower()
    if re.search(r"\bnot (code )?clones?\b|\bnon-clones?\b", t[-400:], re.I):
        return "no"
    if re.search(r"\bare (code )?clones\b", t[-400:], re.I):
        return "yes"
    return None


# --- helpers ------------------------------------------------------------------------------
def chat_prompt(tok, code1, code2):
    if PROMPT_STYLE == "train":
        return train_prompt(tok.name_or_path.lower(), code1, code2)
    if PROMPT_STYLE == "gp":
        msgs = [{"role": "user", "content": gp_prompt(code1, code2)}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt(code1, code2)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def fit_prompt(tok, code1, code2, budget):
    """Chat prompt token ids within `budget`. If too long, cut the snippets (keeping their
    beginnings): a snippet that fits in half the space is kept whole and the other gets the
    rest; otherwise both get half. Instructions and chat template are never cut.
    Returns (ids, truncated)."""
    ids = tok(chat_prompt(tok, code1, code2), add_special_tokens=False)["input_ids"]
    if len(ids) <= budget:
        return ids, False
    c1 = tok(code1, add_special_tokens=False)["input_ids"]
    c2 = tok(code2, add_special_tokens=False)["input_ids"]
    overhead = len(ids) - len(c1) - len(c2)
    avail = budget - overhead - 16
    for _ in range(10):  # re-tokenization can shift lengths slightly
        half = avail // 2
        if len(c1) <= half:
            k1, k2 = len(c1), avail - len(c1)
        elif len(c2) <= half:
            k1, k2 = avail - len(c2), len(c2)
        else:
            k1, k2 = half, avail - half
        a = tok.decode(c1[:k1]) if k1 < len(c1) else code1
        b = tok.decode(c2[:k2]) if k2 < len(c2) else code2
        ids = tok(chat_prompt(tok, a, b), add_special_tokens=False)["input_ids"]
        if len(ids) <= budget:
            return ids, True
        avail -= max(32, len(ids) - budget)
    return ids[:budget], True


def single_token(tok, word):
    """Token id used for `word`; same rule as the original script (last sub-token)."""
    ids = tok.encode(word, add_special_tokens=False)
    return ids[-1], len(ids)


def logprob_of_last(out):
    """Log-probability of the last prompt token given the rest (from prompt_logprobs)."""
    lp = out.prompt_logprobs[-1]
    tid = out.prompt_token_ids[-1]
    return lp[tid].logprob


# --- worker -------------------------------------------------------------------------------
# Context policy. Every model sees the same prompt budget (CTX_LONG - max_new_tokens), so the
# truncation rule is identical for Phi and Qwen (Qwen2.5-Coder's native limit is 32,768).
# Phi-3-mini-128k uses LongRoPE: Hugging Face applies the short factors when the sequence fits in
# 4,096 tokens and the long factors otherwise. vLLM decides per batch, and with transformers 5 it
# derives a 4,096-token limit. So Phi runs in engines by length: "short" (4,096 context) for every
# request that fits, "long" (32,768 context) for the rest, then a short pass for the forced
# conclusion of the long cases (its prompt is short). Other models use one "single" engine.
CTX_LONG = 32768
CTX_SHORT = 4096  # Phi-3 original_max_position_embeddings
LONGROPE_MODELS = {m for m in MODELS if "phi" in m}


def run_worker(args):
    os.environ.setdefault("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")  # Phi: allow > derived 4,096 in the long engine
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import math

    from transformers import AutoTokenizer
    ctx = {"single": args.max_model_len or CTX_LONG, "short": CTX_SHORT, "long": CTX_LONG}[args.engine]
    model_dir = MODEL_ROOT / MODELS[args.model]
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=False)  # same tokenizer vLLM uses
    global PROMPT_STYLE
    PROMPT_STYLE = args.prompt_style
    mnt = args.max_new_tokens
    t0 = time.time()
    llm = None

    def engine():  # load vLLM only when this worker has requests
        nonlocal llm
        if llm is None:
            llm = LLM(model=str(model_dir), tensor_parallel_size=args.tp, dtype="bfloat16",
                      max_model_len=ctx, gpu_memory_utilization=args.gpu_mem,
                      trust_remote_code=False, seed=args.seed)  # Phi-3 and Qwen2 are native; merged Phi configs point to missing remote code
        return llm

    def score_pairs(prompt_ids, yes_id, no_id):
        reqs = [TokensPrompt(prompt_token_ids=p + [w]) for p in prompt_ids for w in (yes_id, no_id)]
        if not prompt_ids:
            return []
        outs = engine().generate(reqs, SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0), use_tqdm=False)
        return [(logprob_of_last(outs[2 * i]), logprob_of_last(outs[2 * i + 1])) for i in range(len(prompt_ids))]

    def add_force(recs):
        yes_id, _ = single_token(tok, " yes")
        no_id, _ = single_token(tok, " no")
        # original: tokenizer(text, truncation=True, max_length=4096) with default special tokens;
        # one slot is kept for the scored token
        ids = [tok(force_prompt(r["gen"]["raw_output"]), truncation=True,
                   max_length=min(4096, ctx - 2))["input_ids"] for r in recs]
        for r, (ly, ln) in zip(recs, score_pairs(ids, yes_id, no_id)):
            r["force"] = {"p_yes": math.exp(ly), "p_no": math.exp(ln), "pred": "yes" if ly >= ln else "no",
                          "engine": args.engine}
            r["final_conclusion"] = r["force"]["pred"]

    if args.force_input:  # force-only pass over generations made by another engine
        recs = [json.loads(l) for l in open(args.force_input)]
        recs = [r for r in recs if "gen" in r and "force" not in r]
        add_force(recs)
        res = recs
    else:
        rows = [json.loads(l) for l in open(args.data)][args.shard::args.num_shards]
        if args.limit:
            rows = rows[: args.limit]
        budget = CTX_LONG - mnt - 8  # same truncation rule for every engine and model
        prompts, trunc = [], []
        for r in rows:
            ids, t = fit_prompt(tok, r["code1"], r["code2"], budget)
            prompts.append(ids)
            trunc.append(t)
        fits_gen = lambda p: len(p) + mnt <= CTX_SHORT
        fits_dir = lambda p: len(p) + 2 <= CTX_SHORT  # prompt + scored token + 1 slot
        pick = {"single": lambda f, p: True, "short": lambda f, p: f(p), "long": lambda f, p: not f(p)}[args.engine]
        do_gen = [("gen" in args.modes or "force" in args.modes) and pick(fits_gen, p) for p in prompts]
        do_dir = ["direct" in args.modes and pick(fits_dir, p) for p in prompts]

        recs = {}
        def rec(i):
            if i not in recs:
                r = rows[i]
                recs[i] = {"index": r["index"], "label": str(r["label"]), "pair_type": r.get("pair_type"),
                           "problem_number": r.get("problem_number"), "model": args.model,
                           "n_prompt_tokens": len(prompts[i]), "truncated": trunc[i]}
            return recs[i]

        idx = [i for i, d in enumerate(do_dir) if d]
        if idx:
            # --direct-prefix (R17): score the label after a fixed answer prefix such as "Answer:";
            # the label then follows a space, as in the training text "Answer: Yes"
            pre = tok(args.direct_prefix, add_special_tokens=False)["input_ids"] if args.direct_prefix else []
            sp_ = " " if args.direct_prefix else ""
            yes_id, ny = single_token(tok, sp_ + "Yes")
            no_id, nn = single_token(tok, sp_ + "No")
            for i, (ly, ln) in zip(idx, score_pairs([prompts[i] + pre for i in idx], yes_id, no_id)):
                rec(i)["direct"] = {"p_yes": math.exp(ly), "p_no": math.exp(ln),
                                    "pred": "yes" if ly >= ln else "no",
                                    "multi_token_label": ny > 1 or nn > 1, "engine": args.engine}

        idx = [i for i, d in enumerate(do_gen) if d]
        if idx:
            # same terminators as the original script (eos + <|end|>/<|endoftext|>/<|eot_id|>), plus <|im_end|>
            stops = {tok.eos_token_id}
            for t in ("<|end|>", "<|endoftext|>", "<|eot_id|>", "<|im_end|>"):
                tid = tok.convert_tokens_to_ids(t)
                if isinstance(tid, int) and tid != tok.unk_token_id:
                    stops.add(tid)
            sp = SamplingParams(max_tokens=mnt, temperature=0.0, seed=args.seed, skip_special_tokens=True,
                                stop_token_ids=sorted(i for i in stops if i is not None),
                                repetition_penalty=args.repetition_penalty,
                                frequency_penalty=args.frequency_penalty)
            outs = engine().generate([TokensPrompt(prompt_token_ids=prompts[i]) for i in idx], sp, use_tqdm=False)
            for i, o in zip(idx, outs):
                text = o.outputs[0].text
                r = rec(i)
                r["gen"] = {"raw_output": text, "pred": parse_yes_no(text),
                            "n_new_tokens": len(o.outputs[0].token_ids),
                            "finish_reason": o.outputs[0].finish_reason, "engine": args.engine}
                # old format, readable by the original Analyser classes
                if PROMPT_STYLE == "paper":
                    r["text"] = f"|user|\n{user_prompt(rows[i]['code1'], rows[i]['code2'])}\n|assistant|\n{text.strip()}"
            if "force" in args.modes and args.engine != "long":
                add_force([recs[i] for i in idx])
        res = [recs[i] for i in sorted(recs)]

    secs = time.time() - t0
    for r in res:
        r.setdefault("seconds", {})[args.engine + ("-force" if args.force_input else "")] = secs / max(1, len(res))
    with open(args.part, "w") as f:
        for r in res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{args.engine}{' force' if args.force_input else ''} shard {args.shard}] {len(res)} records in {secs:.1f}s", flush=True)


def merge_into(store, rec):
    """Merge one worker record into store[index]: later phases add modes, never overwrite."""
    cur = store.setdefault(rec["index"], {})
    for k, v in rec.items():
        if k == "seconds":
            cur.setdefault("seconds", {}).update(v)
        elif k not in cur:
            cur[k] = v


# --- launcher -----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--data", required=True, nargs="+", help="one or more test JSONL files")
    ap.add_argument("--modes", nargs="+", default=["gen", "direct"], choices=["gen", "force", "direct"])
    ap.add_argument("--gpus", type=int, default=int(os.environ.get("SLURM_GPUS_ON_NODE", 1)),
                    help="data-parallel workers (one GPU each, or --tp GPUs each)")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs per worker")
    ap.add_argument("--max-new-tokens", type=int, default=1500)
    ap.add_argument("--frequency-penalty", type=float, default=0.0,
                    help="generation only (A2b, 26 Nov 2026); 0.0 = off, as in every earlier run. "
                         "vLLM counts only the generated tokens, not the prompt")
    ap.add_argument("--repetition-penalty", type=float, default=1.0,
                    help="generation only (A2, 26 Nov 2026); 1.0 = off, as in every earlier run. "
                         "vLLM applies it to tokens of the prompt and of the output")
    ap.add_argument("--direct-prefix", default="", help="direct mode: text appended to the prompt before the scored label (R17)")
    ap.add_argument("--max-model-len", type=int, default=None, help="single-engine models only; default 32,768")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="samples per shard (for smoke tests)")
    ap.add_argument("--out-dir", default="vllm_runs")
    ap.add_argument("--prompt-style", default="paper", choices=["paper", "train", "gp"],
                    help="paper: original inference prompt; train: the fine-tuning prompt format; "
                         "gp: guided prompt from the literature (Moumoula et al. 2025)")
    # internal (worker) arguments
    ap.add_argument("--shard", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--num-shards", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--part", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--engine", default="single", choices=["single", "short", "long"], help=argparse.SUPPRESS)
    ap.add_argument("--force-input", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.shard is not None:  # worker
        args.data = args.data[0]
        return run_worker(args)

    if not (MODEL_ROOT / MODELS[args.model]).is_dir():
        sys.exit(f"model folder not found: {MODEL_ROOT / MODELS[args.model]} (training/merge job not finished?)")
    if args.frequency_penalty != 0.0 and args.out_dir == "vllm_runs":
        sys.exit("--frequency-penalty other than 0.0 needs its own --out-dir (file names do not record it)")
    if args.repetition_penalty != 1.0 and args.out_dir == "vllm_runs":
        sys.exit("--repetition-penalty other than 1.0 needs its own --out-dir (file names do not record it)")
    workers = max(1, args.gpus // args.tp)
    out_dir = HERE / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    engines = ["short", "long"] if args.model in LONGROPE_MODELS else ["single"]

    def run_phase(data_path, final, engine, force_inputs=None):
        procs, parts = [], []
        for w in range(workers):
            if force_inputs is not None and (w >= len(force_inputs) or force_inputs[w] is None):
                continue
            part = out_dir / f".{final.stem}.{engine}{'-force' if force_inputs else ''}.part{w}"
            parts.append(part)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(w * args.tp + k) for k in range(args.tp))
            cmd = [sys.executable, __file__, "--model", args.model, "--data", str(data_path),
                   "--modes", *args.modes, "--tp", str(args.tp),
                   "--max-new-tokens", str(args.max_new_tokens), "--gpu-mem", str(args.gpu_mem),
                   "--repetition-penalty", str(args.repetition_penalty),
                   "--frequency-penalty", str(args.frequency_penalty),
                   "--seed", str(args.seed), "--limit", str(args.limit), "--engine", engine,
                   "--prompt-style", args.prompt_style,
                   "--shard", str(w), "--num-shards", str(workers), "--part", str(part)]
            if args.max_model_len:
                cmd += ["--max-model-len", str(args.max_model_len)]
            if args.direct_prefix:
                cmd += ["--direct-prefix", args.direct_prefix]
            if force_inputs:
                cmd += ["--force-input", str(force_inputs[w])]
            procs.append(subprocess.Popen(cmd, env=env))
        codes = [p.wait() for p in procs]
        if any(codes):
            sys.exit(f"{engine} worker failed for {final.stem}: exit codes {codes}")
        return parts

    for data in args.data:
        data_path = pathlib.Path(data) if os.path.isabs(data) else HERE / data
        stem = data_path.stem
        final = out_dir / f"{stem}__{args.model}__{'-'.join(sorted(args.modes))}{STYLE_SUFFIX[args.prompt_style]}.jsonl"
        if final.exists() and final.with_suffix(".meta.json").exists():
            print(f"{final.name}: already done, skipping", flush=True)
            continue
        t0 = time.time()
        store, phase_counts, cleanup = {}, {}, []
        for engine in engines:
            parts = run_phase(data_path, final, engine)
            cleanup += parts
            for part in parts:
                for line in open(part):
                    merge_into(store, json.loads(line))
                    phase_counts[engine] = phase_counts.get(engine, 0) + 1
            if engine == "long" and "force" in args.modes:
                # forced conclusion for long cases, in the short engine (its prompt is <= 4,096 tokens)
                need = [any("gen" in json.loads(l) for l in open(p)) for p in parts]
                if any(need):
                    fparts = run_phase(data_path, final, "short", [p if n else None for p, n in zip(parts, need)])
                    cleanup += fparts
                    for part in fparts:
                        for line in open(part):
                            merge_into(store, json.loads(line))
                            phase_counts["short-force"] = phase_counts.get("short-force", 0) + 1
        n = 0
        with open(final, "w") as f:
            for rec in store.values():
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
        for part in cleanup:
            part.unlink()
        meta = {"model": args.model, "model_dir": MODELS[args.model], "data": str(data_path),
                "modes": args.modes, "prompt_style": args.prompt_style, "engines": engines, "records_per_phase": phase_counts,
                "prompt_budget_tokens": CTX_LONG - args.max_new_tokens - 8, "gpus": args.gpus, "tp": args.tp, "workers": workers,
                "max_new_tokens": args.max_new_tokens, "repetition_penalty": args.repetition_penalty,
                "frequency_penalty": args.frequency_penalty,
                "direct_prefix": args.direct_prefix, "decoding": "greedy", "dtype": "bfloat16",
                "seed": args.seed, "n": n, "wall_seconds": round(time.time() - t0, 1),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "git_commit": subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"],
                                             capture_output=True, text=True).stdout.strip()}
        json.dump(meta, open(final.with_suffix(".meta.json"), "w"), indent=1)
        print(f"{final.name}: {n} samples, {meta['wall_seconds']}s wall", flush=True)


if __name__ == "__main__":
    main()
