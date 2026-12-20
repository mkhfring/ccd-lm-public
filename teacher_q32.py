"""
R11: second teacher, Qwen3-32B in thinking mode, run locally with vLLM.

Queries the teacher on the unique pairs of the DeepSeek KD-pj training file
(results/finetuning_data_add_full_response_v2.jsonl), so that the new KD and SFT-r students use the
same pairs, split and recipe as the DeepSeek ones and only the teacher changes.

Teacher input is identical to the DeepSeek request (deep_seek_api_concurrent.py): the same system prompt
and the same JSON user prompt. Sampling follows the Qwen3 model card for thinking mode (temperature 0.6,
top_p 0.95, top_k 20), seed 42; the thinking block is the reasoning, the JSON after it is the answer.
Writes one JSON line per pair to --out (appending; pairs already in --out are skipped, so the job can be
resumed): idx, gold, reasoning, answer, conclusion, teacher ("Yes"/"No"/None), token counts, finish reason.
"""
import argparse, json, pathlib, re, sys, time

HERE = pathlib.Path(__file__).resolve().parent
# Existing copy (revision 9216db5781bf21249d130ec9da846c4624c16137, complete: 17/17 shards), shared with the
# rStar-XCCD project; read only.
MODEL = pathlib.Path("/path/to/workspace/rstar-xccd-remote/rStar-XCCD/rstar-xccd/models/Qwen3-32B")
SYSTEM = ("You are a code analysis assistant for cross-language clone detection. "
          "Analyze the user's code snippets and respond *only* in JSON format.")


def user_prompt(code1, code2):  # verbatim from deep_seek_api_concurrent.py (_make_prompt)
    return ("Compare the following two code snippets with regard to:\n"
            "1. Functionality comparison\n"
            "2. Mathematical logic comparison\n"
            "3. Structural differences\n"
            "4. Similarity analysis\n"
            "5. Conclusion on clone status (codes may be in different languages).\n\n"
            "Provide the answer as a JSON object with keys "
            '"functionality_comparison", "mathematical_logic_comparison", '
            '"structural_differences", "similarity_analysis", and "conclusion". '
            "In the conclusion, clearly state Yes for code clones and No for non-clones "
            "before writing the rest of the conclusion.\n\n"
            "Do not include any explanation outside the JSON.\n\n"
            f"Code1:\n{code1}\n\nCode2:\n{code2}")


def parse_answer(answer):
    """JSON 'conclusion' field and its leading Yes/No."""
    s = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", answer.strip())
    concl = None
    try:
        j = json.loads(s)
        if isinstance(j, dict):
            concl = next((str(v) for k, v in j.items() if "conclusion" in k.lower()), None)
    except Exception:
        m = re.search(r'"conclusion"\s*:\s*"((?:[^"\\]|\\.)*)"', s, re.S)
        concl = m.group(1) if m else None
    lab = None
    if concl is not None:
        m = re.match(r"\W*(yes|no)\b", concl, re.I)
        lab = m.group(1).capitalize() if m else None
    return concl, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results" / "q32_teacher" / "qwen3_32b_pj.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="pilot: number of pairs (balanced by gold label)")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--chunk", type=int, default=400)
    args = ap.parse_args()

    seeds = {str(d["index"]): d for d in map(json.loads, open(HERE / "python_java_clones.jsonl"))}
    ids = list(dict.fromkeys(str(json.loads(l)["idx"]) for l in open(HERE / "results" / "finetuning_data_add_full_response_v2.jsonl")))
    if args.limit:
        pos = [i for i in ids if str(seeds[i]["label"]) == "1"][: args.limit // 2]
        neg = [i for i in ids if str(seeds[i]["label"]) != "1"][: args.limit - args.limit // 2]
        ids = pos + neg
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["idx"] for l in open(out)} if out.exists() else set()
    todo = [i for i in ids if i not in done]
    print(f"pairs {len(ids)}, done {len(done & set(ids))}, to do {len(todo)}", flush=True)
    if not todo:
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(str(MODEL))
    think_end = tok.convert_tokens_to_ids("</think>")
    llm = LLM(model=str(MODEL), tensor_parallel_size=args.tp, dtype="bfloat16", max_model_len=args.max_model_len,
              gpu_memory_utilization=0.90, seed=42)
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, max_tokens=args.max_tokens, seed=42)

    def prompt(i):
        s = seeds[i]
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(s["code1"], s["code2"])}]
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)

    for k in range(0, len(todo), args.chunk):
        part = todo[k: k + args.chunk]
        prompts = [prompt(i) for i in part]
        keep = [j for j, p in enumerate(prompts) if len(tok(p)["input_ids"]) + 256 <= args.max_model_len]
        t0 = time.time()
        outs = llm.generate([prompts[j] for j in keep], sp, use_tqdm=False)
        dt = time.time() - t0
        with open(out, "a") as f:
            for j, o in zip(keep, outs):
                ids_ = list(o.outputs[0].token_ids)
                text = o.outputs[0].text
                if think_end in ids_:
                    cut = ids_.index(think_end)
                    reasoning = tok.decode(ids_[:cut], skip_special_tokens=True)
                    answer = tok.decode(ids_[cut + 1:], skip_special_tokens=True)
                    n_reason = cut
                else:
                    reasoning, answer, n_reason = text, "", len(ids_)
                reasoning = reasoning.replace("<think>", "").strip()
                concl, lab = parse_answer(answer)
                i = part[j]
                f.write(json.dumps({"idx": i, "gold": "Yes" if str(seeds[i]["label"]) == "1" else "No",
                                    "reasoning": reasoning, "answer": answer.strip(), "conclusion": concl,
                                    "teacher": lab, "n_prompt_tokens": len(o.prompt_token_ids),
                                    "n_reasoning_tokens": n_reason, "n_new_tokens": len(ids_),
                                    "finish_reason": o.outputs[0].finish_reason,
                                    "chunk_seconds": round(dt, 1)}, ensure_ascii=False) + "\n")
            for j in range(len(part)):
                if j not in keep:
                    i = part[j]
                    f.write(json.dumps({"idx": i, "gold": "Yes" if str(seeds[i]["label"]) == "1" else "No",
                                        "reasoning": "", "answer": "", "conclusion": None, "teacher": None,
                                        "finish_reason": "prompt_too_long"}) + "\n")
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        print(f"chunk {k // args.chunk + 1}: {len(part)} pairs, {n_tok} new tokens, {dt:.0f}s, "
              f"{n_tok / max(dt, 1):.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
