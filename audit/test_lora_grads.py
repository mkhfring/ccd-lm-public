"""
Smoke test for the LoRA gradient fix. One forward/backward per setting, no training.

For each base model, builds the same LoRA setup as the training scripts (r=16, alpha=32, every nn.Linear),
enables gradient checkpointing the way the Hugging Face Trainer does, runs one step, and counts LoRA B
matrices in the transformer layers that receive a non-zero gradient. lora_B starts at zero, so its gradient
is the signal that training can move it. Expected: 0 without the fix, all of them with
model.enable_input_require_grads().
"""
import sys

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

BASES = sys.argv[1:] or ["/path/to/workspace/models/Phi-3-mini-128k-instruct",
                         "/path/to/workspace/models/qwen2.5-Coder-3B-Instruct"]


def run(path, fix):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda()
    model.config.use_cache = False
    targets = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets, lora_dropout=0.05,
                                             bias="none", task_type=TaskType.CAUSAL_LM))
    if fix:
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable()  # what Trainer(gradient_checkpointing=True) calls
    model.train()
    batch = tok(["def add(a, b):\n    return a + b\n# Are these clones? Yes"] * 2, return_tensors="pt").to("cuda")
    out = model(**batch, labels=batch["input_ids"])
    out.loss.backward()
    layer_b = [(n, p) for n, p in model.named_parameters() if "lora_B" in n and "lm_head" not in n]
    head_b = [(n, p) for n, p in model.named_parameters() if "lora_B" in n and "lm_head" in n]
    nz = lambda ps: sum(p.grad is not None and float(p.grad.abs().sum()) > 0 for _, p in ps)
    print(f"{path.split('/')[-1]:32s} fix={fix!s:5s} loss {out.loss.item():.3f} "
          f"layer lora_B with grad {nz(layer_b)}/{len(layer_b)}  lm_head lora_B with grad {nz(head_b)}/{len(head_b)}",
          flush=True)
    del model
    torch.cuda.empty_cache()
    return nz(layer_b), len(layer_b)


if __name__ == "__main__":
    ok = True
    for path in BASES:
        before, _ = run(path, fix=False)
        after, total = run(path, fix=True)
        ok &= before == 0 and after == total
    print("RESULT", "fix works" if ok else "UNEXPECTED")
