# SPDX-License-Identifier: Apache-2.0
"""Greedy HumanEval generation per activation mode. Scoring runs separately in a network-less container."""
import argparse
import json
import os
import time

import pyarrow.parquet as pq
import torch

from fakequant import load, set_modes

ap = argparse.ArgumentParser()
ap.add_argument("model"), ap.add_argument("out")
ap.add_argument("--data", required=True), ap.add_argument("--masks-from", type=int, default=0)
ap.add_argument("--modes", default="a16,a4,res1.0,a8"), ap.add_argument("--batch", type=int, default=6)
ap.add_argument("--tokens", type=int, default=512), ap.add_argument("--threads", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
modes = a.modes.split(",")
model, tok, proj = load(a.model)
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
set_modes(proj, modes)
stops = sorted({i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>"), tok.convert_tokens_to_ids("<end_of_turn>"))
                if isinstance(i, int) and i != tok.unk_token_id})
tasks = pq.read_table(f"{a.data}/humaneval.parquet").to_pylist()
done = {json.loads(l)["task_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
ask = "Complete this Python function. Reply with the full function, including imports, in one Python code block and nothing else.\n\n```python\n{}\n```"
prompts = [(t["task_id"], tok.apply_chat_template([{"role": "user", "content": ask.format(t["prompt"])}], tokenize=False,
            add_generation_prompt=True)) for t in tasks if t["task_id"] not in done]
prompts.sort(key=lambda p: len(p[1]))
t0 = time.time()
with open(a.out, "a") as f:
    for i in range(0, len(prompts), a.batch):
        part = prompts[i:i + a.batch]
        enc = tok([p for _, p in part], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.repeat(len(modes), 1) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        out = model.generate(**enc, max_new_tokens=a.tokens, do_sample=False, eos_token_id=stops, pad_token_id=tok.pad_token_id)
        text = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, (task, _) in enumerate(part):
            f.write(json.dumps({"task_id": task, **{m: text[k * len(part) + j] for k, m in enumerate(modes)}}) + "\n")
        f.flush()
        print(i + len(part), out.shape[1], f"{time.time()-t0:.0f}s", flush=True)
