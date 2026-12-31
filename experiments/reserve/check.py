# SPDX-License-Identifier: Apache-2.0
"""Sanity checks: quantizer reference values, per-mode operator error, and a coherent generation."""
import sys
import time

import torch

import fakequant as fq

torch.set_grad_enabled(False); torch.set_num_threads(12)
grid = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
z = torch.linspace(0, 6, 4801)
code = sum((c.int() for c in (z > .25, z >= .75, z > 1.25, z >= 1.75, z > 2.5, z >= 3.5, z > 5)))
step = torch.where(z < 2, .5, torch.where(z < 4, 1., 2.))
assert torch.equal(grid[code], torch.round(z / step) * step), "E2M1 rounding differs from b12x"

model, tok, proj = fq.load(sys.argv[1])
text = open(sys.argv[2]).read()
ids = tok(text, return_tensors="pt").input_ids[:, :512]
for p in proj.values(): p.stats = 0.
model.model(input_ids=ids, use_cache=False)
for p in proj.values(): p.calibrate(1)
modes = ["a4", "res0.125", "res0.25", "res0.5", "res1.0", "a8", "a8mx"]
tot = {}
def hook(name):
    def f(m, args):
        x = args[0]; ref = torch.nn.functional.linear(x.float(), m.cached.float())
        for k in modes:
            q = fq.activation(x, k, m.g, m.masks)
            y = torch.nn.functional.linear(q.float(), m.cached.float())
            t = tot.setdefault((name.split(".")[-1], k), [0, 0, 0, 0, 0])
            t[0] += float((y - ref).square().sum()); t[1] += float(ref.square().sum())
            t[2] += float((q.float() - x.float()).square().sum()); t[3] += float(x.float().square().sum())
            t[4] += float(((q.float() - x.float()) * x.float()).sum())
    return f
hs = [p.register_forward_pre_hook(hook(n)) for n, p in proj.items() if p.g]
model.model(input_ids=ids, use_cache=False)
for h in hs: h.remove()
kinds = sorted({k for k, _ in tot})
print("output NMSE / input NMSE / input gain bias, by projection")
for k in kinds:
    print(f"{k:28s}", "  ".join(f"{m}:{tot[k,m][0]/tot[k,m][1]:.5f}/{tot[k,m][2]/tot[k,m][3]:.5f}/{tot[k,m][4]/tot[k,m][3]:+.4f}" for m in modes))
chat = tok.apply_chat_template([{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number. Code only."}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
t = time.time(); out = model.generate(**chat, max_new_tokens=80, do_sample=False)
print(f"{time.time()-t:.0f}s", tok.decode(out[0, chat["input_ids"].shape[1]:]))
