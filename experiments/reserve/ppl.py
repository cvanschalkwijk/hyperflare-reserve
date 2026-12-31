# SPDX-License-Identifier: Apache-2.0
"""Paired perplexity and KL of activation modes on WikiText-2 windows.

A mode written `p>d` runs the first --context tokens under p and the rest, which alone are scored, under d.
"""
import argparse
import json
import time

import pyarrow.parquet as pq
import torch

from fakequant import load, set_modes

ap = argparse.ArgumentParser()
ap.add_argument("model"), ap.add_argument("out")
ap.add_argument("--data", required=True), ap.add_argument("--windows", type=int, default=64)
ap.add_argument("--batch", type=int, default=1), ap.add_argument("--stream", action="store_true")
ap.add_argument("--context", type=int, default=0)
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--modes", default="a16,a4,res0.125,res0.25,res0.5,res1.0,a8,a8mx")
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
modes = a.modes.split(",")
model, tok, proj = load(a.model, keep=not a.stream)


def windows(split, count):
    ids = tok("".join(pq.read_table(f"{a.data}/wikitext2_{split}.parquet")["text"].to_pylist()),
              add_special_tokens=False)["input_ids"]
    body = 511
    total = len(ids) // body
    starts = [i * total // count * body for i in range(count)]
    return torch.tensor([[tok.bos_token_id] + ids[s:s + body] for s in starts])


def soften(logits):
    logits = logits.float()
    cap = model.config.final_logit_softcapping
    return torch.tanh(logits / cap) * cap if cap else logits


cal = windows("train", 16)
for p in proj.values():
    p.stats = 0.
for b in cal.split(4):
    model.model(input_ids=b, use_cache=False)
for p in proj.values():
    p.calibrate(4)
ratio = [p.amax * p.g / (448 * 6) for p in proj.values() if p.g]
print(f"observed amax / calibrated amax: min {min(ratio):.3f} median {sorted(ratio)[len(ratio)//2]:.3f} max {max(ratio):.3f}", flush=True)

prefill, decode = ([m.split(">")[i] for m in modes] for i in (0, -1))
set_modes(proj, decode)
count = 511 - a.context
rows, t0 = [], time.time()
for i, b in enumerate(windows("test", a.windows).split(a.batch)):
    x = b.repeat(len(modes), 1)
    if a.context:
        set_modes(proj, prefill)
        cache = model.model(input_ids=x[:, :a.context], use_cache=True).past_key_values
        set_modes(proj, decode)
        hidden = model.model(input_ids=x[:, a.context:], past_key_values=cache, use_cache=True).last_hidden_state
    else:
        hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
    hidden = hidden.view(len(modes), len(b), *hidden.shape[1:])
    for w in range(len(b)):
        nll, kl = torch.zeros(len(modes), dtype=torch.float64), torch.zeros(len(modes), dtype=torch.float64)
        for s in range(0, count, 64):
            if s % 256 == 0:  # few large calls: CPU matmul repacks the vocabulary weight each time
                logits = model.lm_head(hidden[:, w, s:min(s + 256, count)])
            e = min(s + 64, count)
            lp = soften(logits[:, s % 256:s % 256 + e - s]).log_softmax(-1)
            target = b[w, a.context + s + 1:a.context + e + 1].expand(len(modes), -1)[..., None]
            nll -= lp.gather(-1, target)[..., 0].double().sum(-1)
            kl += (lp[:1].exp() * (lp[:1] - lp)).sum(-1).double().sum(-1)
        rows.append({"nll": (nll / count).tolist(), "kl": (kl / count).tolist()})
    json.dump({"modes": modes, "rows": rows}, open(a.out, "w"))
    print(len(rows), f"{time.time()-t0:.0f}s", " ".join(f"{m}={sum(r['nll'][j] for r in rows)/len(rows):.4f}" for j, m in enumerate(modes)), flush=True)
