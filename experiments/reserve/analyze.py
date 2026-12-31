# SPDX-License-Identifier: Apache-2.0
"""Paired bootstrap of perplexity results: excess NLL over a16, KL, and recovery of the a4-to-a8 gap.

usage: analyze.py result.json [reference baseline target]
"""
import json
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
modes = d["modes"]
nll, kl = (np.array([r[k] for r in d["rows"]]) for k in ("nll", "kl"))
n = len(nll)
pick = np.random.default_rng(0).integers(0, n, (20000, n))
ci = lambda v: "[{:+.4f}, {:+.4f}]".format(*np.percentile(v, (2.5, 97.5)))
a16, a4, a8 = (modes.index(m) for m in sys.argv[2:5] or ("a16", "a4", "a8"))
print(f"windows {n}")
print("mode          ppl      dNLL vs a16  95% CI               KL vs a16   recovery(NLL) 95% CI            recovery(KL) 95% CI")
for j, m in enumerate(modes):
    line = f"{m:13s} {np.exp(nll[:, j].mean()):7.2f}  {(nll[:, j]-nll[:, a16]).mean():+.4f}  {ci((nll[:, j]-nll[:, a16])[pick].mean(1))}  {kl[:, j].mean():.5f}"
    if j not in (a16, a4):
        for x in (nll, kl):
            b = x[pick].mean(1)
            r = (b[:, a4] - b[:, j]) / (b[:, a4] - b[:, a8])
            line += f"   {(x[:, a4]-x[:, j]).mean()/(x[:, a4]-x[:, a8]).mean():+.2f} [{np.percentile(r, 2.5):+.2f}, {np.percentile(r, 97.5):+.2f}]"
    print(line)
gap = nll[:, a4] - nll[:, a8]
print(f"{modes[a4]} - {modes[a8]} NLL gap {gap.mean():+.4f} {ci(gap[pick].mean(1))}")
