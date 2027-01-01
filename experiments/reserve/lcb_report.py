# SPDX-License-Identifier: Apache-2.0
"""Paired comparison of graded arms. usage: lcb_report.py score.json prompts.json base.jsonl residue.jsonl"""
import json
import sys
from pathlib import Path

import numpy as np

score, prompts = json.load(open(sys.argv[1])), {p["id"]: p for p in json.load(open(sys.argv[2]))}
names = [Path(f).stem for f in sys.argv[3:5]]
ids = sorted(prompts)
x = np.array([[np.mean([bool(v) for v in score[n][i].values()]) for i in ids] for n in names])
pick = np.random.default_rng(0).integers(0, len(ids), (20000, len(ids)))
ci = lambda v: "[{:+.2f}, {:+.2f}]".format(*(100 * np.percentile(v[pick].mean(1), (2.5, 97.5))))
for n, v in zip(names, x):
    rows = [json.loads(l) for l in open(sys.argv[3 + names.index(n)])]
    print(f"{n}: pass@1 {100 * v.mean():.2f}% {ci(v)}  answers {len(rows)}  cut off {np.mean([r['finish'] == 'length' for r in rows]):.1%}"
          f"  mean tokens {np.mean([r['tokens'] for r in rows]):.0f}")
    print("   per sample:", " ".join(f"{100 * np.mean([score[n][i][str(s)] for i in ids]):.2f}" for s in range(4)))
d = x[1] - x[0]
print(f"difference {100 * d.mean():+.2f} points {ci(d)}; problems better {int((d > 0).sum())}, worse {int((d < 0).sum())}, same {int((d == 0).sum())}")
for level in ("easy", "medium", "hard"):
    k = np.array([prompts[i]["difficulty"] == level for i in ids])
    b = np.random.default_rng(1).integers(0, k.sum(), (20000, k.sum()))
    q = 100 * np.percentile(d[k][b].mean(1), (2.5, 97.5))
    print(f"  {level:6s} n={k.sum()} base {100 * x[0][k].mean():.2f} residue {100 * x[1][k].mean():.2f} diff {100 * d[k].mean():+.2f} [{q[0]:+.2f}, {q[1]:+.2f}]")
