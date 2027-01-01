# SPDX-License-Identifier: Apache-2.0
"""Compare the two served arms. usage: ab_report.py ab.jsonl"""
import json
import statistics as st
import sys
from collections import defaultdict

rows = defaultdict(dict)
for line in open(sys.argv[1]):
    r = json.loads(line)
    rows[r["test"], r["arm"]][r["repeat"]] = r
pct = lambda v, q: sorted(v)[round(q * (len(v) - 1))]
change = lambda a, b: f"{b / a - 1:+.1%}"
print("| Metric | Base, 3 repeats | Residue, 3 repeats | Base median | Residue median | Change |\n|---|---|---|---|---|---|")


def line(name, test, value, digits):
    runs = {arm: [value(r) for _, r in sorted(rows[test, arm].items())] for arm in ("base", "residue")}
    b, r = (st.median(runs[a]) for a in ("base", "residue"))
    show = lambda a: " / ".join(f"{v:.{digits}f}" for v in runs[a])
    print(f"| {name} | {show('base')} | {show('residue')} | {b:.{digits}f} | {r:.{digits}f} | {change(b, r)} |")


calls = lambda key, q: lambda r: pct([c[key] for c in r["calls"] if c[key]], q)
for n in (1, 2, 4):
    line(f"Decode tok/s, batch {n}", f"decode{n}", lambda r: r["tok_s"], 1)
    line(f"Stream tok/s p50, batch {n}", f"decode{n}", calls("tps", .5), 1)
    line(f"Stream tok/s, slowest 10%, batch {n}", f"decode{n}", calls("tps", .1), 1)
    line(f"TTFT ms p50, batch {n}", f"decode{n}", lambda r: 1e3 * calls("ttft", .5)(r), 0)
for size in ("2k", "8k"):
    tokens = st.median(c["prompt"] for c in rows[f"prefill{size}", "base"][1]["calls"])
    for q in (.5, .9):
        line(f"Prefill {tokens:.0f} tokens, TTFT ms p{q * 100:.0f}", f"prefill{size}", lambda r: 1e3 * calls("ttft", q)(r), 1)
print("\nGPU ms per speculative round, pooled over repeats\n\n| Batch x width | Rows | Base rounds | Residue rounds | Base | Residue | Change |\n|---|---|---|---|---|---|---|")
pool = {arm: defaultdict(float) for arm in ("base", "residue")}
for (test, arm), runs in rows.items():
    if test.startswith("decode"):
        for r in runs.values():
            for k, v in r["rounds"].items():
                pool[arm][k] += v
for shape in sorted({k.split("/")[1] for k in pool["base"]}, key=lambda s: tuple(map(int, s.split("x")))):
    n = [pool[a]["rounds/" + shape] for a in ("base", "residue")]
    if min(n) >= 50:
        ms = [pool[a]["gpu_nanoseconds/" + shape] / c / 1e6 for a, c in zip(("base", "residue"), n)]
        b, w = map(int, shape.split("x"))
        print(f"| {shape} | {b * w} | {n[0]:.0f} | {n[1]:.0f} | {ms[0]:.2f} | {ms[1]:.2f} | {change(*ms)} |")
for arm in ("base", "residue"):
    drafted = sum(pool[arm]["rounds/" + s] * int(s.split("x")[0]) for s in {k.split("/")[1] for k in pool[arm]})
    tokens = sum(c["out"] for (t, a), runs in rows.items() if a == arm and t.startswith("decode") for r in runs.values() for c in r["calls"])
    print(f"{arm}: {tokens / drafted:.3f} tokens per request and round; cached prompt tokens",
          max(c["cached"] for (t, a), runs in rows.items() if a == arm for r in runs.values() for c in r["calls"]))
