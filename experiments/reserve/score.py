# SPDX-License-Identifier: Apache-2.0
"""Score generations.jsonl against HumanEval. Executes model output: run only in a disposable sandbox."""
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

tasks = {t["task_id"]: t for t in json.load(open(sys.argv[1]))}
rows = [json.loads(l) for l in open(sys.argv[2])]


def run(job):
    task, mode, text = job
    t = tasks[task]
    found = re.search(r"```(?:python)?\n(.*?)(?:```|\Z)", text, re.S)
    body = found.group(1) if found else text
    code = t["prompt"] + "\n" + body + "\n" + t["test"] + f"\ncheck({t['entry_point']})\n"
    try:
        ok = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, timeout=15).returncode == 0
    except subprocess.TimeoutExpired:
        ok = False
    return task, mode, ok


jobs = [(r["task_id"], m, r[m]) for r in rows for m in r if m != "task_id"]
with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(run, jobs))
table = {}
for task, mode, ok in results:
    table.setdefault(mode, {})[task] = ok
json.dump(table, open(sys.argv[3], "w"))
for mode, r in table.items():
    print(f"{mode}: {sum(r.values())}/{len(r)}")
