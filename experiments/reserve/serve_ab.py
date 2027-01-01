# SPDX-License-Identifier: Apache-2.0
"""One served measurement of a core: fixed prompts, greedy, over the OpenAI API (standard library only).

usage: serve_ab.py url model arm repeat corpus_dir humaneval.json out.jsonl [humaneval]
Prompts depend only on the repeat, so both arms see the same text and nothing hits the prefix cache.
"""
import json
import pathlib
import re
import statistics as st
import sys
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

url, model, arm, repeat, corpus, tasks, out = sys.argv[1:8]
text = "\n\n".join(p.read_text(errors="replace") for p in sorted(pathlib.Path(corpus).iterdir()) if p.is_file())
sink = open(out, "a")
ask = "Complete this Python function. Reply with the full function, including imports, in one Python code block and nothing else.\n\n```python\n{}\n```"
task = "\n\nReview the text above. Explain what it does in detail, then list concrete risks and propose improvements with code."


def emit(**row):
    sink.write(json.dumps({"arm": arm, "repeat": int(repeat), **row}) + "\n"); sink.flush()


def prompt(tokens, label):
    n, seed = int(tokens * 3.6), uuid.uuid5(uuid.NAMESPACE_OID, f"{repeat}/{label}")
    start = seed.int % (len(text) - n)
    return f"[run {seed}]\n{text[start:start + n]}{task}"


def call(content, limit):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": limit, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    begin, first, last, usage, parts = time.perf_counter(), None, None, None, []
    with urllib.request.urlopen(request, timeout=600) as r:
        for line in r:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                s = c["delta"].get("content")
                if s:
                    last = time.perf_counter(); first = first or last; parts.append(s)
    n = usage["completion_tokens"]
    return {"prompt": usage["prompt_tokens"], "out": n, "ttft": first - begin, "text": "".join(parts),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
            "tps": (n - 1) / (last - first) if n > 8 else None}


def rounds():
    found = {}
    for line in urllib.request.urlopen(url + "/metrics").read().decode().splitlines():
        m = re.match(r'flare_speculative_(rounds|gpu_nanoseconds)_total\{batch="(\d+)",width="(\d+)"\} (\S+)', line)
        if m:
            found[f"{m[1]}/{m[2]}x{m[3]}"] = float(m[4])
    return found


def batch(test, contents, limit, workers, keep=False):
    before, begin = rounds(), time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda c: call(c, limit), contents))
    wall, after = time.perf_counter() - begin, rounds()
    emit(test=test, wall=wall, tok_s=sum(r["out"] for r in rows) / wall, rounds={k: after[k] - before.get(k, 0) for k in after if after[k] != before.get(k, 0)},
         calls=[{k: v for k, v in r.items() if keep or k != "text"} for r in rows])
    print(arm, repeat, test, f"tok/s {sum(r['out'] for r in rows) / wall:.1f} ttft p50 {st.median(r['ttft'] for r in rows):.4f} prompt {st.median(r['prompt'] for r in rows)}", flush=True)


batch("warmup", [prompt(2000, f"w{i}") for i in range(8)], 128, 4)
batch("prefill2k", [prompt(2600, f"p2k{i}") for i in range(24)], 1, 1)
batch("prefill8k", [prompt(8600, f"p8k{i}") for i in range(8)], 1, 1)
for workers in (1, 2, 4):
    batch(f"decode{workers}", [prompt(2000, f"d{workers}/{i}") for i in range(max(8, 4 * workers))], 384, workers)
if len(sys.argv) > 8:
    jobs = json.load(open(tasks))
    batch("humaneval", [ask.format(t["prompt"]) for t in jobs], 768, 4, keep=True)
