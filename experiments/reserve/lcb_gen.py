# SPDX-License-Identifier: Apache-2.0
"""Generate LiveCodeBench answers over the OpenAI API (standard library only). Resumable.

usage: lcb_gen.py url model prompts.json out.jsonl think|plain samples workers [limit]
think: thinking on, Google's recommended sampling (temperature 1.0, top_p 0.95, top_k 64).
plain: thinking off, LiveCodeBench's default sampling (temperature 0.2, top_p 0.95, 2,000 tokens).
"""
import json
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

url, model, source, out, mode, samples, workers = sys.argv[1:8]
problems = json.load(open(source))
if len(sys.argv) > 8:
    problems = problems[::max(1, len(problems) // int(sys.argv[8]))][:int(sys.argv[8])]
done = {(r["id"], r["sample"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
jobs = [(p, s) for s in range(int(samples)) for p in problems if (p["id"], s) not in done]
sink, lock, begin, total = open(out, "a"), threading.Lock(), time.time(), [0, 0]
SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct "
          "Python program that matches the specification and passes all tests.")


def call(p, s):
    settings = ({"temperature": 1.0, "top_p": .95, "top_k": 64, "max_tokens": 32768} if mode == "think"
                else {"temperature": .2, "top_p": .95, "max_tokens": 2000})
    body = {"model": model, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p["prompt"]}],
            "seed": 1000 * s + p["index"], "stream": True, "stream_options": {"include_usage": True}, "priority": 999,
            "chat_template_kwargs": {"enable_thinking": mode == "think"}, **settings}
    if os.environ.get("NO_PRIORITY"):
        del body["priority"]
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    text, finish, usage, t0 = [], None, None, time.time()
    with urllib.request.urlopen(request, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("error"):
                raise RuntimeError(d["error"])
            usage = d.get("usage") or usage
            for c in d.get("choices") or []:
                finish = c.get("finish_reason") or finish
                text.append(c["delta"].get("content") or "")
    if finish is None or usage is None:
        raise RuntimeError("stream ended early")
    return {"id": p["id"], "sample": s, "text": "".join(text), "finish": finish, "tokens": usage["completion_tokens"],
            "seconds": round(time.time() - t0, 1)}


def run(job):
    for attempt in range(5):
        try:
            row = call(*job)
            break
        except Exception as e:
            print("retry", job[0]["id"], repr(e)[:200], flush=True)
            time.sleep(20 * (attempt + 1))
    else:
        return
    with lock:
        sink.write(json.dumps(row) + "\n"); sink.flush()
        total[0] += 1; total[1] += row["tokens"]
        if total[0] % 20 == 0:
            spent = time.time() - begin
            print(f"{total[0]}/{len(jobs)} {spent:.0f}s {total[1] / spent:.0f} tok/s, mean {total[1] / total[0]:.0f} tokens", flush=True)


with ThreadPoolExecutor(int(workers)) as pool:
    list(pool.map(run, jobs))
print(f"finished {total[0]}/{len(jobs)}", flush=True)
sys.exit(total[0] != len(jobs))
