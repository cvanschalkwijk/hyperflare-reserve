# SPDX-License-Identifier: Apache-2.0
"""Grade with LiveCodeBench's own extraction and checker. Unpickles the dataset and executes model code: run only in a
disposable container without network. usage: lcb_score.py out.json data_dir answers.jsonl... (LCB repo on PYTHONPATH)"""
import base64
import json
import pickle
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness
from lcb_runner.lm_styles import LMStyle
from lcb_runner.utils.extraction_utils import extract_code

answers = [dict(json.loads(line), file=Path(f).stem) for f in sys.argv[3:] for line in open(f)]
wanted = {}
for a in answers:
    wanted.setdefault(a["id"], []).append(a)
table, pool = {}, ThreadPoolExecutor(10)


def grade(a, sample):
    code = extract_code(a["text"], LMStyle.OpenAIChat)
    if not code:
        return a, False
    result, _ = check_correctness(sample, code, timeout=6, debug=False)
    return a, all(x is True or (not isinstance(x, bool) and x > 0) for x in result) and len(result) > 0


for path in sorted(Path(sys.argv[2]).glob("test*.jsonl")):
    for line in open(path):
        d = json.loads(line)
        if d["question_id"] not in wanted:
            continue
        try:
            private = json.loads(d["private_test_cases"])
        except ValueError:
            private = json.loads(pickle.loads(zlib.decompress(base64.b64decode(d["private_test_cases"]))))
        tests = json.loads(d["public_test_cases"]) + private
        sample = {"input_output": json.dumps({"inputs": [t["input"] for t in tests], "outputs": [t["output"] for t in tests],
                                              "fn_name": json.loads(d["metadata"]).get("func_name")})}
        for a, ok in pool.map(lambda a: grade(a, sample), wanted[d["question_id"]]):
            table.setdefault(a["file"], {}).setdefault(a["id"], {})[a["sample"]] = bool(ok)
    print(path.name, {f: sum(map(len, t.values())) for f, t in table.items()}, flush=True)
json.dump(table, open(sys.argv[1], "w"))
for f, t in table.items():
    flat = [ok for s in t.values() for ok in s.values()]
    print(f"{f}: {sum(flat)}/{len(flat)} = {sum(flat) / len(flat):.1%}")
