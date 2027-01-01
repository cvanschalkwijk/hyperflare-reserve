# SPDX-License-Identifier: Apache-2.0
"""Write LiveCodeBench's generic chat prompts without touching the pickled tests. usage: lcb_prompts.py out.json data.jsonl..."""
import json
import sys

rows = []
for path in sys.argv[2:]:
    for line in open(path):
        d = json.loads(line)
        if d["starter_code"]:
            form = ("### Format: You will use the following starter code to write the solution to the problem and enclose your code "
                    f"within delimiters.\n```python\n{d['starter_code']}\n```\n\n")
        else:
            form = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
                    "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it "
                    "reads the inputs, runs the algorithm and writes output to STDOUT.\n```python\n# YOUR CODE HERE\n```\n\n")
        rows.append({"index": len(rows), "id": d["question_id"], "difficulty": d["difficulty"], "date": d["contest_date"],
                     "platform": d["platform"], "prompt": f"### Question:\n{d['question_content']}\n\n{form}"
                     "### Answer: (use the provided format with backticks)\n\n"})
assert len({r["id"] for r in rows}) == len(rows)
json.dump(rows, open(sys.argv[1], "w"))
print(len(rows))
