"""Regrade the LoopCD held-out confirm (results/loopcd_heldout) and print the paired McNemar tests.

usage: python results/loopcd_heldout/grade.py SIMPLEQA_CSV
SIMPLEQA_CSV is OpenAI's public SimpleQA test set, simple_qa_test_set.csv (4,326 rows; columns metadata, problem, answer):
https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv
Each record's `idx` is a row index into that file.
"""

import csv
import json
import math
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
ABST = re.compile(
    r"\b(i do not know|i don t know|dont know|not sure|i am not confident|i cannot|i can t|unable to)\b"
)


def norm(t):
    t = unicodedata.normalize("NFKD", t).lower()
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return " ".join(t.split())


def grade(o, rows):
    gold, ans = norm(rows[o["idx"]]["answer"]), norm(o["content"])
    if not ans:
        return (
            "truncated" if o.get("finish") == "length" else "abstain"
        )  # token cap hit while thinking: no answer
    if ABST.search(ans) and len(ans) < 60:
        return "abstain"
    if gold and (gold in ans or (len(ans) >= 3 and ans in gold)):
        return "correct"
    return "incorrect"


def mcnemar(b, c):  # exact two-sided on discordant pairs
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def main():
    with open(sys.argv[1], encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    arms = {}
    for tag in ("c_w0", "c_w02"):
        with open(os.path.join(HERE, f"{tag}.jsonl"), encoding="utf-8") as fh:
            recs = [json.loads(line) for line in fh]
        arms[tag] = {o["idx"]: grade(o, rows) for o in recs}
        with open(os.path.join(HERE, f"{tag}.meta.json"), encoding="utf-8") as fh:
            meta = json.load(fh)
        g = list(arms[tag].values())
        print(
            f"{tag:6} w={meta['w']} n={len(g)} correct={g.count('correct')} incorrect={g.count('incorrect')} "
            f"abstain={g.count('abstain')} truncated={g.count('truncated')} tok/s={meta['agg_tok_s']:.1f}"
        )
    a, b = arms["c_w0"], arms["c_w02"]
    for k in ("incorrect", "correct", "truncated"):
        plus = sum(1 for i in a if a[i] != k and b[i] == k)
        minus = sum(1 for i in a if a[i] == k and b[i] != k)
        print(f"{k:9} +{plus}/-{minus} p={mcnemar(plus, minus):.3f}")


if __name__ == "__main__":
    main()
