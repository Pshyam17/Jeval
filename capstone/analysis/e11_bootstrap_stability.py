"""Is 1,000 bootstrap draws enough for E11? Recompute the EPE - cosine interval with other seeds and with 10,000 draws.
Usage: PYTHONPATH=. python capstone/analysis/e11_bootstrap_stability.py PREDICTIONS.jsonl
Result: capstone/analysis/e11_bootstrap_stability.json
"""
import json
import sys

from jeval_v2.locomo import report, score_answer

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
for r in rows:
    r["f1"] = score_answer(r["prediction"], r["gold"], r["category"])
out = {}
for b in (1000, 10000):
    for seed in range(5):
        d = report(rows, bootstrap=b, seed=seed)["paired_difference"]["epe_minus_cosine"]
        out[f"B={b},seed={seed}"] = [round(v, 4) for v in d["group_bootstrap_95pct"]]
out["point"] = round(d["mean_f1_difference"], 4)
print(json.dumps(out, indent=1))
