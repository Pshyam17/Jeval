"""Post-hoc checks of the E11 settings, computed from the saved E11 files (no new model runs).

Usage: python capstone/analysis/e11_settings_check.py RUN_DIR [LOCOMO_JSON]
RUN_DIR holds segments.jsonl, candidates.jsonl and fold-*/scores.jsonl. Prints one JSON object.

What it measures, and which setting each number supports:
- distinct candidates per segment                  -> sampling temperature / top-p (are the 8 samples different?)
- candidate word ratio and share inside the band   -> the +-25% length band
- best-of-k for k = 1..8 (first k candidates)      -> N = 8 (how much does each extra candidate buy?)
- segment words for 6 turns, and for other sizes   -> 6-turn segments vs the 512-token encoder window
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

run = Path(sys.argv[1])
read = lambda p: [json.loads(line) for line in open(p, encoding="utf-8")]
segments = read(run / "segments.jsonl")
cands = defaultdict(list)
for c in read(run / "candidates.jsonl"):
    cands[c["segment_id"]].append(c)
scores = {}
for f in sorted(run.glob("fold-*/scores.jsonl")):
    for r in read(f):
        if r["split"] == "test":
            scores[r["id"]] = r
out = {"segments": len(segments), "scored_candidates": len(scores)}

# 1. are the 8 samples different?
distinct = [len({c["text"].strip() for c in cands[s["id"]]}) for s in segments]
out["distinct_per_segment"] = {"mean": st.mean(distinct), "share_all_8_distinct": float(np.mean([d == 8 for d in distinct])),
                               "share_at_most_4": float(np.mean([d <= 4 for d in distinct]))}

# 2. length: candidate words / budget, and the +-25% band
ratios, inband = [], []
for s in segments:
    budget = 0.5 * s["words"]
    rs = [len(c["text"].split()) / budget for c in cands[s["id"]]]
    ratios += rs
    inband.append(sum(0.75 <= r <= 1.25 for r in rs))
q = np.percentile(ratios, [10, 25, 50, 75, 90])
out["words_over_budget"] = {"p10": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p90": q[4],
                            "share_candidates_in_band": float(np.mean([0.75 <= r <= 1.25 for r in ratios])),
                            "share_over_1_5x_budget": float(np.mean([r > 1.5 for r in ratios]))}
out["in_band_per_segment"] = {"mean": st.mean(inband), "share_0": float(np.mean([n == 0 for n in inband])),
                              "share_ge_2": float(np.mean([n >= 2 for n in inband]))}

# 3. best-of-k using the first k candidates (no band, so k is the only thing that changes)
def pick(seg, k, key):
    pool = [c for c in sorted(cands[seg["id"]], key=lambda c: c["cand"])[:k] if f'{seg["id"]}#{c["cand"]}' in scores]
    return min(pool, key=lambda c: scores[f'{seg["id"]}#{c["cand"]}'][key]) if pool else None
curve = {}
for k in range(1, 9):
    dist, agree = [], []
    for s in segments:
        a, b = pick(s, k, "cosine"), pick(s, k, "epe")
        if a is None:
            continue
        dist.append(scores[f'{s["id"]}#{a["cand"]}']["cosine"])
        agree.append(a["cand"] == b["cand"])
    curve[k] = {"mean_cosine_distance_of_cosine_pick": float(np.mean(dist)), "cosine_epe_agree": float(np.mean(agree))}
out["best_of_k"] = curve

# 4. segment length: 6 turns, and what other sizes would give (needs the LoCoMo file)
words6 = [s["words"] for s in segments]
out["segment_words_6_turns"] = {"mean": st.mean(words6), "max": max(words6)}
if len(sys.argv) > 2:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from jeval_v2.locomo import segment_sample
    data = json.load(open(sys.argv[2], encoding="utf-8"))
    sizes = {}
    for turns in (4, 6, 8, 10, 12):
        ws = [len(seg["original"].split()) for sample in data for seg in segment_sample(sample, turns)]
        sizes[turns] = {"segments": len(ws), "mean_words": st.mean(ws), "max_words": max(ws),
                        "share_over_400_words": float(np.mean([w > 400 for w in ws]))}
    out["segment_size_alternatives"] = sizes
print(json.dumps(out, indent=1, default=float))

# 5. per segment, inside the band actually used by E11: cosine top-two gap, agreement, EPE pick's cosine rank
if len(sys.argv) > 3:
    rows = []
    for s in segments:
        pool = sorted(cands[s["id"]], key=lambda c: c["cand"])
        inside = [c for c in pool if 0.75 * 0.5 * s["words"] <= len(c["text"].split()) <= 1.25 * 0.5 * s["words"]]
        pool = inside or pool
        sc = [scores[f'{s["id"]}#{c["cand"]}'] for c in pool]
        order = sorted(range(len(sc)), key=lambda i: sc[i]["cosine"])
        epe_pick = min(range(len(sc)), key=lambda i: sc[i]["epe"])
        gap = sc[order[1]]["cosine"] - sc[order[0]]["cosine"] if len(sc) > 1 else None
        rows.append({"pool": len(sc), "gap": gap, "agree": order[0] == epe_pick, "epe_rank": order.index(epe_pick) + 1})
    Path(sys.argv[3]).write_text(json.dumps(rows))
