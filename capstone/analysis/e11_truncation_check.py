"""Run on the cluster login node with the cluster venv (needs the cached Qwen2.5-7B tokenizer). Result: capstone/analysis/e11_truncation.json"""
import json, glob
from tokenizers import Tokenizer
H = "/scratch/shyamsundar.p/jeval-cache/hf/hub/"; R = "/scratch/shyamsundar.p/runs/locomo-r50-s0/"
q = Tokenizer.from_file(glob.glob(H + "models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a3545*/tokenizer.json")[0])
segs = {json.loads(l)["id"]: json.loads(l) for l in open(R + "segments.jsonl")}
scores = {}
for f in glob.glob(R + "fold-*/scores.jsonl"):
    for l in open(f):
        x = json.loads(l)
        if x["split"] == "test": scores[x["id"]] = x
by = {}
for l in open(R + "candidates.jsonl"):
    c = json.loads(l); by.setdefault(c["segment_id"], []).append(c)
n = capped = capped_in_band = 0; picked = {"cosine": 0, "epe": 0}; picked_segments = set()
for sid, cs in by.items():
    s = segs[sid]; b = max(5, round(0.5 * s["words"])); cap = 2 * b + 16
    lo, hi = 0.5 * s["words"] * 0.75, 0.5 * s["words"] * 1.25
    info = []
    for c in sorted(cs, key=lambda c: c["cand"]):
        t = len(q.encode(c["text"]).ids); w = len(c["text"].split())
        hit = t >= cap - 1; inb = lo <= w <= hi
        n += 1; capped += hit; capped_in_band += hit and inb
        info.append((c, hit, inb))
    pool = [x for x in info if x[2]] or info
    for key in picked:
        best = min(pool, key=lambda x: scores[f'{sid}#{x[0]["cand"]}'][key])
        if best[1]: picked[key] += 1; picked_segments.add(sid)
print(json.dumps({"candidates": n, "at_token_cap": capped, "at_cap_and_in_band": capped_in_band,
                  "picked_by": picked, "segments_with_a_capped_pick": len(picked_segments)}))
