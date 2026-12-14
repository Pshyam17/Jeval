"""Run on the cluster login node. Results recorded in capstone/analysis/e11_truncation.json"""
import json, glob, statistics as st
from tokenizers import Tokenizer
H = "/scratch/shyamsundar.p/jeval-cache/hf/hub/"
q = Tokenizer.from_file(glob.glob(H + "models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a3545*/tokenizer.json")[0])
b = Tokenizer.from_file(glob.glob(H + "models--BAAI--bge-base-en-v1.5/snapshots/a5beb1e3*/tokenizer.json")[0])
r = []
with open("/scratch/shyamsundar.p/runs/locomo-r50-s0/candidates.jsonl") as f:
    for l in f:
        x = json.loads(l)["text"]; r.append(len(q.encode(x).ids) / max(1, len(x.split())))
r.sort()
print("qwen tokens/word on candidates: mean %.3f p99 %.3f max %.3f share>1.6 %.4f" % (st.mean(r), r[int(.99*len(r))], r[-1], sum(v > 1.6 for v in r)/len(r)))
s = [json.loads(l) for l in open("/scratch/shyamsundar.p/runs/locomo-r50-s0/segments.jsonl")]
m = max(s, key=lambda x: x["words"])
print("longest segment words", m["words"], "bge tokens incl specials", len(b.encode(m["original"]).ids))
