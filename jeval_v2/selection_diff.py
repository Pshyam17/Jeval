# STALE (marked 2026-12-14): EPE-vs-cosine side study (E00-E11). Nothing on the E15/E16 compressor path uses this. See jeval_v2/STALE.md.
"""Where cosine and EPE pick different candidates: what differs, and the questions whose evidence lies there.

Post hoc and secondary: the split by evidence location was chosen after the E11 result, and it uses
LoCoMo's own evidence dialogue IDs, which the selection never saw.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jeval_v2.locomo import eligible, pair_id, read_jsonl, score_answer

WORD = re.compile(r"[a-z0-9']+")


def body(text):
    """Drop the [Session n, date] header line."""
    return text.split("\n", 1)[1] if "\n" in text else text


def kept(original, compressed, pattern):
    """Fraction of the original's distinct matches of pattern that the compression keeps."""
    source = set(re.findall(pattern, body(original)))
    return len(source & set(re.findall(pattern, body(compressed)))) / len(source) if source else np.nan


def picks(segments, candidates, scores, ratio, tolerance):
    """Re-run the E11 cosine and EPE selection with locomo.select's band rule."""
    by_segment = defaultdict(list)
    for cand in candidates:
        by_segment[cand["segment_id"]].append(cand)
    rows = []
    for seg in segments:
        pool, fell = eligible(sorted(by_segment[seg["id"]], key=lambda c: c["cand"]), ratio * seg["words"], tolerance)
        score = lambda c, key, seg_id=seg["id"]: scores[pair_id(seg_id, c["cand"])][key]
        cosine = min(pool, key=lambda c: score(c, "cosine"))
        epe = min(pool, key=lambda c: score(c, "epe"))
        gaps = sorted(score(c, "cosine") for c in pool)
        rows.append({"segment": seg, "cosine": cosine, "epe": epe, "fallback": fell, "pool": len(pool),
                     "cosine_gap": gaps[1] - gaps[0] if len(gaps) > 1 else np.nan,
                     "epe_rank_under_cosine": sorted(pool, key=lambda c: score(c, "cosine")).index(epe),
                     "score": score})
    return rows


def describe(rows):
    same = [r for r in rows if r["cosine"]["cand"] == r["epe"]["cand"]]
    diff = [r for r in rows if r["cosine"]["cand"] != r["epe"]["cand"]]
    mean = lambda xs: float(np.nanmean(xs))
    out = {"segments": len(rows), "differ": len(diff),
           "cosine_top2_gap": {"differ": mean([r["cosine_gap"] for r in diff]), "same": mean([r["cosine_gap"] for r in same])},
           "fallback": {"differ": mean([r["fallback"] for r in diff]), "same": mean([r["fallback"] for r in same])},
           "epe_pick_rank_under_cosine": dict(sorted(Counter(r["epe_rank_under_cosine"] for r in diff).items()))}
    features = {
        "words": lambda o, c: len(c.split()),
        "original_words_kept": lambda o, c: kept(o.lower(), c.lower(), WORD.pattern),
        "capitalised_words_kept": lambda o, c: kept(o, c, r"\b[A-Z][a-z]+\b"),
        "numbers_kept": lambda o, c: kept(o, c, r"\d+"),
    }
    out["on_differing_segments"] = {}
    for name, feature in features.items():
        a = [feature(r["segment"]["original"], r["cosine"]["text"]) for r in diff]
        b = [feature(r["segment"]["original"], r["epe"]["text"]) for r in diff]
        out["on_differing_segments"][name] = {"cosine_pick": mean(a), "epe_pick": mean(b)}
    for key in ("cosine", "epe"):
        a = [r["score"](r["cosine"], key) for r in diff]
        b = [r["score"](r["epe"], key) for r in diff]
        out["on_differing_segments"][f"{key}_score"] = {"cosine_pick": mean(a), "epe_pick": mean(b)}
    return out, {r["segment"]["id"] for r in diff}


def questions(predictions, samples, segments, differing, bootstrap, seed):
    """EPE minus cosine F1 for questions with evidence in a differing segment, and for the rest."""
    evidence = {f"{s['sample_id']}:{i}": set(q.get("evidence", [])) for s in samples for i, q in enumerate(s["qa"])}
    where = {(s["group_id"], d): s["id"] for s in segments for d in s["dia_ids"]}
    f1, meta = defaultdict(dict), {}
    for p in predictions:
        f1[p["id"]][p["arm"]] = score_answer(p["prediction"], p["gold"], p["category"])
        meta[p["id"]] = p
    split = {"evidence_in_differing_segment": [], "evidence_elsewhere": []}
    for q in f1:
        hit = {where.get((meta[q]["group_id"], d)) for d in evidence[q]} & differing
        split["evidence_in_differing_segment" if hit else "evidence_elsewhere"].append(q)
    rng = np.random.default_rng(seed)
    out = {}
    for name, qs in split.items():
        delta = [f1[q]["epe"] - f1[q]["cosine"] for q in qs]
        by_group = defaultdict(list)
        for q, d in zip(qs, delta):
            by_group[meta[q]["group_id"]].append(d)
        groups = sorted(by_group)
        draws = [np.mean([d for g in rng.choice(groups, len(groups)) for d in by_group[g]]) for _ in range(bootstrap)]
        out[name] = {"questions": len(qs), "epe": float(np.mean([f1[q]["epe"] for q in qs])),
                     "cosine": float(np.mean([f1[q]["cosine"] for q in qs])),
                     "original": float(np.mean([f1[q]["original"] for q in qs])),
                     "epe_minus_cosine": float(np.mean(delta)),
                     "interval_95": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
                     "epe_better": sum(d > 0 for d in delta), "cosine_better": sum(d < 0 for d in delta),
                     "tie": sum(d == 0 for d in delta)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="E11 run directory")
    parser.add_argument("--locomo", required=True, help="locomo10.json, for evidence dialogue IDs")
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--tolerance", type=float, default=0.25)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run = Path(args.run_dir)
    scores = {}
    for path in sorted(run.glob("fold-*/scores.jsonl")):
        for row in read_jsonl(path):
            scores[row["id"]] = row
    segments = read_jsonl(run / "segments.jsonl")
    rows = picks(segments, read_jsonl(run / "candidates.jsonl"), scores, args.ratio, args.tolerance)
    out, differing = describe(rows)
    out["questions"] = questions(read_jsonl(run / "predictions.jsonl"),
                                 json.loads(Path(args.locomo).read_text(encoding="utf-8")),
                                 segments, differing, args.bootstrap, args.seed)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
