# STALE (marked 2026-12-14): EPE-vs-cosine side study (E00-E11). Nothing on the E15/E16 compressor path uses this. See jeval_v2/STALE.md.
import numpy as np
import pytest

from jeval_v2.locomo import pair_id
from jeval_v2.selection_diff import describe, kept, picks


def test_kept_ignores_the_session_header():
    original = "[Session 1, 8 May 2023]\nAnna met Ben on 3 May."
    assert kept(original, "[Session 1, 8 May 2023]\nAnna met.", r"\b[A-Z][a-z]+\b") == pytest.approx(1 / 3)
    assert kept(original, "x\nmet on 3", r"\d+") == 1.0
    assert np.isnan(kept("h\nno digits", "h\nnone", r"\d+"))


def test_picks_score_each_segment_with_its_own_scores():
    segments = [{"id": f"s{i}", "original": "h\none two three four", "words": 4} for i in range(2)]
    candidates = [{"segment_id": s["id"], "cand": c, "text": "h one"} for s in segments for c in range(2)]
    # s0: cosine prefers 0, EPE prefers 1; s1: both prefer 0
    raw = {("s0", 0): (0.1, 0.9), ("s0", 1): (0.2, 0.1), ("s1", 0): (0.1, 0.1), ("s1", 1): (0.3, 0.3)}
    scores = {pair_id(s, c): {"cosine": a, "epe": b} for (s, c), (a, b) in raw.items()}
    rows = picks(segments, candidates, scores, ratio=0.5, tolerance=0.5)
    assert [(r["cosine"]["cand"], r["epe"]["cand"]) for r in rows] == [(0, 1), (0, 0)]
    out, differing = describe(rows)
    assert differing == {"s0"}
    # the EPE pick has the lower EPE on its own segment, not on the last segment scored
    assert out["on_differing_segments"]["epe_score"] == {"cosine_pick": 0.9, "epe_pick": 0.1}
