import numpy as np
import pytest

from jeval_v2.compressor_probe import auc, content_words, evidence_ids, kept_share, oof, tokens_in, turn_spans

pytest.importorskip("sklearn")


def test_content_words_drop_speaker_and_stopwords():
    assert content_words("Ann: Yeah, I adopted a puppy named Biscuit in May!") == {"adopted", "puppy", "named", "biscuit", "may"}


def test_kept_share_averages_over_compressions():
    turn = "Ann: adopted puppy Biscuit"
    assert kept_share(turn, ["Ann adopted a puppy, Biscuit.", "Ann got a dog."]) == pytest.approx((1 + 0) / 2)
    assert np.isnan(kept_share("Ann: yeah", ["x"]))


def test_evidence_ids_skip_adversarial_and_split_joined_ids():
    samples = [{"sample_id": "s1", "qa": [{"category": 1, "evidence": ["D1:3; D1:4"]},
                                         {"category": 5, "evidence": ["D2:1"]}]}]
    assert evidence_ids(samples) == {("s1", "D1:3"), ("s1", "D1:4")}


def test_turn_spans_cover_each_turn_in_the_prompt_including_multiline_turns():
    original = "[Session 1, May]\nAnn: hi\nBo: hello there\nsecond line\nAnn: bye"
    prompt = "PREFIX\n" + original + "\nSUFFIX"
    spans = turn_spans(original, prompt.index(original), ("Ann", "Bo"))
    assert [prompt[a:b] for a, b, _ in spans] == ["Ann: hi", "Bo: hello there\nsecond line", "Ann: bye"]
    assert [text for _, _, text in spans] == ["Ann: hi", "Bo: hello there\nsecond line", "Ann: bye"]
    spans = [(a, b) for a, b, _ in spans]
    offsets = [(0, 6), (7, 23), (24, 27), (27, 30), (31, 33), (33, 48)]
    assert tokens_in(offsets, spans[0]) == [2, 3]


def test_oof_recovers_a_planted_signal_and_does_not_leak_across_conversations():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(5), 80)
    X = rng.normal(size=(400, 20))
    y = (X[:, 0] + 0.3 * rng.normal(size=400) > 0).astype(float)
    assert auc(oof(X, y, groups), y.astype(bool)) > 0.9
    # a label that is pure conversation identity cannot be predicted for an unseen conversation
    X_id = np.eye(5)[groups] + 0.01 * rng.normal(size=(400, 5))
    y_id = (groups % 2).astype(float)
    assert auc(oof(X_id, y_id, groups), y_id.astype(bool)) < 0.75
