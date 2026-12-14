import numpy as np
import pytest

from jeval_v2.horizon_lens import (BIN_NAMES, auc, bins_for, contains, conversation, excluded, folds,
                                   gate_stat, middle_half, turn_token_spans, windows)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def tiny_model(layers=2, d=16):
    config = transformers.Qwen3Config(vocab_size=50, hidden_size=d, intermediate_size=32, num_hidden_layers=layers,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                      max_position_embeddings=128, tie_word_embeddings=False)
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(config).double().eval().requires_grad_(False)


def brute(model, ids, w, K):
    """Per row, layer, source t: sum over targets t' in the last K of d (w . h_final,t') / d h_l,t, one target at
    a time."""
    from jeval_v2.jlens import run_layers
    T = ids.shape[1]
    out = torch.zeros(w.shape[0], 2, T, w.shape[1], dtype=torch.float64)
    for k in range(w.shape[0]):
        for tp in range(T - K, T):
            hidden, _ = run_layers(model, ids, grad=True)
            (hidden[2][0, tp] @ w[k]).backward()
            for l in (1, 2):
                out[k, l - 1] += hidden[l].grad[0]
    return out


@pytest.mark.parametrize("batch", [1, 3])
def test_binned_vjp_matches_brute_force(batch):
    from jeval_v2.horizon_lens import binned_vjp
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9, 4, 2, 8, 5, 6, 11]])
    w = torch.randn(4, 16, dtype=torch.float64)
    K = 3
    sums, pairs = binned_vjp(model, ids, w, K, batch)
    ref = brute(model, ids, w, K)
    bins, n = bins_for(ids.shape[1], K)
    for b in range(len(BIN_NAMES)):
        expected = ref[:, :, torch.as_tensor(bins == b)].sum(2)
        assert torch.allclose(sums[:, :, b], expected, atol=1e-8)
        assert pairs[b] == n[bins == b].sum()


def test_all_bins_with_full_window_equal_the_standard_lens():
    """K = T - 1 makes every position after the sink a target: summed over bins, it is E12's all-target lens."""
    from jeval_v2.horizon_lens import binned_vjp
    from jeval_v2.jlens import vjp_sums
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9, 4, 2]])
    w = torch.randn(5, 16, dtype=torch.float64)
    sums, pairs = binned_vjp(model, ids, w, ids.shape[1] - 1, 2)
    ref, ref_pairs = vjp_sums(model, ids, w, "all")
    assert pairs.sum() == ref_pairs == 15
    assert torch.allclose(sums.sum(2).permute(1, 0, 2), ref, atol=1e-8)


def test_bins_and_pair_counts():
    bins, pairs = bins_for(T=3000, K=128)
    assert bins[0] == -1 and pairs[0] == 0
    d = (3000 - 128) - np.arange(3000)
    assert (bins[1:][d[1:] < 64] == 0).all() and (bins[(d >= 64) & (d < 512)] == 1).all()
    assert (bins[(d >= 512) & (d < 2048)] == 2).all() and (bins[(d >= 2048)][1:] == 3).all()
    assert pairs[3000 - 128 - 1] == 128 and pairs[2999] == 1  # inside the window: targets at or after t


def test_conversation_spans_and_token_spans():
    sample = {"conversation": {"speaker_a": "A", "speaker_b": "B", "session_1_date_time": "1 May",
                               "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "hi there"},
                                             {"speaker": "B", "dia_id": "D1:2", "text": "went to Boston"}],
                               "session_2_date_time": "2 May",
                               "session_2": [{"speaker": "A", "dia_id": "D2:1", "text": "nice"}]}}
    text, turns = conversation(sample)
    for t in turns:
        assert text[t["start"]:t["end"]] == t["text"]
    assert [t["dia_id"] for t in turns] == ["D1:1", "D1:2", "D2:1"]
    # character-level "tokens": each character is a token
    offsets = [(i, i + 1) for i in range(len(text))]
    spans = turn_token_spans(offsets, turns)
    assert all((s, e) == (t["start"], t["end"]) for (s, e), t in zip(spans, turns))
    # the last turn of session 1 stops before session 2's header
    assert "[Session 2" not in text[spans[1][0]:spans[1][1]]


def test_windows_cut_at_turn_starts_and_cover_everything():
    starts = [5, 20, 40, 41, 70, 95]
    ws = windows(starts, 100, 30)
    assert ws[0][0] == 0 and ws[-1][1] == 100
    assert all(b - a <= 30 for a, b in ws)
    assert all(b == c for (_, b), (c, _) in zip(ws, ws[1:]))
    assert all(a in [0] + starts for a, _ in ws)


def test_excluded_drops_the_word_and_its_neighbours():
    text = "Caroline went to Boston. boston!"
    offsets = [(0, 8), (8, 13), (13, 16), (16, 23), (23, 24), (24, 31), (31, 32)]
    assert excluded(text, offsets, "Boston") == {2, 3, 4, 5, 6}  # the word, the token before and the one after
    assert contains("She loves Boston.", "boston") and not contains("Bostonian", "Boston")


def test_auc_with_ties_and_folds():
    assert auc([3, 4], [1, 2]) == 1.0
    assert auc([1, 2], [3, 4]) == 0.0
    assert auc([1, 1], [1, 1]) == 0.5
    assert auc([2, 3], [1, 2]) == pytest.approx(0.875)
    f = folds([{"sample_id": f"c{i}"} for i in range(10)], seed=0)
    assert len(f[0]) == len(f[1]) == 5 and not set(f[0]) & set(f[1])


def test_middle_half_and_gate_stat():
    assert [l + 1 for l in middle_half(28)] == list(range(8, 22))
    assert [l + 1 for l in middle_half(36)] == list(range(10, 28))
    m = np.full((28, 5), 0.5)
    m[:, 2] = m[:, 3] = 0.6
    assert gate_stat({"a": m, "b": m}) == pytest.approx(0.1)


class WordTokenizer:
    """Each word, with its leading space, is one token; ids are assigned on first sight."""

    def __init__(self):
        self.vocab = {}

    def encode(self, text, add_special_tokens=False):
        import re
        return [self.vocab.setdefault(w, len(self.vocab)) for w in re.findall(r" ?\S+", text)]


def test_answer_words_and_readout_tokens():
    from jeval_v2.horizon_lens import answer_word, readout_tokens
    texts = {"D1:2": "Bo: I moved to Boston last May", "D1:3": "Al: the lake was cold"}
    assert answer_word({"answer": "Boston", "evidence": ["D1:2"]}, texts) == "Boston"
    assert answer_word({"answer": "in boston", "evidence": ["D1:2"]}, texts) == "Boston"  # casing from the turn
    assert answer_word({"answer": "the lake", "evidence": ["D1:2"]}, texts) is None  # first content word only
    sample = {"sample_id": "c1", "conversation": {"speaker_a": "Al", "speaker_b": "Bo", "session_1_date_time": "May",
              "session_1": [{"speaker": "Bo", "dia_id": "D1:2", "text": "I moved to Boston last May"},
                            {"speaker": "Al", "dia_id": "D1:3", "text": "the lake was cold"}]},
              "qa": [{"question": "Where?", "answer": "Boston", "category": 4, "evidence": ["D1:2"]},
                     {"question": "What?", "answer": "lake", "category": 1, "evidence": ["D1:3"]},
                     {"question": "Adv", "answer": "lake", "category": 5, "evidence": ["D1:3"]}]}
    tokens, questions, dropped = readout_tokens([sample], WordTokenizer(), cap=1, seed=0)
    answers = [t for t in tokens if t["kind"] == "answer"]
    assert len(answers) == 1 and len(questions) == 1  # cap of one answer token; the adversarial question is skipped
    assert {t["kind"] for t in tokens} == {"answer", "rule", "hedge", "neutral"} and not dropped


@pytest.mark.parametrize("batch", [1, 2])
def test_binned_vjp_far_bins_match_brute_force(monkeypatch, batch):
    """With bin edges shrunk to (2, 4, 6), a 12-token context fills all four bins, so bins 1-3 are checked too."""
    import jeval_v2.horizon_lens as hl
    monkeypatch.setattr(hl, "BIN_EDGES", (2, 4, 6))
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9, 4, 2, 8, 5, 6, 11, 12, 13]])
    w = torch.randn(3, 16, dtype=torch.float64)
    K = 3
    sums, pairs = hl.binned_vjp(model, ids, w, K, batch)
    ref = brute(model, ids, w, K)
    bins, n = hl.bins_for(ids.shape[1], K)
    assert all((bins == b).any() for b in range(4))
    for b in range(4):
        assert torch.allclose(sums[:, :, b], ref[:, :, torch.as_tensor(bins == b)].sum(2), atol=1e-8)
        assert pairs[b] == n[bins == b].sum() > 0


def test_empty_bin_and_speaker_prefix():
    from jeval_v2.horizon_lens import content, nan_to_none
    assert np.isnan(auc([0.5, np.nan], [0.1]))  # an empty bin is missing, not a tie at 0.5
    assert nan_to_none({"a": [1.0, float("nan")]}) == {"a": [1.0, None]}
    assert content("Melanie: I painted a lake") == "I painted a lake"
    assert not contains(content("Melanie: I painted a lake"), "Melanie")


def test_multi_token_answer_words_are_skipped():
    from jeval_v2.horizon_lens import readout_tokens

    class DigitTokenizer(WordTokenizer):  # numbers split into a space and digits, as in Qwen
        def encode(self, text, add_special_tokens=False):
            if any(ch.isdigit() for ch in text):
                return [self.vocab.setdefault(p, len(self.vocab)) for p in [" ", *text.strip()]]
            return super().encode(text, add_special_tokens)

    sample = {"sample_id": "c1", "conversation": {"speaker_a": "Al", "speaker_b": "Bo", "session_1_date_time": "May",
              "session_1": [{"speaker": "Bo", "dia_id": "D1:2", "text": "I moved to Boston in 2022"}]},
              "qa": [{"question": "When?", "answer": "2022", "category": 2, "evidence": ["D1:2"]},
                     {"question": "Where?", "answer": "Boston", "category": 4, "evidence": ["D1:2"]}]}
    tokens, questions, _ = readout_tokens([sample], DigitTokenizer(), cap=10, seed=0)
    assert [t["word"] for t in tokens if t["kind"] == "answer"] == ["Boston"] and list(questions) == ["c1:1"]
