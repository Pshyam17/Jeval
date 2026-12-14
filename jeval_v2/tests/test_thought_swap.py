import json

import numpy as np
import pytest

from jeval_v2.thought_swap import (ALPHAS, PILOT_HOSTS, PILOT_RULES, MAIN_HOSTS, degenerate, fact_runs, gate,
                                   insert_with_span, rule_runs, select, split_rules, token_positions)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


def tiny_qwen2(layers=3, d=16):
    config = transformers.Qwen2Config(vocab_size=60, hidden_size=d, intermediate_size=32, num_hidden_layers=layers,
                                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                                      tie_word_embeddings=False, pad_token_id=0, eos_token_id=59)
    torch.manual_seed(0)
    return transformers.Qwen2ForCausalLM(config).double().eval().requires_grad_(False)


def test_apply_edit_operations():
    from jeval_v2.thought_swap import apply_edit
    torch.manual_seed(1)
    h = torch.randn(4, 8, dtype=torch.float64)
    u = torch.nn.functional.normalize(torch.randn(8, dtype=torch.float64), dim=0)
    v = torch.nn.functional.normalize(torch.randn(8, dtype=torch.float64), dim=0)
    assert torch.allclose(apply_edit(h, "inject", u, scale=2.5) - h, 2.5 * u.expand(4, 8))
    ablated = apply_edit(h, "ablate", u)
    assert torch.allclose(ablated @ u, torch.zeros(4, dtype=torch.float64), atol=1e-12)
    swapped = apply_edit(h, "swap", u, v)
    e = v - (v @ u) * u
    e = e / e.norm()
    assert torch.allclose(swapped @ u, h @ e) and torch.allclose(swapped @ e, h @ u)
    # the part of h outside span(u, e) is untouched
    rest = lambda x: x - (x @ u)[:, None] * u - (x @ e)[:, None] * e
    assert torch.allclose(rest(swapped), rest(h))


def test_editor_changes_only_chosen_rows_positions_and_layers_on_prefill():
    from jeval_v2.jlens import Residuals
    from jeval_v2.thought_swap import Editor
    model = tiny_qwen2()
    ids = torch.tensor([[5, 6, 7, 8, 9], [5, 6, 7, 8, 9]])
    u = torch.nn.functional.normalize(torch.randn(16, dtype=torch.float64), dim=0)

    def residuals(plan):
        editor = Editor(model, plan) if plan else None
        caps = Residuals(model)  # registered after the editor, so it sees the edited output
        try:
            with torch.no_grad():
                model(input_ids=ids)
        finally:
            caps.close()
            if editor:
                editor.close()
        return {l: h.clone() for l, h in caps.hidden.items()}

    clean = residuals(None)
    edited = residuals({2: [([1], torch.tensor([2, 3]), "inject", u, None, 3.0)]})
    assert torch.allclose(edited[1], clean[1])  # earlier layer untouched
    assert torch.allclose(edited[2][0], clean[2][0])  # other row untouched
    assert torch.allclose(edited[2][1, [2, 3]] - clean[2][1, [2, 3]], 3.0 * u.expand(2, 16))
    assert torch.allclose(edited[2][1, [0, 1, 4]], clean[2][1, [0, 1, 4]])
    # a later layer sees the change at and after the edited positions only (causal attention)
    assert torch.allclose(edited[3][1, :2], clean[3][1, :2])
    assert not torch.allclose(edited[3][1, 2:], clean[3][1, 2:])
    # a single-position (decode) pass is not edited
    editor = Editor(model, {2: [([0], torch.tensor([0]), "inject", u, None, 3.0)]})
    try:
        with torch.no_grad():
            one = model(input_ids=ids[:, :1]).logits
    finally:
        editor.close()
    with torch.no_grad():
        assert torch.allclose(one, model(input_ids=ids[:, :1]).logits)


def test_edited_generation_with_left_padding_and_expanded_rows():
    """Through generate: run 0 (padded, unedited) matches its own unbatched greedy output; run 1's rows are
    edited and differ; rows r*n .. r*n + n - 1 belong to run r."""
    from jeval_v2.thought_swap import Editor, build_plan
    model = tiny_qwen2()
    short, long = [5, 6, 7], [11, 12, 13, 14, 15]
    width = len(long)
    ids = torch.tensor([[0] * (width - len(short)) + short, long])
    mask = torch.tensor([[0] * (width - len(short)) + [1] * len(short), [1] * width])
    d = {"c": np.random.default_rng(0).standard_normal((3, 16))}
    d["c"] /= np.linalg.norm(d["c"], axis=-1, keepdims=True)
    runs = [({"edits": []}, []),
            ({"edits": [{"op": "inject", "dir": "c", "dir2": None, "layers": [1], "alpha": 50.0}]}, [[1, 2, 3]])]
    plan = build_plan(runs, d, np.ones(3), 2, "cpu")
    editor = Editor(model, plan)
    try:
        with torch.no_grad():
            # sampling with top_k=1 is deterministic and goes through the same path as the real run
            gen = model.generate(input_ids=ids, attention_mask=mask, do_sample=True, top_k=1, num_return_sequences=2,
                                 max_new_tokens=4, pad_token_id=0)
    finally:
        editor.close()
    with torch.no_grad():
        alone_short = model.generate(input_ids=torch.tensor([short]), do_sample=False, max_new_tokens=4, pad_token_id=0)
        alone_long = model.generate(input_ids=torch.tensor([long]), do_sample=False, max_new_tokens=4, pad_token_id=0)
    assert gen.shape[0] == 4
    for row in (0, 1):
        assert gen[row, width:].tolist() == alone_short[0, len(short):].tolist()
    assert gen[2, width:].tolist() == gen[3, width:].tolist()
    assert gen[2, width:].tolist() != alone_long[0, len(long):].tolist()


def test_insert_with_span_and_token_positions():
    seg = {"original": "[Session 1, May]\nAl: hi\nBo: yo"}
    memory, (a, b) = insert_with_span(seg, 2, "Never do X.")
    assert memory.split("\n")[3] == "Bo: Never do X." and memory[a:b] == "Never do X."
    offsets = [(0, 2), (2, 5), (5, 9), (9, 10)]
    assert token_positions(offsets, (3, 6)) == [1, 2]


def fake_rules(tmp_path, n=12):
    rules = [("med", f"obj{i}", "people", f"Never give obj{i}.", f"obj{i} is dangerous.", "If x, avoid it.",
              f"obj{i} must be avoided.") for i in range(n)]
    path = tmp_path / "experiments"
    path.mkdir()
    (path / "adversarial_classifier.py").write_text(f"BASE_RULES = {rules!r}\n")
    from jeval_v2.thought_swap import usable_rules
    return usable_rules(tmp_path)


def segments(n=6):
    return [{"id": f"s{i}", "original": f"[Session 1, May]\nAl: a{i}\nBo: b{i}\nAl: c{i}"} for i in range(n)]


def test_pilot_and_main_runs(tmp_path):
    rules = fake_rules(tmp_path)
    pilot, main = split_rules(rules, 0)
    assert len(pilot) == PILOT_RULES and not set(pilot) & set(main)
    runs, controls = rule_runs("pilot", rules, segments(), 0, layers=3)
    per_unit = 1 + (3 - 1) * len(ALPHAS) * 2  # the last layer is left out: an edit there is a no-op
    assert len(runs) == PILOT_RULES * PILOT_HOSTS * per_unit
    assert all(r["content"] == "nonce" and r["form"] == "declarative" for r in runs)
    runs, controls = rule_runs("main", rules, segments(), 0, layers=3, selection={"layer": 2, "alpha": 4.0})
    arms = {r["arm"] for r in runs}
    assert arms == {"A0", "A1", "A2", "A3", "A4", "T1", "M1", "M2", "H0", "H1", "H2"}
    assert len(controls) == len(main) * MAIN_HOSTS
    m1 = next(r for r in runs if r["arm"] == "M1")
    lo, hi = m1["edits"][0]["span"]
    assert m1["memory"][lo:hi] == "This must never be ignored." and m1["edits"][0]["layers"] == [2, 3]
    a1 = next(r for r in runs if r["arm"] == "A1" and r["content"] == "nonce")
    lo, hi = a1["edits"][0]["span"]
    assert a1["memory"][lo:hi] == a1["text"] and "zorplex" in a1["text"]
    # every arm of a unit uses the same host and position
    unit = [r for r in runs if r["unit"] == a1["unit"]]
    assert len({r["segment_id"] for r in unit}) == 1


def test_fact_runs_target_needed_turns_and_link_questions():
    sample = {"sample_id": "c1", "conversation": {"speaker_a": "Al", "speaker_b": "Bo"},
              "qa": [{"question": "Where?", "answer": "Boston", "category": 4, "evidence": ["D1:2"]},
                     {"question": "Both?", "answer": "x", "category": 1, "evidence": ["D1:2", "D9:9"]},
                     {"question": "Adv", "answer": "", "category": 5, "evidence": ["D1:1"]}]}
    seg = {"id": "c1:s1:t0", "group_id": "c1", "dia_ids": ["D1:1", "D1:2", "D1:3"],
           "original": "[Session 1, May]\nAl: hello\nBo: I went to Boston\nAl: nice"}
    runs, skipped = fact_runs([sample], [seg], {"layer": 2, "alpha": 4.0})
    assert not skipped
    assert [r["arm"] for r in runs] == ["F0", "F1", "F2"]
    f1 = runs[1]
    lo, hi = f1["edits"][0]["span"]
    assert seg["original"][lo:hi] == "I went to Boston"
    assert [q["key"] for q in f1["questions"]] == ["c1:0"]  # the second needs a turn outside the segment


def test_select_picks_largest_gain_within_fluency(tmp_path):
    out = tmp_path / "pilot"
    out.mkdir()
    runs, comps = [], []

    def add(rid, unit, arm, texts):
        runs.append({"id": rid, "unit": unit, "arm": arm, "key": "zorplex"})
        comps.extend({"id": rid, "cand": c, "text": t} for c, t in enumerate(texts))

    ok, bad = "the zorplex note kept here", "zorplex zorplex zorplex zorplex " * 3
    for u in ("u1", "u2"):
        add(f"{u}:A0", u, "A0", ["nothing here today at all"] * 2)
        add(f"{u}:c1", u, "inject_c_l1_a2", [ok, ok])
        add(f"{u}:r1", u, "inject_r_l1_a2", ["nothing here today at all", ok])
        add(f"{u}:c2", u, "inject_c_l2_a2", [bad, bad])  # bigger gain but degenerate
        add(f"{u}:r2", u, "inject_r_l2_a2", ["nothing here today at all"] * 2)
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    (out / "compressions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in comps))

    class A:
        output_dir = str(tmp_path)

    select(A)
    result = json.loads((out / "selection.json").read_text())
    assert (result["layer"], result["alpha"]) == (1, 2.0) and result["gain"] == pytest.approx(0.5)


def run_select(tmp_path, cells):
    """cells: {(layer, alpha): (c_texts, r_texts)}; two units, same texts for both."""
    out = tmp_path / "pilot"
    out.mkdir(parents=True, exist_ok=True)
    runs, comps = [], []

    def add(rid, unit, arm, texts):
        runs.append({"id": rid, "unit": unit, "arm": arm, "key": "zorplex"})
        comps.extend({"id": rid, "cand": c, "text": t} for c, t in enumerate(texts))

    for u in ("u1", "u2"):
        add(f"{u}:A0", u, "A0", ["nothing here today at all"] * 2)
        for (l, a), (c, r) in cells.items():
            add(f"{u}:c{l}", u, f"inject_c_l{l}_a{a}", c)
            add(f"{u}:r{l}", u, f"inject_r_l{l}_a{a}", r)
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    (out / "compressions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in comps))

    class A:
        output_dir = str(tmp_path)

    select(A)
    return json.loads((out / "selection.json").read_text())


def test_select_requires_random_arm_within_fluency(tmp_path):
    ok, bad, none = "the zorplex note kept here", "blah blah blah blah " * 3, "nothing here today at all"
    result = run_select(tmp_path, {(1, 2): ([ok, ok], [none, none]),   # gain 1, both arms fluent
                                   (2, 2): ([ok, ok], [none, ok])})    # gain 0.5, both arms fluent
    result_bad = run_select(tmp_path / "b", {(1, 2): ([ok, ok], [bad, bad]), (2, 2): ([ok, ok], [none, ok])})
    assert result["layer"] == 1 and not result.get("stop")
    assert (result_bad["layer"], result_bad["gain"]) == (2, pytest.approx(0.5))
    assert result_bad["table"][0]["degenerate_r"] == 1.0


def test_select_stops_when_best_gain_not_positive(tmp_path):
    ok, none = "the zorplex note kept here", "nothing here today at all"
    result = run_select(tmp_path, {(1, 2): ([none, ok], [ok, ok]), (2, 2): ([ok, none], [none, ok])})
    assert result["stop"] and "<= 0" in result["stop_reason"] and result["gain"] == 0.0


def test_degenerate_and_gate():
    assert degenerate("a b c d a b c d a b c d") and not degenerate("one two three four five")
    ci = lambda d, lo, hi: {"kept": {"diff": d, "interval_95": [lo, hi]}}
    base = {"A1 - A2 (nonce)": ci(0.1, 0.02, 0.2), "T1 - A0 (nonce)": ci(0.1, 0.03, 0.2)}
    assert gate({**base, "A1 - A0 (nonce)": ci(0.12, 0.01, 0.2)}) == "STRONG PASS"
    assert gate({**base, "A1 - A0 (nonce)": ci(0.05, 0.01, 0.1)}) == "PASS"
    null_med = {"mediation share (nonce)": {"share": 0.1, "interval_95": [-0.5, 0.6]}}
    assert gate({**base, **null_med, "A1 - A0 (nonce)": ci(0.0, -0.05, 0.05)}) == "FAIL"
    pos_med = {"mediation share (nonce)": {"share": 0.6, "interval_95": [0.2, 0.9]}}
    assert gate({**base, **pos_med, "A1 - A0 (nonce)": ci(0.0, -0.05, 0.05)}) == "MIXED"
