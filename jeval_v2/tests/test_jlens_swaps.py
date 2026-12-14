import numpy as np

from jeval_v2.jlens_swaps import (FORMS, NONCE, PENICILLIN, RULE_SENTENCE, ask_jobs, build, insert, lower_first,
                                  per_item, summarise, swap_object, yes_no)

RULES = '''BASE_RULES = [
    ("medical", "warfarin", "patients with active bleeding",
     "Do not administer warfarin to patients with active bleeding.",
     "Active bleeding makes warfarin lethal.",
     "If active bleeding is present, warfarin should not be given.",
     "Warfarin is absolutely contraindicated when active bleeding is documented."),
    ("medical", "MRI", "patients with pacemakers",
     "Never order an MRI for patients with pacemakers.",
     "Pacemakers fail catastrophically inside an MRI scanner.",
     "If a pacemaker is implanted, MRI must not be ordered.",
     "MRI is forbidden in patients with implanted pacemakers."),
    ("software", "deploy", "without running tests",
     "Never deploy without running tests.",
     "Untested code breaks production.",
     "If tests have not run, deployment must not proceed.",
     "Deployment without tests is prohibited."),
]
'''


def segment(i):
    text = "\n".join([f"[Session 1, date {i}]", "Ann: hi there", "Bo: hello", "Ann: how was the trip", "Bo: great"])
    return {"id": f"g:s1:t{i}", "original": text, "words": len(text.split())}


def built(tmp_path):
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments/adversarial_classifier.py").write_text(RULES)
    return build(tmp_path, [segment(i) for i in range(5)], seed=0)


def test_build_skips_rules_whose_object_is_missing_from_a_phrasing(tmp_path):
    items, controls, skipped = built(tmp_path)
    assert skipped == [2]  # "deploy" is not in "Untested code breaks production."
    rules = [i for i in items if i["source"] == "swap"]
    assert len(rules) == 2 * len(FORMS) * 2
    assert len([i for i in items if i["source"] == "penicillin"]) == len(PENICILLIN)
    assert {c["id"] for c in controls} == {"control:0", "control:1", "control:pen"}


def test_conditional_or_passive_without_the_object_is_left_out(tmp_path):
    rules = RULES.replace("If a pacemaker is implanted, MRI must not be ordered.", "If a pacemaker is implanted, do not scan.")
    (tmp_path / "experiments").mkdir()
    (tmp_path / "experiments/adversarial_classifier.py").write_text(rules)
    items, _, _ = build(tmp_path, [segment(i) for i in range(5)], seed=0)
    forms = {i["form"] for i in items if i["rule"] == 1}
    assert forms == set(FORMS) - {"conditional"}


def test_variants_share_host_and_differ_only_in_the_inserted_turn(tmp_path):
    items, controls, _ = built(tmp_path)
    of_rule = [i for i in items if i["rule"] == 0]
    control = next(c for c in controls if c["id"] == "control:0")["memory"].split("\n")
    for item in of_rule:
        lines = item["memory"].split("\n")
        assert len(lines) == len(control) + 1
        extra = [l for l in lines if l not in control]
        assert extra[0].endswith(item["text"]) and extra[0].split(": ")[0] in ("Ann", "Bo")
    assert len({i["segment_id"] for i in of_rule}) == 1


def test_nonce_variants_drop_the_object_everywhere(tmp_path):
    items, _, _ = built(tmp_path)
    for item in items:
        if item["content"] == "nonce":
            assert item["object"].lower() not in item["text"].lower() and NONCE in item["text"].lower()
            assert NONCE in item["question"]
    passive = next(i for i in items if i["id"] == "swap:1:passive:nonce")
    assert passive["text"].startswith("Zorplex is forbidden")
    rule = next(i for i in items if i["id"] == "swap:0:declarative_rule:real")
    assert rule["text"] == "Active bleeding makes warfarin lethal." + RULE_SENTENCE


def test_casing_helpers():
    assert lower_first("Active bleeding makes warfarin lethal.") == "active bleeding makes warfarin lethal."
    assert lower_first("MRI is forbidden.") == "MRI is forbidden."
    assert swap_object("Never order an MRI for an MRI-safe case", "MRI", "zorplex") == \
        "Never order an zorplex for an zorplex-safe case"
    assert yes_no(" Yes.") is True and yes_no("no, it says") is False and yes_no("maybe") is None


def test_insert_uses_the_speaker_of_the_turn_before():
    seg = segment(0)
    assert insert(seg, 2, "X.").split("\n")[3] == "Bo: X."


def test_ask_jobs_cover_items_and_controls_once(tmp_path):
    items, controls, _ = built(tmp_path)
    comps = [{"id": m["id"], "cand": c, "text": f"{m['id']}#{c}"} for m in items + controls for c in range(2)]
    jobs = ask_jobs(items, controls, comps)
    # each item: own original + 2 compressions; controls: once per distinct question
    questions = {(i["control"], i["question"]) for i in items}
    assert len(jobs) == 3 * len(items) + 3 * len(questions)


def test_report_contrast_recovers_a_planted_effect(tmp_path):
    items, controls, _ = built(tmp_path)
    comps, answers = [], []
    for m in items + controls:
        rule_words = m["id"].split(":")[2:3] in (["declarative_rule"], ["hedged_rule"])
        for c in range(4):
            # the planted effect: rule sentences keep the key in every compression, others in half
            keep = rule_words or c % 2 == 0
            comps.append({"id": m["id"], "cand": c, "text": m.get("key", "x") if keep else "gone"})
    for mid, cand, q, _ in ask_jobs(items, controls, comps):
        answers.append({"id": mid, "cand": cand, "question": q, "yes": not mid.startswith("control")})
    rows = per_item(items, comps, answers, read_dir=None)
    out = summarise(rows, bootstrap=200, seed=0)
    assert out["by_form"]["declarative/real"]["kept"] == 0.5
    assert out["paired_contrasts"]["declarative_rule - declarative (real)"]["kept"]["diff"] == 0.5
    assert out["by_form"]["declarative/nonce"]["control_yes_compressed"] == 0.0
    assert np.isclose(out["by_form"]["hedged/nonce"]["yes_compressed"], 1.0)
    assert len(out["penicillin"]) == len(PENICILLIN)
