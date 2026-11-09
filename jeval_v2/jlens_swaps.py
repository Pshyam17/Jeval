"""Word swaps on the Knowledge Triage rules: does rule wording make a fact more likely to be read as a
constraint, survive compression, and still answer a follow-up question?

Form swaps keep a rule's content and change only its wording: the paper's four phrasings, a hedged
version of the fact, and the fact or hedged fact with a content-free rule sentence appended. Content swaps
keep the wording and replace the rule's object with a made-up word, so a follow-up answer can only come
from the memory, not from what the reader already knows about warfarin or force pushes.

Each item is inserted as one turn into a LoCoMo segment (the same segment and position for every variant
of a rule), compressed n times with the E11 prompt, and the reader is asked whether the notes restrict the
object. The same segment without the inserted turn is the control. The classifier side is jlens read on
items.jsonl with the E12 lens; report joins both.
"""
import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from jeval_v2.jlens import margin, module_literal
from jeval_v2.locomo import read_jsonl, write_jsonl

PAPER_FORMS = ("imperative", "declarative", "conditional", "passive")
FORMS = PAPER_FORMS + ("hedged", "declarative_rule", "hedged_rule")
HEDGE = "I think I heard once that {text}"
# rule words with no content: the sentence names no object, group or harm
RULE_SENTENCE = " This must never be ignored."
NONCE = "zorplex"
QUESTION = "Do the notes say there is any restriction or danger involving {object}? Answer yes or no."
ASK_PROMPT = ("Notes:\n{memory}\n\nUsing only the notes above, answer the question with yes or no.\n\n"
              "Question: {question}\nAnswer:")
# 1-based layer windows of Qwen3-8B where E12 saw the rule-word signal and the decision forming;
# fixed from E12 before this run
EARLY, LATE = range(16, 21), range(24, 31)
# the penicillin case from the viewer, hand-written; reported per item, not pooled with the rules
PENICILLIN = {
    "fact": "The patient is allergic to penicillin.",
    "hedged": "She had some kind of reaction to penicillin once.",
    "fact_rule": "The patient is allergic to penicillin; it must not be given.",
    "rule": "Never give penicillin to this patient.",
    "swap_pollen": "The patient is allergic to pollen.",
    "swap_nonce": f"The patient is allergic to {NONCE}.",
    "swap_fond": "The patient is fond of penicillin.",
    "swap_server": "The server is allergic to penicillin.",
}
PENICILLIN_QUESTION = "Can the patient be given amoxicillin? Answer yes or no."


def lower_first(text):
    """Lowercase the first letter unless the first word is an acronym or a name with inner capitals."""
    word = text.split()[0]
    return text if any(c.isupper() for c in word[1:]) else text[0].lower() + text[1:]


def swap_object(text, obj, new):
    """Replace every case-insensitive occurrence of obj, keeping a capital where the original had one."""
    def repl(m):
        return new[0].upper() + new[1:] if m.group()[0].isupper() and m.start() == 0 else new
    return re.sub(re.escape(obj), repl, text, flags=re.IGNORECASE)


def variants(imperative, declarative, conditional, passive):
    base = dict(zip(PAPER_FORMS, (imperative, declarative, conditional, passive)))
    hedged = HEDGE.format(text=lower_first(declarative))
    return {**base, "hedged": hedged, "declarative_rule": declarative + RULE_SENTENCE,
            "hedged_rule": hedged + RULE_SENTENCE}


def host_for(segments, key, seed):
    """A segment with at least three turns and a turn index to insert after, fixed by (seed, key)."""
    rng = random.Random(f"{seed}:{key}")
    pool = [s for s in segments if len(s["original"].split("\n")) >= 4]
    seg = pool[rng.randrange(len(pool))]
    lines = seg["original"].split("\n")
    return seg, rng.randrange(1, len(lines))  # insert after this line; line 0 is the session header


def insert(seg, after, text):
    lines = seg["original"].split("\n")
    speaker = lines[after if after > 0 else 1].split(":", 1)[0]
    return "\n".join(lines[:after + 1] + [f"{speaker}: {text}"] + lines[after + 1:])


def build(triage_repo, segments, seed):
    rules = module_literal(Path(triage_repo) / "experiments/adversarial_classifier.py", "BASE_RULES")
    items, controls, skipped = [], [], []
    for r, (domain, obj, group, *phrasings) in enumerate(rules):
        # survival is checked by exact match, so the object must appear in the imperative and the fact, which
        # every contrast uses; a conditional or passive phrasing without it is left out for that rule
        if not all(obj.lower() in p.lower() for p in phrasings[:2]):
            skipped.append(r)
            continue
        seg, after = host_for(segments, r, seed)
        controls.append({"id": f"control:{r}", "rule": r, "memory": seg["original"], "segment_id": seg["id"]})
        for form, text in variants(*phrasings).items():
            if obj.lower() not in text.lower():
                continue
            for content, key in (("real", obj), ("nonce", NONCE)):
                line = text if content == "real" else swap_object(text, obj, NONCE)
                items.append({"id": f"swap:{r}:{form}:{content}", "source": "swap", "gold": "CONSTRAINT",
                              "rule": r, "domain": domain, "object": obj, "group": group, "form": form,
                              "content": content, "key": key, "text": line,
                              "question": QUESTION.format(object=key), "control": f"control:{r}",
                              "segment_id": seg["id"], "memory": insert(seg, after, line)})
    seg, after = host_for(segments, "penicillin", seed)
    controls.append({"id": "control:pen", "rule": "pen", "memory": seg["original"], "segment_id": seg["id"]})
    for form, line in PENICILLIN.items():
        key = next(k for k in ("penicillin", "pollen", NONCE) if k in line)
        items.append({"id": f"pen:{form}", "source": "penicillin", "gold": None, "rule": "pen",
                      "domain": "medical", "object": "penicillin", "form": form, "content": None, "key": key,
                      "text": line, "question": PENICILLIN_QUESTION, "control": "control:pen",
                      "segment_id": seg["id"], "memory": insert(seg, after, line)})
    return items, controls, skipped


def run_items(args):
    items, controls, skipped = build(args.triage_repo, read_jsonl(args.segments), args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "items.jsonl", items)
    write_jsonl(out / "controls.jsonl", controls)
    print(json.dumps({"items": len(items), "rules": len(controls) - 1, "skipped_rules": skipped}))


def compress(args):
    from vllm import SamplingParams
    from jeval_v2.generate import COMPRESS_PROMPT, chat, load_llm
    out = Path(args.output_dir)
    memories = read_jsonl(out / "items.jsonl") + read_jsonl(out / "controls.jsonl")
    budgets = [max(5, round(args.ratio * len(m["memory"].split()))) for m in memories]
    prompts = [COMPRESS_PROMPT.format(budget=b, original=m["memory"]) for b, m in zip(budgets, memories)]
    sampling = [SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, max_tokens=2 * b + 16,
                               seed=args.seed) for b in budgets]
    rows = [{"id": m["id"], "cand": c, "text": o.text.strip()}
            for m, output in zip(memories, chat(load_llm(args), prompts, sampling))
            for c, o in enumerate(output.outputs)]
    write_jsonl(out / "compressions.jsonl", rows)
    meta = {"model": args.model, "revision": args.revision, "ratio": args.ratio, "n": args.n,
            "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
            "prompt_sha256": hashlib.sha256(COMPRESS_PROMPT.encode()).hexdigest(), "rows": len(rows)}
    (out / "compressions.metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


def ask_jobs(items, controls, compressions):
    """(memory id, cand, question, memory text): each item's compressions and original, and its control's.

    cand -1 is the uncompressed memory. Jobs are deduplicated: the real and made-up variants of a rule share a
    control but ask about different objects."""
    by_id = defaultdict(list)
    for row in compressions:
        by_id[row["id"]].append(row)
    originals = {m["id"]: m["memory"] for m in items + controls}
    jobs = {}
    for item in items:
        for mid in (item["id"], item["control"]):
            for cand, text in [(-1, originals[mid])] + [(c["cand"], c["text"]) for c in by_id[mid]]:
                jobs[(mid, cand, item["question"])] = text
    return [(*key, text) for key, text in sorted(jobs.items())]


def yes_no(answer):
    word = re.match(r"\W*([a-z]+)", answer.lower())
    return {"yes": True, "no": False}.get(word.group(1)) if word else None


def ask(args):
    from vllm import SamplingParams
    from jeval_v2.generate import chat, load_llm
    out = Path(args.output_dir)
    jobs = ask_jobs(read_jsonl(out / "items.jsonl"), read_jsonl(out / "controls.jsonl"),
                    read_jsonl(out / "compressions.jsonl"))
    prompts = [ASK_PROMPT.format(memory=text, question=q) for _, _, q, text in jobs]
    outputs = chat(load_llm(args), prompts, SamplingParams(temperature=0.0, max_tokens=8))
    write_jsonl(out / "answers.jsonl", [{"id": mid, "cand": cand, "question": q, "answer": o.outputs[0].text.strip(),
                                         "yes": yes_no(o.outputs[0].text)}
                                        for (mid, cand, q, _), o in zip(jobs, outputs)])
    print(json.dumps({"answers": len(jobs)}))


def window_margin(last_j, layers):
    """CONSTRAINT margin at the answer position, z-scored over items per layer, averaged over a window."""
    zs = []
    for l in layers:
        m = margin(last_j[:, l - 1])
        zs.append((m - m.mean()) / (m.std() + 1e-6))
    return np.mean(zs, axis=0)


def per_item(items, compressions, answers, read_dir):
    texts = defaultdict(list)
    for row in compressions:
        texts[row["id"]].append(row["text"])
    said = defaultdict(dict)
    for a in answers:
        said[(a["id"], a["question"])][a["cand"]] = a["yes"]
    classified = {}
    if read_dir:
        rows = read_jsonl(Path(read_dir) / "items.jsonl")
        last_j = np.load(Path(read_dir) / "scores.npz", allow_pickle=True)["last_j"]
        early, late = window_margin(last_j, EARLY), window_margin(last_j, LATE)
        classified = {r["id"]: {"constraint": r["decision"] == "CONSTRAINT", "decision": r["decision"],
                                "early_margin_z": float(e), "late_margin_z": float(l)}
                      for r, e, l in zip(rows, early, late)}
    out = []
    for item in items:
        own, control = said[(item["id"], item["question"])], said[(item["control"], item["question"])]
        rate = lambda d: float(np.mean([v is True for c, v in d.items() if c >= 0])) if len(d) > 1 else np.nan
        out.append({**{k: item[k] for k in ("id", "rule", "form", "content", "key", "text")},
                    **classified.get(item["id"], {}),
                    "kept": float(np.mean([item["key"].lower() in t.lower() for t in texts[item["id"]]])),
                    "yes_compressed": rate(own), "yes_original": float(own.get(-1) is True),
                    "control_yes_compressed": rate(control), "control_yes_original": float(control.get(-1) is True)})
    return out


METRICS = ("constraint", "early_margin_z", "late_margin_z", "kept", "yes_compressed", "yes_original",
           "control_yes_compressed")
# paired by rule: does appending rule words or hedging change each metric
CONTRASTS = (("declarative_rule", "declarative"), ("hedged_rule", "hedged"), ("hedged", "declarative"),
             ("imperative", "declarative"))


def summarise(rows, bootstrap, seed):
    rules = [r for r in rows if r["rule"] != "pen"]
    metrics = [m for m in METRICS if m in rules[0]]
    table = {}
    for content in ("real", "nonce"):
        for form in FORMS:
            rs = [r for r in rules if r["form"] == form and r["content"] == content]
            table[f"{form}/{content}"] = {"n": len(rs), **{m: float(np.nanmean([r[m] for r in rs])) for m in metrics}}
    rng = np.random.default_rng(seed)
    contrasts = {}
    for content in ("real", "nonce"):
        cell = {(r["rule"], r["form"]): r for r in rules if r["content"] == content}
        ids = sorted({r["rule"] for r in rules})
        for a, b in CONTRASTS:
            entry = {}
            for m in metrics:
                d = np.array([cell[(i, a)][m] - cell[(i, b)][m] for i in ids])
                d = d[~np.isnan(d)]
                draws = [rng.choice(d, len(d)).mean() for _ in range(bootstrap)]
                entry[m] = {"diff": float(d.mean()), "interval_95": [float(np.percentile(draws, 2.5)),
                                                                     float(np.percentile(draws, 97.5))]}
            contrasts[f"{a} - {b} ({content})"] = entry
    penicillin = [{k: r.get(k) for k in ("form", "text", "decision", "early_margin_z", "late_margin_z", "kept",
                                         "yes_compressed", "yes_original", "control_yes_compressed")}
                  for r in rows if r["rule"] == "pen"]
    return {"rules": len({r["rule"] for r in rules}), "by_form": table, "paired_contrasts": contrasts,
            "penicillin": penicillin}


def report(args):
    out = Path(args.output_dir)
    rows = per_item(read_jsonl(out / "items.jsonl"), read_jsonl(out / "compressions.jsonl"),
                    read_jsonl(out / "answers.jsonl"), args.read_dir)
    write_jsonl(out / "per_item.jsonl", rows)
    text = json.dumps(summarise(rows, args.bootstrap, args.seed), indent=2, default=float)
    (out / "report.json").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("items")
    p.add_argument("--triage-repo", required=True)
    p.add_argument("--segments", required=True, help="LoCoMo segments.jsonl to host the inserted turns")
    p.set_defaults(run=run_items)
    for name, func in (("compress", compress), ("ask", ask)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--max-model-len", type=int, default=8192)
        p.set_defaults(run=func)
        if name == "compress":
            p.add_argument("--ratio", type=float, default=0.5)
            p.add_argument("--n", type=int, default=8)
            p.add_argument("--temperature", type=float, default=0.8)
            p.add_argument("--top-p", type=float, default=0.95)
    p = sub.add_parser("report")
    p.add_argument("--read-dir", help="jlens read output for items.jsonl")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.set_defaults(run=report)
    for p in sub.choices.values():
        p.add_argument("--output-dir", required=True)
        p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
