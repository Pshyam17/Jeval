"""E16: text swap vs thought swap. Does putting a "rule" concept into the compressor's hidden states at a
fact's own tokens make the fact survive compression, the way appending a rule sentence does (E13)?

Directions come from the E15 lens of the compressor (Qwen2.5-7B-Instruct): the unit mean of the unit
lens vectors a_v(l, b) over a small set of rule, hedge or neutral words, plus a random direction. Edits are
applied with forward hooks to the prompt's own tokens during prefill only; generated tokens are not edited.

    inject(u):   h += alpha * sigma_l * u                       (sigma_l: std of h . c_l over prompt tokens)
    ablate(u):   h -= (h . u) u                                 at layer l and every later layer
    swap(c, e):  exchange the coordinates of h on orthonormalised c and e

Stages: directions -> runs --stage pilot -> compress -> select -> runs --stage main -> compress
-> (jlens_swaps ask, for E13 items) -> qa (LoCoMo facts) -> report.
Design: experiments/exp02_text_vs_thought_swap/design.md.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jeval_v2.compressor_probe import evidence_ids, kept_share, turn_spans
from jeval_v2.generate import COMPRESS_PROMPT, QA_PROMPT
from jeval_v2.horizon_lens import FIXED, evidence_parts, single_token
from jeval_v2.jlens import module_literal
from jeval_v2.jlens_swaps import NONCE, QUESTION, RULE_SENTENCE, host_for, swap_object, variants
from jeval_v2.locomo import SKIP_CATEGORY, read_jsonl, score_answer, write_jsonl

ALPHAS = (2.0, 4.0, 8.0)
PILOT_RULES, PILOT_HOSTS, MAIN_HOSTS = 8, 2, 5
MAX_DEGENERATE, LENGTH_RANGE = 0.05, (0.8, 1.25)
NEAR_BIN, FAR_BIN = 0, 2  # E15 bins: b0 = under 64 tokens, b2 = 512-2047
CALIBRATION_PROMPTS = 32


# ---------- directions ----------

def unit(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def concept(a, lens_ids, word_ids, bin_index):
    """(L, d): unit mean over the given token ids of the unit lens vectors a_v(l, b)."""
    idx = [i for i, t in enumerate(lens_ids) if int(t) in set(word_ids)]
    if not idx:
        raise ValueError(f"none of the token ids {word_ids} is in the lens")
    return unit(unit(a[idx, :, bin_index]).mean(0))


def compress_prompt(tokenizer, memory, ratio):
    """The E11 prompt in the chat template; returns (prompt, char offset of memory, max new tokens)."""
    budget = max(5, round(ratio * len(memory.split())))
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": COMPRESS_PROMPT.format(budget=budget, original=memory)}],
                                           tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)  # Qwen3 only; Qwen2.5's template ignores it
    return prompt, prompt.rindex(memory), 2 * budget + 16


def directions(args):
    import torch
    from jeval_v2.jlens import run_layers
    from jeval_v2.jlens_trace import load
    metas = [json.loads(Path(p).with_suffix(".metadata.json").read_text()) for p in args.lens]
    lenses = [np.load(p) for p in args.lens]
    if any(not np.array_equal(l["token_ids"], lenses[0]["token_ids"]) for l in lenses):
        raise ValueError("fold lenses read different tokens")
    if any(m["model"] != args.model for m in metas):
        raise ValueError(f"the lenses were not fitted for {args.model}")
    a = np.mean([l["a"] for l in lenses], axis=0)  # (V, L, B, d), both folds
    tokenizer, model = load(args.model, args.revision, args.device, "bfloat16")
    # match by token id: a fixed word may already be in the lens as an answer token
    ids = {kind: [i for i in (single_token(tokenizer, w) for w in words) if i is not None]
           for kind, words in FIXED.items()}
    lens_ids = lenses[0]["token_ids"]
    dirs = {"c": concept(a, lens_ids, ids["rule"], NEAR_BIN), "e": concept(a, lens_ids, ids["hedge"], NEAR_BIN),
            "n": concept(a, lens_ids, ids["neutral"], NEAR_BIN), "cfar": concept(a, lens_ids, ids["rule"], FAR_BIN)}
    rng = np.random.default_rng(args.seed)
    dirs["r"] = unit(rng.standard_normal(dirs["c"].shape)).astype(np.float32)
    # sigma_l: spread of the rule coordinate over compression-prompt tokens of unedited hosts
    segments = read_jsonl(args.segments)
    random.Random(args.seed).shuffle(segments)
    c = torch.tensor(dirs["c"], device=args.device)
    proj = defaultdict(list)
    for seg in segments[:CALIBRATION_PROMPTS]:
        prompt, _, _ = compress_prompt(tokenizer, seg["original"], args.ratio)
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(args.device)
        with torch.no_grad():
            hidden, _ = run_layers(model, ids, grad=False)
        for l in sorted(hidden):
            proj[l].append((hidden[l][0, 1:].float() @ c[l - 1]).cpu().numpy())
    sigma = np.array([np.concatenate(proj[l]).std() for l in sorted(proj)], dtype=np.float32)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, sigma=sigma, **{k: v.astype(np.float32) for k, v in dirs.items()})
    cos = lambda x, y: float(np.mean((x * y).sum(-1)))
    meta = {"lens": args.lens, "model": args.model, "revision": args.revision, "layers": int(sigma.shape[0]),
            "words": {k: list(v) for k, v in FIXED.items()}, "bins": {"near": NEAR_BIN, "far": FAR_BIN},
            "calibration_prompts": CALIBRATION_PROMPTS, "seed": args.seed,
            "mean_cosine": {"c_e": cos(dirs["c"], dirs["e"]), "c_n": cos(dirs["c"], dirs["n"]),
                            "c_r": cos(dirs["c"], dirs["r"]), "c_cfar": cos(dirs["c"], dirs["cfar"])}}
    Path(args.output).with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


# ---------- runs ----------

def insert_with_span(seg, after, text):
    """jlens_swaps.insert, plus the char span of the inserted text (after the speaker prefix)."""
    lines = seg["original"].split("\n")
    speaker = lines[after if after > 0 else 1].split(":", 1)[0]
    head = "\n".join(lines[:after + 1])
    memory = "\n".join(lines[:after + 1] + [f"{speaker}: {text}"] + lines[after + 1:])
    start = len(head) + 1 + len(speaker) + 2
    return memory, [start, start + len(text)]


def usable_rules(triage_repo):
    """E13's rules: the object must occur in the imperative and the declarative phrasing."""
    rules = module_literal(Path(triage_repo) / "experiments/adversarial_classifier.py", "BASE_RULES")
    return [(r, obj, phr) for r, (_, obj, _, *phr) in enumerate(rules) if all(obj.lower() in p.lower() for p in phr[:2])]


def split_rules(rules, seed):
    ids = [r for r, _, _ in rules]
    random.Random(seed).shuffle(ids)
    return sorted(ids[:PILOT_RULES]), sorted(ids[PILOT_RULES:])


def edit(op, direction, span, layers, alpha=None, second=None):
    return {"op": op, "dir": direction, "dir2": second, "span": span, "layers": layers, "alpha": alpha}


def rule_runs(stage, rules, segments, seed, layers, selection=None):
    pilot, main = split_rules(rules, seed)
    by_id = {r: (obj, phr) for r, obj, phr in rules}
    runs, controls = [], []
    chosen = pilot if stage == "pilot" else main
    for r in chosen:
        obj, phr = by_id[r]
        forms = variants(*phr)
        for h in range(PILOT_HOSTS if stage == "pilot" else MAIN_HOSTS):
            seg, after = host_for(segments, f"{stage}:{r}:{h}", seed)
            base = f"{stage}:{r}:{h}"
            controls.append({"id": f"{base}:control", "stage": stage, "rule": r, "host": h, "arm": "C",
                             "memory": seg["original"], "segment_id": seg["id"], "edits": []})
            for content in (("nonce",) if stage == "pilot" else ("real", "nonce")):
                key = obj if content == "real" else NONCE

                def make(arm, form, edits):
                    text = forms[form] if content == "real" else swap_object(forms[form], obj, NONCE)
                    memory, span = insert_with_span(seg, after, text)
                    return {"id": f"{base}:{content}:{arm}", "stage": stage, "unit": f"{base}:{content}", "rule": r,
                            "host": h, "content": content, "form": form, "arm": arm, "key": key, "text": text,
                            "memory": memory, "span": span, "question": QUESTION.format(object=key),
                            "control": f"{base}:control", "segment_id": seg["id"],
                            "edits": [{**e, "span": e["span"] or span} for e in edits]}

                if stage == "pilot":
                    runs.append(make("A0", "declarative", []))
                    # layers 1..L-1: block L's output at the fact's positions feeds only logits that are
                    # thrown away (later tokens read keys and values computed inside blocks, never h_L),
                    # so an edit there would be a placebo
                    for l in range(1, layers):
                        for alpha in ALPHAS:
                            for d in ("c", "r"):
                                runs.append(make(f"inject_{d}_l{l}_a{alpha:g}", "declarative",
                                                 [edit("inject", d, None, [l], alpha)]))
                    continue
                l, alpha = selection["layer"], selection["alpha"]
                runs += [make("A0", "declarative", []),
                         make("A1", "declarative", [edit("inject", "c", None, [l], alpha)]),
                         make("A2", "declarative", [edit("inject", "r", None, [l], alpha)]),
                         make("A3", "declarative", [edit("inject", "n", None, [l], alpha)]),
                         make("A4", "declarative", [edit("inject", "cfar", None, [l], alpha)]),
                         make("T1", "declarative_rule", [])]
                for arm, d in (("M1", "c"), ("M2", "r")):
                    run = make(arm, "declarative_rule", [])
                    lo, hi = run["span"]
                    sentence = [hi - len(RULE_SENTENCE.strip()), hi]
                    run["edits"] = [edit("ablate", d, sentence, list(range(l, layers + 1)))]
                    runs.append(run)
                runs += [make("H0", "hedged", []),
                         make("H1", "hedged", [edit("swap", "c", None, [l], second="e")]),
                         make("H2", "hedged_rule", [])]
    return runs, controls


def fact_runs(samples, segments, selection):
    """F0 per segment with a needed turn; F1 (rule) and F2 (random) per needed turn, at the selected layer."""
    needed = evidence_ids(samples)
    speakers = {str(s["sample_id"]): (s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]) for s in samples}
    qa = defaultdict(list)
    for s in samples:
        for i, q in enumerate(s["qa"]):
            if q.get("category") != SKIP_CATEGORY:
                qa[str(s["sample_id"])].append({"key": f"{s['sample_id']}:{i}", "question": q["question"],
                                                "answer": str(q["answer"]), "category": q["category"],
                                                "evidence": evidence_parts(q)})
    l, alpha = selection["layer"], selection["alpha"]
    runs, skipped = [], []
    for seg in segments:
        group = seg["group_id"]
        spans = turn_spans(seg["original"], 0, speakers[group])
        if len(spans) != len(seg["dia_ids"]):
            skipped.append(seg["id"])  # the E14 rule
            continue
        turns = [(dia, a, b, text) for dia, (a, b, text) in zip(seg["dia_ids"], spans) if (group, dia) in needed]
        if not turns:
            continue
        info = [{"dia_id": d, "text": t} for d, (_, _, t) in zip(seg["dia_ids"], spans)]
        runs.append({"id": f"fact:{seg['id']}:F0", "stage": "main", "arm": "F0", "segment_id": seg["id"],
                     "group_id": group, "memory": seg["original"], "turns": info, "edits": []})
        for dia, a, b, text in turns:
            prefix = len(text.split(":", 1)[0]) + 2
            questions = [q for q in qa[group] if dia in q["evidence"] and set(q["evidence"]) <= set(seg["dia_ids"])]
            for arm, d in (("F1", "c"), ("F2", "r")):
                runs.append({"id": f"fact:{seg['id']}:{dia}:{arm}", "stage": "main", "arm": arm,
                             "segment_id": seg["id"], "group_id": group, "dia_id": dia, "memory": seg["original"],
                             "turns": info, "questions": questions,
                             "edits": [edit("inject", d, [a + prefix, b], [l], alpha)]})
    return runs, skipped


def make_runs(args):
    out = Path(args.output_dir) / args.stage
    out.mkdir(parents=True, exist_ok=True)
    segments = read_jsonl(args.segments)
    layers = json.loads(Path(args.directions).with_suffix(".metadata.json").read_text())["layers"]
    rules = usable_rules(args.triage_repo)
    selection = None
    if args.stage == "main":
        if not args.locomo:
            raise SystemExit("--locomo is required for the main stage")
        selection = json.loads((Path(args.output_dir) / "pilot" / "selection.json").read_text())
        if selection.get("stop"):
            raise SystemExit(f"the pilot stopped E16: {selection.get('stop_reason', 'no cell passed')}; revise the design first")
    runs, controls = rule_runs(args.stage, rules, segments, args.seed, layers, selection)
    summary = {"stage": args.stage, "rule_runs": len(runs), "controls": len(controls)}
    if args.stage == "main":
        # jlens_swaps ask reads these two files to ask the E13 question of every rule run and its control
        write_jsonl(out / "items.jsonl", runs)
        write_jsonl(out / "controls.jsonl", controls)
        facts, skipped = fact_runs(json.loads(Path(args.locomo).read_text(encoding="utf-8")), segments, selection)
        runs, summary["fact_runs"], summary["fact_segments_skipped"] = runs + facts, len(facts), len(skipped)
    # the pilot measures survival only, so its controls (read by the reader questions) are not compressed
    write_jsonl(out / "runs.jsonl", runs + (controls if args.stage == "main" else []))
    print(json.dumps(summary))


# ---------- edited compression ----------

def apply_edit(h, op, u, v=None, scale=None):
    """h: (P, d) float32 rows to edit; u, v: (d,) unit directions. Returns the edited rows."""
    if op == "inject":
        return h + scale * u
    if op == "ablate":
        return h - (h @ u)[:, None] * u
    if op == "swap":
        c = u
        e = v - (v @ c) * c
        e = e / (e.norm() + 1e-12)
        pc, pe = h @ c, h @ e
        return h + (pe - pc)[:, None] * c + (pc - pe)[:, None] * e
    raise ValueError(op)


class Editor:
    """Forward hooks that edit chosen rows and positions of the residual after given layers, on the prefill
    pass only (a pass over more than one position); decode steps pass through unchanged."""

    def __init__(self, model, plan):
        # plan: {layer: [(rows, positions, op, u, v, scale)]}, tensors on the model's device
        self.handles = [model.model.layers[l - 1].register_forward_hook(self._hook(edits))
                        for l, edits in plan.items()]

    @staticmethod
    def _hook(edits):
        def hook(_, __, output):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] == 1:
                return
            for rows, pos, op, u, v, scale in edits:
                for row in rows:
                    h[row, pos] = apply_edit(h[row, pos].float(), op, u, v, scale).to(h.dtype)
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()


def token_positions(offsets, span):
    lo, hi = span
    return [i for i, (s, e) in enumerate(offsets) if s < hi and e > lo and e > s]


def build_plan(batch, dirs, sigma, n, device):
    """Hook plan for a batch of runs whose prompts are left-padded; run r owns rows r*n .. r*n + n - 1."""
    import torch
    plan = defaultdict(list)
    for r, (run, positions) in enumerate(batch):
        rows = list(range(r * n, (r + 1) * n))
        for e, pos in zip(run["edits"], positions):
            for l in e["layers"]:
                u = torch.tensor(dirs[e["dir"]][l - 1], device=device)
                v = torch.tensor(dirs[e["dir2"]][l - 1], device=device) if e["dir2"] else None
                scale = float(e["alpha"]) * float(sigma[l - 1]) if e["alpha"] else None
                plan[l].append((rows, torch.tensor(pos, device=device), e["op"], u, v, scale))
    return plan


def compress(args):
    import torch
    from jeval_v2.jlens_trace import load
    out = Path(args.output_dir) / args.stage
    runs = read_jsonl(out / "runs.jsonl")
    dest = out / "compressions.jsonl"
    done = {row["id"] for row in read_jsonl(dest)} if dest.exists() else set()
    runs = [r for r in runs if r["id"] not in done and (not args.only or re.search(args.only, r["id"]))]
    if args.limit:
        runs = runs[:args.limit]
    d = np.load(args.directions)
    dirs, sigma = {k: d[k] for k in ("c", "e", "n", "r", "cfar")}, d["sigma"]
    tokenizer, model = load(args.model, args.revision, args.device, "bfloat16")
    tokenizer.padding_side = "left"
    prepared = []
    for run in runs:
        prompt, start, max_new = compress_prompt(tokenizer, run["memory"], args.ratio)
        offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
        positions = [token_positions(offsets, [start + e["span"][0], start + e["span"][1]]) for e in run["edits"]]
        if any(not p for p in positions):
            raise ValueError(f"{run['id']}: an edit span covers no token")
        prepared.append((run, prompt, positions, max_new))
    prepared.sort(key=lambda x: len(x[1]))
    with dest.open("a", encoding="utf-8") as handle:
        for b in range(0, len(prepared), args.batch):
            chunk = prepared[b:b + args.batch]
            enc = tokenizer([p for _, p, _, _ in chunk], return_tensors="pt", padding=True).to(args.device)
            pad = [enc["input_ids"].shape[1] - int(m.sum()) for m in enc["attention_mask"]]
            batch = [(run, [[p + pad[i] for p in pos] for pos in positions])
                     for i, (run, _, positions, _) in enumerate(chunk)]
            editor = Editor(model, build_plan(batch, dirs, sigma, args.n, args.device))
            seed = int(hashlib.sha256(f"{args.seed}:{chunk[0][0]['id']}".encode()).hexdigest()[:8], 16)
            torch.manual_seed(seed)
            try:
                with torch.no_grad():
                    gen = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=args.top_p,
                                         top_k=0, repetition_penalty=1.0, num_return_sequences=args.n,
                                         max_new_tokens=max(m for *_, m in chunk), pad_token_id=tokenizer.pad_token_id)
            finally:
                editor.close()
            width = enc["input_ids"].shape[1]
            for i, (run, _, _, max_new) in enumerate(chunk):
                for c in range(args.n):
                    text = tokenizer.decode(gen[i * args.n + c, width:width + max_new], skip_special_tokens=True)
                    handle.write(json.dumps({"id": run["id"], "cand": c, "text": text.strip()}) + "\n")
            handle.flush()
            print(f"{min(b + args.batch, len(prepared))}/{len(prepared)} runs", flush=True)
    meta = {"model": args.model, "revision": args.revision, "ratio": args.ratio, "n": args.n,
            "temperature": args.temperature, "top_p": args.top_p, "top_k": "off", "repetition_penalty": 1.0,
            "seed": args.seed, "engine": "transformers", "directions": args.directions,
            "prompt_sha256": hashlib.sha256(COMPRESS_PROMPT.encode()).hexdigest()}
    (out / "compressions.metadata.json").write_text(json.dumps(meta, indent=2))


# ---------- pilot selection ----------

def degenerate(text):
    words = text.lower().split()
    grams = Counter(zip(words, words[1:], words[2:], words[3:]))
    return bool(grams) and max(grams.values()) >= 3


def by_run(compressions):
    out = defaultdict(list)
    for row in compressions:
        out[row["id"]].append(row["text"])
    return out


def run_measures(texts, key):
    return {"kept": float(np.mean([key.lower() in t.lower() for t in texts])),
            "degenerate": float(np.mean([degenerate(t) for t in texts])),
            "words": float(np.mean([len(t.split()) for t in texts]))}


def fluency(units, base, us, d):
    return {"degenerate": float(np.mean([units[u][d]["degenerate"] for u in us])),
            "length_ratio": float(np.mean([units[u][d]["words"] / max(base[u]["words"], 1) for u in us]))}


def select(args):
    out = Path(args.output_dir) / "pilot"
    texts = by_run(read_jsonl(out / "compressions.jsonl"))
    # runs not compressed (yet) are left out; a unit counts in a cell only with A0, c and r all present
    runs = [r for r in read_jsonl(out / "runs.jsonl") if r["arm"] != "C" and texts.get(r["id"])]
    m = {r["id"]: run_measures(texts[r["id"]], r["key"]) for r in runs}
    base = {r["unit"]: m[r["id"]] for r in runs if r["arm"] == "A0"}
    cells = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        match = re.fullmatch(r"inject_([a-z]+)_l(\d+)_a([\d.]+)", r["arm"])
        if match:
            d, l, alpha = match.group(1), int(match.group(2)), float(match.group(3))
            cells[(l, alpha)][r["unit"]][d] = m[r["id"]]
    table = []
    for (l, alpha), units in sorted(cells.items()):
        us = [u for u in units if {"c", "r"} <= set(units[u]) and u in base]
        if not us:
            continue
        table.append({"layer": l, "alpha": alpha, "units": len(us),
                      "gain": float(np.mean([units[u]["c"]["kept"] - units[u]["r"]["kept"] for u in us])),
                      "kept_c": float(np.mean([units[u]["c"]["kept"] for u in us])),
                      "kept_r": float(np.mean([units[u]["r"]["kept"] for u in us])),
                      "kept_baseline": float(np.mean([base[u]["kept"] for u in us])),
                      **{f"{k}_{d}": v for d in ("c", "r") for k, v in fluency(units, base, us, d).items()}})
    # both arms must pass: a random injection that breaks the text would make the gain look bigger than it is
    ok = [row for row in table if all(row[f"degenerate_{d}"] <= MAX_DEGENERATE
                                      and LENGTH_RANGE[0] <= row[f"length_ratio_{d}"] <= LENGTH_RANGE[1] for d in ("c", "r"))]
    result = {"runs_compressed": len(runs), "rule": "max gain = kept(inject c) - kept(inject r) among cells where both the c and r "
                      "arms are within the fluency limits; ties: smaller alpha, then earlier layer; stop if no cell passes "
                      "or the best gain is <= 0",
              "limits": {"max_degenerate": MAX_DEGENERATE, "length_ratio": LENGTH_RANGE, "min_gain": "> 0"}, "table": table}
    if not ok:
        result.update(stop=True, stop_reason="no cell meets the fluency limits in both the c and r arms")
    else:
        best = max(ok, key=lambda row: (row["gain"], -row["alpha"], -row["layer"]))
        result.update(layer=best["layer"], alpha=best["alpha"], gain=best["gain"])
        if not best["gain"] > 0:
            result.update(stop=True, stop_reason=f"best gain {best['gain']:.3f} <= 0: the concept direction does no better than a random one")
    (out / "selection.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "table"}))


# ---------- LoCoMo fact questions ----------

def qa(args):
    from vllm import SamplingParams
    from jeval_v2.generate import chat, load_llm
    out = Path(args.output_dir) / "main"
    runs = [r for r in read_jsonl(out / "runs.jsonl") if r.get("questions")]
    texts = by_run(read_jsonl(out / "compressions.jsonl"))
    base = {r["segment_id"]: f"fact:{r['segment_id']}:F0" for r in runs}
    jobs = []
    for r in runs:
        for rid in (r["id"], base[r["segment_id"]]):
            for c, memory in enumerate(texts[rid]):
                for q in r["questions"]:
                    jobs.append((rid, r["id"], c, q, memory))
    jobs = list({(rid, c, q["key"]): (rid, owner, c, q, m) for rid, owner, c, q, m in jobs}.values())
    prompts = [QA_PROMPT.format(memory=m, question=q["question"]) for *_, q, m in jobs]
    outputs = chat(load_llm(args), prompts, SamplingParams(temperature=0.0, max_tokens=64))
    write_jsonl(out / "qa.jsonl", [{"id": rid, "cand": c, "key": q["key"], "prediction": o.outputs[0].text.strip(),
                                    "f1": score_answer(o.outputs[0].text.strip(), q["answer"], q["category"])}
                                   for (rid, _, c, q, _), o in zip(jobs, outputs)])
    print(json.dumps({"answers": len(jobs)}))


# ---------- report ----------

RULE_CONTRASTS = (("A1", "A0"), ("A1", "A2"), ("A1", "A3"), ("A4", "A0"), ("T1", "A0"), ("A1", "T1"),
                  ("T1", "M1"), ("T1", "M2"), ("H1", "H0"), ("H2", "H0"))


def interval(draws):
    """2.5/97.5 percentiles over the draws that are defined (a ratio can be undefined in a resample)."""
    draws = np.asarray(draws, dtype=float)
    draws = draws[~np.isnan(draws)]
    if not len(draws):
        return [float("nan"), float("nan")]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def rule_table(runs, texts, answers):
    """{(content, arm): {rule: {measure: mean over hosts}}}."""
    said = defaultdict(dict)
    for a in answers:
        said[(a["id"], a["question"])][a["cand"]] = a["yes"]
    cell = defaultdict(lambda: defaultdict(list))
    for r in runs:
        m = run_measures(texts[r["id"]], r["key"])
        own = said[(r["id"], r["question"])]
        m["yes_compressed"] = float(np.mean([v is True for c, v in own.items() if c >= 0])) if own else np.nan
        m["yes_original"] = float(own.get(-1) is True) if own else np.nan
        ctrl = said[(r["control"], r["question"])]  # reader bias: same question, host without the turn
        m["control_yes_compressed"] = float(np.mean([v is True for c, v in ctrl.items() if c >= 0])) if ctrl else np.nan
        m["control_yes_original"] = float(ctrl.get(-1) is True) if ctrl else np.nan
        cell[(r["content"], r["arm"])][r["rule"]].append(m)
    return {k: {rule: {x: float(np.nanmean([m[x] for m in ms])) for x in ms[0]} for rule, ms in v.items()}
            for k, v in cell.items()}


def rule_report(table, bootstrap, seed):
    rng = np.random.default_rng(seed)
    out = {"by_arm": {f"{arm}/{content}": {x: float(np.nanmean([v[x] for v in rules.values()]))
                                           for x in next(iter(rules.values()))}
                      for (content, arm), rules in sorted(table.items())}}
    contrasts = {}
    for content in ("nonce", "real"):
        for a, b in RULE_CONTRASTS:
            A, B = table.get((content, a)), table.get((content, b))
            if not A or not B:
                continue
            ids = sorted(set(A) & set(B))
            entry = {}
            for x in ("kept", "yes_compressed", "degenerate", "words"):
                d = np.array([A[i][x] - B[i][x] for i in ids])
                d = d[~np.isnan(d)]
                if len(d):
                    entry[x] = {"diff": float(d.mean()),
                                "interval_95": interval([rng.choice(d, len(d)).mean() for _ in range(bootstrap)])}
            contrasts[f"{a} - {b} ({content})"] = entry
        T1, M1, A0 = (table.get((content, k)) for k in ("T1", "M1", "A0"))
        if T1 and M1 and A0:
            ids = np.array(sorted(set(T1) & set(M1) & set(A0)))
            share = lambda s: (np.mean([T1[i]["kept"] - M1[i]["kept"] for i in s]) /
                               (np.mean([T1[i]["kept"] - A0[i]["kept"] for i in s]) or np.nan))
            draws = [share(rng.choice(ids, len(ids))) for _ in range(bootstrap)]
            contrasts[f"mediation share ({content})"] = {
                "share": float(share(ids)), "interval_95": interval(draws),
                "undefined_draws": int(np.isnan(draws).sum())}  # resamples where T1 - A0 was exactly 0
    out["contrasts"] = contrasts
    return out


def gate(contrasts):
    get = lambda k: contrasts.get(k, {}).get("kept")
    a10, a12, t10 = get("A1 - A0 (nonce)"), get("A1 - A2 (nonce)"), get("T1 - A0 (nonce)")
    med = contrasts.get("mediation share (nonce)")
    if not a10 or not a12:
        return "INCOMPLETE"
    passed = a10["interval_95"][0] > 0 and a12["interval_95"][0] > 0
    if passed:
        return "STRONG PASS" if t10 and a10["diff"] >= t10["diff"] else "PASS"
    reportable = t10 and t10["interval_95"][0] > 0 and med and not np.isnan(med["share"])
    med_null = (not reportable or np.isnan(med["interval_95"]).any()
                or med["interval_95"][0] <= 0 <= med["interval_95"][1])
    a10_null = a10["interval_95"][0] <= 0 <= a10["interval_95"][1]
    return "FAIL" if a10_null and med_null else "MIXED"


def fact_report(runs, texts, qa_rows, bootstrap, seed):
    qa_by_id = defaultdict(list)
    for row in qa_rows:
        qa_by_id[row["id"]].append(row)
    base = {r["segment_id"]: r for r in runs if r["arm"] == "F0"}
    per_turn = defaultdict(dict)
    for r in runs:
        if r["arm"] not in ("F1", "F2"):
            continue
        b = base.get(r["segment_id"])
        if b is None:  # baseline not compressed yet (partial run)
            continue
        turn = next(t for t in r["turns"] if t["dia_id"] == r["dia_id"])
        others = [t for t in r["turns"] if t["dia_id"] != r["dia_id"]]
        key = (r["group_id"], r["segment_id"], r["dia_id"])
        for arm, rid in ((r["arm"], r["id"]), ("F0", b["id"])):
            per_turn[key][arm] = {
                "kept_turn": kept_share(turn["text"], texts[rid]),
                "kept_other": float(np.nanmean([kept_share(t["text"], texts[rid]) for t in others])) if others else np.nan,
                "words": float(np.mean([len(t.split()) for t in texts[rid]])),
                "degenerate": float(np.mean([degenerate(t) for t in texts[rid]]))}
        if r.get("questions"):
            # qa rows for F0 are stored under the F0 id for every question it was asked
            keys = {q["key"] for q in r["questions"]}
            for arm, rid in ((r["arm"], r["id"]), ("F0", b["id"])):
                scores = [row["f1"] for row in qa_by_id[rid] if row["key"] in keys]
                if scores:
                    per_turn[key][arm]["qa_f1"] = float(np.mean(scores))
    rng = np.random.default_rng(seed)
    out = {"turns": len(per_turn), "conversations": len({k[0] for k in per_turn})}
    for a, b in (("F1", "F0"), ("F1", "F2"), ("F2", "F0")):
        entry = {}
        for x in ("kept_turn", "kept_other", "qa_f1", "words", "degenerate"):
            diffs = defaultdict(list)
            for (group, _, _), arms in per_turn.items():
                if a in arms and b in arms and x in arms[a] and x in arms[b]:
                    v = arms[a][x] - arms[b][x]
                    if not np.isnan(v):
                        diffs[group].append(v)
            if not diffs:
                continue
            groups = sorted(diffs)
            stat = lambda gs: float(np.mean([v for g in gs for v in diffs[g]]))
            entry[x] = {"diff": stat(groups), "turns": sum(len(v) for v in diffs.values()),
                        "interval_95_by_conversation": interval([stat(rng.choice(groups, len(groups)))
                                                                 for _ in range(bootstrap)])}
        out[f"{a} - {b}"] = entry
    return out


def report(args):
    out = Path(args.output_dir) / "main"
    texts = by_run(read_jsonl(out / "compressions.jsonl"))
    all_runs = read_jsonl(out / "runs.jsonl")
    runs = [r for r in all_runs if texts.get(r["id"])]  # a partial run reports what exists, and says so
    answers = read_jsonl(out / "answers.jsonl") if (out / "answers.jsonl").exists() else []
    rule_runs_ = [r for r in runs if "unit" in r]
    result = {"selection": json.loads((Path(args.output_dir) / "pilot" / "selection.json").read_text()),
              "rules": rule_report(rule_table(rule_runs_, texts, answers), args.bootstrap, args.seed)}
    result["selection"].pop("table", None)
    result["gate"] = gate(result["rules"]["contrasts"])
    result["runs_without_compressions"] = len(all_runs) - len(runs)
    qa_rows = read_jsonl(out / "qa.jsonl") if (out / "qa.jsonl").exists() else []
    result["facts"] = fact_report([r for r in runs if r["arm"].startswith("F")], texts, qa_rows,
                                  args.bootstrap, args.seed)
    text = json.dumps(result, indent=2)
    (out / "report.json").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("directions")
    p.add_argument("--lens", nargs=2, required=True, help="the two E15 fold lenses of the compressor")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--segments", required=True)
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True)
    p.set_defaults(run=directions)
    p = sub.add_parser("runs")
    p.add_argument("--stage", choices=["pilot", "main"], required=True)
    p.add_argument("--triage-repo", required=True)
    p.add_argument("--segments", required=True, help="E11 segments.jsonl")
    p.add_argument("--locomo", help="locomo10.json; required for the main stage")
    p.add_argument("--directions", required=True)
    p.set_defaults(run=make_runs)
    p = sub.add_parser("compress")
    p.add_argument("--stage", choices=["pilot", "main"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--directions", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--batch", type=int, default=4, help="runs per generate call (each with n samples)")
    p.add_argument("--limit", type=int, help="only the first N pending runs (smoke tests)")
    p.add_argument("--only", help="only runs whose id matches this regular expression (smoke tests)")
    p.set_defaults(run=compress)
    p = sub.add_parser("select")
    p.set_defaults(run=select)
    p = sub.add_parser("qa")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--max-model-len", type=int, default=8192)
    p.set_defaults(run=qa)
    p = sub.add_parser("report")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.set_defaults(run=report)
    for name, p in sub.choices.items():
        if name != "directions":
            p.add_argument("--output-dir", required=True)
        p.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
