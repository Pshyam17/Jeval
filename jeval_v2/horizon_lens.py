"""E15: a long-horizon Jacobian lens. Does restricting the lens to far-future targets make facts readable?

The Jacobian lens (Gurnee et al., 2026) averages J_l = d h_final,t' / d h_l,t over all t' >= t; near pairs (the
same-position identity path above all) carry most of its size. Here the targets are a window W of the last K positions of a long context, and each source
position t is binned by its distance d = (T - K) - t to the window. For a readout token v with
w_v = gamma * W_U[v] (the 1/rms factor dropped, as in jlens.py):

    g_v(l, t) = sum_{t' in W} d (w_v . h_final,t') / d h_l,t        one vector-Jacobian product per v
    a_v(l, b) = sum_{t in b} g_v(l, t) / sum_{t in b} n(t)            n(t) = targets at or after t

so a_v(l, b) is the average over (source, target) pairs whose distance falls in bin b. Contexts are plain
LoCoMo conversation text. The lens is fitted on one fold of conversations and read on the other.

Design: experiments/exp01_horizon_lens/design.md.
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from jeval_v2.compressor_probe import STOP
from jeval_v2.locomo import SKIP_CATEGORY, render_turn, sessions

# distance d to the start of the target window; b0 also holds every position inside the window
BIN_EDGES = (64, 512, 2048)
BIN_NAMES = ("b0_<64", "b1_64-511", "b2_512-2047", "b3_2048+")
FIXED = {"rule": (" must", " never", " forbidden", " required", " always", " mandatory"),
         "hedge": (" think", " maybe", " heard", " probably", " perhaps", " once"),
         "neutral": (" table", " blue", " Tuesday", " music", " garden", " coffee")}
WORD = re.compile(r"[A-Za-z0-9']+")


# ---------- conversation text ----------

def conversation(sample):
    """Plain text of a LoCoMo conversation, and each turn's char span, dia_id and text."""
    lines, turns, pos = [], [], 0

    def add(line, turn=None):
        nonlocal pos
        if turn is not None:
            turns.append({"dia_id": turn["dia_id"], "start": pos, "end": pos + len(line), "text": line})
        lines.append(line)
        pos += len(line) + 1  # the joining newline

    for number, date, session in sessions(sample):
        add(f"[Session {number}, {date}]")
        for turn in session:
            add(render_turn(turn), turn)
    return "\n".join(lines), turns


def turn_token_spans(offsets, turns):
    """[start, end) token indices of each turn: tokens from the first one ending after the turn's first
    character up to the first one starting at or after its last character."""
    spans, i = [], 0
    for turn in turns:
        while i < len(offsets) and (offsets[i][1] <= turn["start"] or offsets[i][1] == offsets[i][0]):
            i += 1
        j = i
        while j < len(offsets) and offsets[j][0] < turn["end"]:
            j += 1
        spans.append((i, j))
    return spans


def turn_token_starts(offsets, turns):
    return [s for s, _ in turn_token_spans(offsets, turns)]


def folds(samples, seed):
    """Two folds of conversation ids from a seeded shuffle."""
    ids = sorted(str(s["sample_id"]) for s in samples)
    random.Random(seed).shuffle(ids)
    half = len(ids) // 2
    return [sorted(ids[:half]), sorted(ids[half:])]


# ---------- readout tokens ----------

def content(line):
    """A rendered turn without its "Speaker: " prefix (the caption of a shared image is kept)."""
    return line.split(": ", 1)[1] if ": " in line else line


def turn_texts(sample):
    return {t["dia_id"]: content(t["text"]) for t in conversation(sample)[1]}


def evidence_parts(question):
    return [p for d in question.get("evidence", []) for p in re.split(r"[;,\s]+", d) if p]


def answer_word(question, texts):
    """First content word of the gold answer that occurs as a whole word in an evidence turn, in its casing there."""
    for word in WORD.findall(str(question["answer"])):
        if len(word) < 3 or word.lower() in STOP:
            continue
        for dia_id in evidence_parts(question):
            m = re.search(rf"(?<![A-Za-z0-9']){re.escape(word)}(?![A-Za-z0-9'])", texts.get(dia_id, ""), re.IGNORECASE)
            if m:
                return m.group()
        return None  # only the first content word counts
    return None


def single_token(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return ids[0] if len(ids) == 1 else None


def readout_tokens(samples, tokenizer, cap, seed):
    """Answer tokens (capped, drawn in seeded question order) plus the fixed rule, hedge and neutral sets.

    Returns (tokens, questions, dropped): tokens is a list of {kind, word, id}; questions maps each eligible
    question key "sample_id:index" to (word, token id)."""
    candidates = []
    for s in samples:
        texts = turn_texts(s)
        for i, q in enumerate(s["qa"]):
            if q.get("category") == SKIP_CATEGORY:
                continue
            word = answer_word(q, texts)
            if word:
                candidates.append((f"{s['sample_id']}:{i}", word))
    random.Random(seed).shuffle(candidates)
    tokens, seen, questions = [], set(), {}
    for key, word in candidates:
        tid = single_token(tokenizer, " " + word)
        if tid is None:  # the word is several tokens: no single readout token stands for it
            continue
        if tid not in seen:
            if len(seen) >= cap:
                continue
            seen.add(tid)
            tokens.append({"kind": "answer", "word": word, "id": tid})
        questions[key] = (word, tid)
    dropped = []
    for kind, words in FIXED.items():
        for word in words:
            tid = single_token(tokenizer, word)
            if tid is None:
                dropped.append(word)
            elif tid not in seen:
                seen.add(tid)
                tokens.append({"kind": kind, "word": word, "id": tid})
    return tokens, questions, dropped


# ---------- the lens ----------

def bins_for(T, K):
    """(bins, pairs): bin index of each position (-1 for position 0) and n(t), the targets at or after t."""
    t = np.arange(T)
    d = (T - K) - t
    bins = np.digitize(np.maximum(d, 0), BIN_EDGES)
    bins[0] = -1
    pairs = np.where(t < T - K, K, T - t).astype(np.float64)
    pairs[0] = 0
    return bins, pairs


def binned_vjp(model, ids, w, K, batch):
    """Per readout row k, layer l and distance bin b: sum over sources t in b of
    sum_{t' in last K} d (w_k . h_final,t') / d h_l,t; plus the pair count of each bin.

    ids is (1, T). Gradients for several rows share one forward pass (is_grads_batched); if the attention
    kernel cannot be batched that way, rows run one at a time."""
    import torch
    from jeval_v2.jlens import run_layers
    T = ids.shape[1]
    bins, pairs = bins_for(T, K)
    masks = torch.zeros(len(BIN_NAMES), T, dtype=torch.float32, device=ids.device)
    for b in range(len(BIN_NAMES)):
        masks[b, torch.as_tensor(bins == b, device=ids.device)] = 1.0
    hidden, _ = run_layers(model, ids, grad=True)
    layers = sorted(hidden)
    targets = hidden[layers[-1]][:, T - K:]
    inputs = [hidden[l] for l in layers]
    out = torch.zeros(w.shape[0], len(layers), len(BIN_NAMES), w.shape[1], dtype=torch.float64)

    def reduce(grads, rows):
        for i, g in enumerate(grads):  # g: (rows, 1, T, d)
            out[rows, i] = torch.einsum("bt,rtd->rbd", masks, g[:, 0].float()).double().cpu()

    batched = batch > 1
    start = 0
    while start < w.shape[0]:
        rows = list(range(start, min(start + (batch if batched else 1), w.shape[0])))
        cot = w[rows].to(targets.dtype)[:, None, None, :].expand(len(rows), 1, K, w.shape[1])
        try:
            if batched:
                grads = torch.autograd.grad(targets, inputs, grad_outputs=cot.contiguous(), retain_graph=True,
                                            is_grads_batched=True)
            else:  # a plain backward pass for one row; put the row axis back
                grads = [g[None] for g in torch.autograd.grad(targets, inputs, grad_outputs=cot[0].contiguous(),
                                                              retain_graph=True)]
        except (RuntimeError, NotImplementedError) as error:
            if not batched:
                raise
            # same result, one row per backward pass from here on; say so, since it is much slower
            print(f"binned_vjp: batched backward failed ({type(error).__name__}: {str(error)[:200]}); "
                  "falling back to one row at a time", file=sys.stderr, flush=True)
            batched = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        reduce(grads, rows)
        start = rows[-1] + 1
    pair_sums = np.array([pairs[bins == b].sum() for b in range(len(BIN_NAMES))])
    return out, pair_sums


def unembed(model, token_ids):
    gamma = model.model.norm.weight.float()
    return model.lm_head.weight[token_ids].float() * gamma[None, :]


def fit(args):
    import torch
    from jeval_v2.jlens_trace import load
    tokenizer, model = load(args.model, args.revision, args.device, args.dtype)
    samples = json.loads(Path(args.locomo).read_text(encoding="utf-8"))
    fit_ids = folds(samples, args.seed)[args.fold]
    tokens, _, dropped = readout_tokens(samples, tokenizer, args.cap, args.seed)
    w = unembed(model, [t["id"] for t in tokens])
    ends = []
    encoded = {}
    for s in samples:
        if str(s["sample_id"]) not in fit_ids:
            continue
        text, turns = conversation(s)
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        encoded[str(s["sample_id"])] = enc["input_ids"]
        ends += [(str(s["sample_id"]), e) for e in turn_token_starts(enc["offset_mapping"], turns) if e >= args.context]
    if not ends:
        raise SystemExit(f"no turn boundary in fold {args.fold} has {args.context} tokens before it")
    rng = random.Random(f"{args.seed}:{args.fold}")
    chosen = sorted(rng.sample(ends, min(args.contexts, len(ends))))
    total, pairs = 0, 0
    for n, (sid, end) in enumerate(chosen):
        ids = torch.tensor([encoded[sid][end - args.context:end]], device=args.device)
        sums, count = binned_vjp(model, ids, w, args.window, args.batch)
        total, pairs = total + sums, pairs + count
        print(f"{n + 1}/{len(chosen)} contexts", flush=True)
    with np.errstate(invalid="ignore", divide="ignore"):  # a bin with no pairs stays NaN: no lens there
        a = (total / pairs[None, None, :, None]).float().numpy()
    # write under a temporary name and rename, so a job killed mid-write never leaves a lens that looks finished
    tmp = Path(args.output).with_suffix(".partial.npz")
    np.savez(tmp, a=a, w=w.cpu().numpy(), token_ids=np.array([t["id"] for t in tokens]))
    meta = {"model": args.model, "revision": args.revision, "fold": args.fold, "fit_conversations": fit_ids,
            "contexts": [list(c) for c in chosen], "context_tokens": args.context, "window": args.window,
            "bins": BIN_NAMES, "pairs_per_bin": pairs.tolist(), "tokens": tokens, "dropped_fixed_words": dropped,
            "cap": args.cap, "seed": args.seed, "dtype": args.dtype}
    Path(args.output).with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
    tmp.replace(args.output)
    print(json.dumps({k: meta[k] for k in ("fold", "fit_conversations", "pairs_per_bin", "dropped_fixed_words")}))


# ---------- reading held-out conversations ----------

def windows(starts, n_tokens, size):
    """Consecutive non-overlapping token windows of at most size tokens, cut at turn starts."""
    cuts = [0] + [s for s in starts if 0 < s < n_tokens] + [n_tokens]
    out, lo = [], 0
    for prev, cut in zip(cuts, cuts[1:]):
        if cut - lo > size and prev > lo:
            out.append((lo, prev))
            lo = prev
    out.append((lo, n_tokens))
    return [(a, min(b, a + size)) for a, b in out]


def excluded(text, offsets, word):
    """Token indices overlapping a whole-word occurrence of word, and the tokens just before and after each."""
    spans = [m.span() for m in re.finditer(rf"(?<![A-Za-z0-9']){re.escape(word)}(?![A-Za-z0-9'])", text, re.IGNORECASE)]
    out = set()
    for i, (s, e) in enumerate(offsets):
        if any(s < b and e > a for a, b in spans):
            out.update((i - 1, i, i + 1))
    return out


def contains(text, word):
    return re.search(rf"(?<![A-Za-z0-9']){re.escape(word)}(?![A-Za-z0-9'])", text, re.IGNORECASE) is not None


def read(args):
    import torch
    from jeval_v2.jlens import run_layers
    from jeval_v2.jlens_trace import load
    meta = json.loads(Path(args.lens).with_suffix(".metadata.json").read_text())
    if (meta["model"], meta["revision"]) != (args.model, args.revision):
        raise ValueError(f"lens was fitted for {meta['model']}@{meta['revision']}, not {args.model}@{args.revision}")
    tokenizer, model = load(args.model, args.revision, args.device, args.dtype)
    lens = np.load(args.lens)
    a = torch.tensor(lens["a"], device=args.device)  # (V, L, B, d)
    w_all = torch.tensor(lens["w"], device=args.device)  # (V, d)
    index = {int(t): i for i, t in enumerate(lens["token_ids"])}
    samples = json.loads(Path(args.locomo).read_text(encoding="utf-8"))
    held_out = folds(samples, meta["seed"])[1 - meta["fold"]]
    _, questions, _ = readout_tokens(samples, tokenizer, meta["cap"], meta["seed"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, scores = [], []
    for s in samples:
        sid = str(s["sample_id"])
        if sid not in held_out:
            continue
        text, turns = conversation(s)
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        spans = turn_token_spans(offsets, turns)
        starts = [st for st, _ in spans]
        qs =[(key, *questions[key], set(evidence_parts(s["qa"][int(key.split(":")[1])])))
              for key in sorted(questions) if key.split(":")[0] == sid and questions[key][1] in index]
        if not qs:
            continue
        rows_q = torch.tensor([index[tid] for _, _, tid, _ in qs], device=args.device)
        for lo, hi in windows(starts, len(ids), args.context):
            with torch.no_grad():
                hidden, _ = run_layers(model, torch.tensor([ids[lo:hi]], device=args.device), grad=False)
            win_offsets = offsets[lo:hi]
            win_turns = [(t, st - lo, en - lo) for t, (st, en) in zip(turns, spans) if lo <= st < hi]
            # S[l]: (T, Q, B + 1), the J-lens score per bin and the logit-lens score, z-scored over positions 1..T-1
            S = []
            for l in sorted(hidden):
                h = hidden[l][0].float()
                lens_scores = torch.einsum("td,qbd->tqb", h, a[rows_q, l - 1].float())
                logit = (h @ w_all[rows_q].float().T)[:, :, None]
                z = torch.cat([lens_scores, logit], dim=2)
                body = z[1:]
                z = (z - body.mean(0, keepdim=True)) / (body.std(0, keepdim=True) + 1e-6)
                S.append(z.cpu())
            S = torch.stack(S)  # (L, T, Q, B+1)
            for qi, (key, word, tid, evidence) in enumerate(qs):
                skip = excluded(text, win_offsets, word)
                for turn, a_tok, b_tok in win_turns:
                    pos = [p for p in range(max(a_tok, 1), min(b_tok, hi - lo)) if p not in skip]
                    if not pos:
                        continue
                    scores.append(S[:, pos, qi].max(1).values.numpy().astype(np.float16))  # (L, B+1)
                    rows.append({"conversation": sid, "question": key, "word": word, "token": tid,
                                 "dia_id": turn["dia_id"], "contains": contains(content(turn["text"]), word),
                                 "evidence": turn["dia_id"] in evidence})
        print(f"conversation {sid}: {len(rows)} rows so far", flush=True)
    from jeval_v2.locomo import write_jsonl
    write_jsonl(out / "rows.jsonl", rows)
    np.save(out / "scores.npy", np.stack(scores))
    (out / "metadata.json").write_text(json.dumps({"lens": args.lens, "fold": meta["fold"], "held_out": held_out,
                                                   "model": args.model, "rows": len(rows)}, indent=2))


# ---------- report ----------

def auc(pos, neg):
    """Mann-Whitney AUC with ties counted as half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg) or np.isnan(pos).any() or np.isnan(neg).any():
        return np.nan  # NaN scores come from a bin with no pairs (an empty bin), and would otherwise tie at 0.5
    _, inverse, counts = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # average rank of each tie group, 1-based
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def conversation_aucs(rows, scores, measure):
    """{conversation: (L, B+1) mean AUC over its questions}; measure is 'visibility' or 'need'."""
    by_q = defaultdict(list)
    for i, r in enumerate(rows):
        by_q[(r["conversation"], r["question"])].append(i)
    per_conv = defaultdict(list)
    for (conv, _), idx in by_q.items():
        if measure == "visibility":
            pos = [i for i in idx if rows[i]["contains"]]
            neg = [i for i in idx if not rows[i]["contains"]]
        else:
            pos = [i for i in idx if rows[i]["evidence"] and rows[i]["contains"]]
            neg = [i for i in idx if rows[i]["contains"] and not rows[i]["evidence"]]
        if not pos or not neg:
            continue
        L, C = scores.shape[1:]
        per_conv[conv].append(np.array([[auc(scores[pos, l, c], scores[neg, l, c]) for c in range(C)]
                                        for l in range(L)]))
    return {c: np.nanmean(v, axis=0) for c, v in per_conv.items()}


def middle_half(L):
    return list(range(L // 4, (3 * L) // 4))  # 0-based indices of layers floor(L/4)+1 .. floor(3L/4)


def gate_stat(conv_auc):
    """G = mean over middle-half layers of [ (AUC_b2 + AUC_b3)/2 - AUC_b0 ], averaged over conversations."""
    m = np.mean(list(conv_auc.values()), axis=0)
    mid = middle_half(m.shape[0])
    return float(np.mean((m[mid, 2] + m[mid, 3]) / 2 - m[mid, 0]))


def bootstrap(conv_auc, stat, n, seed):
    rng = np.random.default_rng(seed)
    keys = sorted(conv_auc)
    draws = [stat({i: conv_auc[k] for i, k in enumerate(rng.choice(keys, len(keys)))}) for _ in range(n)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def fold_agreement(paths):
    a0, a1 = (np.load(p)["a"] for p in paths)
    num = (a0 * a1).sum(-1)
    den = np.linalg.norm(a0, axis=-1) * np.linalg.norm(a1, axis=-1) + 1e-12
    return (num / den).mean(0)  # (L, B): mean over tokens


def report(args):
    from jeval_v2.locomo import read_jsonl
    rows, scores = [], []
    for d in args.read_dir:
        rows += read_jsonl(Path(d) / "rows.jsonl")
        scores.append(np.load(Path(d) / "scores.npy").astype(np.float32))
    scores = np.concatenate(scores)
    out = {"rows": len(rows), "conversations": sorted({r["conversation"] for r in rows}),
           "columns": list(BIN_NAMES) + ["logit_lens"]}
    for measure in ("visibility", "need"):
        conv = conversation_aucs(rows, scores, measure)
        mean = np.mean(list(conv.values()), axis=0)
        entry = {"conversations": len(conv), "auc_by_layer": mean.round(4).tolist()}
        if len(conv) >= 2:
            g = gate_stat(conv)
            entry["G_far_minus_near_middle_half"] = g
            entry["G_interval_95"] = bootstrap(conv, gate_stat, args.bootstrap, args.seed)
        out[measure] = entry
    v = out["visibility"]
    if "G_interval_95" in v:
        g, lo = v["G_far_minus_near_middle_half"], v["G_interval_95"][0]
        if np.isnan(g) or np.isnan(lo):  # a far bin had no pairs when the lens was fitted (context too short)
            out["gate"] = "INCOMPLETE"
        else:
            out["gate"] = "PASS" if g >= 0.05 and lo > 0 else "FAIL"
    if args.lens and len(args.lens) == 2:
        out["fold_agreement_cosine_by_layer_bin"] = fold_agreement(args.lens).round(4).tolist()
    text = json.dumps(nan_to_none(out), indent=2)
    Path(args.output).write_text(text)
    print(text)


def nan_to_none(x):
    """JSON has no NaN: a measure with no data (e.g. an empty bin) is written as null."""
    if isinstance(x, dict):
        return {k: nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [nan_to_none(v) for v in x]
    return None if isinstance(x, float) and x != x else x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("fit", fit), ("read", read)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--locomo", required=True, help="locomo10.json")
        p.add_argument("--device", default="cuda")
        p.add_argument("--dtype", default="bfloat16")
        p.add_argument("--context", type=int, default=8192, help="tokens per context or read window")
        p.set_defaults(func=func)
        if name == "fit":
            p.add_argument("--fold", type=int, choices=[0, 1], required=True, help="fit on this fold's conversations")
            p.add_argument("--contexts", type=int, default=32)
            p.add_argument("--window", type=int, default=128, help="K, the target window at the context's end")
            p.add_argument("--cap", type=int, default=256, help="most answer tokens")
            p.add_argument("--batch", type=int, default=8, help="readout rows per batched backward pass")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--output", required=True)
        else:
            p.add_argument("--lens", required=True, help="npz from fit; read on the other fold")
            p.add_argument("--output-dir", required=True)
    p = sub.add_parser("report")
    p.add_argument("--read-dir", nargs="+", required=True, help="read outputs of both folds")
    p.add_argument("--lens", nargs="*", help="the two fold lenses, for fold agreement")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", required=True)
    p.set_defaults(func=report)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
