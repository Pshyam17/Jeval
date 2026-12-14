"""Does the compressor's residual stream, while it reads a turn, predict whether the turn survives compression,
and whether a later question needs it?

The compressor is the E11 model on the E11 prompt (generate.COMPRESS_PROMPT, ratio 0.5). For every turn of
every LoCoMo segment:
- kept: mean over the segment's 8 E11 compressions of the share of the turn's content words that the
  compression contains (lowercase exact match; a paraphrase counts as a drop);
- needed: the turn's dia_id is evidence for a category 1-4 LoCoMo question.
Features are the residual after each layer (0 = embeddings), mean-pooled over the turn's tokens, plus the
logit-lens probability of each token's own identity, averaged over the turn. Probes are ridge regressions,
trained leave-one-conversation-out, so no probe sees the conversation it scores.

The question for training a compressor: if a probe finds needed turns that the compressor drops, the model
represents more than it acts on.
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from jeval_v2.locomo import SKIP_CATEGORY, read_jsonl

WORD = re.compile(r"[a-z0-9']+")
STOP = frozenset("""the and for that this with you your are was were have has had but not just what when where
who how its it's i'm i've i'll can could would should will about from they them their there then than been
being into out our ours his her hers him she he we me my mine yes yeah oh so too very really also some any
all one get got like know think going thanks thank hey wow great good nice sure that's don't did does doing
""".split())
SURFACE = ("log_words", "turn_index", "segment_frac", "has_digit", "capitalised", "has_image", "surprisal")


def content_words(turn_text):
    """Content words of a rendered turn, without the speaker prefix."""
    body = turn_text.split(":", 1)[1] if ":" in turn_text else turn_text
    return {w for w in WORD.findall(body.lower()) if len(w) >= 3 and w not in STOP}


def kept_share(turn_text, compressions):
    words = content_words(turn_text)
    if not words or not compressions:
        return np.nan
    return float(np.mean([len(words & set(WORD.findall(c.lower()))) / len(words) for c in compressions]))


def evidence_ids(samples):
    """(sample_id, dia_id) pairs cited as evidence by a category 1-4 question."""
    out = set()
    for s in samples:
        for q in s["qa"]:
            if q.get("category") != SKIP_CATEGORY:
                for d in q.get("evidence", []):
                    for part in re.split(r"[;,\s]+", d):
                        if part:
                            out.add((str(s["sample_id"]), part))
    return out


def turn_spans(original, start, speakers):
    """Char span in the prompt and text of each turn of a segment (line 0 is the session header).

    A turn's text can contain line breaks, so a new turn starts only at a line beginning with a speaker."""
    turns, pos = [], start
    for i, line in enumerate(original.split("\n")):
        if i > 0:
            if not turns or any(line.startswith(f"{sp}: ") for sp in speakers):
                turns.append([pos, pos + len(line)])
            else:
                turns[-1][1] = pos + len(line)
        pos += len(line) + 1
    return [(a, b, original[a - start:b - start]) for a, b in turns]


def tokens_in(offsets, span):
    lo, hi = span
    return [i for i, (s, e) in enumerate(offsets) if s < hi and e > lo and e > s]


def surface(turn_text, index, order_frac, surprisal):
    body = turn_text.split(":", 1)[1] if ":" in turn_text else turn_text
    return [np.log1p(len(body.split())), index, order_frac, float(bool(re.search(r"\d", body))),
            len(re.findall(r"\b[A-Z][a-z]+", body)), float("[shared image" in body), surprisal]


def features(args):
    import torch
    from jeval_v2.jlens import run_layers
    from jeval_v2.jlens_trace import compress_prompt, load
    tokenizer, model = load(args.model, args.revision, args.device, "bfloat16")
    segments = read_jsonl(args.segments)
    by_segment = defaultdict(list)
    for c in read_jsonl(args.candidates):
        by_segment[c["segment_id"]].append(c["text"])
    samples = json.loads(Path(args.locomo).read_text(encoding="utf-8"))
    needed = evidence_ids(samples)
    speakers = {str(s["sample_id"]): (s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]) for s in samples}
    orders = defaultdict(int)
    for s in segments:
        orders[s["group_id"]] = max(orders[s["group_id"]], s["order"])
    gamma, eps, W = model.model.norm.weight.float(), model.model.norm.variance_epsilon, model.lm_head.weight
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, pooled, own, skipped = [], [], [], []
    for n, seg in enumerate(segments):
        spans = turn_spans(seg["original"], 0, speakers[seg["group_id"]])
        if len(spans) != len(seg["dia_ids"]):
            skipped.append(seg["id"])  # a turn that starts with a speaker name in its own text
            continue
        prompt, (lo, _), _ = compress_prompt(tokenizer, seg["original"], args.ratio)
        enc = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
        ids = enc["input_ids"].to(args.device)
        offsets = enc["offset_mapping"][0].tolist()
        with torch.no_grad():
            hidden, logits = run_layers(model, ids, grad=False)
            hidden[0] = model.get_input_embeddings()(ids)
            # surprisal of each token under the model's own next-token prediction
            logp = logits[0, :-1].float().log_softmax(-1)
            surprisal = torch.cat([torch.zeros(1, device=ids.device), -logp.gather(1, ids[0, 1:, None])[:, 0]])
            for t, (a, b, text) in enumerate(turn_spans(seg["original"], lo, speakers[seg["group_id"]])):
                pos = tokens_in(offsets, (a, b))
                if not pos:
                    continue
                H = torch.stack([hidden[l][0, pos].float() for l in range(len(hidden))])  # (L+1, tokens, d)
                pooled.append(H.mean(1).cpu().numpy().astype(np.float16))
                z = gamma * H * torch.rsqrt(H.pow(2).mean(-1, keepdim=True) + eps)
                own_lp = (z.to(W.dtype) @ W.T).float().log_softmax(-1)[:, torch.arange(len(pos)), ids[0, pos]]
                own.append(own_lp.mean(1).cpu().numpy())
                rows.append({"segment_id": seg["id"], "group_id": seg["group_id"], "dia_id": seg["dia_ids"][t],
                             "turn": t, "text": text,
                             "kept": kept_share(text, by_segment[seg["id"]]),
                             "needed": (seg["group_id"], seg["dia_ids"][t]) in needed,
                             "surface": surface(text, t, seg["order"] / max(1, orders[seg["group_id"]]),
                                                float(surprisal[pos].mean()))})
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(segments)} segments", flush=True)
    with (out / "turns.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    np.save(out / "pooled.npy", np.stack(pooled))
    np.save(out / "own_logit.npy", np.stack(own))
    meta = {"model": args.model, "revision": args.revision, "ratio": args.ratio, "turns": len(rows),
            "needed": int(sum(r["needed"] for r in rows)), "layers": len(pooled[0]),
            "segments_skipped": skipped}
    (out / "features.metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


def oof(X, y, groups, alphas=(1e-1, 1, 10, 100, 1e3, 1e4)):
    """Out-of-fold ridge predictions, leaving one conversation out; alpha by efficient LOO on the training part."""
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    pred = np.full(len(y), np.nan)
    for g in np.unique(groups):
        test = groups == g
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=alphas)).fit(X[~test], y[~test])
        pred[test] = model.predict(X[test])
    return pred


def auc(score, label):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(score)
    return float(roc_auc_score(label[ok], score[ok])) if len(set(label[ok])) == 2 else np.nan


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(spearmanr(a[ok], b[ok]).statistic)


def by_conversation_interval(stat, groups, bootstrap, seed, *arrays):
    """95% interval of stat over a resample of whole conversations."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    draws = []
    for _ in range(bootstrap):
        idx = np.concatenate([np.flatnonzero(groups == g) for g in rng.choice(ids, len(ids))])
        draws.append(stat(*(a[idx] for a in arrays)))
    return [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))]


def probe(args):
    out = Path(args.output_dir)
    rows = read_jsonl(out / "turns.jsonl")
    pooled = np.load(out / "pooled.npy", mmap_mode="r")
    own = np.load(out / "own_logit.npy")
    keep = np.array([r["kept"] for r in rows], dtype=float)
    ok = ~np.isnan(keep)  # turns with no content words have no kept score
    rows, pooled, own, keep = [r for r, o in zip(rows, ok) if o], pooled[ok], own[ok], keep[ok]
    need = np.array([r["needed"] for r in rows])
    groups = np.array([r["group_id"] for r in rows])
    S = np.array([r["surface"] for r in rows], dtype=float)
    layers = pooled.shape[1]
    report = {"turns": len(rows), "needed_share": float(need.mean()), "kept_mean": float(keep.mean()),
              "kept_auc_for_needed": auc(keep, need), "surface_features": SURFACE}

    # baselines: surface features, and the words of the turn
    from sklearn.feature_extraction.text import TfidfVectorizer
    words = TfidfVectorizer(min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    T = words.fit_transform([r["text"].split(":", 1)[-1] for r in rows]).toarray().astype(np.float32)
    base = {"surface": S, "words": T}
    preds = {}
    for name, X in base.items():
        preds[f"{name}->kept"] = oof(X, keep, groups)
        preds[f"{name}->needed"] = oof(X, need.astype(float), groups)
    report["baselines"] = {name: {"kept_spearman": spearman(preds[f"{name}->kept"], keep),
                                  "needed_auc": auc(preds[f"{name}->needed"], need)} for name in base}

    # per layer: hidden-state probes and the logit-lens own-token readout
    per_layer = {}
    for l in range(layers):
        X = np.asarray(pooled[:, l], dtype=np.float32)
        pk, pn = oof(X, keep, groups), oof(X, need.astype(float), groups)
        preds[f"layer{l}->kept"], preds[f"layer{l}->needed"] = pk, pn
        per_layer[l] = {"kept_spearman": spearman(pk, keep), "needed_auc": auc(pn, need),
                        "own_logit_kept_spearman": spearman(own[:, l], keep)}
        print(l, json.dumps(per_layer[l]), flush=True)
    report["per_layer"] = per_layer
    best_k = max(per_layer, key=lambda l: per_layer[l]["kept_spearman"])
    best_n = max(per_layer, key=lambda l: per_layer[l]["needed_auc"])
    report["best_layer"] = {"kept": best_k, "needed": best_n}
    # the best layer is chosen on the same out-of-fold scores; intervals below are for that layer, so they
    # are slightly optimistic; the per-layer curve is the less selected view

    # beyond surface: hidden state plus surface features against surface alone
    Xn = np.hstack([np.asarray(pooled[:, best_n], dtype=np.float32), S])
    preds["layer+surface->needed"] = oof(Xn, need.astype(float), groups)
    Xk = np.hstack([np.asarray(pooled[:, best_k], dtype=np.float32), S])
    preds["layer+surface->kept"] = oof(Xk, keep, groups)

    # the training question: among turns the compressor mostly drops, can the probe still find needed ones?
    dropped = keep < np.median(keep)
    pn = preds[f"layer{best_n}->needed"]
    report["needed_among_dropped"] = {
        "turns": int(dropped.sum()), "needed": int(need[dropped].sum()),
        "probe_auc": auc(pn[dropped], need[dropped]),
        "surface_auc": auc(preds["surface->needed"][dropped], need[dropped]),
        "words_auc": auc(preds["words->needed"][dropped], need[dropped])}
    # and is the probe's needed score related to keeping at all, once need is fixed
    report["probe_needed_vs_kept_spearman"] = {"needed_turns": spearman(pn[need], keep[need]),
                                               "other_turns": spearman(pn[~need], keep[~need])}

    iv = lambda f, *a: by_conversation_interval(f, groups, args.bootstrap, args.seed, *a)
    report["intervals"] = {
        "kept_auc_for_needed": iv(auc, keep, need),
        f"layer{best_n}_needed_auc": iv(auc, pn, need),
        "surface_needed_auc": iv(auc, preds["surface->needed"], need),
        "words_needed_auc": iv(auc, preds["words->needed"], need),
        "layer+surface_needed_auc": iv(auc, preds["layer+surface->needed"], need),
        "probe_minus_kept_needed_auc": iv(lambda p, k, n: auc(p, n) - auc(k, n), pn, keep, need),
        "probe_minus_surface_needed_auc": iv(lambda p, s, n: auc(p, n) - auc(s, n), pn, preds["surface->needed"], need),
        f"layer{best_k}_kept_spearman": iv(spearman, preds[f"layer{best_k}->kept"], keep),
        "surface_kept_spearman": iv(spearman, preds["surface->kept"], keep),
        "layer+surface_kept_spearman": iv(spearman, preds["layer+surface->kept"], keep)}
    report["point"] = {"layer+surface_needed_auc": auc(preds["layer+surface->needed"], need),
                       "layer+surface_kept_spearman": spearman(preds["layer+surface->kept"], keep)}
    np.savez(out / "oof.npz", **{k.replace("->", "_to_").replace("+", "_"): v for k, v in preds.items()})
    text = json.dumps(report, indent=2, default=float)
    (out / "report.json").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("features")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--segments", required=True, help="E11 segments.jsonl")
    p.add_argument("--candidates", required=True, help="E11 candidates.jsonl")
    p.add_argument("--locomo", required=True, help="locomo10.json, for evidence dialogue IDs")
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--device", default="cuda")
    p.set_defaults(run=features)
    p = sub.add_parser("probe")
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=probe)
    for p in sub.choices.values():
        p.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
