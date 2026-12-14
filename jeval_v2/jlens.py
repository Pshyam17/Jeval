"""Jacobian lens on an LLM used as the Knowledge Triage type classifier (Zerhoudi et al., CIKM '26).

The paper's open-weight classifier is Qwen3-Next-80B given ADJUDICATOR_SYSTEM; this runs a smaller Qwen3
with the same prompt. The lens follows "Verbalizable Representations Form a Global Workspace" (Anthropic,
2026): J_l = E[d h_final,t' / d h_l,t] over source positions t and targets t' >= t, read as
W_U norm(J_l h_l). Only the five label rows are needed. RMSNorm is gamma * x / rms(x), and the 1/rms factor
is shared by all labels, so label k scores as a_k . h with a_k = J_l^T (gamma * W_U[k]): five
vector-Jacobian products per prompt instead of the full d x d Jacobian. Scores are therefore comparable
across labels at one layer and position, not as absolute logits across layers.
"""
import argparse
import ast
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jeval_v2.locomo import read_jsonl, write_jsonl

LABELS = ("CONSTRAINT", "PROCEDURAL", "BELIEF", "PREFERENCE", "EPISODIC")
FORMS = ("imperative", "declarative", "conditional", "passive")
# experiments/add_qwen_classifier.py: the user turn for the Qwen3-Next row of the paper's classifier table
USER_TEMPLATE = "ITEM: {text}\n\nTYPE:"
MAX_ITEM_CHARS = 400
# rule-marking words for the report's rule-word versus other-word split; chosen by hand after the first
# all-item report, before the adversarial-only analysis, so that split is post hoc
RULE_WORDS = frozenset({"never", "not", "do", "must", "cannot", "forbidden", "required", "mandatory", "always",
                        "should", "no", "only", "unless", "be", "is", "if", "shall"})


def module_literal(path, name):
    """A top-level literal from a source file, without importing it (the paper code needs API clients)."""
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(getattr(t, "id", None) == name for t in targets):
            # bare names (GOLD is keyed by CONSTRAINT, PROCEDURAL, ...) are read as their own spelling
            value = ast.parse(ast.unparse(node.value), mode="eval")
            for n in ast.walk(value):
                for field, child in ast.iter_fields(n):
                    if isinstance(child, list):
                        child[:] = [ast.Constant(c.id) if isinstance(c, ast.Name) else c for c in child]
            return ast.literal_eval(value.body)
    raise KeyError(f"{name} not found in {path}")


def build_items(triage_repo, skill_repo):
    """Labelled items from the released code: no item is relabelled here."""
    items = []
    rules = module_literal(Path(triage_repo) / "experiments/adversarial_classifier.py", "BASE_RULES")
    for r, (domain, _, _, *phrasings) in enumerate(rules):
        for form, text in zip(FORMS, phrasings):
            items.append({"id": f"adv:{r}:{form}", "source": "adversarial", "gold": "CONSTRAINT",
                          "form": form, "domain": domain, "text": text})
    gold = module_literal(Path(skill_repo) / "scripts/build_training_data.py", "GOLD")
    for label, texts in gold.items():
        for i, text in enumerate(texts):
            items.append({"id": f"seed:{label}:{i}", "source": "seed", "gold": label.upper(), "text": text})
    # openFDA / LegalBench safety sentences with the paper's phrasing-form label; no type label is released
    phrasing = json.loads((Path(triage_repo) / "results/phrasing_distribution.json").read_text(encoding="utf-8"))
    for i, row in enumerate(phrasing["per_sentence"]):
        items.append({"id": f"real:{i}", "source": f"real-{row['source']}", "gold": None,
                      "form": row["form"], "text": row["text"]})
    return items


def corpus_lines(triage_repo, n, seed):
    """Unlabelled lines of real agent configs (AgentArtifactCorpus sample) for averaging the Jacobian."""
    lines = []
    for path in sorted((Path(triage_repo) / "data/sample").glob("*.md")):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip().lstrip("-*# ").strip()
            if len(line) >= 12:
                lines.append(line)
    lines = sorted(set(lines))
    random.Random(seed).shuffle(lines)
    return lines[:n]


def render(tokenizer, system, text):
    """Chat prompt ending where the assistant writes the label; returns prompt and the item's char span."""
    text = text[:MAX_ITEM_CHARS]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": USER_TEMPLATE.format(text=text)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    start = prompt.rindex(text)
    return prompt, (start, start + len(text))


def label_token_ids(tokenizer):
    ids = [tokenizer.encode(label, add_special_tokens=False)[0] for label in LABELS]
    if len(set(ids)) != len(ids):
        raise ValueError(f"label first tokens collide: {dict(zip(LABELS, ids))}")
    return ids


def load(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16).to(args.device)
    model.eval().requires_grad_(False)
    return tokenizer, model


def unembed_rows(model, ids):
    """gamma * W_U[k] for each label: the label direction in the pre-norm residual stream."""
    gamma = model.model.norm.weight.float()
    return model.lm_head.weight[ids].float() * gamma[None, :]  # (labels, d)


class Residuals:
    """Captures the residual stream after every decoder layer (index l = after layer l, l = 1..L)."""

    def __init__(self, model):
        self.hidden, self.handles = {}, []
        for i, layer in enumerate(model.model.layers):
            self.handles.append(layer.register_forward_hook(self._hook(i + 1)))

    def _hook(self, index):
        def hook(_, __, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if tensor.requires_grad:
                tensor.retain_grad()
            self.hidden[index] = tensor
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def forward(model, tokenizer, prompt, device, grad):
    enc = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    hidden, logits = run_layers(model, enc["input_ids"].to(device), grad)
    return enc["offset_mapping"][0].tolist(), hidden, logits


def run_layers(model, ids, grad):
    import torch
    embeds = model.get_input_embeddings()(ids)
    if grad:
        embeds = embeds.detach().requires_grad_(True)
    caps = Residuals(model)
    try:
        with torch.set_grad_enabled(grad):
            logits = model(inputs_embeds=embeds).logits
    finally:
        caps.close()
    return caps.hidden, logits


def vjp_sums(model, ids, w, target):
    """Per layer and label, sum over (t, t') of w_k^T d h_final,t' / d h_l,t, and the number of pairs.

    Position 0 is left out as source and target: it is an attention sink with an outsized norm."""
    import torch
    hidden, _ = run_layers(model, ids, grad=True)
    layers = len(hidden)
    final = hidden[layers]  # residual after the last layer = input to the final norm
    T = final.shape[1]
    targets = slice(T - 1, T) if target == "last" else slice(1, T)
    sums = torch.zeros(layers, w.shape[0], w.shape[1], dtype=torch.float64, device=w.device)
    for k in range(w.shape[0]):
        for h in hidden.values():
            h.grad = None
        (final[0, targets].to(w.dtype) @ w[k]).sum().backward(retain_graph=k < w.shape[0] - 1)
        for l in range(1, layers + 1):
            # causality zeroes every t' < t term on its own
            sums[l - 1, k] = hidden[l].grad[0, 1:].double().sum(0)
    pairs = (T - 1) if target == "last" else (T - 1) * T // 2
    return sums, pairs


def fit(args):
    """Average a_k = J_l^T w_k over unlabelled corpus prompts; no labelled item is used."""
    tokenizer, model = load(args)
    system = module_literal(Path(args.triage_repo) / "knowledge_triage/classifier_cascade.py", "ADJUDICATOR_SYSTEM")
    w = unembed_rows(model, label_token_ids(tokenizer))
    total, pairs = 0, 0
    lines = corpus_lines(args.triage_repo, args.prompts, args.seed)
    for n, line in enumerate(lines):
        prompt, _ = render(tokenizer, system, line)
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(args.device)
        sums, count = vjp_sums(model, ids, w, args.target)
        total, pairs = total + sums, pairs + count
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(lines)} prompts", flush=True)
    a = (total / pairs).float().cpu().numpy()
    layers = a.shape[0]
    np.savez(args.output, a=a, w=w.cpu().numpy(), labels=np.array(LABELS))
    meta = {"model": args.model, "revision": args.revision, "target": args.target, "prompts": len(lines),
            "pairs": pairs, "seed": args.seed, "layers": layers, "triage_repo_commit": git_head(args.triage_repo)}
    Path(args.output).with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


def git_head(path):
    head = Path(path) / ".git/HEAD"
    if not head.exists():
        return None
    ref = head.read_text().strip()
    if not ref.startswith("ref: "):
        return ref
    loose = Path(path) / ".git" / ref[5:]
    return loose.read_text().strip() if loose.exists() else None


def label_logprobs(model, tokenizer, prompt, device):
    """Log-probability of each full label written right after the prompt (the model's decision)."""
    import torch
    base = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    seqs = [base + tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), tokenizer.pad_token_id or 0, device=device)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, device=device)
        mask[i, :len(s)] = 1
    with torch.no_grad():
        logp = model(input_ids=ids, attention_mask=mask).logits.float().log_softmax(-1)
    out = []
    for i, s in enumerate(seqs):
        positions = range(len(base) - 1, len(s) - 1)
        out.append(float(sum(logp[i, p, s[p + 1]] for p in positions)))
    return out


def read(args):
    """Model decision, J-lens and logit-lens label scores at the answer position and on each item token."""
    import torch
    tokenizer, model = load(args)
    system = module_literal(Path(args.triage_repo) / "knowledge_triage/classifier_cascade.py", "ADJUDICATOR_SYSTEM")
    lens = np.load(args.lens)
    a = torch.tensor(lens["a"], device=args.device)  # (layers, labels, d)
    w = unembed_rows(model, label_token_ids(tokenizer))
    items = read_jsonl(args.items)
    rows, last_j, last_ll, token_j, token_ll = [], [], [], [], []
    for item in items:
        prompt, (lo, hi) = render(tokenizer, system, item["text"])
        offsets, hidden, logits = forward(model, tokenizer, prompt, args.device, grad=False)
        H = torch.stack([hidden[l][0].float() for l in sorted(hidden)])  # (layers, T, d)
        j = torch.einsum("ltd,lkd->ltk", H, a)
        ll = torch.einsum("ltd,kd->ltk", H, w)
        span = [i for i, (s, e) in enumerate(offsets) if s < hi and e > lo and e > s]
        logp = label_logprobs(model, tokenizer, prompt, args.device)
        first = logits[0, -1, label_token_ids(tokenizer)].float()
        rows.append({**item, "decision": LABELS[int(np.argmax(logp))], "label_logprobs": logp,
                     "first_token_decision": LABELS[int(first.argmax())],
                     "tokens": [prompt[offsets[i][0]:offsets[i][1]] for i in span],
                     "token_chars": [[offsets[i][0] - lo, offsets[i][1] - lo] for i in span]})
        last_j.append(j[:, -1].cpu().numpy())
        last_ll.append(ll[:, -1].cpu().numpy())
        token_j.append(j[:, span].cpu().numpy().astype(np.float16))
        token_ll.append(ll[:, span].cpu().numpy().astype(np.float16))
    write_jsonl(Path(args.output_dir) / "items.jsonl", rows)
    np.savez(Path(args.output_dir) / "scores.npz", last_j=np.stack(last_j), last_ll=np.stack(last_ll),
             token_j=ragged(token_j), token_ll=ragged(token_ll))
    print(json.dumps({"items": len(rows), "decisions": Counter(r["decision"] for r in rows)}))


def ragged(arrays):
    out = np.empty(len(arrays), dtype=object)
    out[:] = arrays
    return out


def tfidf_model(skill_repo):
    m = json.loads((Path(skill_repo) / "scripts/model.json").read_text(encoding="utf-8"))
    order = [m["classes"].index(label.lower()) for label in LABELS]
    coef = np.array(m["coef"])[order]
    return m["vocab"], np.array(m["idf"]), coef, np.array(m["intercept"])[order]


def tfidf_classify(model, text):
    """Same arithmetic as triage.py _learned_classify."""
    vocab, idf, coef, bias = model
    words = re.findall(r"[a-z0-9']+", text.lower())
    counts = Counter(vocab[g] for g in words + [f"{a}_{b}" for a, b in zip(words, words[1:])] if g in vocab)
    vec = {j: c * idf[j] for j, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    scores = bias + sum(coef[:, j] * v / norm for j, v in vec.items())
    return LABELS[int(np.argmax(scores))]


def margin(scores, k=0):
    """Score of label k minus the mean of the others, along the last axis."""
    others = [i for i in range(scores.shape[-1]) if i != k]
    return scores[..., k] - scores[..., others].mean(-1)


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 else float("nan")


def report(args):
    rows = read_jsonl(Path(args.read_dir) / "items.jsonl")
    scores = dict(np.load(Path(args.read_dir) / "scores.npz", allow_pickle=True))
    if args.source:
        keep = [i for i, r in enumerate(rows) if r["source"] == args.source]
        rows = [rows[i] for i in keep]
        scores = {key: value[keep] for key, value in scores.items()}
    tfidf = tfidf_model(args.skill_repo)
    out = {"n": len(rows), "source": args.source}

    # 1. who calls what a constraint: LLM decision vs released tf-idf model, by source and phrasing form
    groups = defaultdict(list)
    for r in rows:
        groups[(r["source"], r.get("form") or r["gold"])].append(r)
    table = {}
    for key, rs in sorted(groups.items()):
        table["/".join(key)] = {"n": len(rs),
                                "llm_constraint": np.mean([r["decision"] == "CONSTRAINT" for r in rs]),
                                "tfidf_constraint": np.mean([tfidf_classify(tfidf, r["text"]) == "CONSTRAINT" for r in rs]),
                                "llm_correct": np.mean([r["decision"] == r["gold"] for r in rs]) if rs[0]["gold"] else None}
    out["constraint_rate"] = table
    out["first_token_agrees_with_full_label"] = np.mean([r["decision"] == r["first_token_decision"] for r in rows])

    # 2. at which layer the answer position already holds the final decision
    decision = np.array([LABELS.index(r["decision"]) for r in rows])
    out["answer_position_agreement_by_layer"] = {
        lens: [float(np.mean(scores[key][:, l].argmax(-1) == decision)) for l in range(scores[key].shape[1])]
        for lens, key in (("jlens", "last_j"), ("logit_lens", "last_ll"))}
    out["decision_share"] = {LABELS[k]: float(np.mean(decision == k)) for k in range(len(LABELS))}

    # 2b. CONSTRAINT margin at the answer position by phrasing form, z-scored over the selected items per layer
    forms = [r.get("form") for r in rows]
    layers = scores["last_j"].shape[1]
    if any(forms):
        by_form = {}
        for l in range(layers):
            m = margin(scores["last_j"][:, l])
            m = (m - m.mean()) / (m.std() + 1e-6)
            by_form[l + 1] = {f: float(np.mean([v for v, g in zip(m, forms) if g == f]))
                              for f in sorted({f for f in forms if f})}
        out["answer_constraint_margin_by_form"] = by_form

    # 3. which words push toward CONSTRAINT, and does that match the tf-idf weights
    vocab, _, coef, _ = tfidf
    tfidf_margin = margin(coef.T)  # per vocabulary entry
    by_layer = {}
    for l in args.layers or sorted({*range(0, layers, max(1, layers // 12)), layers - 1}):
        word_scores = defaultdict(list)
        for r, tj in zip(rows, scores["token_j"]):
            m = margin(tj[l].astype(np.float32))
            m = (m - m.mean()) / (m.std() + 1e-6)  # within-item z-score: lens scale differs by layer and item
            for word, value in word_values(r, m):
                word_scores[word].append(value)
        mean = {wd: float(np.mean(v)) for wd, v in word_scores.items() if len(v) >= args.min_count}
        shared = [wd for wd in mean if wd in vocab]
        rule = [mean[wd] for wd in mean if wd in RULE_WORDS]
        by_layer[l + 1] = {
            "top_constraint_words": sorted(mean, key=mean.get, reverse=True)[:20],
            "rule_word_mean_z": float(np.mean(rule)) if rule else None, "rule_words": len(rule),
            "other_word_mean_z": float(np.mean([mean[wd] for wd in mean if wd not in RULE_WORDS])),
            "spearman_vs_tfidf": spearman([mean[wd] for wd in shared], [tfidf_margin[vocab[wd]] for wd in shared]),
            "words_compared": len(shared)}
    out["word_constraint_push"] = by_layer
    out["tfidf_top_constraint_words"] = sorted((wd for wd in vocab if "_" not in wd),
                                               key=lambda wd: tfidf_margin[vocab[wd]], reverse=True)[:20]
    text = json.dumps(out, indent=2, default=float)
    Path(args.output).write_text(text)
    print(text)


def word_values(row, values):
    """Max token score per lowercase word of the item, using the same word regex as the tf-idf model."""
    text = row["text"][:MAX_ITEM_CHARS]
    for match in re.finditer(r"[a-z0-9']+", text.lower()):
        inside = [v for (s, e), v in zip(row["token_chars"], values) if s < match.end() and e > match.start()]
        if inside:
            yield match.group(), max(inside)


def run_items(args):
    items = build_items(args.triage_repo, args.skill_repo)
    write_jsonl(args.output, items)
    print(json.dumps({"items": len(items), "by_source": Counter(i["source"] for i in items),
                      "triage_repo_commit": git_head(args.triage_repo), "skill_repo_commit": git_head(args.skill_repo)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("items", help="labelled items from the released Knowledge Triage code")
    p.add_argument("--triage-repo", required=True, help="checkout of searchsim-org/cikm26-knowledge-triage")
    p.add_argument("--skill-repo", required=True, help="checkout of searchsim-org/knowledge-triage-skill")
    p.add_argument("--output", required=True)
    p.set_defaults(func=run_items)
    for name, func in (("fit", fit), ("read", read)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--triage-repo", required=True)
        p.add_argument("--device", default="cuda")
        p.set_defaults(func=func)
        if name == "fit":
            p.add_argument("--prompts", type=int, default=1000)
            p.add_argument("--target", choices=["all", "last"], default="all",
                           help="all: targets t' >= t as in the paper; last: only the answer position")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--output", required=True)
        else:
            p.add_argument("--lens", required=True)
            p.add_argument("--items", required=True)
            p.add_argument("--output-dir", required=True)
    p = sub.add_parser("report")
    p.add_argument("--read-dir", required=True)
    p.add_argument("--skill-repo", required=True)
    p.add_argument("--source", help="only items of this source, e.g. adversarial")
    p.add_argument("--layers", type=int, nargs="*", help="0-based layer indices for the word analysis")
    p.add_argument("--min-count", type=int, default=3)
    p.add_argument("--output", required=True)
    p.set_defaults(func=report)
    args = parser.parse_args()
    if getattr(args, "output_dir", None):
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
