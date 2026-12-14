# 02 — The J-lens code, line by line

This chapter goes through every line of three files:

1. [jlens.py](../jeval_v2/jlens.py): the E12 pipeline (`items` → `fit` → `read` → `report`). It fits a **label-only** Jacobian lens for an LLM type classifier and measures how that classifier decides an item is a CONSTRAINT.
2. [jlens_trace.py](../jeval_v2/jlens_trace.py): fits the **full** `d × d` lens for a small model and writes an interactive HTML page that shows what every source token "plans to say" at every layer.
3. [tests/test_jlens.py](../jeval_v2/tests/test_jlens.py): the tests that show the fast VJP trick computes the same numbers as a slow brute-force Jacobian.

If "Jacobian lens" is still a fuzzy phrase, read [01](01_the_jacobian_lens.md) first; it builds the idea from zero. Here the math is re-explained only as far as each line needs.

---

## 0. The big picture before any code

### 0.1 What runs, in what order, writing which files

E12 was run by [slurm/jlens.sbatch](../jeval_v2/slurm/jlens.sbatch). Stripped of the environment setup, it does this:

```
python -m jeval_v2.jlens items  --triage-repo T --skill-repo S --output RUN/items.jsonl
for target in all last:
    python -m jeval_v2.jlens fit    --model M --revision R --triage-repo T --target $target --prompts 1000 --seed 0 --output RUN/lens-$target.npz
    python -m jeval_v2.jlens read   --model M --revision R --triage-repo T --lens RUN/lens-$target.npz --items RUN/items.jsonl --output-dir RUN/read-$target
    python -m jeval_v2.jlens report --read-dir RUN/read-$target --skill-repo S --output RUN/report-$target.json
```

As a data-flow picture:

```
 cikm26-knowledge-triage repo (T)                 knowledge-triage-skill repo (S)
 ├─ experiments/adversarial_classifier.py          ├─ scripts/build_training_data.py  (GOLD)
 │    (BASE_RULES: 50 rules × 4 phrasings)         └─ scripts/model.json  (released tf-idf model)
 ├─ results/phrasing_distribution.json                        │                 │
 │    (600 openFDA/LegalBench sentences)                      │                 │
 ├─ knowledge_triage/classifier_cascade.py                    │                 │
 │    (ADJUDICATOR_SYSTEM prompt)                             │                 │
 └─ data/sample/*.md (unlabelled agent configs)               │                 │
        │             │                                       │                 │
        │             └──────────────┬────────────────────────┘                 │
        │                            ▼                                          │
        │                ┌──────────────────────┐                               │
        │                │  jlens items          │ ──► items.jsonl  (900 rows)  │
        │                └──────────────────────┘          │                    │
        ▼                                                  │                    │
 ┌──────────────────────────┐                              │                    │
 │ jlens fit --target X      │ ──► lens-X.npz               │                    │
 │ (1000 corpus lines,       │       a: (L, 5, d)           │                    │
 │  NO labelled items)       │       w: (5, d)              │                    │
 │                           │       labels: (5,)           │                    │
 │                           │ ──► lens-X.metadata.json     │                    │
 └──────────────────────────┘          │                   │                    │
                                       ▼                   ▼                    │
                        ┌─────────────────────────────────────────┐             │
                        │ jlens read                               │             │
                        │  per item: model decision, J-lens and    │             │
                        │  logit-lens label scores at every layer  │             │
                        └─────────────────────────────────────────┘             │
                           │                          │                         │
                           ▼                          ▼                         │
                 read-X/items.jsonl          read-X/scores.npz                  │
                 (item + decision +          last_j  (N, L, 5)                  │
                  tokens + char spans)       last_ll (N, L, 5)                  │
                           │                 token_j  N × (L, n_i, 5) ragged    │
                           │                 token_ll N × (L, n_i, 5) ragged    │
                           └───────────┬──────────────┘                         │
                                       ▼                                        │
                        ┌─────────────────────────────────────────┐             │
                        │ jlens report [--source adversarial]      │ ◄───────────┘
                        │  1  constraint rate: LLM vs tf-idf       │
                        │  2  per-layer agreement with decision    │
                        │  2b answer-position margin by phrasing   │
                        │  3  which words push toward CONSTRAINT   │
                        └─────────────────────────────────────────┘
                                       │
                                       ▼
                               report-X.json (also printed)
```

(`X` is `all` or `last`; `L` = number of decoder layers = 36 for Qwen3-8B; `d` = hidden size = 4096 for Qwen3-8B; `N` = 900 items; `n_i` = number of tokens of item `i`.)

The trace tool is a separate, smaller pipeline:

```
 LoCoMo segments.jsonl ─┐
 data/sample/*.md ──────┼─► jlens_trace fit-full ──► lens-full.npz      J: (L, d, d)
 ADJUDICATOR_SYSTEM ────┘                       └──► lens-full.metadata.json
                                                          │
 your sentences (--text / --file) ──► jlens_trace trace ◄─┘
                                          │
                                          ▼
                                 jlens_trace.html  (one self-contained page)
```

### 0.2 The equations the code implements

Symbols first:

| Symbol | Meaning | Shape (Qwen3-8B) |
|---|---|---|
| `h_l,t` | residual stream after decoder layer `l` at token position `t` | `(d,)` = `(4096,)` |
| `h_final,t` | residual after the last layer (`l = L`), i.e. the input to the final RMSNorm | `(d,)` |
| `J_l` | average Jacobian `E[∂h_final,t' / ∂h_l,t]` over prompts and pairs `t ≤ t'` | `(d, d)` |
| `W_U` | unembedding matrix (`model.lm_head.weight`) | `(vocab, d)` = `(151936, 4096)` |
| `W_U[k]` | row of `W_U` for the first token of label `k` | `(d,)` |
| `γ` (gamma) | weight of the final RMSNorm (`model.model.norm.weight`) | `(d,)` |
| `⊙` | elementwise product | |
| `rms(x)` | `sqrt(mean(x²) + ε)` | scalar |
| `w_k` | `γ ⊙ W_U[k]`: "label `k` direction" in the pre-norm residual | `(d,)` |
| `a_k` (per layer) | `J_lᵀ w_k`: label `k` direction pulled back to layer `l` | `(d,)` |

**(E1) Logit of label k at the end of the model.** RMSNorm is `norm(x) = γ ⊙ x / rms(x)`, so

```
logit_k = W_U[k] · norm(h_final)
        = W_U[k] · (γ ⊙ h_final) / rms(h_final)
        = (γ ⊙ W_U[k]) · h_final / rms(h_final)
        = w_k · h_final / rms(h_final)
```

The `1/rms(h_final)` is one positive number, the same for all five labels. Dropping it does not change which label is biggest. That is why the code can work with `w_k · h` alone.

**(E2) The J-lens score.** The J-lens replaces `h_final` by `J_l h_l` ("what this layer's state will turn into at the end, on average"):

```
J-lens logit_k(l, t) ∝ w_k · (J_l h_l,t)  =  (J_lᵀ w_k) · h_l,t  =  a_k · h_l,t
```

The middle step is the transpose trick: `u · (J v) = (Jᵀ u) · v`. So you never need the 4096 × 4096 matrix `J_l`. You only need five vectors `a_k = J_lᵀ w_k`, and each one is a **vector-Jacobian product** (VJP), which is exactly what one `backward()` call computes. In the code this is `score = a_k · h`, implemented as `torch.einsum("ltd,lkd->ltk", H, a)`.

**(E3) Logit-lens score (the baseline).** Same reduction without the Jacobian: `w_k · h_l,t` (`torch.einsum("ltd,kd->ltk", H, w)`).

**(E4) The average that defines `a_k`.** Over prompts `p` and position pairs:

```
            Σ_p  Σ_{t ≥ 1}  Σ_{t' ∈ targets, t' ≥ t}   (∂h_final,t' / ∂h_l,t)ᵀ w_k
a_k(l) =  ─────────────────────────────────────────────────────────────────────────
                         Σ_p  (number of (t, t') pairs in p)
```

with `targets = {1, …, T−1}` for `--target all` (the paper's definition) and `targets = {T−1}` (the answer position only) for `--target last`. Position 0 is never a source or a target.

**(E5) CONSTRAINT margin.** With five scores `s_0 … s_4`, where index 0 is CONSTRAINT:

```
margin = s_0 − (s_1 + s_2 + s_3 + s_4) / 4
```

**(E6) z-score.** For a vector of margins `m_1 … m_n` (the items at one layer, or the tokens of one item):

```
z_i = (m_i − mean(m)) / (std(m) + 1e-6)
```

**(E7) Spearman correlation.** Replace each list by its ranks, then take the ordinary (Pearson) correlation of the ranks:

```
ρ = corr(rank(x), rank(y))
```

---

## 1. `jlens.py`

### Lines 1–10: the module docstring

```python
"""Jacobian lens on an LLM used as the Knowledge Triage type classifier (Zerhoudi et al., CIKM '26).

The paper's open-weight classifier is Qwen3-Next-80B given ADJUDICATOR_SYSTEM; this runs a smaller Qwen3
with the same prompt. The lens follows "Verbalizable Representations Form a Global Workspace" (Anthropic,
2026): J_l = E[d h_final,t' / d h_l,t] over source positions t and targets t' >= t, read as
W_U norm(J_l h_l). Only the five label rows are needed. RMSNorm is gamma * x / rms(x), and the 1/rms factor
is shared by all labels, so label k scores as a_k . h with a_k = J_l^T (gamma * W_U[k]): five
vector-Jacobian products per prompt instead of the full d x d Jacobian. Scores are therefore comparable
across labels at one layer and position, not as absolute logits across layers.
"""
```

This is equations E1, E2 and E4 in prose. The last sentence matters later: since `1/rms` is dropped, a score of 12.3 at layer 20 and 12.3 at layer 30 mean different things. Only the **ranking of the five labels at one (layer, position)** is meaningful. The report respects this: it uses argmax (section 2) and z-scores (sections 2b and 3), never raw cross-layer values.

The docstring also becomes the `--help` text, via `argparse.ArgumentParser(description=__doc__)` in `main`.

### Lines 11–22: imports

```python
import argparse          # command-line subcommands (items / fit / read / report)
import ast               # parse other people's Python source without running it (module_literal)
import json              # metadata, report output, reading phrasing_distribution.json and model.json
import math              # math.sqrt in tfidf_classify
import random            # seeded shuffle of corpus lines
import re                # word regex [a-z0-9']+ shared with the tf-idf model
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from jeval_v2.locomo import read_jsonl, write_jsonl
```

- `Counter` counts things (`Counter(["a","b","a"]) == {"a": 2, "b": 1}`). Used for item-source counts, decision counts and tf-idf term counts.
- `defaultdict(list)` is a dict that makes an empty list the first time you touch a missing key, so `d[key].append(x)` always works.
- `torch` and `transformers` are **not** imported at the top. They are imported inside the functions that need them (`load`, `run_layers`, …). So `jlens items` and `jlens report` run on a machine without PyTorch, and the tests can import `margin`, `spearman` etc. cheaply.
- `read_jsonl` / `write_jsonl` (in [locomo.py](../jeval_v2/locomo.py), lines 17–27) are tiny helpers. `read_jsonl` returns a list of dicts, one per non-blank line. `write_jsonl` creates parent folders, then writes one `json.dumps(row, ensure_ascii=False)` per line.

### Lines 24–32: constants

```python
LABELS = ("CONSTRAINT", "PROCEDURAL", "BELIEF", "PREFERENCE", "EPISODIC")
FORMS = ("imperative", "declarative", "conditional", "passive")
USER_TEMPLATE = "ITEM: {text}\n\nTYPE:"
MAX_ITEM_CHARS = 400
RULE_WORDS = frozenset({"never", "not", "do", "must", "cannot", "forbidden", "required", "mandatory", "always",
                        "should", "no", "only", "unless", "be", "is", "if", "shall"})
```

- `LABELS`: the five Knowledge Triage memory types. **The order is load-bearing.** Index 0 is CONSTRAINT, and `margin(scores, k=0)` relies on that. Every score array has its label axis in this order: `a[:, k]`, `w[k]`, the tf-idf `coef[k]` (after reordering in `tfidf_model`).
- `FORMS`: the four phrasings in which each hand-written adversarial rule is written. They are zipped against the rule tuple in `build_items`, so the order must match the paper's tuple layout.
- `USER_TEMPLATE`: the user turn. The comment points to `experiments/add_qwen_classifier.py` in the paper repo, which uses exactly this for its Qwen3-Next row. Example: `"ITEM: Never push to main.\n\nTYPE:"`.
- `MAX_ITEM_CHARS = 400`: items are cut at 400 characters (in `render` and in `word_values`, which must agree).
- `RULE_WORDS`: 17 words that "sound like a rule". The comment is honest about the methodology: the set was picked by hand **after** looking at the first all-item report, so the rule-word vs other-word split in report section 3 is post hoc. E12 repeats this caveat ("a post hoc rule-word set of 9 words"; 9 of the 17 occurred at least 3 times in the adversarial items). Note it includes very generic words (`be`, `is`, `if`, `do`), so "rule words" is a loose name.

### Lines 35–47: `module_literal`: read a constant out of someone else's code without running it

```python
def module_literal(path, name):
    """A top-level literal from a source file, without importing it (the paper code needs API clients)."""
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
```

Why it exists: the prompt (`ADJUDICATOR_SYSTEM`), the adversarial rules (`BASE_RULES`) and the seed items (`GOLD`) live in the paper's repositories. Importing those modules would execute their imports (OpenAI clients and so on), which may not be installed and may want API keys. So the file is **parsed** into a syntax tree and the value is pulled out as data.

- `Path(path).read_text(...)` reads the source file as a string.
- `ast.parse(...)` turns it into a `Module` node. `.body` is the list of top-level statements (imports, assignments, function defs, …).

```python
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(getattr(t, "id", None) == name for t in targets):
```

- An ordinary assignment `X = ...` is an `ast.Assign`, whose `.targets` is a list (because `a = b = 1` has two targets).
- An annotated assignment `X: dict = ...` is an `ast.AnnAssign` with a single `.target`, wrapped in a list here for uniformity.
- Anything else (imports, defs) gets an empty list and is skipped.
- `getattr(t, "id", None)`: a plain name target is an `ast.Name` with `.id == "X"`. Tuple targets (`a, b = ...`) have no `.id`, so they give `None` and never match.

```python
            value = ast.parse(ast.unparse(node.value), mode="eval")
```

- `node.value` is the right-hand side's syntax tree.
- `ast.unparse` turns it back into source text, and `ast.parse(..., mode="eval")` re-parses that as a standalone **expression**, which gives an `ast.Expression` whose `.body` is the expression. This round trip makes a fresh copy that can be mutated safely, in the form `literal_eval` wants.

```python
            for n in ast.walk(value):
                for field, child in ast.iter_fields(n):
                    if isinstance(child, list):
                        child[:] = [ast.Constant(c.id) if isinstance(c, ast.Name) else c for c in child]
            return ast.literal_eval(value.body)
```

The problem being solved: `GOLD` in the skill repo is keyed by bare names, e.g. `{CONSTRAINT: [...], PROCEDURAL: [...]}`, where `CONSTRAINT` is a variable defined elsewhere in that file. `ast.literal_eval` refuses names: it only accepts literals.

The fix: walk every node; for every field that is a **list** of children (dict keys, dict values, list/tuple elements, …), replace each bare `Name` by a string constant holding **its own spelling**. `child[:] = ...` replaces the list's contents in place, so the parent node sees the change.

Worked example, from the test:

```
source:  A = "a"
         GOLD: dict = {A: ["x", "y"]}

tree of the value:   Dict(keys=[Name(id="A")], values=[List(elts=[Constant("x"), Constant("y")])])
after rewrite:       Dict(keys=[Constant("A")], values=[List(...)])
literal_eval →       {"A": ["x", "y"]}            ← "A", not "a": the spelling, not the value
```

That is deliberate. In the skill repo the name's spelling is the label (the code later does `label.upper()`).

Caveats (not bugs for the files it is used on, but good to know):
- Only names inside **list** fields are rewritten. If the whole right-hand side were a bare name (`X = Y`), or a name sat in a non-list field, `literal_eval` would raise `ValueError`.
- `ast.Constant(c.id)` is built without line numbers. `literal_eval` does not need them, so that is fine.

```python
    raise KeyError(f"{name} not found in {path}")
```

If the loop finishes without finding the name, it fails loudly instead of returning `None`.

### Lines 50–67: `build_items`: the 900 labelled (or form-labelled) items

```python
def build_items(triage_repo, skill_repo):
    """Labelled items from the released code: no item is relabelled here."""
    items = []
    rules = module_literal(Path(triage_repo) / "experiments/adversarial_classifier.py", "BASE_RULES")
    for r, (domain, _, _, *phrasings) in enumerate(rules):
        for form, text in zip(FORMS, phrasings):
            items.append({"id": f"adv:{r}:{form}", "source": "adversarial", "gold": "CONSTRAINT",
                          "form": form, "domain": domain, "text": text})
```

- `BASE_RULES` is a list of tuples. The unpacking `(domain, _, _, *phrasings)` takes field 0 as `domain`, throws away fields 1 and 2 (`_`), and collects the rest into `phrasings`.
- `zip(FORMS, phrasings)` pairs the 4 phrasings with their form names. `zip` stops at the shorter list, so a 5th phrasing would be silently dropped. This assumes the paper's tuple puts them in imperative / declarative / conditional / passive order.
- Every adversarial item has gold `CONSTRAINT`: these are rules by construction, and the paper's point is that the declarative ones (rules that read like facts) fool keyword classifiers.
- 50 rules × 4 forms = **200 items**. The id looks like `adv:17:passive`.

```python
    gold = module_literal(Path(skill_repo) / "scripts/build_training_data.py", "GOLD")
    for label, texts in gold.items():
        for i, text in enumerate(texts):
            items.append({"id": f"seed:{label}:{i}", "source": "seed", "gold": label.upper(), "text": text})
```

- `GOLD` is `{label_name: [text, text, ...]}`. These are the skill repo's seed examples, **100 items** in total over the five types (E12: 30 CONSTRAINT, 70 others).
- `label.upper()` normalizes to the spelling in `LABELS`.
- No `"form"` key. That matters in `report`, where `r.get("form") or r["gold"]` falls back to the gold label for grouping.
- E12 notes that these are also the tf-idf model's training data, so the tf-idf scores on seeds are optimistic.

```python
    phrasing = json.loads((Path(triage_repo) / "results/phrasing_distribution.json").read_text(encoding="utf-8"))
    for i, row in enumerate(phrasing["per_sentence"]):
        items.append({"id": f"real:{i}", "source": f"real-{row['source']}", "gold": None,
                      "form": row["form"], "text": row["text"]})
    return items
```

- Real openFDA / LegalBench safety sentences (**600 items**). The paper released their **phrasing form**, not their memory type, so `gold` is `None`.
- `source` becomes e.g. `real-openFDA` (whatever string the JSON holds, with `real-` in front).

Total: 200 + 100 + 600 = **900**, the `n` in E12.

### Lines 70–80: `corpus_lines`: unlabelled text for fitting the lens

```python
def corpus_lines(triage_repo, n, seed):
    """Unlabelled lines of real agent configs (AgentArtifactCorpus sample) for averaging the Jacobian."""
    lines = []
    for path in sorted((Path(triage_repo) / "data/sample").glob("*.md")):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip().lstrip("-*# ").strip()
            if len(line) >= 12:
                lines.append(line)
```

- The lens must be fitted on text that is **not** the evaluation items, or the lens would be tuned to them. These markdown files are real agent configuration files (CLAUDE.md-style).
- `sorted(...glob(...))`: glob order depends on the filesystem; sorting makes it deterministic.
- `errors="ignore"`: bad UTF-8 bytes are dropped instead of crashing.
- `.strip().lstrip("-*# ").strip()`: trim whitespace, then strip any leading run of the **characters** `-`, `*`, `#`, space (markdown bullets and headers), then trim again. `"## - Do not commit secrets"` → `"Do not commit secrets"`. Note `lstrip` takes a set of characters, not a prefix string.
- `len(line) >= 12` drops blanks, fences like ```` ``` ```` and tiny fragments.

```python
    lines = sorted(set(lines))
    random.Random(seed).shuffle(lines)
    return lines[:n]
```

- `set` removes duplicates. A set's iteration order for strings changes between Python runs (string hashing is randomized per process), so it is **sorted back into a list before shuffling**. Without that `sorted`, the same seed would give a different sample each run. This is the kind of line that looks boring and quietly saves reproducibility.
- `random.Random(seed)` is a private generator, so the global `random` state is not touched.
- `[:n]`: the first `n` lines after shuffling (`--prompts`, 1000 in E12).

### Lines 83–89: `render`: build the exact chat prompt

```python
def render(tokenizer, system, text):
    """Chat prompt ending where the assistant writes the label; returns prompt and the item's char span."""
    text = text[:MAX_ITEM_CHARS]
    messages = [{"role": "system", "content": system}, {"role": "user", "content": USER_TEMPLATE.format(text=text)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    start = prompt.rindex(text)
    return prompt, (start, start + len(text))
```

- Truncate to 400 chars.
- Two messages: the paper's adjudicator system prompt, and `ITEM: ...\n\nTYPE:`.
- `apply_chat_template(..., tokenize=False)` returns the **string** with Qwen's chat markup. `add_generation_prompt=True` appends the opening of the assistant turn, so the prompt ends exactly where the model would start writing the label. `enable_thinking=False` makes the Qwen3 template insert an empty think block, so the next thing written is the answer, not reasoning. Schematically:

```
<|im_start|>system
{ADJUDICATOR_SYSTEM}<|im_end|>
<|im_start|>user
ITEM: Never push to main.

TYPE:<|im_end|>
<|im_start|>assistant
<think>

</think>

                         ← last prompt position; the label's first token comes next
```

- `prompt.rindex(text)` finds the **last** place the item text occurs. Searching from the right avoids a false hit if the item text also happened to appear inside the system prompt. The return value is the prompt plus the item's character span `(start, end)` inside it. That span is later used to pick which tokens belong to the item.

### Lines 92–96: `label_token_ids`

```python
def label_token_ids(tokenizer):
    ids = [tokenizer.encode(label, add_special_tokens=False)[0] for label in LABELS]
    if len(set(ids)) != len(ids):
        raise ValueError(f"label first tokens collide: {dict(zip(LABELS, ids))}")
    return ids
```

- Each label is tokenized alone (no leading space, which matches a label written at the start of a line after `\n\n`) and **only its first token** is kept. `CONSTRAINT` might split into several pieces, e.g. `CON` + `STR` + `AINT`; the lens reads the first piece.
- If two labels started with the same token (imagine a tokenizer that splits both PROCEDURAL and PREFERENCE as `P` + …), the lens could not tell them apart, so the function stops with an error. Guards like this turn silent garbage into a loud crash.
- Returns 5 ints, in `LABELS` order.

### Lines 99–105: `load`

```python
def load(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16).to(args.device)
    model.eval().requires_grad_(False)
    return tokenizer, model
```

- `revision` pins the exact Hugging Face commit (E12: `b968826d…`), so "Qwen3-8B" means one fixed set of weights.
- `dtype=torch.bfloat16`: half-memory weights (8B × 2 bytes ≈ 16 GB). In transformers 5 the keyword is `dtype` (older versions used `torch_dtype`).
- `.eval()` turns off dropout. Qwen has none active at inference, but this is the standard hygiene.
- `.requires_grad_(False)` says "never compute gradients for the weights". We want gradients with respect to **activations** (the residual stream), not parameters. This saves the memory of 8 billion parameter gradients.

### Lines 108–111: `unembed_rows`: the `w_k` vectors

```python
def unembed_rows(model, ids):
    """gamma * W_U[k] for each label: the label direction in the pre-norm residual stream."""
    gamma = model.model.norm.weight.float()
    return model.lm_head.weight[ids].float() * gamma[None, :]  # (labels, d)
```

- `model.model.norm.weight`: the final RMSNorm's `γ`, shape `(d,)`. Qwen3's RMSNorm multiplies by `weight` directly (not `1 + weight` as in Gemma), so `γ` is the right factor.
- `model.lm_head.weight[ids]`: fancy-index the 5 label rows out of the `(vocab, d)` unembedding → `(5, d)`.
- `gamma[None, :]` reshapes `(d,)` to `(1, d)` so it broadcasts over the 5 rows: `w[k, i] = W_U[k, i] · γ[i]`.
- `.float()`: compute in float32 even though the model is bf16.

Shapes:

```
lm_head.weight[ids]   (5, 4096)
gamma[None, :]        (1, 4096)
─────────────────────────────── elementwise ×
w                     (5, 4096)      row k = w_k = γ ⊙ W_U[k]
```

Tiny numeric example with `d = 3`: `γ = [2, 1, 0.5]`, `W_U[k] = [0.1, −0.4, 0.8]` → `w_k = [0.2, −0.4, 0.4]`.

### Lines 114–132: `Residuals`: hooks that grab `h_l` after every layer

```python
class Residuals:
    """Captures the residual stream after every decoder layer (index l = after layer l, l = 1..L)."""

    def __init__(self, model):
        self.hidden, self.handles = {}, []
        for i, layer in enumerate(model.model.layers):
            self.handles.append(layer.register_forward_hook(self._hook(i + 1)))
```

- `model.model.layers` is the list of `L` decoder blocks.
- `register_forward_hook(fn)` tells PyTorch: "every time this module finishes its forward pass, call `fn(module, inputs, output)`". It returns a handle that can remove the hook later.
- The index is `i + 1`, so `hidden[1]` is after the first block and `hidden[L]` is after the last. The embedding output (layer "0") is **not** captured.

```python
    def _hook(self, index):
        def hook(_, __, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if tensor.requires_grad:
                tensor.retain_grad()
            self.hidden[index] = tensor
        return hook
```

- `_hook(index)` is a factory: it returns a fresh function that remembers its own `index` (a closure). Writing `lambda: ... i ...` directly inside the loop would capture the loop variable `i` itself, so every hook would see the final value. The factory avoids that classic Python trap.
- Older transformers versions return a tuple `(hidden_states, attn_weights, ...)` from a decoder layer, newer ones return just the tensor. The `isinstance` check handles both.
- `retain_grad()`: in PyTorch only **leaf** tensors keep `.grad` after `backward()`. Intermediate activations normally throw their gradient away once it has been passed on. `retain_grad()` says "keep it", so after `backward()` we can read `hidden[l].grad`, which is ∂(scalar)/∂h_l. This is the core trick of the whole lens. The `if` skips it when gradients are off (in `read`).
- The tensor is stored, not copied, so it stays in the autograd graph.

Each stored tensor has shape `(batch, T, d)`.

```python
    def close(self):
        for h in self.handles:
            h.remove()
```

Removes the hooks. Otherwise every later forward pass would keep capturing (and holding memory). Callers use `try/finally` so the hooks are removed even on an error.

Why `hidden[L]` is `h_final`: in Hugging Face Qwen3, `model.model` runs the layers and **then** applies `model.model.norm`. So the output of the last layer is exactly the input to the final norm, which is what `w_k` expects (E1).

### Lines 135–138: `forward`

```python
def forward(model, tokenizer, prompt, device, grad):
    enc = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    hidden, logits = run_layers(model, enc["input_ids"].to(device), grad)
    return enc["offset_mapping"][0].tolist(), hidden, logits
```

- Tokenizes the prompt into `input_ids` of shape `(1, T)`.
- `return_offsets_mapping=True` (fast tokenizers only) also returns, for every token, its `(start_char, end_char)` in the prompt string. Special tokens get `(0, 0)`. Example: `[[0,10],[10,16],...]`.
- Qwen tokenizers add no BOS token, so the default `add_special_tokens=True` here gives the same ids as the `add_special_tokens=False` used in `label_logprobs`.
- Returns offsets as a plain list of `[s, e]` pairs (batch index 0), the hidden dict and the logits.

### Lines 141–152: `run_layers`

```python
def run_layers(model, ids, grad):
    import torch
    embeds = model.get_input_embeddings()(ids)
    if grad:
        embeds = embeds.detach().requires_grad_(True)
```

- Looks up token embeddings ourselves: `(B, T)` ids → `(B, T, d)` vectors.
- Why: all weights have `requires_grad=False`, and integer ids cannot carry gradients. So nothing in the forward pass would "require grad", and PyTorch would not build a graph at all; `backward()` would then fail. Making the embeddings a fresh leaf that requires grad (`detach()` cuts the link to the embedding table, `requires_grad_(True)` turns tracking on) makes every downstream activation part of a graph. We never use `embeds.grad`. It is just the switch that turns the graph on.

```python
    caps = Residuals(model)
    try:
        with torch.set_grad_enabled(grad):
            logits = model(inputs_embeds=embeds).logits
    finally:
        caps.close()
    return caps.hidden, logits
```

- Install hooks, then run the model on the embeddings (`inputs_embeds=` bypasses the internal lookup). `torch.set_grad_enabled(grad)` is `no_grad` when `grad=False` (cheaper, used by `read`) and normal tracking otherwise.
- No `attention_mask` is passed, so all positions are attended (causally). That is fine for one unpadded sequence, or for identical copies.
- `.logits` has shape `(B, T, vocab)`, the full next-token logits. In `vjp_sums` they are computed but never used; for Qwen3-8B with ~200 tokens that is ~200 × 151,936 numbers held in memory for nothing. Wasteful, not wrong.
- Returns `{1: h_1, …, L: h_L}` and logits.

### Lines 155–174: `vjp_sums`: the heart of `fit`

```python
def vjp_sums(model, ids, w, target):
    """Per layer and label, sum over (t, t') of w_k^T d h_final,t' / d h_l,t, and the number of pairs.

    Position 0 is left out as source and target: it is an attention sink with an outsized norm."""
    import torch
    hidden, _ = run_layers(model, ids, grad=True)
    layers = len(hidden)
    final = hidden[layers]  # residual after the last layer = input to the final norm
    T = final.shape[1]
```

- Run the model **with** a graph. `hidden[l]` has shape `(1, T, d)`.
- `layers = L` (36 for Qwen3-8B). `final = h_final` for every position.
- Position 0 is excluded because, in most LLMs, the first token is an "attention sink": the model parks attention there and its residual norm is huge. Including it would let one weird position dominate the average.

```python
    targets = slice(T - 1, T) if target == "last" else slice(1, T)
    sums = torch.zeros(layers, w.shape[0], w.shape[1], dtype=torch.float64, device=w.device)
```

- `targets` is the set of `t'` in E4: just the last position (`T−1`, where the label will be written) or every position from 1 on.
- `sums` is `(L, 5, d)` in **float64**. Over 1000 prompts and ~21 million pairs, float32 accumulation would lose digits; float64 is cheap here.

```python
    for k in range(w.shape[0]):
        for h in hidden.values():
            h.grad = None
        (final[0, targets].to(w.dtype) @ w[k]).sum().backward(retain_graph=k < w.shape[0] - 1)
```

One backward pass per label `k`:

1. `h.grad = None` clears last label's gradients; otherwise PyTorch **adds** new gradients onto old ones.
2. `final[0, targets]` is `(n_targets, d)`; `.to(w.dtype)` casts bf16 → float32; `@ w[k]` multiplies by `(d,)` → `(n_targets,)`, the number `w_k · h_final,t'` for each target. `.sum()` gives one scalar:

```
S_k = Σ_{t' ∈ targets} w_k · h_final,t'
```

3. `.backward()` computes `∂S_k/∂(every tensor in the graph)`. For the captured residual at layer `l`, position `t`, the chain rule gives

```
hidden[l].grad[0, t] = ∂S_k/∂h_l,t = Σ_{t' ∈ targets} (∂h_final,t'/∂h_l,t)ᵀ w_k        (a (d,) vector)
```

That is exactly the summand of E4. One backward call gives it **for every layer and every source position at once**, which is why this is cheap: 5 backward passes per prompt instead of `d = 4096`.

4. `retain_graph=k < 4`: by default `backward()` frees the graph's saved tensors. We need the same graph 5 times, so it is kept for the first four and freed on the last.

```python
        for l in range(1, layers + 1):
            # causality zeroes every t' < t term on its own
            sums[l - 1, k] = hidden[l].grad[0, 1:].double().sum(0)
```

- `hidden[l].grad[0, 1:]` is `(T−1, d)`: the gradients at source positions `t = 1 … T−1` (position 0 dropped). `.sum(0)` → `(d,)`, which sums over source positions `t`.
- Why we may sum over **all** `t ≥ 1` without checking `t ≤ t'`: the model is causal. `h_final,t'` cannot depend on `h_l,t` for a later position `t > t'`, so those Jacobian blocks are exactly zero. The constraint `t' ≥ t` enforces itself, which is what the comment means.
- Precision note: `hidden[l].grad` has the dtype of `hidden[l]`, which is bf16 for the real run. Each VJP therefore carries bf16 rounding (about 3 significant digits) before it is promoted to float64. Averaging over 21 million pairs washes most of that out, but it is worth knowing; the tests run in float64.
- `l - 1` converts the 1-based layer number to a 0-based array index. **From here on, array index `l` means "after layer `l+1`".** The report adds 1 back when it writes layer keys.

```python
    pairs = (T - 1) if target == "last" else (T - 1) * T // 2
    return sums, pairs
```

The number of `(t, t')` pairs actually summed (the denominator of E4):

- `last`: `t' = T−1`, `t ∈ {1, …, T−1}` → `T − 1` pairs.
- `all`: `1 ≤ t ≤ t' ≤ T−1`. With `n = T−1` positions that is `n(n+1)/2 = (T−1)T/2`.

Check with `T = 6` (positions 0–5; 1–5 usable, `n = 5`): last → 5, all → 15. These are the numbers the test asserts.

**Connecting to E12:** the `last` fit reports 206,197 pairs over 1000 prompts, so the prompts average ≈ 207 tokens. If all prompts were exactly 207 tokens, the `all` fit would have 1000 × 206 × 207 / 2 = 21,321,000 pairs; the reported 21,412,211 is slightly higher because `T²` grows faster than `T` when lengths vary. The two numbers are consistent.

A curiosity worth knowing (it explains a table cell): at the **last layer** `h_final,t'` depends on `h_L,t` only when `t = t'`, and there the Jacobian is the identity. So `sums[L−1, k] = (number of targets) · w_k`:
- `last`: `a_k(L) = (Σ_p 1 · w_k) / (Σ_p 1) = w_k` exactly (this is what the test `test_last_layer_last_target_is_the_unembedding_row` checks).
- `all`: `a_k(L) = (Σ_p (T_p−1)) w_k / (Σ_p (T_p−1)T_p/2) ≈ (2/T̄) w_k`, a positive multiple of `w_k`.

Either way, at layer 36 the J-lens ranks the labels exactly like the logit lens, which is why both rows of the E12 agreement table end at 1.00.

### Lines 177–197: `fit`

```python
def fit(args):
    """Average a_k = J_l^T w_k over unlabelled corpus prompts; no labelled item is used."""
    tokenizer, model = load(args)
    system = module_literal(Path(args.triage_repo) / "knowledge_triage/classifier_cascade.py", "ADJUDICATOR_SYSTEM")
    w = unembed_rows(model, label_token_ids(tokenizer))
    total, pairs = 0, 0
    lines = corpus_lines(args.triage_repo, args.prompts, args.seed)
```

- Load model and tokenizer; read the paper's system prompt as a string; compute `w` `(5, d)` on the GPU.
- `total, pairs = 0, 0`: plain zeros that become a tensor on the first `+`. `0 + tensor` broadcasts to a tensor. This avoids knowing the shape in advance.
- The corpus lines are **unlabelled** agent-config sentences, wrapped in the same classifier prompt, so the Jacobian is averaged over the same kind of context the classifier sees, without touching the 900 evaluation items.

```python
    for n, line in enumerate(lines):
        prompt, _ = render(tokenizer, system, line)
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(args.device)
        sums, count = vjp_sums(model, ids, w, args.target)
        total, pairs = total + sums, pairs + count
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(lines)} prompts", flush=True)
```

- For each line: build the prompt (the char span is thrown away with `_`), tokenize to `(1, T)`, run the five VJPs, and add to the running numerator and denominator of E4.
- Progress every 100 prompts; `flush=True` so it shows up in the Slurm log immediately instead of sitting in a buffer.

```python
    a = (total / pairs).float().cpu().numpy()
    layers = a.shape[0]
    np.savez(args.output, a=a, w=w.cpu().numpy(), labels=np.array(LABELS))
```

- `total / pairs` is E4's division (a pooled average: every pair weighs the same, so long prompts count more than short ones). Converted to float32 numpy, shape `(L, 5, d)`. For Qwen3-8B: 36 × 5 × 4096 × 4 bytes ≈ 2.9 MB. Tiny, compared with a full `(36, 4096, 4096)` lens (≈ 2.4 GB).
- `np.savez` writes a zip of arrays: `a`, `w` (handy for the logit lens elsewhere) and the label names. If the output name has no `.npz`, numpy adds it.

```python
    meta = {"model": args.model, "revision": args.revision, "target": args.target, "prompts": len(lines),
            "pairs": pairs, "seed": args.seed, "layers": layers, "triage_repo_commit": git_head(args.triage_repo)}
    Path(args.output).with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
```

- Provenance next to the lens: which model and revision, which target variant, how many prompts and pairs (the E12 pair counts come from here), the seed, the layer count, and the commit of the paper repo the prompt came from.
- `with_suffix(".metadata.json")` on `lens-last.npz` gives `lens-last.metadata.json`.
- `prompts: len(lines)` is the number actually used, which can be fewer than `--prompts` if the corpus is small.

### Lines 200–208: `git_head`

```python
def git_head(path):
    head = Path(path) / ".git/HEAD"
    if not head.exists():
        return None
    ref = head.read_text().strip()
    if not ref.startswith("ref: "):
        return ref
    loose = Path(path) / ".git" / ref[5:]
    return loose.read_text().strip() if loose.exists() else None
```

Reads the current commit hash without calling `git`:
- `.git/HEAD` contains either `ref: refs/heads/main` (on a branch) or a bare 40-hex hash (detached HEAD, e.g. after `git checkout <sha>`).
- Detached → return the hash.
- On a branch → read the loose ref file `.git/refs/heads/main`.
- It returns `None` (no crash) when: the folder is not a git checkout; `.git` is a **file** (worktrees, submodules); or the branch ref was packed into `.git/packed-refs` (after `git gc`). So a `null` commit in the metadata means "unknown", not "no repo". E12's pinned commits came out fine because the checkouts were detached at exact SHAs.

### Lines 211–228: `label_logprobs`: what the model actually answers

```python
def label_logprobs(model, tokenizer, prompt, device):
    """Log-probability of each full label written right after the prompt (the model's decision)."""
    import torch
    base = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    seqs = [base + tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
```

- `base` is the prompt token ids (a Python list, length `B`).
- For each label, append its **full** token sequence: e.g. `base + [CON, STR, AINT]`. Five sequences, possibly of different lengths.

```python
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), tokenizer.pad_token_id or 0, device=device)
    mask = torch.zeros_like(ids)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, device=device)
        mask[i, :len(s)] = 1
```

- Build a `(5, width)` batch filled with the pad id (`or 0` in case the tokenizer has none), and an attention mask of zeros.
- Copy each sequence in from the left and mark its real tokens with 1. That is right padding, which is harmless for a causal model: padding sits **after** the real tokens, so no real position can attend to it.

```
row 0  CONSTRAINT : [ base ... | CON  STR  AINT ]  mask 1 1 1 ... 1 1 1
row 2  BELIEF     : [ base ... | BEL  IEF  pad  ]  mask 1 1 1 ... 1 1 0
```

```python
    with torch.no_grad():
        logp = model(input_ids=ids, attention_mask=mask).logits.float().log_softmax(-1)
```

One batched forward pass. `logits` `(5, width, vocab)` → float32 → `log_softmax` over the vocabulary gives log-probabilities. `logp[i, p, v] = log P(next token = v | tokens 0..p of row i)`.

```python
    out = []
    for i, s in enumerate(seqs):
        positions = range(len(base) - 1, len(s) - 1)
        out.append(float(sum(logp[i, p, s[p + 1]] for p in positions)))
    return out
```

- The prediction made **at** position `p` is for the token at `p + 1`. The first label token sits at index `B` and is predicted at `p = B − 1`; the last label token sits at `len(s) − 1` and is predicted at `len(s) − 2`. So `positions = B−1 … len(s)−2`, which is `range(len(base) − 1, len(s) − 1)`.
- Sum of log-probs = log of the product = `log P(full label | prompt)` (chain rule of probability).
- Returns 5 floats. `read` takes the argmax as the model's **decision**. This is not length-normalized, so a three-token label pays for three predictions; in practice the continuation tokens after the first are near-certain (log-prob ≈ 0), so this barely matters. E12 reports that the first-token argmax agrees with this full-label argmax for 99.7% of items.

### Lines 231–261: `read`: score all 900 items

```python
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
```

- Same model and prompt as in `fit`. `np.load` of an `.npz` gives a dict-like object; `lens["a"]` is the `(L, 5, d)` array, moved to the GPU as a float32 tensor.
- `w` is recomputed from the model (it equals the saved `lens["w"]`).
- Five accumulator lists, filled once per item.

```python
    for item in items:
        prompt, (lo, hi) = render(tokenizer, system, item["text"])
        offsets, hidden, logits = forward(model, tokenizer, prompt, args.device, grad=False)
        H = torch.stack([hidden[l][0].float() for l in sorted(hidden)])  # (layers, T, d)
```

- Build the prompt; `(lo, hi)` is the item's char span.
- One forward pass without gradients, capturing all residuals.
- `hidden[l][0]` drops the batch dim → `(T, d)`; `sorted(hidden)` gives keys 1…L in order; `torch.stack` → `H` of shape `(L, T, d)`, float32.

```python
        j = torch.einsum("ltd,lkd->ltk", H, a)
        ll = torch.einsum("ltd,kd->ltk", H, w)
```

The two lenses, as einsum (Einstein summation: letters that appear on the left but not on the right are summed over).

- `"ltd,lkd->ltk"`: for each layer `l`, position `t`, label `k`: `j[l,t,k] = Σ_d H[l,t,d] · a[l,k,d] = a_k(l) · h_l,t`. That is E2. Each layer uses **its own** `a`.
- `"ltd,kd->ltk"`: `ll[l,t,k] = w_k · h_l,t`. That is E3; the same `w` at every layer.

```
H  (36, T, 4096)      a (36, 5, 4096)       w (5, 4096)
        \                 /                     |
   einsum over d (per l)             einsum over d (all l)
           |                                    |
   j  (36, T, 5)                        ll (36, T, 5)
```

Tiny example (`d = 3`, one layer, one position): `h = [1.0, −2.0, 0.5]`, `a_CONSTRAINT = [0.3, −0.1, 0.4]`, `a_BELIEF = [0.2, 0.1, −0.2]` → CONSTRAINT score `0.3 + 0.2 + 0.2 = 0.7`, BELIEF `0.2 − 0.2 − 0.1 = −0.1`. The lens says CONSTRAINT leads here.

```python
        span = [i for i, (s, e) in enumerate(offsets) if s < hi and e > lo and e > s]
```

Token indices that belong to the item text: their char range `[s, e)` overlaps `[lo, hi)` (two intervals overlap iff each starts before the other ends), and `e > s` drops zero-width special tokens. A token that straddles the boundary (part `ITEM: `, part item) is included; its char start relative to the item will then be negative, which is harmless downstream.

```python
        logp = label_logprobs(model, tokenizer, prompt, args.device)
        first = logits[0, -1, label_token_ids(tokenizer)].float()
```

- The model's real answer: 5 full-label log-probs (a second forward pass, batched over the 5 labels).
- `first`: logits at the last prompt position for the 5 first-label tokens, from the forward pass we already ran. Its argmax is the "first-token decision". This is the same quantity as the last-layer logit lens at the answer position (E1: argmax is unchanged by the shared `1/rms`).

```python
        rows.append({**item, "decision": LABELS[int(np.argmax(logp))], "label_logprobs": logp,
                     "first_token_decision": LABELS[int(first.argmax())],
                     "tokens": [prompt[offsets[i][0]:offsets[i][1]] for i in span],
                     "token_chars": [[offsets[i][0] - lo, offsets[i][1] - lo] for i in span]})
```

- `{**item, ...}` copies the item's fields (id, source, gold, form, text, …) and adds:
  - `decision`: the label with the highest full log-prob.
  - `label_logprobs`: the 5 numbers.
  - `first_token_decision`: argmax of the first-token logits.
  - `tokens`: the item's token strings, e.g. `["Never", " push", " to", " main", "."]`.
  - `token_chars`: each token's char span **relative to the item text**, e.g. `[[0,5],[5,10],[10,13],[13,18],[18,19]]`. `word_values` uses these to map tokens to words.

```python
        last_j.append(j[:, -1].cpu().numpy())
        last_ll.append(ll[:, -1].cpu().numpy())
        token_j.append(j[:, span].cpu().numpy().astype(np.float16))
        token_ll.append(ll[:, span].cpu().numpy().astype(np.float16))
```

- `j[:, -1]`: all layers, last position (the answer position) → `(L, 5)`.
- `j[:, span]`: all layers, the item's tokens → `(L, n_i, 5)`, stored as float16 to halve the file size. The report z-scores these within an item, so 3-digit precision is plenty.

```python
    write_jsonl(Path(args.output_dir) / "items.jsonl", rows)
    np.savez(Path(args.output_dir) / "scores.npz", last_j=np.stack(last_j), last_ll=np.stack(last_ll),
             token_j=ragged(token_j), token_ll=ragged(token_ll))
    print(json.dumps({"items": len(rows), "decisions": Counter(r["decision"] for r in rows)}))
```

- `items.jsonl`: one enriched row per item.
- `scores.npz`: `last_j`, `last_ll` are stacked into `(N, L, 5)`; the token arrays have different `n_i` per item, so they cannot be stacked and are stored with `ragged` (next).
- The printed decision counts are where E12's overall label shares come from (CONSTRAINT 0.688 of 900 ≈ 619 items, …).

### Lines 264–267: `ragged`

```python
def ragged(arrays):
    out = np.empty(len(arrays), dtype=object)
    out[:] = arrays
    return out
```

A 1-D numpy array of Python objects, where element `i` is item `i`'s `(L, n_i, 5)` array. Why not `np.array(arrays, dtype=object)`? If all items happened to have the same token count, numpy would "helpfully" build one 4-D array instead; and with mismatched shapes it may raise. Pre-allocating an object array of length N and then slice-assigning forces "one object per item". Saving object arrays uses pickle, so loading needs `allow_pickle=True` (see `report`).

### Lines 270–274: `tfidf_model`: the paper's released keyword classifier

```python
def tfidf_model(skill_repo):
    m = json.loads((Path(skill_repo) / "scripts/model.json").read_text(encoding="utf-8"))
    order = [m["classes"].index(label.lower()) for label in LABELS]
    coef = np.array(m["coef"])[order]
    return m["vocab"], np.array(m["idf"]), coef, np.array(m["intercept"])[order]
```

- `model.json` holds a logistic-regression-style linear model over tf-idf features: `classes` (lowercase names, in the model's own order), `coef` (classes × vocabulary), `intercept` (per class), `vocab` (word → column index) and `idf` (per column).
- `order` finds where each of our `LABELS` sits in `classes`, so `coef[order]` reorders the rows into `LABELS` order (CONSTRAINT first). Same for the intercepts.
- Returns `(vocab dict, idf (V,), coef (5, V), intercept (5,))`.

### Lines 277–285: `tfidf_classify`

```python
def tfidf_classify(model, text):
    """Same arithmetic as triage.py _learned_classify."""
    vocab, idf, coef, bias = model
    words = re.findall(r"[a-z0-9']+", text.lower())
    counts = Counter(vocab[g] for g in words + [f"{a}_{b}" for a, b in zip(words, words[1:])] if g in vocab)
```

- Lowercase, split into runs of letters, digits and apostrophes: `"Don't push to main!"` → `["don't", "push", "to", "main"]`.
- Features are unigrams plus bigrams joined by `_` (`zip(words, words[1:])` pairs each word with the next one: `don't_push`, `push_to`, `to_main`).
- Keep only features in the vocabulary, map to column indices, count them. Result: `{column: term count}`.

```python
    vec = {j: c * idf[j] for j, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    scores = bias + sum(coef[:, j] * v / norm for j, v in vec.items())
    return LABELS[int(np.argmax(scores))]
```

- tf-idf weight = count × idf.
- L2 norm of the sparse vector; `or 1.0` avoids dividing by zero when no feature is in the vocabulary.
- `scores = b + Σ_j coef[:, j] · (tfidf_j / ‖tfidf‖)`: a `(5,)` vector (each `coef[:, j]` is a column of 5 class weights). If `vec` is empty, `sum` of nothing is `0`, so `scores = bias`.
- Argmax → label. The docstring says this mirrors the skill repo's `triage.py _learned_classify`; the test below checks the arithmetic on a toy model, not against that file.

### Lines 288–291: `margin` (E5)

```python
def margin(scores, k=0):
    """Score of label k minus the mean of the others, along the last axis."""
    others = [i for i in range(scores.shape[-1]) if i != k]
    return scores[..., k] - scores[..., others].mean(-1)
```

- `...` means "all leading axes", so this works on `(5,)`, `(N, 5)`, `(n_tokens, 5)` or `(V, 5)` alike, and returns the shape without the last axis.
- With `k = 0`: CONSTRAINT minus the average of the other four.
- Example: scores `[3, 1, 1, 1, 1]` → `3 − 1 = 2` (the test). Scores `[0.7, −0.1, 0.4, 0.0, 0.2]` → `0.7 − (0.5/4) = 0.575`.

Why "minus the mean of the others" rather than "minus the runner-up"? It is smooth (not dominated by whichever label happens to be second) and linear in the scores, so for the lens it equals `(a_0 − mean_{k≠0} a_k) · h`: one "CONSTRAINT-ness" direction.

### Lines 294–296: `spearman` (E7)

```python
def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1]) if len(x) > 2 else float("nan")
```

- `argsort(argsort(x))` gives ranks. Worked example: `x = [0.3, −1.2, 0.8, 0.8]`. `argsort(x) = [1, 0, 2, 3]` (index of the smallest, then the next, …). `argsort` of that `= [1, 0, 2, 3]`, i.e. 0.3 has rank 1, −1.2 rank 0, the two 0.8s ranks 2 and 3.
- `np.corrcoef` returns the 2 × 2 correlation matrix; `[0, 1]` is the cross term.
- With 2 or fewer points a correlation is meaningless, so `nan`.
- Caveat: ties get **different** ranks, in input order, whereas textbook Spearman gives tied values their average rank (2.5 and 2.5 above). With continuous z-scores ties are rare, but tf-idf coefficients can tie (for example many exact zeros), so this is a slight deviation from `scipy.stats.spearmanr`. It is small at E12's scale and does not change the conclusion (ρ between −0.10 and +0.22).

### Lines 299–307: `report`: setup

```python
def report(args):
    rows = read_jsonl(Path(args.read_dir) / "items.jsonl")
    scores = dict(np.load(Path(args.read_dir) / "scores.npz", allow_pickle=True))
```

- `rows`: 900 dicts. `scores`: `{"last_j": (N,L,5), "last_ll": (N,L,5), "token_j": object(N), "token_ll": object(N)}`. `dict(...)` loads everything eagerly; `allow_pickle=True` is required for the ragged arrays.

```python
    if args.source:
        keep = [i for i, r in enumerate(rows) if r["source"] == args.source]
        rows = [rows[i] for i in keep]
        scores = {key: value[keep] for key, value in scores.items()}
```

- `--source adversarial` keeps only the 200 hand-written rules. Indexing with a list (`value[keep]`) works on both normal and object arrays and keeps rows and scores aligned. E12's word and phrasing numbers on "hand-written rules only (200)" come from this mode.

```python
    tfidf = tfidf_model(args.skill_repo)
    out = {"n": len(rows), "source": args.source}
```

### Lines 309–320: report section 1, who calls what a constraint

```python
    groups = defaultdict(list)
    for r in rows:
        groups[(r["source"], r.get("form") or r["gold"])].append(r)
```

The group key is `(source, form)`, or `(source, gold)` when there is no form (seed items). Examples: `("adversarial", "declarative")`, `("real-openFDA", "passive")`, `("seed", "CONSTRAINT")`.

```python
    table = {}
    for key, rs in sorted(groups.items()):
        table["/".join(key)] = {"n": len(rs),
                                "llm_constraint": np.mean([r["decision"] == "CONSTRAINT" for r in rs]),
                                "tfidf_constraint": np.mean([tfidf_classify(tfidf, r["text"]) == "CONSTRAINT" for r in rs]),
                                "llm_correct": np.mean([r["decision"] == r["gold"] for r in rs]) if rs[0]["gold"] else None}
    out["constraint_rate"] = table
```

- Per group: size; share of items the LLM called CONSTRAINT (the mean of booleans is a proportion); share the tf-idf model called CONSTRAINT (note: on the **untruncated** text, while the LLM saw at most 400 chars); and LLM accuracy when a gold label exists (`rs[0]["gold"]` is `None` for real items → `None`).
- Keys like `"adversarial/declarative"`. This is E12's first table: `adversarial/declarative` → `llm_constraint 0.90`, `tfidf_constraint 0.32`, the headline "LLM catches rules phrased as facts".

```python
    out["first_token_agrees_with_full_label"] = np.mean([r["decision"] == r["first_token_decision"] for r in rows])
```

E12's "first label token agrees with it for 99.7% of items". This number justifies a lens that only reads first tokens.

### Lines 322–327: report section 2, at which layer the answer is already there

```python
    decision = np.array([LABELS.index(r["decision"]) for r in rows])
    out["answer_position_agreement_by_layer"] = {
        lens: [float(np.mean(scores[key][:, l].argmax(-1) == decision)) for l in range(scores[key].shape[1])]
        for lens, key in (("jlens", "last_j"), ("logit_lens", "last_ll"))}
    out["decision_share"] = {LABELS[k]: float(np.mean(decision == k)) for k in range(len(LABELS))}
```

- `decision`: `(N,)` ints 0–4.
- For each lens and each layer index `l`: `scores[key][:, l]` is `(N, 5)`; `.argmax(-1)` is the lens's top label per item; compare with the decision; mean → agreement fraction. One list of `L` numbers per lens.
- `decision_share`: how often each label is the decision.

This is E12's second table. The note under it ("before layer 20 most values equal the label shares") is explained by `decision_share`: if a lens says CONSTRAINT for **every** item, its agreement equals the share of CONSTRAINT decisions, 0.688 ≈ 0.69. So 0.69 at layer 20 for `last` does not mean "knows the answer"; it means "always says CONSTRAINT". Agreement must clear the largest label share to mean anything.

Note the report contains one J-lens row per report file. The E12 table's `last` and `all` rows come from `report-last.json` and `report-all.json`; the logit-lens row is the same in both (it does not depend on the lens).

### Lines 329–339: report section 2b, answer-position margin by phrasing

```python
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
```

- `forms`: per item, the phrasing form or `None` (seed items). If no item has a form (for example `--source seed`), the section is skipped.
- For each layer: `margin(...)` → `(N,)` CONSTRAINT margins at the answer position; z-score them **across the selected items** (E6). That removes the layer's arbitrary scale (remember: no `1/rms`), so values become "standard deviations above or below the average item at this layer". `+ 1e-6` avoids dividing by zero if all margins are equal.
- Then the mean z per form. Keyed by 1-based layer `l + 1`.

z-score worked example: margins `[1.5, −0.5, 0.2, 2.1]` → mean 0.825, std ≈ 1.028 → z ≈ `[0.66, −1.29, −0.61, 1.24]`.

E12 connection: with `--source adversarial`, at layer 24 `last` the z-means are imperative 0.17, **declarative −1.02**, conditional 0.34, passive 0.52: declarative rules sit about one standard deviation below the rest, even though 90% of them are still called CONSTRAINT.

Subtlety: without `--source`, the z-score runs over **all** items, seeds included (their `None` form drops out of the per-form means but still shapes the mean and std). So all-item and adversarial-only numbers are not on the same scale.

### Lines 341–366: report section 3, which words push toward CONSTRAINT

```python
    vocab, _, coef, _ = tfidf
    tfidf_margin = margin(coef.T)  # per vocabulary entry
```

- `coef.T` is `(V, 5)`; `margin` → `(V,)`: for each vocabulary feature, its CONSTRAINT weight minus the mean of the other four weights. "How much this word pushes the keyword model toward CONSTRAINT."

```python
    by_layer = {}
    for l in args.layers or sorted({*range(0, layers, max(1, layers // 12)), layers - 1}):
```

- Layers to analyse, **0-based**. With `--layers 15 19 23 27` you get exactly those. By default: every `L // 12`-th layer plus the last one. For `L = 36`: step 3 → `{0, 3, …, 33} ∪ {35}`, 13 layers, reported as 1, 4, …, 34, 36. E12 quotes layers 16, 20, 24, 28; 20 and 24 are not in the default set (0-based 19 and 23 are not multiples of 3), so those runs must have passed `--layers`.
- `max(1, ...)` stops a model with fewer than 12 layers from getting step 0 (which would crash `range`).

```python
        word_scores = defaultdict(list)
        for r, tj in zip(rows, scores["token_j"]):
            m = margin(tj[l].astype(np.float32))
            m = (m - m.mean()) / (m.std() + 1e-6)  # within-item z-score: lens scale differs by layer and item
            for word, value in word_values(r, m):
                word_scores[word].append(value)
```

For each item:
- `tj` is `(L, n_i, 5)` float16; `tj[l]` is `(n_i, 5)` at this layer; cast to float32 for safe arithmetic.
- `margin` → `(n_i,)`: the CONSTRAINT margin of each token of the item.
- z-score **within the item** (E6 over the item's tokens). This asks "which tokens of this item push hardest toward CONSTRAINT, relative to the item's other tokens", and removes differences in overall scale between items and layers. Consequence: every item's token z-scores average to 0, so a word's mean z says whether it stands out **inside** its sentences, not whether its sentences are rules.
- `word_values` turns token values into per-word values (the max over the word's tokens). Each occurrence of a word anywhere is one entry in `word_scores[word]`.

```python
        mean = {wd: float(np.mean(v)) for wd, v in word_scores.items() if len(v) >= args.min_count}
        shared = [wd for wd in mean if wd in vocab]
        rule = [mean[wd] for wd in mean if wd in RULE_WORDS]
```

- Average z per word over its occurrences, kept only if the word occurs at least `--min-count` (3) times, to avoid one-off noise.
- `shared`: words that also exist in the tf-idf vocabulary (for the correlation).
- `rule`: the means of the words in `RULE_WORDS`.

```python
        by_layer[l + 1] = {
            "top_constraint_words": sorted(mean, key=mean.get, reverse=True)[:20],
            "rule_word_mean_z": float(np.mean(rule)) if rule else None, "rule_words": len(rule),
            "other_word_mean_z": float(np.mean([mean[wd] for wd in mean if wd not in RULE_WORDS])),
            "spearman_vs_tfidf": spearman([mean[wd] for wd in shared], [tfidf_margin[vocab[wd]] for wd in shared]),
            "words_compared": len(shared)}
    out["word_constraint_push"] = by_layer
```

Per (1-based) layer:
- `top_constraint_words`: the 20 words with the highest mean z. E12: at layer 16 "contraindicated, blocked, not, force, forbidden"; at layers 24–28 "compliance, lockfile, contraindicated, immunocompromised, metformin".
- `rule_word_mean_z` vs `other_word_mean_z`: the average of the per-word means (each word counts once, however often it occurs). E12: 0.67 vs −0.28 at layer 16 (`last`, adversarial). `rule_words` is how many rule words passed `min_count` (9 in E12). If no non-rule word passed the filter, `np.mean([])` would give `nan` with a warning; it does not happen on real data.
- `spearman_vs_tfidf`: rank correlation between the lens's per-word push and the tf-idf CONSTRAINT margin of the same words. E12: between −0.10 and +0.22, i.e. the LLM's word-level reasons barely resemble the keyword weights.

```python
    out["tfidf_top_constraint_words"] = sorted((wd for wd in vocab if "_" not in wd),
                                               key=lambda wd: tfidf_margin[vocab[wd]], reverse=True)[:20]
    text = json.dumps(out, indent=2, default=float)
    Path(args.output).write_text(text)
    print(text)
```

- For comparison: the tf-idf model's top-20 CONSTRAINT unigrams (bigrams contain `_` and are excluded; the word regex never produces `_`, so `_` reliably marks a bigram).
- `default=float`: `json` cannot serialize numpy scalars (`np.float64`, `np.bool_` means, …); `default` is called on any unknown object, and `float(x)` converts it. The report is written and printed.

### Lines 369–375: `word_values`: tokens → words

```python
def word_values(row, values):
    """Max token score per lowercase word of the item, using the same word regex as the tf-idf model."""
    text = row["text"][:MAX_ITEM_CHARS]
    for match in re.finditer(r"[a-z0-9']+", text.lower()):
        inside = [v for (s, e), v in zip(row["token_chars"], values) if s < match.end() and e > match.start()]
        if inside:
            yield match.group(), max(inside)
```

- Same 400-char cut as `render`, so char positions line up with `token_chars` (which are relative to the item start).
- Same regex as the tf-idf model, so "word" means the same thing on both sides of the Spearman comparison.
- For each word: collect the values of tokens whose char span overlaps the word; yield `(word, max)`. A generator (`yield`), consumed by the loop in `report`.

Worked example: text `"Never deploy unreviewed code."`, tokens and z-values:

```
token         chars      z
"Never"       [0,5]     1.4
" deploy"     [5,12]    0.2
" unre"       [12,17]  -0.3
"viewed"      [17,23]   0.9
" code"       [23,28]  -0.8
"."           [28,29]  -1.4

words:  never [0,5) → 1.4 ;  deploy [6,12) → 0.2 ;  unreviewed [13,23) → max(−0.3, 0.9) = 0.9 ;  code [24,28) → −0.8
```

(The leading space belongs to the token, so the token `" deploy"` [5,12) overlaps the word `deploy` [6,12).)

Why max: a word that splits into several tokens usually "fires" on one of them (often the last), and max picks that one. Small catch: `text.lower()` can change the length of rare Unicode characters (e.g. `"İ"` becomes two characters), which would shift the word offsets after it. For the English items here it does not matter.

### Lines 378–382: `run_items`

```python
def run_items(args):
    items = build_items(args.triage_repo, args.skill_repo)
    write_jsonl(args.output, items)
    print(json.dumps({"items": len(items), "by_source": Counter(i["source"] for i in items),
                      "triage_repo_commit": git_head(args.triage_repo), "skill_repo_commit": git_head(args.skill_repo)}))
```

Build the 900 items, write them, print counts per source and the two repo commits (which is where E12's `a6ceb01…` and `26877d9…` come from). `Counter` is a `dict` subclass, so `json.dumps` handles it.

### Lines 385–425: `main`: the command line

```python
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
```

A top-level parser with **subcommands** (like `git commit` / `git push`). `required=True` means a bare `python -m jeval_v2.jlens` errors out instead of doing nothing.

```python
    p = sub.add_parser("items", help="labelled items from the released Knowledge Triage code")
    p.add_argument("--triage-repo", required=True, help="checkout of searchsim-org/cikm26-knowledge-triage")
    p.add_argument("--skill-repo", required=True, help="checkout of searchsim-org/knowledge-triage-skill")
    p.add_argument("--output", required=True)
    p.set_defaults(func=run_items)
```

`items` subcommand. `set_defaults(func=...)` attaches the function to run; `main` later calls `args.func(args)`. argparse turns `--triage-repo` into `args.triage_repo` (dashes become underscores).

```python
    for name, func in (("fit", fit), ("read", read)):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True)
        p.add_argument("--revision", required=True)
        p.add_argument("--triage-repo", required=True)
        p.add_argument("--device", default="cuda")
        p.set_defaults(func=func)
```

`fit` and `read` share the model options. `--revision` is **required**: there is no "latest" by accident.

```python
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
```

- `fit`: corpus size, target variant (`choices` rejects typos), seed, output `.npz`.
- `read`: lens file, items file, output folder.

```python
    p = sub.add_parser("report")
    p.add_argument("--read-dir", required=True)
    p.add_argument("--skill-repo", required=True)
    p.add_argument("--source", help="only items of this source, e.g. adversarial")
    p.add_argument("--layers", type=int, nargs="*", help="0-based layer indices for the word analysis")
    p.add_argument("--min-count", type=int, default=3)
    p.add_argument("--output", required=True)
    p.set_defaults(func=report)
```

- `--layers` takes zero or more ints (`nargs="*"`), **0-based**, while the report's keys are 1-based. To get "layer 16" in the JSON, pass `--layers 15`. Easy to trip over.
- `report` does not need the model: no GPU needed.

```python
    args = parser.parse_args()
    if getattr(args, "output_dir", None):
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
```

- Parse; if this subcommand has `--output-dir` (only `read`), create the folder. `getattr(..., None)` because other subcommands have no such attribute.
- Dispatch to the chosen function.
- The `__main__` guard runs `main()` only for `python -m jeval_v2.jlens ...`, not when imported (by tests or by `jlens_trace.py`).

---

## 2. `jlens_trace.py`

Same idea, two differences:

1. It fits the **full** `J_l` (`d × d` per layer), not just five label directions. Then it can read the J-lens over the **whole vocabulary**: "what token does this state push the model to say", not only "which of 5 labels".
2. It writes a single HTML page where you click through layers × tokens.

It also adds a second prompt type: the **compressor** prompt from the LoCoMo runs (`generate.COMPRESS_PROMPT`), so you can see which words the compressor "plans to keep".

### Lines 1–8: docstring

```python
"""Layer-by-layer Jacobian-lens trace of your own sentences through a small model, written as one HTML page.

fit-full computes the full per-layer lens J_l = E[d h_final,t' / d h_l,t] (d x d, targets t' >= t, position 0
left out) over unlabelled prompts, one vector-Jacobian product per row; it needs a GPU for anything but tiny
models. trace runs each sentence through the compressor prompt of the LoCoMo run (generate.COMPRESS_PROMPT)
or the Knowledge Triage classifier prompt, and reads every source token at every layer two ways:
J-lens softmax(W_U norm(J_l h)) and logit lens softmax(W_U norm(h)). It runs on a laptop CPU or MPS.
"""
```

The key formula: unlike `jlens.py`, here the full `norm` (including `1/rms`) is applied and a **softmax over the whole vocabulary** is taken, so the output is a real probability distribution:

```
J-lens:     p_J(v | l, t)  = softmax_v( W_U · norm(J_l h_l,t) )
logit lens: p_LL(v | l, t) = softmax_v( W_U · norm(h_l,t) )
```

"One vector-Jacobian product per row": to get all of `J_l` you need `d` VJPs (one per output dimension, i.e. one per row), instead of 5. For Qwen3-0.6B, `d = 1024`.

### Lines 9–22: imports and `WORD`

```python
import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from jeval_v2.generate import COMPRESS_PROMPT
from jeval_v2.jlens import (LABELS, Residuals, corpus_lines, git_head, label_logprobs, label_token_ids, module_literal,
                            render, run_layers)
from jeval_v2.locomo import read_jsonl

WORD = re.compile(r"[a-z0-9']+")
```

- Reuses most of `jlens.py`: hooks, the forward helper, the prompt renderer, label ids, the decision function.
- `COMPRESS_PROMPT` ([generate.py](../jeval_v2/generate.py) lines 9–11) is: "Compress the following conversation excerpt to about {budget} words. Keep every concrete fact: … Output only the compressed text.\n\n{original}".
- `WORD` is the same word regex, precompiled.

### Lines 25–27: `device_default`

```python
def device_default():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
```

Pick NVIDIA GPU, else Apple-silicon GPU (MPS), else CPU. Used when `--device` is not given.

### Lines 30–35: `load`

```python
def load(model_id, revision, device, dtype):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=getattr(torch, dtype)).to(device)
    return tokenizer, model.eval().requires_grad_(False)
```

Like `jlens.load`, but with a selectable dtype: `getattr(torch, "bfloat16")` → `torch.bfloat16`. `fit-full` defaults to bfloat16 (GPU), `trace` to float32 (CPUs are slow or imprecise with bf16).

### Lines 38–43: `compress_prompt`

```python
def compress_prompt(tokenizer, text, ratio):
    budget = max(5, round(ratio * len(text.split())))
    messages = [{"role": "user", "content": COMPRESS_PROMPT.format(budget=budget, original=text)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    start = prompt.rindex(text)
    return prompt, (start, start + len(text)), 2 * budget + 16
```

- Word budget = ratio × word count, at least 5. A 20-word sentence at ratio 0.5 → budget 10.
- A single user message (no system prompt), as in the LoCoMo compression runs.
- Returns the prompt, the text's char span, and the generation limit `2 · budget + 16`. That matches `max_tokens=2 * b + 16` in [generate.py](../jeval_v2/generate.py) line 33, so the trace compresses under the same limit as the real runs. Unlike `render`, there is **no** 400-character cut.

### Lines 46–54: `corpus_prompts`

```python
def corpus_prompts(tokenizer, args):
    """Half compressor prompts over LoCoMo segments, half classifier prompts over agent-config lines; unlabelled."""
    system = module_literal(Path(args.triage_repo) / "knowledge_triage/classifier_cascade.py", "ADJUDICATOR_SYSTEM")
    segments = [s["original"] for s in read_jsonl(args.segments)]
    random.Random(args.seed).shuffle(segments)
    half = args.prompts // 2
    prompts = [compress_prompt(tokenizer, text, args.ratio)[0] for text in segments[:half]]
    prompts += [render(tokenizer, system, line)[0] for line in corpus_lines(args.triage_repo, args.prompts - half, args.seed)]
    return prompts
```

- The full lens is meant to serve **both** prompt types, so it is averaged over both: `half` compressor prompts on shuffled LoCoMo segments, plus `prompts − half` classifier prompts on agent-config lines. With 400 prompts: 200 + 200.
- `[0]` keeps only the prompt string from each helper's return tuple.
- One lens for two tasks is a compromise: J is "averaged over contexts", and here the contexts are a 50/50 mix.

### Lines 57–80: `jacobian_sums`: the full Jacobian, by batched VJPs

```python
def jacobian_sums(model, ids, batch):
    """Per layer, the full sum over (t, t' >= t), t >= 1, of d h_final,t' / d h_l,t, and the number of pairs.

    One copy of the prompt per Jacobian row in a chunk; copy b back-propagates output dimension rows[b]."""
    import torch
    d = model.config.hidden_size
    hidden, _ = run_layers(model, ids.expand(batch, -1), grad=True)
```

The trick: we need `d` VJPs, one for each one-hot vector `e_r` (`r = 0 … d−1`), since `J_lᵀ e_r` is row `r` of `J_l`. Doing them one at a time would need `d` backward passes. Instead, run the **same prompt `batch` times** as a batch (`ids.expand(batch, -1)`: `(1, T)` → `(batch, T)`, a view without copying). Batch elements never interact in a transformer, so copy `b` can carry its own VJP, and one backward pass gives `batch` rows at once.

```
hidden[l]: (batch, T, d)       copy 0 ── backprops e_{start+0}
                               copy 1 ── backprops e_{start+1}
                               ...
                               copy B-1 ─ backprops e_{start+B-1}
```

```python
    layers = len(hidden)
    final = hidden[layers]
    T = ids.shape[1]
    acc = torch.float32 if ids.device.type == "mps" else torch.float64  # MPS has no float64
    sums = torch.zeros(layers, d, d, dtype=acc, device=ids.device)
    eye = torch.eye(d, device=ids.device, dtype=final.dtype if final.dtype == torch.float64 else torch.float32)
```

- Accumulator `(L, d, d)`: float64 where available. Apple MPS does not support float64, so it falls back to float32 there.
- `eye`: the `d × d` identity, whose rows are the one-hot vectors. float64 if the model runs in float64 (the tests), else float32.

```python
    for start in range(0, d, batch):
        rows = torch.arange(start, min(start + batch, d), device=ids.device)
        for h in hidden.values():
            h.grad = None
        pick = torch.zeros(batch, d, device=ids.device, dtype=eye.dtype)
        pick[:len(rows)] = eye[rows]
```

- Chunks of rows: `[0, 32), [32, 64), …`. The last chunk may be partial: with `d = 16`, `batch = 5`: `[0,5), [5,10), [10,15), [15,16)`.
- `pick[b]` = one-hot for row `rows[b]`; extra copies in a partial chunk get an **all-zero** vector, so they contribute nothing (and their gradients are ignored below).

```python
        (final[:, 1:].to(eye.dtype) * pick[:, None, :]).sum().backward(retain_graph=start + batch < d)
```

- `final[:, 1:]`: `(batch, T−1, d)`, all targets `t' ≥ 1` (this tool only does the `all` variant).
- `pick[:, None, :]`: `(batch, 1, d)`, broadcast over positions.
- Product and sum → scalar `S = Σ_b Σ_{t' ≥ 1} h_final,t'^{(b)}[rows[b]]`: copy `b` contributes the sum, over target positions, of output coordinate `rows[b]`.
- After backward, `hidden[l].grad[b, t] = Σ_{t'} (∂h_final,t'[rows[b]] / ∂h_l,t)` = row `rows[b]` of `Σ_{t'} ∂h_final,t'/∂h_l,t`.
- Keep the graph until the last chunk.

```python
        for l in range(1, layers + 1):
            # causality zeroes every t' < t term; sum over source positions 1..T-1
            sums[l - 1, rows] = hidden[l].grad[:len(rows), 1:].to(acc).sum(1)
    return sums, (T - 1) * T // 2
```

- `hidden[l].grad[:len(rows), 1:]`: real copies only, sources `t ≥ 1` → `(len(rows), T−1, d)`; `.sum(1)` over source positions → `(len(rows), d)`; written into rows `rows` of the layer's `(d, d)` matrix.
- After all chunks: `sums[l−1][r, c] = Σ_{t ≥ 1} Σ_{t' ≥ t} ∂h_final,t'[r] / ∂h_l,t[c]`: rows are **output** dimensions, columns are **input** dimensions, as in a normal Jacobian.
- `(T−1)T/2` pairs, as in `vjp_sums` with `all`.

Cost: `⌈d / batch⌉` backward passes, each on `batch` copies. For Qwen3-0.6B with `batch = 32`: 32 passes of batch 32 per prompt. That is roughly 200 times the work of the 5-VJP label lens, which is why it is only done for a small model.

### Lines 83–100: `fit_full`

```python
def fit_full(args):
    tokenizer, model = load(args.model, args.revision, args.device, args.dtype)
    total, pairs = 0, 0
    prompts = corpus_prompts(tokenizer, args)
    for n, prompt in enumerate(prompts):
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"][:, :args.max_tokens].to(args.device)
        sums, count = jacobian_sums(model, ids, args.batch)
        total, pairs = total + sums, pairs + count
        if (n + 1) % 25 == 0:
            print(f"{n + 1}/{len(prompts)} prompts", flush=True)
```

Same accumulate-then-divide pattern as `fit`. One new thing: `[:, :args.max_tokens]` cuts each prompt at 192 tokens to bound memory (`batch` copies × T × layers of activations). Consequence: a long compressor prompt loses its **end**, including the generation prompt and the tail of the segment, so for long prompts the lens never sees the "about to answer" positions. That is a deliberate trade-off, but it means the lens is averaged mostly over early-to-middle positions of long prompts.

```python
    J = (total / pairs).float().cpu().numpy()
    layers, d = J.shape[0], J.shape[1]
    np.savez(args.output, J=J)
    meta = {"model": args.model, "revision": args.revision, "prompts": len(prompts), "pairs": pairs,
            "max_tokens": args.max_tokens, "seed": args.seed, "layers": layers, "hidden": d,
            "triage_repo_commit": git_head(args.triage_repo)}
    Path(args.output).with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))
```

`J`: `(L, d, d)` float32. For Qwen3-0.6B (28 layers, d = 1024): 28 × 1024² × 4 bytes ≈ 117 MB. Metadata as before; `trace` later reads `model` (for a safety check) and `prompts` (shown on the page).

### Lines 103–124: `readout`: turn residuals into probabilities

```python
def readout(model, tokenizer, J, hidden, positions, own_ids, label_ids, top_k):
    """Per layer and position: top-k tokens, probability of the position's own token, label shares; both lenses."""
    import torch
    gamma = model.model.norm.weight.float()
    eps = model.model.norm.variance_epsilon
    W = model.lm_head.weight
    out = {"jlens": [], "logit": []}
```

`γ`, the norm's `ε`, and the full unembedding `W` `(vocab, d)`.

```python
    for l in sorted(hidden):
        h = hidden[l][0, positions].float()
        for lens, v in (("jlens", h @ J[l - 1].T), ("logit", h)):
```

- `h`: `(P, d)`, the residuals at the chosen positions.
- J-lens vector: we want `J_l h` for each row of `h`. With row vectors, `(J h)ᵀ = hᵀ Jᵀ`, so it is `h @ J[l−1].T` → `(P, d)`. Logit lens: `h` itself.

```python
            z = gamma * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)
            probs = (z.to(W.dtype) @ W.T).float().softmax(-1)
```

- An explicit RMSNorm: `rsqrt(x) = 1/sqrt(x)`, so `z = γ ⊙ v / sqrt(mean(v²) + ε)`. Here the `1/rms` **is** applied, because the softmax over the whole vocabulary depends on the absolute size of the logits.
- Logits `(P, vocab)` → softmax → probabilities.

A consequence worth spelling out: RMSNorm is (up to `ε`) scale-invariant, `norm(c · v) = norm(v)` for `c > 0`. At the last layer the `all`-target `J_L` is a positive multiple of the identity (see `vjp_sums` above), so at layer `L` the J-lens and logit-lens readouts **coincide**. Differences appear only at earlier layers.

```python
            top = probs.topk(top_k, dim=-1)
            labels = probs[:, label_ids]
```

- `topk`: the 5 most probable tokens and their probabilities per position.
- `labels`: `(P, 5)` probabilities of the five label first tokens.

```python
            cells = []
            for p in range(len(positions)):
                cells.append({"top": [[tokenizer.decode([int(i)]), round(float(q), 4)]
                                      for i, q in zip(top.indices[p], top.values[p])],
                              "own": round(float(probs[p, own_ids[p]]), 5) if own_ids[p] is not None else None,
                              "labels": [round(float(x), 5) for x in labels[p] / labels[p].sum()]})
            out[lens].append(cells)
    return out
```

One "cell" per (layer, position):
- `top`: `[[token string, probability], …]`, e.g. `[["pen", 0.41], [" penicillin", 0.12], …]`.
- `own`: the probability this state assigns to **its own token** (the token at this position in the source). Intuition: in the compressor prompt, if the state at "penicillin" pushes the model to say "penicillin" now or soon, the model is set up to copy it into the compression. `None` for the answer position (it has no "own" source token).
- `labels`: the five label probabilities **renormalized to sum to 1**: "of the probability going to these 5 labels, what share goes to each". Example: raw `[0.02, 0.001, 0.006, 0.0005, 0.0025]` (sum 0.03) → `[0.667, 0.033, 0.2, 0.017, 0.083]`.
- Rounded to keep the HTML small.

`out["jlens"][l][p]` and `out["logit"][l][p]` (a list per layer, in layer order).

### Lines 127–162: `trace_one`

```python
def trace_one(model, tokenizer, J, system, text, mode, args):
    import torch
    if mode == "compress":
        prompt, (lo, hi), max_new = compress_prompt(tokenizer, text, args.ratio)
    else:
        prompt, (lo, hi) = render(tokenizer, system, text)
```

Build the prompt for one mode.

```python
    enc = tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True)
    ids = enc["input_ids"].to(args.device)
    offsets = enc["offset_mapping"][0].tolist()
    span = [i for i, (s, e) in enumerate(offsets) if s < hi and e > lo and e > s]
```

Tokenize with offsets; find the item's tokens (same overlap test as `read`).

```python
    caps = Residuals(model)
    try:
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        caps.close()
```

One forward pass without gradients, capturing all residuals in `caps.hidden`.

```python
    if mode == "compress":
        with torch.no_grad():
            gen = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False)
        output = tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
    else:
        logp = label_logprobs(model, tokenizer, prompt, args.device)
        output = LABELS[int(np.argmax(logp))]
```

- Compress mode: greedy decoding (`do_sample=False`, deterministic) up to `2 · budget + 16` new tokens; decode only the new part (`gen[0, ids.shape[1]:]` drops the prompt). The explicit all-ones `attention_mask` silences a transformers warning. The real LoCoMo runs used vLLM with sampling, so a greedy compression here is one plausible output, not "the" output.
- Classify mode: the full-label decision, as in `read`.

```python
    kept_words = set(WORD.findall(output.lower()))
    source_words = [(m.start() + lo, m.end() + lo, m.group() in kept_words) for m in WORD.finditer(text.lower())]
```

- `kept_words`: the set of lowercase words in the output.
- `source_words`: every word of the source with its char span **in prompt coordinates** (`+ lo`) and whether it appears in the output. This is an exact string match: "allergic" vs "allergy" counts as dropped, and the page says so.
- In classify mode the output is a label like `CONSTRAINT`, so nearly nothing is "kept"; that is fine because the next lines only use `kept` in compress mode.
- Small mismatch: in classify mode `render` cut the text to 400 chars while `source_words` uses the full text. Only tokens in `span` are looked up, so words beyond the cut are simply never used. No harm.

```python
    tokens = []
    for i in span:
        s, e = offsets[i]
        marks = [k for ws, we, k in source_words if ws < e and we > s]
        tokens.append({"text": prompt[s:e], "kept": all(marks) if mode == "compress" and marks else None})
```

- For each source token, the kept flags of the words it overlaps.
- `kept` is `True` if all of those words survived, `False` if any did not, and `None` for tokens that touch no word (spaces, punctuation) or in classify mode. A token spanning two words (rare) is "kept" only if both are.

```python
    positions = span + [ids.shape[1] - 1]  # the last prompt position is where the answer starts
    own = [int(ids[0, i]) for i in span] + [None]
    return {"mode": mode, "text": text, "output": output, "tokens": tokens,
            "lenses": readout(model, tokenizer, J, caps.hidden, positions, own, label_token_ids(tokenizer), args.top_k)}
```

- Positions to read: the item's tokens plus the final prompt position (the "answer →" column).
- `own`: each source token's own id; `None` for the answer position.
- The returned dict is one "run" in the page's dropdown.

### Lines 165–187: `trace`

```python
def trace(args):
    import torch
    tokenizer, model = load(args.model, args.revision, args.device, args.dtype)
    lens = np.load(args.lens)
    J = torch.tensor(lens["J"], device=args.device)
    meta = json.loads(Path(args.lens).with_suffix(".metadata.json").read_text())
    if meta["model"] != args.model:
        raise ValueError(f"lens was fitted for {meta['model']}, not {args.model}")
```

- Load the model, the `(L, d, d)` lens and its metadata.
- Guard: a lens is only meaningful for the model it was fitted on (shapes might even match across fine-tunes of one base). It checks the model **name** but not the revision; a lens from another revision of the same model would pass silently.

```python
    system = module_literal(Path(args.triage_repo) / "knowledge_triage/classifier_cascade.py", "ADJUDICATOR_SYSTEM")
    texts = list(args.text or [])
    if args.file:
        texts += [line.strip() for line in Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise SystemExit("give --text or --file")
```

Collect sentences from repeated `--text` flags and/or a file (one per non-blank line). `SystemExit` with a message prints it and exits with status 1, which is friendlier than a traceback.

```python
    traces = []
    for text in texts:
        for mode in args.mode:
            traces.append(trace_one(model, tokenizer, J, system, text, mode, args))
            print(f"[{mode}] {text[:60]!r} -> {traces[-1]['output'][:80]!r}", flush=True)
```

Every sentence × every mode (default both). Prints e.g. `[compress] 'Patient is allergic to penicillin.' -> 'Patient allergic to penicillin.'`. `!r` adds quotes, which makes empty outputs visible.

```python
    page = {"model": args.model, "revision": args.revision, "lens": meta, "labels": list(LABELS), "traces": traces}
    body = PAGE.replace("__PROMPTS__", str(meta["prompts"])).replace("__DATA__", json.dumps(page).replace("</", "<\\/"))
    Path(args.output).write_text(body, encoding="utf-8")
    print(f"wrote {args.output}")
```

- All data goes into one JSON blob, injected into the HTML template.
- `.replace("</", "<\\/")` is a security and correctness detail: the JSON sits inside `<script type="application/json">`. If a sentence or decoded token contained `</script>`, the browser would end the script block early and treat the rest as HTML (broken page, or script injection). `<\/` means the same thing to the JSON parser (`\/` is a legal escape for `/`) but cannot close the tag.
- The result is a single self-contained file: no server, no internet.

### Lines 190–286: `PAGE`, the HTML viewer

A raw string (`r"""…"""`, so backslashes in the JS regex survive) with two placeholders, `__PROMPTS__` and `__DATA__`.

**Structure (lines 190–240):**

```
┌───────────────────────────────────────────────────────────────────────────┐
│ Jacobian-lens trace                                                       │
│ Qwen/Qwen3-0.6B @ c1899de2 · 28 layers · lens over 400 prompts   (#sub)   │
│ [Run ▾ compress: Patient is allergic…] Lens [J-lens][Logit lens]          │
│ Colour by [▾ Plans to say this word]  ☑ show top token          (.bar)    │
├──────────────────────────────┬────────────────────────────────────────────┤
│ YOUR TEXT  (#input)          │ MODEL'S COMPRESSION / LABEL  (#output)     │
│ tokens coloured green/red    │ the generated text or the label            │
├──────────────────────────────┴───────────────────────┬────────────────────┤
│ (#grid)            P a t i e n t … answer →            │ CELL  (#detail)    │
│   L28   ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢                            │ Layer 14 · "pen"   │
│   L27   ▢ ▢ ▢ ...                                       │ J-lens top tokens  │
│   ...                                                   │  pen   41.0% ████  │
│   L1    ▢ ▢ ▢ ...                                       │ Logit-lens top ... │
│ legend: 0 [ramp] 1  <colour meaning>                    │ Label shares       │
│ how-to text (#howto)                                    │                    │
└─────────────────────────────────────────────────────────┴────────────────────┘
 footnote: "Lens fitted on N unlabelled prompts. … not proof of why …"
```

- `<style>` (lines 193–218): CSS variables for a light palette, a dark palette used when the OS prefers dark (unless `data-theme="light"` forces light), and a forced-dark variant. Layout: two-column grids that collapse to one column on narrow screens; table cells 30 × 20 px; token headers written vertically (`writing-mode: vertical-rl` plus a 180° rotation so they read bottom to top); green / red / accent colours for kept / dropped / answer column; `.sel` outlines the clicked cell; `.ramp` is the legend gradient from `--cell0` (pale) to `--cell1` (blue).
- `<body>` (lines 219–239): the title, subtitle, control bar, input/output cards, grid card with legend and how-to note, detail card, and the footnote with `__PROMPTS__` filled in. The footnote is a good honesty clause: lens scores show "what the model is set up to say, not proof of why".
- Line 240: `<script id="data" type="application/json">__DATA__</script>`. Because of the `type`, the browser does not execute this block; it is just a place to keep text.

**JavaScript logic (lines 241–285), function by function:**

```js
const D=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id);
let run=0,lens='jlens',colour=null,sel=null;
```

- `D`: the parsed page data (`model`, `revision`, `lens` metadata, `labels`, `traces`).
- `$`: a shorthand for `getElementById`.
- State: which trace (`run`), which lens, which colouring, which cell is selected (`sel = [layer, position]` or `null`).

```js
$('sub').textContent=`${D.model} @ ${D.revision.slice(0,8)} · ${D.lens.layers} layers · lens over ${D.lens.prompts} prompts`;
D.traces.forEach((t,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${t.mode}: ${t.text.slice(0,70)}`;$('pick').appendChild(o)});
```

Subtitle; one dropdown option per trace ("compress: Patient is allergic…"). `textContent` (not `innerHTML`) means user text cannot inject HTML.

```js
const COLOURS={compress:[['own','Plans to say this word (own-token probability)'],['conf','Confidence (top-1 probability)']],
               classify:[['cons','Leans CONSTRAINT (share among the 5 labels)'],['conf','Confidence (top-1 probability)']]};
function value(c){if(colour==='own')return c.own==null?null:Math.sqrt(c.own);if(colour==='conf')return c.top[0][1];if(colour==='cons')return c.labels[0];return 0}
```

- The colouring options depend on the mode.
- `value(cell)` maps a cell to a number in [0, 1]:
  - `own`: `sqrt(own-token probability)`. The square root stretches small values (0.01 → 0.1, 0.25 → 0.5) so faint signals are visible. `null` for the answer column, which is then drawn transparent.
  - `conf`: the top-1 token's probability.
  - `cons`: CONSTRAINT's share among the 5 labels (`labels[0]`, CONSTRAINT being first in `LABELS`).

```js
let C0,C1;function mix(v){return `color-mix(in srgb, ${C1} ${Math.round(100*v)}%, ${C0})`}
function esc(s){return s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function show(t){return JSON.stringify(t).slice(1,-1).replace(/\\n/g,'⏎')}
```

- `mix(v)`: CSS `color-mix` blends `v · 100%` of the dark end into the light end: the heat-map colour.
- `esc`: HTML-escapes the four dangerous characters, because tokens and text are inserted with `innerHTML` below.
- `show`: makes whitespace visible. `JSON.stringify("\n pen")` is `"\"\\n pen\""` (quotes plus a backslash escape); `.slice(1,-1)` drops the quotes; the regex `/\\n/` matches the two characters backslash, `n` and replaces them by ⏎. So a newline token shows as `⏎`, tabs as `\t`, and quotes as `\"`.

```js
function setColours(){const t=D.traces[run];$('colour').innerHTML='';COLOURS[t.mode].forEach(([k,n])=>{...});colour=COLOURS[t.mode][0][0]}
```

Refill the "Colour by" dropdown for the current trace's mode, and select its first option (`own` for compress, `cons` for classify).

`draw()` (lines 254–272) renders everything for the current state:

1. `t` = current trace, `L` = `t.lenses[lens]` (a list of layers, each a list of cells), `n` = number of source tokens.
2. Read the current theme's `--cell0` / `--cell1` colours (so dark mode works).
3. `#input`: every token as a `<span>`, green if `kept === true`, red if `kept === false`, default colour if `null`.
4. Output label ("Model's compression" or "Model's label") and the output text.
5. The how-to text for the mode, and the legend text (the selected colouring's name).
6. The table header: an empty corner, one vertical header per token (with the kept/dropped class), and an `answer →` column.
7. Rows from `l = L.length − 1` down to 0, so **the last layer is at the top** (reading downward goes back in depth). Each row has a header `L{l+1}`, then for `p = 0 … n` (n tokens plus the answer column) a `<td>`: background `mix(clamp(value))` or transparent when `null`; text = the cell's top-1 token if "show top token" is ticked; white text when the background is dark (`v > .55`); class `sel` on the selected cell; `data-l` / `data-p` attributes remember its coordinates.
8. `innerHTML` the whole table at once (fast), then attach a click handler to every cell: set `sel`, redraw (to move the outline), and show its detail.
9. If a cell is selected, refresh its detail (for example after switching lens).

```js
function list(c){return '<div class="top">'+c.top.map(([s,q])=>`<span>${esc(show(s))}</span><span>${(100*q).toFixed(1)}%</span><div class="b" style="width:${Math.max(2,100*q)}%"></div><span></span>`).join('')+'</div>'}
```

`list(cell)` renders the top-k tokens as a small bar chart: token, percentage, a bar whose width is the probability (at least 2% so it stays visible). A 2-column CSS grid, with an empty `<span>` keeping the bar rows aligned.

```js
function detail(){const t=D.traces[run],[l,p]=sel,n=t.tokens.length;const tok=p<n?t.tokens[p].text:'(answer position)';
 const cj=t.lenses.jlens[l][p],cl=t.lenses.logit[l][p];
 ...
```

`detail()` fills the right card for the selected cell, **always for both lenses** whichever one the grid shows:
- A header "Layer X · token".
- In compress mode, for a source token: kept or dropped, plus the own-token probability under both lenses. Small display bug: a punctuation token has `kept === null`, which is falsy, so it is shown as "Dropped from the compression" although it was never judged.
- J-lens top tokens, then logit-lens top tokens (via `list`).
- J-lens label shares for all five labels.

```js
document.querySelectorAll('button[data-lens]').forEach(b=>b.onclick=()=>{lens=b.dataset.lens;...setAttribute('aria-pressed',x===b));draw()});
$('pick').onchange=e=>{run=+e.target.value;sel=null;setColours();draw();$('detail').innerHTML='...Click a cell.'};
$('colour').onchange=e=>{colour=e.target.value;draw()};$('showtok').onchange=draw;
setColours();draw();
```

- Lens buttons: set `lens`, mark the pressed button (`aria-pressed`, which the CSS also uses for styling and screen readers use for state), redraw.
- Run picker: switch trace (`+` converts the string to a number), clear the selection, reset the colouring options, redraw, reset the detail card.
- Colour picker and checkbox: redraw.
- Initial render.

**What the viewer shows, in one sentence:** for each source token (column) and each layer (row), how strongly that layer's state, read through the J-lens or the logit lens, points at the token itself (compress mode: "is the model set up to copy this word?") or at CONSTRAINT (classify mode), with the top predicted tokens shown when you click a cell. The full `fit-full` lens is what E13's "local look" in the experiment log refers to (Qwen3-0.6B, "full lens from job 11234055").

### Lines 289–322: `main`

```python
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func in (("fit-full", fit_full), ("trace", trace)):
        p = sub.add_parser(name)
        p.add_argument("--model", default="Qwen/Qwen3-0.6B")
        p.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
        p.add_argument("--triage-repo", required=True, help="checkout of searchsim-org/cikm26-knowledge-triage")
        p.add_argument("--device", default=None)
        p.add_argument("--ratio", type=float, default=0.5, help="compression budget as a fraction of the words")
        p.set_defaults(func=func)
```

Shared options. Unlike `jlens.py`, model and revision have defaults (Qwen3-0.6B at a pinned commit), so the laptop command is short. `--device None` means "auto-detect" (below). `--ratio` matters for both: the corpus compressor prompts in `fit-full`, and the trace prompts.

```python
        if name == "fit-full":
            p.add_argument("--segments", required=True, help="LoCoMo segments.jsonl from locomo segment")
            p.add_argument("--prompts", type=int, default=400)
            p.add_argument("--max-tokens", type=int, default=192)
            p.add_argument("--batch", type=int, default=32, help="Jacobian rows per backward pass")
            p.add_argument("--dtype", default="bfloat16")
            p.add_argument("--seed", type=int, default=0)
            p.add_argument("--output", required=True)
        else:
            p.add_argument("--lens", required=True, help="npz from fit-full")
            p.add_argument("--text", action="append", help="a sentence; repeat for more")
            p.add_argument("--file", help="one sentence per line")
            p.add_argument("--mode", nargs="+", choices=["compress", "classify"], default=["compress", "classify"])
            p.add_argument("--top-k", type=int, default=5)
            p.add_argument("--dtype", default="float32")
            p.add_argument("--output", default="jlens_trace.html")
```

- `fit-full`: LoCoMo segments file, prompt count, token cut, rows per backward pass (bigger = faster but more memory), dtype, seed, output.
- `trace`: the lens file; `action="append"` lets you write `--text "A" --text "B"`; `--mode` takes one or both; `top-k` tokens per cell; float32 by default; output HTML path.

```python
    args = parser.parse_args()
    args.device = args.device or device_default()
    args.func(args)


if __name__ == "__main__":
    main()
```

Fill in the device if it was not given, then dispatch.

A typical laptop session:

```
python -m jeval_v2.jlens_trace trace --triage-repo ~/cikm26-knowledge-triage \
    --lens lens-full.npz --text "Patient is allergic to penicillin." --text "Never push to main."
open jlens_trace.html
```

---

## 3. `tests/test_jlens.py`: why we can trust the numbers

The central claim of `jlens.py` is "five cheap backward passes give exactly `Σ_{t,t'} J_{t',t}ᵀ w_k`". If that is wrong, every E12 number is wrong. The tests prove it on a tiny random model by computing the same quantity **the slow, obvious way** and comparing.

### Lines 1–7: setup

```python
import numpy as np
import pytest

from jeval_v2.jlens import LABELS, margin, module_literal, spearman, tfidf_classify

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
```

`pytest.importorskip` imports the module, or **skips** the whole file (instead of failing) if it is not installed. So the test suite still passes on a machine without PyTorch, with these tests marked skipped.

### Lines 10–15: `tiny_model`

```python
def tiny_model(layers=2, d=16):
    config = transformers.Qwen3Config(vocab_size=50, hidden_size=d, intermediate_size=32, num_hidden_layers=layers,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                      max_position_embeddings=32, tie_word_embeddings=False)
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(config).double().eval().requires_grad_(False)
```

- A real Qwen3 architecture (same code paths: RMSNorm, rotary attention, grouped KV heads, SwiGLU MLP), but tiny: 50-token vocabulary, `d = 16`, 2 layers, 2 query heads sharing 1 KV head, head size 8.
- `tie_word_embeddings=False`: a separate `lm_head`, like the real 8B model.
- `manual_seed(0)`: the same random weights every run.
- `.double()`: float64 everywhere, so comparisons can use tight tolerances (`1e-6`, `1e-8`) and any mismatch is a real bug, not rounding.
- `.eval().requires_grad_(False)`: exactly as `load` does.

### Lines 18–50: `explicit`: the brute-force reference

```python
def explicit(model, ids, w, layer, target):
    """Brute force: full Jacobian of the final residual w.r.t. the layer-l residual, contracted with w."""
    from jeval_v2.jlens import Residuals
    caps = Residuals(model)
    with torch.no_grad():
        model(input_ids=ids)
    caps.close()
    h = caps.hidden[layer].detach()
    final = model.model.layers[-1]
```

- Run once and save `h = h_layer`, shape `(1, T, d)`: the point where we take the derivative.
- `final` is the last decoder block (its output is `h_final`).

```python
    def run(x):
        # rerun the whole model with the layer-l residual replaced by x; read the input to the final norm
        def replace(_, __, output):
            return (x, *output[1:]) if isinstance(output, tuple) else x
        seen = {}
        handles = [model.model.layers[layer - 1].register_forward_hook(replace),
                   final.register_forward_hook(lambda _, __, out: seen.update(h=out[0] if isinstance(out, tuple) else out))]
        try:
            model(input_ids=ids)
        finally:
            for handle in handles:
                handle.remove()
        return seen["h"]
```

`run(x)` is the function `x ↦ h_final` written out explicitly:
- A forward hook that **returns** a value replaces the module's output. So `replace` swaps layer `layer`'s output for `x`, and everything after it is recomputed from `x`.
- A second hook on the last block records its output.
- Hooks run in registration order, and each sees the output as replaced by earlier hooks. So when `layer` is the last layer (both hooks on the same block), `seen["h"]` is `x` itself and `run` is the identity, as it should be.

```python
    J = torch.autograd.functional.jacobian(run, h)[0, :, :, 0, :, :]  # (t', d_out, t, d_in)
```

`torch.autograd.functional.jacobian` computes the **whole** Jacobian of `run` at `h`, by brute force. The output `(1, T, d)` and input `(1, T, d)` give a 6-D tensor `(1, T, d, 1, T, d)`; dropping the batch indices leaves `J[t', i, t, j] = ∂h_final,t'[i] / ∂h_l,t[j]`. This is computed with no knowledge of hooks, `retain_grad`, causality or pair counting, which is exactly what makes it a good referee.

```python
    T = ids.shape[1]
    targets = [T - 1] if target == "last" else range(1, T)
    total = torch.zeros(w.shape[0], w.shape[1], dtype=torch.float64)
    for k in range(w.shape[0]):
        for tp in targets:
            for t in range(1, tp + 1):
                total[k] += w[k].double() @ J[tp, :, t, :]
    return total
```

The literal sum of E4's numerator for one prompt:

```
total[k] = Σ_{t' ∈ targets} Σ_{t = 1}^{t'} w_kᵀ J[t', :, t, :]          (a (d_in,) vector)
```

`w[k] @ J[tp, :, t, :]` is `(d,) @ (d_out, d_in) → (d_in,)`, i.e. `(J_{t',t})ᵀ w_k` written as a row vector. Note that the loops **explicitly** restrict to `t ≤ t'`, while `vjp_sums` sums over all `t ≥ 1` and trusts causality to zero the rest. If the model leaked information backwards (or a hook were misplaced), the two would disagree. So the test also checks the causality argument.

### Lines 53–62: `test_vjp_sums_match_brute_force_jacobian`

```python
@pytest.mark.parametrize("target", ["all", "last"])
def test_vjp_sums_match_brute_force_jacobian(target):
    from jeval_v2.jlens import vjp_sums
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9, 4, 2]])
    w = torch.randn(len(LABELS), 16, dtype=torch.float64)
    sums, pairs = vjp_sums(model, ids, w, target)
    assert pairs == (5 if target == "last" else 15)
    for layer in (1, 2):
        assert torch.allclose(sums[layer - 1], explicit(model, ids, w, layer, target), atol=1e-6)
```

- Runs twice, once per target variant (`parametrize`).
- A 6-token prompt (`T = 6`) and random `w` (any 5 vectors work; the identity being tested holds for every `w`).
- Pair counts: `T − 1 = 5`; `(T − 1)T/2 = 15`.
- For both layers, the fast result equals the brute force to `1e-6`.

What this proves: (a) the hooks capture the right tensor (the one whose change propagates to the output); (b) `retain_grad` plus `backward` gives `Σ_{t'} Jᵀ w`; (c) resetting `.grad` between labels works (otherwise label 1 would contain label 0's gradient, and so on); (d) dropping position 0 and summing over sources is right; (e) causality really zeroes `t > t'`; (f) the pair count is right. Layer 2 is the last layer, so the identity case is covered as well.

### Lines 65–72: `test_last_layer_last_target_is_the_unembedding_row`

```python
def test_last_layer_last_target_is_the_unembedding_row():
    from jeval_v2.jlens import vjp_sums
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9]])
    w = torch.randn(len(LABELS), 16, dtype=torch.float64)
    sums, _ = vjp_sums(model, ids, w, "last")
    # at the final layer only t = t' contributes, and its Jacobian is the identity
    assert torch.allclose(sums[-1], w)
```

An analytic check, no brute force: at the last layer, `h_final,t' = h_L,t'`, so `∂h_final,t'/∂h_L,t` is `I` if `t = t'` and `0` otherwise. With one target, the sum is `Iᵀ w_k = w_k`. So the J-lens at the final layer **is** the (reduced) logit lens, which is the sanity anchor for the 1.00 at layer 36 in E12. It would catch, for example, an off-by-one in the layer indexing (reading `hidden[L−1]` as "final").

### Lines 75–78: `test_margin_and_spearman`

```python
def test_margin_and_spearman():
    scores = np.array([[3.0, 1.0, 1.0, 1.0, 1.0]])
    assert margin(scores)[0] == 2.0
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
```

- `margin`: `3 − mean(1,1,1,1) = 2`, with a leading batch axis, so it also checks the `...` indexing.
- `spearman`: perfectly monotone lists → ρ = 1. A smoke test: it does not cover ties or negative correlation.

### Lines 81–85: `test_module_literal_reads_bare_name_keys`

```python
def test_module_literal_reads_bare_name_keys(tmp_path):
    source = tmp_path / "m.py"
    source.write_text('A = "a"\nGOLD: dict = {A: ["x", "y"]}\nRULES = [("m", "d", 1)]\n')
    assert module_literal(source, "GOLD") == {"A": ["x", "y"]}
    assert module_literal(source, "RULES") == [("m", "d", 1)]
```

- `tmp_path` is a pytest-provided temporary folder.
- Checks the three behaviours `build_items` depends on: an **annotated** assignment is found; a bare-name key becomes its **spelling** (`"A"`, not `"a"`); a list of tuples (the shape of `BASE_RULES`) round-trips.

### Lines 88–95: `test_tfidf_classify_matches_triage_arithmetic`

```python
def test_tfidf_classify_matches_triage_arithmetic():
    vocab = {"never": 0, "run": 1, "never_run": 2}
    coef = np.zeros((len(LABELS), 3))
    coef[0, 0] = 2.0  # CONSTRAINT likes "never"
    coef[1, 1] = 1.0  # PROCEDURAL likes "run"
    model = (vocab, np.ones(3), coef, np.zeros(len(LABELS)))
    assert tfidf_classify(model, "Never deploy") == "CONSTRAINT"
    assert tfidf_classify(model, "run tests") == "PROCEDURAL"
```

A hand-built model. `"Never deploy"` → words `never`, `deploy`; only `never` (col 0) is in the vocabulary; tf-idf = 1 × 1, norm 1 → scores `[2, 0, 0, 0, 0]` → CONSTRAINT. `"run tests"` → only `run` → `[0, 1, 0, 0, 0]` → PROCEDURAL. This checks lowercasing, vocabulary lookup and the argmax-to-label mapping. Despite the name, it does not compare against the skill repo's `triage.py`; the claim "same arithmetic" rests on reading that code. The bigram path (`never_run`) is set up but not exercised by these two sentences.

### Lines 98–108: `test_full_jacobian_sums_agree_with_label_row_sums`

```python
def test_full_jacobian_sums_agree_with_label_row_sums():
    from jeval_v2.jlens import vjp_sums
    from jeval_v2.jlens_trace import jacobian_sums
    model = tiny_model()
    ids = torch.tensor([[3, 7, 1, 9, 4, 2]])
    w = torch.randn(len(LABELS), 16, dtype=torch.float64)
    full, pairs = jacobian_sums(model, ids, batch=5)  # 16 rows in chunks of 5, last chunk partial
    rows, rows_pairs = vjp_sums(model, ids, w, "all")
    assert pairs == rows_pairs == 15
    # a_k = J^T w_k, so w @ (sum of J) must equal the label-row sums at every layer
    assert torch.allclose(torch.einsum("kd,lde->lke", w, full), rows, atol=1e-8)
```

Ties the two tools together:
- `full`: `(L, d, d)` summed Jacobians from the batched one-hot method, with `batch = 5` on `d = 16`, so chunks of 5, 5, 5, **1**. The last chunk is partial and exercises the zero-padding of `pick`.
- `rows`: `(L, 5, d)` from the 5-VJP method.
- `einsum("kd,lde->lke", w, full)`: for each layer `l`, `out[l, k, e] = Σ_d w[k, d] · full[l, d, e]`, i.e. `w_kᵀ (Σ J)`, which is `(Σ J)ᵀ w_k`. That is the definition of the label-row sum, by linearity (`Σ (Jᵀ w) = (Σ J)ᵀ w`).
- They must agree to `1e-8`.

What this proves: (a) the batched-copy trick gives the right rows (copies do not contaminate each other); (b) the matrix orientation is right: rows of `full` are **output** dimensions and columns are **input** dimensions. If `jacobian_sums` had stored `Jᵀ`, the einsum would compute `J w` instead of `Jᵀ w` and the test would fail; (c) the partial last chunk is handled; (d) both tools count pairs identically. Combined with the brute-force test above, the full lens used by `jlens_trace` is verified **transitively**: brute force = `vjp_sums` = `w ·` `jacobian_sums`.

What the tests do **not** cover, for honesty: `read`, `report` and `label_logprobs` run untested (E12 says the all-item report was regenerated from saved scores and matched the cluster's, which checks reproducibility, not correctness); `readout`'s RMSNorm re-implementation is not compared with `model.model.norm`; and nothing tests the HTML page.

---

## 4. Cheat sheet: E12 numbers → where the code makes them

| E12 statement | Code that produces it |
|---|---|
| 900 items: 200 adversarial, 100 seed, 600 real | `build_items`; printed by `run_items` |
| Lens averaged over 1000 corpus lines, seed 0 | `corpus_lines(..., n=1000, seed=0)` in `fit` |
| 21,412,211 pairs (`all`), 206,197 (`last`) | `pairs` from `vjp_sums`, summed in `fit`, saved in `lens-*.metadata.json` |
| Decision = highest full-label log-prob | `label_logprobs` + `np.argmax` in `read` |
| First token agrees 99.7% | report `first_token_agrees_with_full_label` |
| Constraint rate table (0.90 vs 0.32 declarative) | report `constraint_rate["adversarial/declarative"]` |
| Label shares CONSTRAINT 0.688, … | report `decision_share` |
| Layer-agreement table (J-lens `last` 0.93 at L24, logit lens 0.06) | report `answer_position_agreement_by_layer` (index `l` = layer `l+1`) |
| 1.00 at layer 36 for every lens | `a(L) ∝ w` (see `vjp_sums` notes and the last-layer test) |
| Rule words 0.67 vs other −0.28 at layer 16 | report `word_constraint_push["16"]` with `--source adversarial`, `--layers` including 15 |
| Spearman −0.10 … +0.22 | `spearman_vs_tfidf` |
| Declarative −1.02 at layer 24 | `answer_constraint_margin_by_form["24"]["declarative"]` with `--source adversarial` |

And the oddities spotted along the way, in one place:

1. `spearman` breaks ties by order instead of averaging ranks: a small deviation from textbook Spearman.
2. `report --layers` is 0-based while the report's keys are 1-based.
3. The 2b z-scores without `--source` include seed items in the normalization, so they are on a different scale from the adversarial-only numbers.
4. tf-idf classifies the untruncated text; the LLM sees at most 400 characters.
5. `git_head` returns `None` for packed refs and worktrees.
6. `run_layers` computes full-vocabulary logits during `fit` for nothing: memory, not correctness.
7. In `fit`, each VJP is computed in bf16 before float64 accumulation.
8. `fit-full` cuts prompts at 192 tokens, so long compressor prompts lose their answer-side positions in the lens average.
9. `trace` checks the lens's model name but not its revision.
10. In the viewer, punctuation tokens (`kept = null`) are described as "Dropped" in the detail card.

None of these changes an E12 conclusion. Items 1–3 are worth remembering when you rerun the report with new options.
