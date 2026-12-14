# Explained: the Jacobian lens, every experiment, every mistake

This folder explains the project from the ground up: every equation, every line of
code, and every wrong turn. It is written in plain language with diagrams and
worked numbers. It is long on purpose, so read it in order the first time and
use it as a reference after that.

## The project in one picture

```
 a long agent session (thousands of turns)
        │
        ▼
 ┌──────────────┐   compressed text    ┌──────────────┐
 │  COMPRESSOR  │ ───────────────────▶ │    READER    │ ──▶ answers a later question
 │ (an LLM, e.g.│                      │ (an LLM)     │
 │ Qwen2.5-7B)  │                      └──────────────┘
 └──────────────┘
        ▲
        │  the question this project asks:
        │  what does the compressor's brain (its hidden states)
        │  know about what matters, and why doesn't it keep it?
        │
   tools for looking inside:   Jacobian lens (J-lens), probes
   tools for changing inside:  word swaps (text) and thought swaps (hidden states)
```

The long-term goal is an **iterative compressor for live, long agent sessions**:
it compresses a session, then compresses again round after round, without
dropping what a future question will need.

## Reading order

| # | File | What you get | Status of the work it describes |
|---|---|---|---|
| 01 | [01_the_jacobian_lens.md](01_the_jacobian_lens.md) | The J-lens from zero: residual stream, logit lens, Jacobians, the J-lens formula, the vector-Jacobian trick, J-space, the new long-horizon lens. Toy examples with numbers. | concept |
| 02 | [02_code_jlens_line_by_line.md](02_code_jlens_line_by_line.md) | `jlens.py`, `jlens_trace.py` and their tests, line by line. | used in E12/E13 |
| 03 | [03_E00_to_E11_cosine_vs_epe.md](03_E00_to_E11_cosine_vs_epe.md) | Where the project started: cosine vs EPE, the LoCoMo best-of-N pipeline, and all the code behind it. | done (a null result) |
| 04 | [04_E12_to_E14.md](04_E12_to_E14.md) | The lens on a classifier (E12), word swaps (E13), the compressor probe (E14). Math, code, results. | done |
| 05 | [05_E15_horizon_lens.md](05_E15_horizon_lens.md) | The long-horizon lens: does the model's "this matters later" signal live in J-space when you look thousands of tokens ahead? | built, smoke-tested, not run on the cluster |
| 06 | [06_E16_text_vs_thought_swap.md](06_E16_text_vs_thought_swap.md) | Writing a "rule" concept into a fact's hidden states vs appending a rule sentence. | built, not run |
| 07 | [07_hpc_grab_and_smoke_tests.md](07_hpc_grab_and_smoke_tests.md) | The GPU-grabbing watcher, the stage files, the laptop smoke test. | dry-run tested |
| 08 | [08_mistakes_and_changes.md](08_mistakes_and_changes.md) | Everything that went wrong or got changed, with the math of why. | — |

Chapters 01–07 were written from the code and the experiment log. Chapter 08
also draws on the design discussions in this working session.

## The story in eight lines

1. **E00–E10:** an idea called EPE (a learned "predictive error" of the compression's
   embedding) might detect harmful compression better than cosine similarity.
   Algebra showed that untrained EPE *is* cosine (E01), so a learned predictor was needed.
2. **E11:** on real LoCoMo conversations, EPE and cosine chose the same candidate 82% of
   the time and scored the same on QA (+0.003 F1, interval contains 0). A null result.
3. **E12:** we pointed a Jacobian lens at an LLM classifier deciding "is this a rule to
   keep?". The decision forms around layer 24 of 36. Rule words matter at layers 16–20.
4. **E13:** we swapped words. Appending a content-free rule sentence makes a fact
   survive compression more often (+9–12 points). Hedging flips the classifier but not survival.
5. **E14:** a linear probe on the compressor's own residual stream predicts which turns a
   later question needs (AUC 0.87), while what the compressor actually keeps scores
   0.47 (chance level). **The compressor knows and ignores it.**
6. **E15 (next):** the standard J-lens is dominated by nearby targets, because their Jacobians are large, not because they are many. A new
   *horizon* lens asks what a token contributes 2,000+ tokens ahead.
7. **E16 (next):** instead of appending a rule sentence, write the "rule" direction
   straight into the fact's hidden states during compression (a thought swap) and see
   whether the fact survives better.
8. **Infrastructure:** a watcher that grabs the best free GPU (H200 → … → the minimum
   the job needs) instead of queueing.

## Glossary (short; each chapter defines everything again in full)

| Term | Meaning |
|---|---|
| token | a piece of text the model reads, often part of a word |
| position `t` | the index of a token in the prompt, 0, 1, 2, … |
| layer `l` | one transformer block. Layer 0 = embeddings, layer L = last |
| hidden state / residual stream `h_l,t` | the vector of `d` numbers the model holds for token `t` after layer `l` |
| `W_U` | the unembedding matrix: turns a final hidden state into a score per vocabulary word |
| RMSNorm, `γ` | the final normalisation: divide by the root-mean-square, multiply by learned weights `γ` |
| logit lens | read an intermediate `h_l` as if it were final |
| Jacobian `∂y/∂x` | a table of "nudge input number i, how much does output number j move" |
| J-lens | the average Jacobian from layer `l` to the final layer, used to translate `h_l` into words |
| VJP | vector-Jacobian product, i.e. backprop: get `Jᵀv` without building `J` |
| J-space | the span of J-lens vectors; claimed to be a shared "workspace" of verbalizable concepts |
| compressor | the LLM that shortens the conversation (Qwen2.5-7B-Instruct here) |
| kept | share of a turn's content words that appear in the compression |
| needed | the turn is annotated as evidence for some LoCoMo question |
| AUC | probability that a random positive outranks a random negative (0.5 = chance) |
| bootstrap | resample conversations (or rules) with replacement to get an interval |
| LoCoMo | the dataset: 10 long two-person conversations with QA and evidence labels |
