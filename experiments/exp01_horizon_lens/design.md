# E15 design: long-horizon Jacobian lens (pre-registered 2026-12-13, before any run)

## Models
| Role | Model | Why |
|---|---|---|
| Primary | `Qwen/Qwen2.5-7B-Instruct` at the E11 revision (`JEVAL_LLM_REVISION`) | It is our compressor, so the answer is about our system |
| Replication | `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218` | The E12 classifier; a second family |
| Smoke test only | `Qwen/Qwen3-0.6B` | Code check on a laptop; not reported as a result |

## Data
- LoCoMo, all 10 conversations (`locomo10.json`). Conversations are rendered as plain text: one `[Session n, date]` line per session, then one `Speaker: text` line per turn (`locomo.render_turn`). No compression prompt: the lens is about the conversation stream itself.
- **Two-fold cross-fit by conversation.** The 10 conversations are split 5/5 by a seeded shuffle (seed 0). The lens is fitted on one fold's conversations and read on the other's, then the folds swap, so every conversation is evaluated by a lens that never saw its text. The fit uses no labels.

## Lens
For a context of `T` tokens with a target window `W` = the last `K = 128` positions, and a readout token `v` with `w_v = gamma * W_U[v]` (the final-norm weight times the unembedding row; the shared `1/rms` factor is dropped, as in E12):

`g_v(l, t) = sum_{t' in W} d (w_v . h_final,t') / d h_l,t` — one vector-Jacobian product per token `v` per context.

A source position `t` is placed in a **distance bin** by `d = (T - K) - t`, its distance to the start of the target window:

| Bin | Distance `d` (tokens) |
|---|---|
| b0 (near) | `d < 64`, including positions inside the window |
| b1 | 64–511 |
| b2 | 512–2047 |
| b3 | 2048–8063 |

Each bin's lens vector is `a_v(l, b) = sum_contexts sum_{t in b} g_v(l, t) / sum_contexts sum_{t in b} n(t)`, where `n(t)` is the number of targets at or after `t`. That is the average over (source, target) pairs, as in the paper. Position 0 (the attention sink) is excluded as a source and a target. Layers are 1..L, the residual after each decoder layer.

- **Fit contexts.** 32 per fold, each `T = 8192` tokens, ending at a turn boundary. End points are drawn uniformly (seed 0) among turn boundaries with at least 8192 tokens before them in the fold's conversations. Contexts may overlap; their target windows differ.
- **Readout tokens `V`**:
  - **Answer tokens:** LoCoMo questions of categories 1–4 whose gold answer's first content word (not a stopword, at least 3 characters) occurs as a whole word in one of the question's evidence turns. The token is `" " + word` and must be a single token, with the word's casing at its first occurrence in an evidence turn; words that split into several tokens are skipped. *(Changed before any run: reading a multi-token word by its first piece read every number as a bare space token, because Qwen splits digits, and let words share a first piece.)* Evidence turns are searched without their `Speaker:` prefix. If there are more than 256 unique tokens, questions are drawn in seeded order (seed 0) until 256 unique tokens are reached.
  - **Fixed sets, for E16:**
    - rule: ` must`, ` never`, ` forbidden`, ` required`, ` always`, ` mandatory`
    - hedge: ` think`, ` maybe`, ` heard`, ` probably`, ` perhaps`, ` once`
    - neutral: ` table`, ` blue`, ` Tuesday`, ` music`, ` garden`, ` coffee`
  - A word that is not a single token for a model is dropped for that model and listed in the metadata.

## Readout and measures
- **Read contexts.** Each held-out conversation is tiled into consecutive non-overlapping windows of at most 8192 tokens, cut at turn boundaries. Every turn is read once, with hidden states from one forward pass.
- **Score.** For question `q` with answer token `v` and word `w`, at layer `l` and bin `b`: `s(t) = a_v(l, b) . h_l,t`, z-scored over the window's positions 1..T−1 for that (q, l, b); position 0, the attention sink, is left out.
  - **Excluded positions:** tokens overlapping an occurrence of `w`, and the tokens right before and right after each such occurrence. Those positions would show `w` trivially: as the token itself, as the next-token prediction, or as the token that just read it. *(The token after was added before any run.)*
  - **Turn score:** the maximum of `s` over the turn's remaining positions.
- **Baseline.** The logit lens with the same reduction: `w_v . h_l,t`, same exclusions and z-scoring.
- **M1 visibility AUC (primary).** Per question: turns containing `w` (whole word, case-insensitive, in the turn's text without the `Speaker:` prefix) against turns not containing it, within the conversation. Questions with no turn of either kind are skipped.
- **M2 need AUC (secondary).** Per question: the question's evidence turns against the other turns that contain `w`. This asks whether the readout picks out the turn the question needs among lexical look-alikes. Questions without both kinds are skipped.
- **Aggregation.** Per (l, b), the mean AUC over questions within a conversation, then the mean over conversations.
- **Interval.** 95% percentile interval from 2000 bootstrap resamples of conversations.
- **Empty bins.** A bin with no source positions in the fitted contexts has no lens; its AUCs are reported as null, and a gate that needs it reads INCOMPLETE (only possible with contexts shorter than 2048 + K tokens, e.g. the laptop smoke test).

## Decision gate (primary statistic, fixed now)
- **Statistic.** `G = mean over the middle half of the layers of [AUC_M1(l, far) − AUC_M1(l, b0)]`, where `AUC(l, far) = (AUC(l, b2) + AUC(l, b3)) / 2`.
- **Middle half.** Layers `floor(L/4)+1 .. floor(3L/4)`: 8–21 for the 28-layer Qwen2.5-7B, 10–27 for the 36-layer Qwen3-8B. It is fixed by this formula, not chosen from the data. The full per-layer curves are reported.
- **PASS:** `G >= 0.05` and the interval's lower bound > 0, on Qwen2.5-7B. Qwen3-8B is reported alongside; a pass there too counts as replication.
- **FAIL:** the interval of `G` includes 0, or `G < 0.05`.
- 0.05 AUC is the smallest difference we treat as worth building on. It is a judgement made now, not derived.

## Known limits
- **One fit sample per fold.** Lens noise is shown by the agreement of the two folds' lens vectors: the mean cosine of `a_v(l, b)` between the folds, reported for every (l, b).
- **Bins are relative to a 128-token target window**, not to single target positions.
- **Readability is not use.** A word that can be read at a turn need not be used by the model later; see hypothesis.md.
- **Lexical exclusion is approximate.** A subword split of `w` that does not match the word boundary could leak; positions are matched by character spans, which limits this.

## Changes after registration
(none yet)
