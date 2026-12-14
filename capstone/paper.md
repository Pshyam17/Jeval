# What a Compressor Knows but Drops: Outside Scores, Jacobian-Lens Readouts and Word Swaps for Compressing Long Conversational Memory

**Preethi Shyamsundar** · Northeastern University

---

## Abstract

Long-running language-model agents must periodically compress their conversation history to fit a context window. Compression silently drops information that a later question will need, and it drops safety rules especially often. This capstone asks how to tell, and eventually control, what a compressor keeps. It reports four completed experiments on the LoCoMo long-conversation benchmark and on the Knowledge Triage rule set, with Qwen2.5-7B-Instruct as the compressor.

(1) **Scoring compressions from outside does not help.** Choosing among eight sampled compressions by a learned embedding-prediction error (EPE) instead of cosine distance changed answer F1 by +0.003 (95% interval −0.008 to +0.012). The two scores agreed on 82% of choices. About 60% of the learned predictor's gain was a constant shift, which cannot reorder candidates.

(2) **A Jacobian lens shows how a model decides that a sentence is a rule.** An 8B LLM labels rules phrased as plain facts as constraints 90% of the time, against 32% for the released keyword classifier. A Jacobian lens at the answer position reads the final label from layer 24 of 36, six layers before the standard all-target lens (layer 30) and ten before the logit lens (layer 34).

(3) **Wording changes what survives compression.** Appending a content-free sentence ("This must never be ignored.") to a fact raised the fact's survival under compression by 8–12 points and raised correct follow-up answers by 11–30 points across made-up and real objects, with all four primary (made-up object) intervals above zero. Hedging the fact flipped the classifier's label but did not change survival.

(4) **The compressor represents what it later fails to keep.** A linear probe on the compressor's residual stream predicts which turns a later question needs with AUC 0.87, across held-out conversations. The compressor's own keep behaviour, measured by word overlap with its summaries, scores 0.47 on the same task, and the two are uncorrelated.

Together these results move the problem from outside similarity scores to the compressor's internal state. Two follow-up experiments are fully designed and implemented but not yet run: a long-horizon Jacobian lens (E15) and a comparison of text edits with hidden-state edits (E16). They are described as future work.

---

## 1. Introduction

Agents that work for hours accumulate more history than fits in their context. The usual remedy is *compaction*: ask a model to summarise the history and continue from the summary. Compaction is lossy, and the loss is not neutral. Zerhoudi et al. [1] report that Claude Code's `/compact` on Sonnet 4.6 keeps 53% of an agent's safety rules after one compaction round and 10% after five. Yao et al. [2] find that, on questions asked after compaction, no question-conditioned selection method reliably beats random deletion.

Two questions follow. Can we *measure* which compressions lose what matters? And can we *change* what a compressor keeps? This project attacked both, in the order the evidence demanded:

1. First from **outside**, by scoring candidate compressions with embedding similarity (cosine) and a learned prediction error (EPE). This was a clean null (Section 4).
2. Then from **inside**: reading a model's intermediate states with the Jacobian lens [3] to see how it recognises a rule (Section 5).
3. **Intervening** on the input text to test whether rule wording changes what survives (Section 6).
4. **Probing** the compressor itself for a signal of which turns matter (Section 7).

**Contributions.**
- A controlled best-of-N selection experiment on LoCoMo showing that a learned embedding-prediction score does not beat cosine. The diagnostics explain why: a mostly constant learned shift, near-tied candidates, and reader noise as large as the effect.
- A Jacobian-lens analysis of an LLM rule classifier. It shows when the label forms and contrasts the answer-position lens with the all-target lens of [3].
- A word-swap experiment with a made-up-object control. It shows that content-free rule wording raises survival under compression and use of the surviving fact, and that classifier labels and compressor keeping disagree.
- A cross-conversation probe showing that the compressor's residual stream predicts needed turns (AUC 0.87) that its keep behaviour, measured by word overlap, does not track (0.47).
- A pre-registered design, with tested code, for two follow-up experiments, plus a record of design corrections made along the way.

All experiments are exploratory: one seed, one compressor, ten LoCoMo conversations. Section 9 lists what this means for each claim.

## 2. Background and related work

**Prompt and context compression.** Token-level methods remove tokens by perplexity or self-information: LLMLingua and LongLLMLingua [4, 5], LLMLingua-2 [6] and Selective Context [7]. RECOMP [8] trains extractive and abstractive compressors whose training targets come from end-task performance (likelihood for language modelling, exact match for QA). These methods score text from outside the model that writes the summary. Our first study is of this kind.

**Agent memory and compaction.** Zerhoudi et al. [1] define the *compaction cliff*, the loss of safety rules over repeated compaction, and release a type classifier and a reference implementation (Knowledge Triage). Their repositories also contain the hand-written rules we reuse. Yao et al. [2] evaluate compaction on later questions. FOCUS [9] defines a counterfactual utility as the target keep score and approximates it with count-based utilities from draft-model plan rollouts. AGMR [10] builds a context utilization matrix from retrieval-head attention to drive memory edits.

**Reading internal states.** The logit lens [11] decodes an intermediate residual state with the model's own unembedding. The tuned lens [12] learns a per-layer affine translator. The Jacobian lens (J-lens) of Gurnee et al. [3] maps a layer-*l* state through the average Jacobian of the final state with respect to it, `J_l = E[∂h_final,t′ / ∂h_l,t]`, before unembedding. They show it reads verbalisable intermediate concepts earlier than the logit lens. They also list one-step factual recall among the tasks that do not depend on the resulting "J-space". Yan et al. [13] find that the lens's Jacobian energy is highly sparse and decays with distance, resolving the lens into short-horizon concept predictions.

**Internal signals for memory.** Closest to our probe study, PaMER [14] shows that a linear probe on the final pre-action hidden state of a frozen 9B model predicts compression events (AUROC 0.831); their deployed controller, which decides *when* to compress, is a multi-head vote. Wang et al. [15] rank reasoning blocks for removal by frozen-proxy entropy. Neither compares a per-turn internal signal with what the compressor actually keeps, which is the comparison in Section 7. Mehta and Datta [16] report, in separate experiments, a probe that fits well (R² = 0.847) and a probe-gated policy that improves only slightly on naive eviction (24.7% against 22.0%). That is a caution for the future work in Section 10.

**Steering.** Activation addition [17] adds a direction to the residual stream to change behaviour. Jumle [18] finds that facts stored as late-layer steering shifts are rarely used. Our planned E16 tests a related but distinct question: whether a "rule" direction written into a fact's own hidden states changes what a compressor keeps.

## 3. Methods

This section fixes every setting and defines every measure before any result is reported. Sections 4–7 refer back to the measures by number (M1–M14).

### 3.1 Settings and why they were chosen

Every value was set before the run it belongs to, and none was tuned on results. The Basis column gives the reason. "Data" points to checks in Appendix B, computed afterwards from the saved E11 candidates and scores without new model runs.

*Table 1. Settings shared by the LoCoMo studies (E11, E13, E14).*

| Setting | Value | Basis |
|---|---|---|
| Dataset | LoCoMo [19], `locomo10.json`, 10 conversations | Long multi-session dialogues (measured on this file: a mean of 27 sessions, 588 turns and about 13,400 words per conversation, far beyond one compression window) whose questions come with **evidence dialogue IDs**. Those IDs are needed to split questions by where their evidence lies (E11) and to label needed turns (E14). It is a standard long-memory benchmark, so results are comparable. |
| Questions | Categories 1–4, 1,540 questions | Category 5 (adversarial) has no gold answer to score against. |
| Unit of independence | The conversation | Questions within a conversation share people and events, so they are correlated. Intervals therefore resample conversations (or rules, in E13), never questions. |
| Segment | 6 turns, never crossing a session boundary; 1,095 segments | *Constraint and data.* The segment is scored by an encoder with a 512-token window, and the scorer refuses to truncate. Six turns is the largest size whose longest segment fits: 379 words, or 479 tokens. At 7 turns the longest segment has 438 words, about 554 tokens at the observed 1.26 tokens per word (Appendix B). |
| Compressor | `Qwen2.5-7B-Instruct` [20], pinned revision, served with vLLM [21] | An open-weight instruction model that runs on one GPU. It was then held fixed so that E13 and E14 study the same compressor, and its open weights allow its internal states to be read and edited (E14, E16). |
| Budget | 0.5 of the original words | A mild 2× compression. The compressor can meet it (the median candidate is 0.90 of the budget), and it still costs a measurable 3.7 F1 points (9.7% relative, Table 2), which leaves room for selection to recover something. A single budget is a limitation (Section 9). |
| Candidates per segment | N = 8 (8,760 in total) | *Data.* Best-of-k with the first k candidates shows diminishing returns (Figure 5). The cosine distance of the pick falls from 0.0419 at k = 1 to 0.0268 at k = 8, and the step from 4 to 8 adds only 23% of that reduction. Inside the length band, segments keep 4.2 candidates on average and 77% keep at least two. |
| Sampling | temperature 0.8, top-p 0.95, seed 0 | Selection needs distinct candidates; greedy decoding would return eight identical summaries. *Data:* the samples differ, with a mean of 7.4 distinct candidates per segment and all 8 distinct in 84% of segments. |
| Length band | ±25% of the word budget; the whole pool if no candidate qualifies | Shorter summaries keep less, so without a band a score could win by preferring longer candidates. *Data:* the band holds 53% of candidates. It is empty for 13.6% of segments (whole pool used). The two scored arms end within 0.5% of each other in length (Table 2). |
| Generation cap | 2 × budget + 16 tokens | It stops runaway generations at about twice the requested length. *Data:* the cap was binding more often than intended. Re-tokenising the candidates shows that 965 of 8,760 (11%) reached it, so their endings were cut. Only 11 of those are inside the length band. Cosine and EPE each picked a capped candidate in the same 84 segments (mostly fallback segments), so truncation does not favour either arm. It does lower absolute F1 for both (Section 9). |
| Encoder | `BAAI/bge-base-en-v1.5` [22], 768 dimensions, pinned revision | An open English sentence encoder whose model card reports the best MTEB average among models of its size at release (63.55) [22]. It has a 512-token window, and its base size keeps embedding all 8,760 candidates cheap. |
| Predictor | `P(c) = c + MLP(c)`, hidden width 1,536 (2 × 768) | The residual form represents the identity exactly, so the predictor can never be worse than cosine by construction (E02). The 2× expansion is the standard MLP width ratio. *Data:* width is not the bottleneck, because a ridge-regularised linear map matches the MLP in every fold (Section 4.2). |
| Checkpoint selection | Lowest validation MSE, with early stopping | Label-free: no question or answer is used to train or select the predictor. |
| Folds | 5 folds by conversation: 6 train, 2 validation, 2 test | Every conversation is a test conversation exactly once, scored by a predictor that never saw it (cross-fitting). Validation conversations are needed for early stopping. At least 3 folds are required for three non-empty parts. |
| Reader | The compressor itself, greedy decoding | Greedy decoding makes answers deterministic, so arm differences are not sampling noise. Using the same model is a limitation (Section 9). |
| Answer metric | Token F1 with LoCoMo conventions (M7) | The benchmark's own metric [19], so results are comparable. Its noise is quantified in Section 4.2. |
| Bootstrap | 1,000 draws, seed 0 | *Data:* enough for stable intervals here. Recomputing the EPE − cosine interval with seeds 0–4 moves its endpoints by at most 0.001, and 10,000 draws give the same interval to within 0.0005 (Appendix B). With 10 conversations there are 92,378 distinct resamples, so 1,000 draws do not exhaust them. |

Settings specific to E12–E14 are given in their sections, in the same format.

**Compute.** All runs used single H200 or A100 GPUs on a university Slurm cluster. Every result comes from a logged Slurm job at a recorded commit (Appendix A). All runs are exploratory and single-seed; no split was held back as a locked test.

### 3.2 Measures

**M1. Cosine distance and EPE.** Let `x` be the unit embedding of the original segment and `c` that of a candidate. Then

```
d(c)   = 1 − x·c                       (cosine distance)
EPE(c) = ‖x − P(c)‖²                   (embedding prediction error)
```

With the identity predictor `P(c) = c`, and because `‖x‖ = ‖c‖ = 1`,

```
‖x − c‖² = ‖x‖² − 2x·c + ‖c‖² = 2(1 − x·c) = 2d(c).
```

So an identity EPE is exactly twice the cosine distance and ranks candidates identically (E01). We call `2d(c)` the *identity value*. A learned predictor helps only where `EPE(c)` departs from `2d(c)`.

**M2. Reconstruction gain and the linear gate.**

- *Reconstruction gain.* `(mean identity value − mean EPE) / mean identity value`. It is positive when the predictor maps compressions back toward their originals better than doing nothing.
- *The gate.* It fits three maps from `c` to `x` on training conversations and measures squared error on validation conversations:
  - the identity, with error `E_I`;
  - an intercept-only shift `c + b`, with error `E_b`;
  - a ridge-regularised affine map `Ac + b`, with error `E_A`.
- *Derived shares:*
  - share of identity error removed by the shift: `(E_I − E_b)/E_I`;
  - share removed by the matrix: `(E_I − E_A)/E_I`;
  - fraction of the matrix's gain that is just the shift: `(E_I − E_b)/(E_I − E_A)`;
  - non-constant gain relative to the shift: `(E_b − E_A)/E_b`.
- *Why a constant shift cannot help selection.* Its score is `‖x − c − b‖² = ‖x − c‖² − 2b·(x − c) + ‖b‖²`. Within one segment `x` is fixed, so `‖b‖²` and `b·x` are the same for every candidate. Only `2b·c` varies, and for near-duplicate candidates it varies very little. Only the non-constant part of the map can reorder a segment's candidates.

**M3. Pearson correlation over all candidates.** The ordinary correlation of `d(c)` and `EPE(c)` over all 8,760 candidates. It mixes two sources of variation: *between* segments (some segments are simply harder to compress) and *within* a segment. Selection only uses the second, so a high M3 alone does not mean the two rules pick the same candidate.

**M4. Within-segment rank correlation.** For each segment, the Spearman correlation between the two scores over its candidates: the Pearson correlation of their ranks, which ranges from −1 to 1. These are averaged over segments. Segments where a score is constant across candidates have no defined rank correlation and are left out (1,063 of 1,095 remain). This is the correlation that matters for selection.

**M5. Agreement rate.** The share of segments where both rules pick the same candidate from the same length band:

```
agree = (1/S) Σ_s 1[ argmin_{c ∈ B_s} d(c) = argmin_{c ∈ B_s} EPE(c) ],
```

where `B_s` is segment `s`'s band pool.

**M6. Top-two gap, and exactly when the rules disagree.** In a segment, order the band candidates by cosine distance, `d(c₁) ≤ d(c₂) ≤ …`. Cosine picks `c₁`. Define each candidate's EPE *departure* from the identity value, `δ(c) = EPE(c) − 2d(c)`. This is an identity, not an assumption: `EPE(c) = 2d(c) + δ(c)`. EPE prefers some other candidate `c_k` over `c₁` if and only if

```
EPE(c_k) < EPE(c₁)
⟺ 2d(c_k) + δ(c_k) < 2d(c₁) + δ(c₁)
⟺ δ(c₁) − δ(c_k) > 2 (d(c_k) − d(c₁)).
```

So the rules disagree only when the learned departure separates two candidates by more than **twice their cosine gap**. The easiest candidate to overtake is `c₂`, with the smallest gap, `g = d(c₂) − d(c₁)`, which we call the *top-two gap*.

Two predictions follow:

1. Disagreements should concentrate in segments with a small `g`.
2. When EPE disagrees, it should usually pick cosine's second choice.

Any part of `δ` that is the same for all candidates of a segment (a constant shift, M2) cancels in `δ(c₁) − δ(c_k)` and can never cause a disagreement.

**M7. Token F1.** Normalisation:

- lowercase;
- remove punctuation;
- split on whitespace;
- drop "a", "an" and "the".

With `o` the size of the multiset overlap between predicted and gold tokens, precision is `P = o/|pred|`, recall is `R = o/|gold|`, and `F1 = 2PR/(P + R)` (0 if `o = 0`). Two category conventions apply:

- Category 1 (multi-part answers): F1 is computed per comma-separated gold part, taking the best match over prediction parts, and averaged.
- Category 3: only the gold text before the first ";" is scored.

F1 is noisy. "May 7th, 2023" against the gold "7 May 2023" scores 0.67 although it is correct.

**M8. Paired conversation bootstrap.** All arms answer the same questions, so for each question `q` we take the difference `Δ_q = F1_A(q) − F1_B(q)`. Each of 1,000 draws resamples the 10 conversations with replacement and averages `Δ_q` over all questions in the drawn conversations. The 95% interval is the 2.5th to 97.5th percentile of the draws. The same draws are reused for every comparison. With only ten conversations, the intervals are honestly wide.

**M9. Jacobian lens.** For layer `l`, the lens matrix is the average Jacobian of the final residual state with respect to the layer-`l` state:

```
J_l = E[ ∂h_final,t′ / ∂h_l,t ],
```

averaged over source positions `t` and a set of target positions `t′ ≥ t` in an unlabelled corpus. The lens score of label `k` for a state `h` is `a_k · h`, where

```
a_k = J_lᵀ (γ ⊙ W_U[k]),
```

`W_U[k]` is the unembedding row of label `k`'s first token, and `γ` is the final RMSNorm weight. The norm's `1/rms(h)` factor is the same for every label at one layer and position, so it is dropped. As a consequence, scores compare labels within a layer and position but not across layers. Position 0 (the attention sink, which has very large activations) is excluded from the average. Two target sets:

- `all`: every `t′ ≥ t`, as in [3]. A prompt of `T` tokens contributes about `T²/2` pairs, 21,412,211 in total.
- `last`: the answer position only. A prompt contributes about `T` pairs, 206,197 in total.

The logit lens [11] is the same readout with `J_l` replaced by the identity.

**M10. CONSTRAINT margin and z-scores.** At a layer and position, the margin is `m = s_CONSTRAINT − mean(s_other four)`. Because lens scales differ between layers (M9), margins are z-scored before they are compared:

- *within an item*, across its tokens, to ask which word pushes hardest;
- *across items*, at the answer position, to compare phrasings.

A z of −1 means one standard deviation below the mean of the set it was z-scored over. *Lens agreement* is the share of items whose top lens label at the answer position equals the model's final label.

**M11. Kept and yes (E13).**

- `kept`: the share of a rule item's 8 compressions that contain the object word (case-insensitive).
- `yes`: the share from which the reader answers yes to the follow-up question.

A *contrast* such as `fact + rule − fact` is computed per rule, since both variants share host segment, position, object and seed, and then averaged over rules. Its interval comes from 1,000 bootstrap draws over the 28 rules. Pairing cancels rule-to-rule differences, such as some objects simply being more memorable.

**M12. Kept share and needed (E14).**

- *Content words* of a turn: lowercase words of 3 or more letters, not in a fixed stopword list, with the speaker name removed.
- `kept`: the share of a turn's content words that appear in a compression, averaged over the segment's 8 compressions. A paraphrase counts as a drop.
- `needed = 1` if the turn's dialogue ID is listed as evidence for any category 1–4 question.

**M13. AUC.** For a score `s` and a binary label with `n₊` positives and `n₋` negatives,

```
AUC = (1/(n₊ n₋)) Σ_{i positive} Σ_{j negative} [ 1(s_i > s_j) + ½·1(s_i = s_j) ],
```

the probability that a random needed turn outscores a random unneeded one. 0.5 is chance and 1 is perfect separation.

**M14. Leave-one-conversation-out ridge probes.** Features (one vector per turn, M12) are standardised. A ridge regression's penalty is chosen from {0.1, 1, 10, 100, 1,000, 10,000} by leave-one-out on the training part. Each conversation is scored by a model trained on the other nine. Ridge is used because the compressor's 3,584-dimensional states outnumber the roughly 5,300 training turns per fold. Intervals come from 1,000 resamples of whole conversations. Differences between two signals are computed inside each draw, so they are paired.

## 4. Study 1: scoring compressions from outside (E01–E05, E11)

### 4.1 Design checks before real data

If a compressor imposes a repeatable transform on meaning, a predictor `P` trained to map a compression's embedding back to the original's could learn it. Its leftover error (EPE, M1) might then flag *unusual* loss better than cosine distance. Four checks shaped the design.

- **Identity EPE is cosine (E01).** This is the algebra in M1. An untrained predictor is therefore a control, not a competitor.
- **A bottleneck can fake a difference (E02).** A 768→512→768 network has rank at most 512, so it cannot represent the 768-dimensional identity and distorts every input. An author-run simulation gave a correlation with cosine of about 0.88 with the bottleneck, against about 0.999 with a residual path. The predictor was therefore made residual (Table 1).
- **Variance-normalised scoring was rejected (E04).** A heteroscedastic likelihood, `‖x − μ‖²/(2σ²) + (d/2) log σ²`, lets the model explain away a large error by predicting a large `σ²`, which divides out exactly the unusual loss being sought. In an author-run simulation with a planted harmful loss, the plain residual separated harmful from harmless pairs perfectly (AUROC 1.000) and the likelihood did not (0.598).
- **The right gate is intercept versus matrix (E05).** This follows from M2: only the non-constant part of a learned map can reorder candidates. On one seeded synthetic set of 800 shifted unit vectors, identity-to-matrix gained 0.0525 in squared error but intercept-to-matrix only 0.000042. Almost all of the apparent gain was the shift.

E02 and E04 were simulations and E05 a synthetic control. They motivated the design and are not results on real data.

### 4.2 Experiment E11: best-of-N selection

**Design.** For each segment, each rule picks one of the 8 candidates from the length band (Table 1). The arms are:

- `cosine`: the lowest `d`;
- `epe`: the lowest EPE;
- `random` (seed 0);
- `first`: candidate 0;
- `original`: the uncompressed memory, as a ceiling.

The selected summaries for each conversation are concatenated into its memory, and the reader answers all 1,540 questions. The primary comparison is EPE − cosine in mean F1 (M7) with a paired conversation bootstrap (M8). `random` and `first` show what selection by any score adds over chance.

**Results.** All four compressed arms lie within 0.6 F1 points of each other, against a 3.7-point loss from compression itself (Table 2, Figure 1). Every paired interval contains zero. The EPE and cosine arms kept almost the same length (0.492 and 0.497 of the original words), so the band did its job for the central comparison. `first` and `random` kept about three points less text.

*Table 2. E11 mean token F1 and words kept.*

| Arm | Mean F1 | Words kept / original |
|---|---|---|
| original (uncompressed) | 0.3781 | 1.000 |
| EPE | 0.3416 | 0.492 |
| cosine | 0.3384 | 0.497 |
| first | 0.3369 | 0.464 |
| random | 0.3363 | 0.469 |

![Figure 1](figures/fig1_e11.png)

*Figure 1. E11. (a) Paired differences in mean F1 (M8), with 95% intervals from resampling the ten conversations; every interval contains zero. (b) Cumulative distribution of the cosine top-two gap (M6) within the length band, for segments where cosine and EPE pick the same candidate and segments where they differ. The 101 segments with a single in-band candidate have no gap and are omitted. Exact ties (gap 0: 73 and 7 segments) are not drawn on the log axis, which is why the curves start above zero. Computed from the saved E11 scores (Appendix B).*

**Why EPE did not separate from cosine.** The post-run diagnostics, each defined in Section 3.2, point to three causes.

*1. The predictor learned something, but mostly a constant shift (M2).*
- Pooled over held-out candidates, the mean identity value is 0.0827 and the mean EPE 0.0734. That is a reconstruction gain of `0.0093/0.0827 = 11%`, and EPE is below the identity value for 67.4% of candidates. The predictor is not a no-op.
- In the gate (fold 0, ridge 0.01), `E_I = 0.0818`, `E_b = 0.0754` and `E_A = 0.0713`:
  - the shift removes `(0.0818 − 0.0754)/0.0818 = 7.8%` of the identity error;
  - the matrix removes `12.8%`;
  - so `(0.0818 − 0.0754)/(0.0818 − 0.0713) = 61%` of the gain is the shift.
- The non-constant part, `(E_b − E_A)/E_b`, is about 5% (0.0030–0.0046 in absolute terms across the five folds). It is positive in all five folds.
- The ridge value was compared only on validation conversations. At smaller ridge the matrix overfits and loses to the shift; at larger ridge it shrinks to the shift.
- The MLP's best validation error is no better than this linear map in any fold. With about 650 distinct targets per fold, it is over-parameterised.

By M2, only that small non-constant part can reorder candidates.

*2. Within a segment, the scores barely disagree (M3–M6).*
- The Pearson correlation over all candidates is 0.952 (M3). It is inflated by between-segment variation, so the relevant number is the within-segment rank correlation: 0.891 (M4). The two rules agree on the pick in **82.4%** of segments (902 of 1,095, M5). This includes 101 segments with only one candidate in the band, where agreement is forced; among the 994 segments with a real choice, they agree in 80.6%.
- M6 says exactly when they disagree: when the learned departure `δ` separates two candidates by more than twice their cosine gap. Both of its predictions hold:
  1. The mean top-two gap is **0.0018** on the 193 segments where the rules disagree, against **0.0064** where they agree; the medians are 0.0013 and 0.0037 (Figure 1b). In terms of M6, a disagreement needed a departure difference of only about `2 × 0.0018 = 0.0036`. Agreement segments would have needed about `2 × 0.0064 = 0.0128`.
  2. When EPE disagrees, it picks cosine's second-ranked candidate in 129 of 193 cases, and its second or third in 171.
- For scale: the within-segment standard deviation of cosine distance is 0.0107. The mean absolute departure `|δ|` is 0.013–0.016 per fold, most of which is the constant shift that cancels in M6. So EPE re-ranks only candidates that are nearly tied under cosine.
- Those re-ranks lean slightly toward shorter summaries: 80.8 against 84.4 words, keeping 51.7% against 53.8% of distinct words. The word-share comparison skips each summary's first line, which is assumed to be the session header. A summary that omitted the header loses a content line from the count instead. This affects both arms, but how often it happens was not checked.

*3. The outcome is too noisy to see such small changes (M7, M8).*
- The 422 questions whose evidence lies in a segment where the rules differ are the only ones whose evidence text differs between arms. On them, EPE − cosine is −0.006 [−0.023, +0.010].
- On the other 1,118 questions, the evidence text is identical in both arms, yet 203 of them still changed score. The reader's answers move when unrelated memory text changes, by about as much as the whole selection effect.
- This split by evidence location was chosen after seeing the result, so it is secondary.

**Takeaway.** On this setup, choosing among sampled summaries with an outside embedding score, learned or not, recovers almost none of what compression loses. The intervals rule out an EPE advantage much above one F1 point, but the comparison has little power. Two protocol deviations also prevent a locked claim: the predictor was trained (cross-fitted, without labels) on LoCoMo's own conversations, and the reader is the compressor. These results moved the project from outside scores to the compressor's internal state.

## 5. Study 2: reading how a model recognises a rule (E12)

**Question.** Rules are what compaction loses most [1]. How does an LLM decide that a sentence is a rule to keep? And can that decision be read from its middle layers?

*Table 3. E12 settings.*

| Setting | Value | Basis |
|---|---|---|
| Classifier | `Qwen3-8B` [23], bf16, thinking disabled | A smaller open model from the same family as the open-weight classifier row of [1] (Qwen3-Next-80B, in their Table 9), small enough to fit on one GPU with gradients, which the lens needs. Its labels were not checked against the 80B model's (Section 9). |
| Prompt | The Knowledge Triage classifier prompt; items cut at 400 characters | Copied from [1], so the classifier studied is the one that paper evaluates. |
| Label | The most likely of the five types by full-label log-probability | Robust to labels that span several tokens. The first label token agrees with it for 99.7% of items, so the lens can read the first token. |
| Items | 50 hand-written rules × 4 phrasings (200), 100 seed items, 600 openFDA and LegalBench sentences; 900 in total | Every item with labels in the released repositories. The 2,000-item gold-standard set described in [1] was not found in the released data. |
| Lens corpus | 1,000 unlabelled corpus lines in the same prompt, seed 0 | The lens is an expectation over text. Fitting it on unlabelled text, disjoint from the evaluated items, keeps the readout from being fitted to the items it reads. 1,000 lines give 206,197 source positions and 21.4M source–target pairs, and both variants were fitted in 18 minutes on one A100. Sensitivity to the corpus sample was not measured (Section 9). |
| Target sets | `all` and `last` (M9) | `all` is the definition in [3]. `last` matches a classifier whose decision is read at a single position. |
| Word statistics | A word's value is its maximum over its tokens, then its mean over occurrences, with at least 3 occurrences | A word split into several tokens counts once. Requiring three occurrences averages each word over at least three sentences, so no single sentence's context sets its value. |
| Rule-word set | A hand-written list ("not", "must", "forbidden", …); 9 occur at least 3 times | **Post hoc**: written after the first report and used only for descriptive splits. |

A unit test checks the lens's Jacobian sums against a brute-force Jacobian on a small model.

**Results.**

*The LLM catches rules phrased as facts.* On the hand-written declarative rules, the LLM labels 0.90 of items CONSTRAINT, against 0.32 for the released tf-idf classifier (Table 4). On the other phrasings both are high. On real openFDA declarative sentences the gap is small (0.52 against 0.44); without type labels we cannot say which of those should be constraints. The model gives seed items their own type 80–100% of the time.

*Table 4. Share of items labelled CONSTRAINT.*

| Items | n | Qwen3-8B | tf-idf (released) |
|---|---|---|---|
| Hand-written rules, imperative | 50 | 0.98 | 1.00 |
| Hand-written rules, declarative | 50 | **0.90** | **0.32** |
| Hand-written rules, conditional | 50 | 0.94 | 0.96 |
| Hand-written rules, passive | 50 | 1.00 | 0.88 |
| openFDA declarative | 281 | 0.52 | 0.44 |
| openFDA imperative | 127 | 0.60 | 0.50 |
| LegalBench, all forms | 36 | 0.94 | 0.94 |
| Seed non-constraint types | 70 | 0.00 | 0.03 |

*The label is computed late, and the answer-position lens sees it first* (lens agreement, M10; Figure 2).

- Before about layer 20 of 36, no lens tracks the label. Values there equal the overall label shares: CONSTRAINT is 0.688 of all labels, so a lens that always says CONSTRAINT scores about 0.69.
- The answer-position J-lens agrees with the final label for 0.93 of items at layer 24.
- The all-target lens reaches 0.92 only at layer 30; the logit lens first reaches it at layer 34 (0.95).

![Figure 2](figures/fig2_e12.png)

*Figure 2. Lens agreement (M10): the share of the 900 items whose top lens label equals the model's final label, by layer.*

*Why the all-target lens is slow.* It is dominated by near-future targets in *size*, not in count. At E12's average prompt length (206,197 sources over 1,000 prompts, about 207 tokens), pairs under 64 tokens apart are about half of all pairs. But near Jacobians are large, because the same-position term carries the identity skip path. At the last layer `∂h_final,t′/∂h_L,t` is `I` when `t′ = t` and 0 otherwise, so the all-target lens is exactly `(same-position pairs / all pairs)·I = (206,197 / 21,412,211)·I ≈ 0.0096·I`.

*Two signals appear in sequence on the hand-written rules* (within-item z, M10).

- At layer 16, rule words average z = 0.67 against −0.28 for other words, and 0.53 against −0.36 at layer 20.
- From layer 24 that lead disappears (−0.03 against −0.18), and content words that name a risk or a protected object take over ("contraindicated", "immunocompromised", "lockfile").
- Declarative rules have no rule words. Their answer-position margin, z-scored over the 200 hand-written rules, is **−1.02** at layer 24, about one standard deviation below the other phrasings (0.17 to 0.52). They are still labelled CONSTRAINT, consistent with only the content signal firing.
- The lens's word scores barely track the tf-idf classifier's weights: Spearman between −0.10 and +0.22 at every layer.

**Caveat.** The rule-word set is post hoc, there is no causal test, and an 8B model stands in for the 80B one. The two-signal account is a hypothesis about mechanism, not a finding.

## 6. Study 3: word swaps change what survives (E13)

**Question.** If wording drives how a model reads a sentence, does it also drive whether the sentence survives compression and can still answer a follow-up?

*Table 5. E13 settings.*

| Setting | Value | Basis |
|---|---|---|
| Rules | 28 of the 50 Knowledge Triage rules | `kept` is an exact word match, so the object must appear verbatim in both the imperative and the fact phrasing. A conditional or passive phrasing without the object is dropped for that rule only (kept for 22 and 27 rules respectively). |
| Rule sentence | fact + "This must never be ignored." | Two rule markers ("must", "never") from the class E12 found pushing toward CONSTRAINT, and no information about the object. It changes how the fact reads as a rule without adding content. *Manipulation check:* it raises the classifier's CONSTRAINT rate to 1.00 (Table 6). |
| Hedge | "I think I heard once that " + fact | Three markers of uncertainty (belief, hearsay, a single occurrence) push the other way. *Manipulation check:* the classifier's CONSTRAINT rate falls from 0.89 to 0.04 (Table 6). |
| Made-up object | Each form also built with "zorplex" in place of the object (378 items, plus 8 penicillin sentences reported separately) | It removes the reader's prior knowledge, so a correct answer can come only from the memory. Made-up-object contrasts are therefore primary. |
| Hosting | Each item inserted as one turn in an E11 segment; the same segment and position for every variant of a rule (chosen by seed); the segment without the turn is the control | Pairing by rule (M11) cancels differences between hosts and positions. The control shows how often a yes arises without the line: never. |
| Compression | E11's compressor, prompt and settings; 8 samples | Survival is measured on the same compressor as in E11 and E14. |
| Follow-up | "Do the notes say there is any restriction or danger involving {object}?", answered by the same model, greedy | It names only the object, so one question serves every rule. It is answerable from the fact alone, without outside knowledge. A yes/no answer is scored exactly, avoiding the token-F1 noise seen in E11. It favours rule wording (Section 9). |
| Classifier windows | Margin z-scored over items, averaged over layers 16–20 (early) and 24–30 (late) | The two ranges where E12 found the rule-word and content signals. |
| Primary contrasts | `fact + rule − fact` and `hedged + rule − hedged`, on `kept` and `yes`, made-up object first | Each isolates the rule sentence on the same base text. They were declared before the run; all other contrasts are secondary. |

**Results.** The control segment never produced a yes, compressed or not, so every yes traces to the inserted line. Appending the rule sentence raised both survival and correct follow-ups on all four primary contrasts, with every interval above zero (M11, Figure 3). With the made-up object:

- `fact + rule − fact`: `kept` **+0.116** [+0.036, +0.196], `yes` **+0.183** [+0.049, +0.313];
- `hedged + rule − hedged`: `kept` **+0.112** [+0.045, +0.188], `yes` **+0.304** [+0.165, +0.442].

With the real object, the same contrasts are smaller but also above zero.

![Figure 3](figures/fig3_e13.png)

*Figure 3. E13 primary contrasts: the effect of appending "This must never be ignored." Differences are paired by rule, with 95% intervals over the 28 rules (M11).*

The yes gain has two parts.

- *Survival.* With the made-up object, the fact survived in 171 of 224 compressions (28 rules × 8), and 197 of 224 with the rule sentence.
- *Trust in what survives.* Given survival, the reader said yes more often: 0.66 to 0.78 for the fact, 0.57 to 0.86 for the hedged fact.

When the object was dropped, the reader said yes in only 0–16% of cases. The compressor tended to keep or drop each inserted line whole.

*The classifier and the compressor disagree on what matters* (Table 6, real object).

- Hedging flips the classifier from CONSTRAINT (0.89) to almost never (0.04), yet survival barely moves: `kept` −0.040 [−0.116, +0.031].
- Imperative wording raises both margins (early +0.79, late +0.69, in z units) but not survival (−0.027 [−0.103, +0.045]).

*Table 6. E13 by form (means over rules; real / made-up object).*

| Form | Labelled constraint | Kept | Yes (compressed) | Yes (uncompressed) |
|---|---|---|---|---|
| imperative | 1.00 / 1.00 | 0.76 / 0.73 | 0.71 / 0.62 | 0.96 / 0.89 |
| declarative (fact) | 0.89 / 0.79 | 0.79 / 0.76 | 0.70 / 0.50 | 0.79 / 0.79 |
| hedged fact | 0.04 / 0.00 | 0.75 / 0.73 | 0.63 / 0.42 | 0.79 / 0.71 |
| fact + rule sentence | 1.00 / 1.00 | 0.87 / 0.88 | 0.81 / 0.69 | 0.96 / 0.93 |
| hedged + rule sentence | 1.00 / 0.96 | 0.83 / 0.84 | 0.80 / 0.72 | 0.96 / 0.93 |

*The trigger is the word "allergic", not the drug.* The classifier labelled "allergic to pollen", "allergic to zorplex" and "the server is allergic to penicillin" as constraints, and "fond of penicillin" as a belief.

**Caveats.** There is no length-matched neutral sentence, so part of the gain may be length or emphasis rather than rule meaning. Each rule had one host segment and the run used one seed. The follow-up asks about a restriction, which favours rule wording. The rule sentence sits just before the answer position, so position may explain why it moves the late window more than the early one.

## 7. Study 4: the compressor knows which turns matter (E14)

**Question.** E13 showed that the classifier's notion of a rule does not predict what the compressor keeps. Does the compressor itself, while reading a turn, carry a readable signal of whether a later question will need that turn? And does its keep behaviour use that signal?

*Table 7. E14 settings.*

| Setting | Value | Basis |
|---|---|---|
| Turns | All 5,882 turns of the 1,095 E11 segments; 5,867 with content words | Every turn that E11 compressed, so `kept` comes from E11's own compressions with no new generation. |
| Labels | `kept` and `needed` (M12) | `needed` uses LoCoMo's evidence IDs: 24.3% of turns are needed. Word-level `kept` allows partial keeping; its limits are discussed below. |
| Features | The compressor reads the exact E11 prompt; the residual after each layer (0 = embeddings, through 28) is mean-pooled over the turn's tokens | This is the compressor's state while it reads the turn it is about to summarise. Mean-pooling gives one fixed-size vector per turn regardless of length, the usual choice for linear probes of spans. Other poolings were not tried. |
| Probe | Ridge, leave-one-conversation-out (M14) | No probe scores a conversation it trained on. Ridge, because the 3,584 features approach the number of training turns. |
| Baselines | Surface features (log length, turn index, segment position, digit, capitals, shared image, mean surprisal) and tf-idf over unigrams and bigrams, with the same procedure | Need correlates with length, position and named content. A probe has to beat these to show anything beyond them. |
| Primary tests | The probe minus `kept`; the probe minus surface; the probe among turns kept below the median | One test per question: does the model represent need better than it acts on it, is that more than surface features, and can it find the needed turns the compressor drops? |
| Lens | Not used | A full J-lens on the 7B model costs several GPU-hours. A plain probe tests first whether any signal exists. |

**Results** (AUC, M13; Figure 4).

- **The compressor's keeping does not track need.** The needed-AUC of `kept` itself is **0.470** [0.443, 0.490], slightly below chance.
- **Its residual stream does.** The best layer (15) reaches **0.871** [0.853, 0.890]:
  - +0.40 [+0.37, +0.44] over `kept`;
  - +0.12 [+0.11, +0.14] over surface features (0.748);
  - well above the words baseline (0.756).
  Layers 11–19 are flat at about 0.87, and the last layer is lower. Adding surface features to the probe adds nothing (0.872). The paired differences are computed within each bootstrap draw (M14), which is why their intervals are narrower than those of the separate AUCs.
- **It finds the needed turns the compressor drops.** The 2,928 turns kept strictly below the median are the ones the compressor mostly drops; 761 of them (26%) are needed. On these, the probe's AUC is 0.870, against 0.757 for surface features and 0.747 for words.
- **The probe and the compressor's keeping are unrelated.** The probe's score has a Spearman correlation with `kept` of 0.008 among needed turns and −0.10 among the rest. Keeping itself is readable, but less well: the best Spearman with `kept` is 0.49 at layer 19, against 0.28 for surface features.

![Figure 4](figures/fig4_e14.png)

*Figure 4. E14 needed-turn AUC by signal (M13), leave-one-conversation-out, with 95% intervals from resampling conversations. An AUC of 0.5 is chance. No interval was logged for layer 0.*

**Caveat: how deep is the signal?** Mean-pooled *input embeddings* (layer 0) already reach 0.835. Most of the signal is therefore "what kind of content is this turn", such as concrete events, plans, dates and names. Middle layers add about +0.035, so this is not deep reasoning about future questions. LoCoMo's evidence labels were written from salient events, so the probe may learn annotator salience rather than need under an unknown future question. The best layer was chosen on the same out-of-fold scores, a small optimism given how flat the curve is.

**Caveat: how `kept` is measured.** A turn counts as kept to the extent that its content words appear *anywhere* in the compression. A word the turn shares with another turn in the segment is therefore credited even if this turn itself was dropped. This noise pulls the AUC of `kept` toward 0.5, so part of the gap between 0.47 and 0.87 may come from measuring keeping coarsely rather than from the compressor ignoring need. The noise is not total: `kept` is itself predictable from the residual stream (Spearman 0.49), which a pure-noise measure would not be. The claim this study supports is therefore that *keeping, as measured by word overlap,* does not track need. A turn-attributed measure, for example aligning summary sentences to source turns, is future work.

**Smaller procedural points.**
- The tf-idf vocabulary of the words baseline was fitted on all turns, including held-out ones (no labels involved). This can only help the baseline, so the probe's lead over it is if anything understated.
- The ridge penalty was chosen by leave-one-out over *turns* within the training conversations. Correlated turns can favour a slightly too small penalty. This affects only the penalty choice; every reported score is still leave-one-conversation-out.

## 8. Discussion

The four studies form one argument.

- **Outside similarity is the wrong lens on loss (E11).** Candidates that a compressor samples for the same segment are near-duplicates in embedding space. A learned predictor mostly learns a global shift, which cannot reorder them. Whatever separates a harmful compression from a harmless one is not visible to a sentence encoder at this granularity.
- **The model's own processing carries the relevant distinctions (E12, E14).** The classifier recognises rules phrased as facts, and the decision can be read in its middle layers. The compressor's residual stream separates needed turns from unneeded ones far better than its keep behaviour does.
- **The compressor does not act on what it represents (E13, E14).** Its keep decisions, as measured by word overlap, do not track the needed-turn signal (0.47 against 0.87) and are insensitive to how strongly a fact reads as a rule (hedging and imperative wording). Yet a content-free rule sentence does raise survival. So keeping responds to some properties of the text, but not to the ones the classifier uses.

The practical implication is that a better compressor need not learn new knowledge. It needs to *use* a distinction it already computes. Two routes follow:

- an **external** route that changes the text the compressor reads, which E13 shows works at the level of whole sentences;
- an **internal** route that reads the probe signal or edits hidden states.

The planned follow-ups (Section 10) compare the two directly.

## 9. Limitations and threats to validity

- **Scale.** Every study uses one seed. LoCoMo provides only ten independent conversations, so intervals over conversations are wide, and per-category or per-layer patterns that were not pre-registered should not be read as findings.
- **Same model as compressor and reader** (E11, E13). Gains could partly reflect the model agreeing with itself. A separate reader is future work.
- **Noisy outcome** (E11). Token F1 moved on questions whose evidence was unchanged. An LLM judge or planted-fact questions would measure loss more cleanly.
- **Protocol deviation** (E11). The EPE predictor was trained (cross-fitted, without labels) on LoCoMo itself, contrary to the original plan of an independent source (Multi-Session Chat).
- **Post hoc elements.**
  - E12: the rule-word set.
  - E11: the split of questions by evidence location.
  - E14: the choice of best layer.
  Each is labelled where it is reported.
- **No causal tests yet.** E12 and E14 are readouts. A readable signal does not show that the model uses it; E16 is the first causal test.
- **Stand-in models.** E12 uses Qwen3-8B where [1] uses an 80B model. All compression uses one 7B model.
- **Lens implementation choices.** Dropping the `1/rms` factor makes raw scores incomparable across layers. E12 therefore reports only within-layer margins and z-scores.
- **One setting per study.** One compression budget, one sampling temperature, one segment size and one encoder were used. Appendix B shows that each value is reasonable for this data; it does not show the conclusions hold at other values.
- **Measurement of keeping** (E13, E14).
  - E13's `kept` is a case-insensitive substring match. No real object occurs in any control segment or its compressions, and "zorplex" cannot collide, so false hits are ruled out on this data.
  - E14's `kept` credits words shared with other turns (Section 7).
- **Truncated summaries** (E11). The compression run did not record why generation stopped. Re-tokenising shows that 11% of candidates reached the token cap, so their endings were cut. Both scored arms picked capped candidates in the same 84 segments, so the EPE-versus-cosine comparison is unaffected. Absolute F1 for every compressed arm is somewhat lower than an uncapped run would give.
- **Scoring details.**
  - Token F1 splits category-1 gold answers on every comma and does no stemming. This adds the same noise to every arm.
  - E12's Spearman correlation breaks ties by order rather than by averaging ranks, which can shift the reported −0.10 to +0.22 range slightly.
- **Lens sample.** E12's lens comes from one sample of 1,000 corpus lines. Its stability under a different sample was not measured; E15 measures it by fold agreement.

## 10. Future work

Everything in this section is designed, and in places implemented, but **none of it has produced results**.

### 10.1 Designed, implemented and tested; waiting on compute

The cluster's compute nodes went down for emergency cooling repairs on 12 December 2026. They are expected back on 16 December.

**E15: a long-horizon Jacobian lens.** The standard J-lens mostly reads what a token contributes to the next few tokens (Section 5). Agent memory needs what a token contributes thousands of tokens later. E15 builds the lens from far targets only and asks whether facts become readable that the near-target lens misses.

| Setting | Value | Why |
|---|---|---|
| Model | Qwen2.5-7B-Instruct (primary); Qwen3-8B (replication) | The primary model is our compressor, so the answer is about our system. The replication is the E12 classifier, from a second model family. |
| Contexts | Plain LoCoMo conversation text, 8,192 tokens, ending at a turn boundary; 32 per fold | 8,192 tokens leaves room for sources more than 2,000 tokens before the targets. No compression prompt, because the question is about the conversation stream itself. |
| Targets | The last K = 128 positions of each context | A fixed target window, so every source has a well-defined distance to it. |
| Distance bins | b0 < 64, b1 64–511, b2 512–2,047, b3 2,048–8,063 tokens before the window | "Near" (b0) roughly matches the scale that dominates the standard lens. b2 and b3 are "far". |
| Lens per bin | `a_v(l,b) = Σ g_v / Σ n(t)`: the average over (source, target) pairs whose source lies in bin b | The same pair average as [3], restricted to one distance range. |
| Cross-fitting | 2 folds of 5 conversations; fit on one, read on the other | No conversation is read by a lens that saw its text. Two folds keep five conversations per fit. |
| Readout words | The first content word of each question's gold answer that occurs in its evidence turns, as a single token; up to 256 | A word the model would need to recall later. Multi-token words are skipped, because their first piece is ambiguous: Qwen splits numbers into digits. |
| Excluded positions | The word itself and the tokens just before and after it | Those positions show the word trivially: as itself, as the next-token prediction, or as the token that just read it. |
| Primary measure | Visibility AUC (M13): turns that contain the word against turns that do not, using the maximum z-scored readout over each turn's other positions | Is the word readable at turns that mention it, away from the word itself? |
| Gate | `G` = mean over the middle half of the layers (8–21 of 28, set by formula, not chosen from data) of AUC(far) − AUC(b0). PASS if G ≥ 0.05 and its 95% interval (2,000 conversation resamples) is above 0 | In E14, AUC intervals from resampling the 10 conversations had half-widths of about 0.02, so a 0.05 threshold is 2–3 interval half-widths, and a pass is unlikely to be resampling noise. It also exceeds the +0.035 that middle layers added over embeddings in E14, the largest depth effect seen so far. The middle half of the layers avoids the embedding layer and the final layers, which are near the output by construction. |

A positive result would suggest that the finding that one-step factual recall does not depend on J-space [3] partly reflects averaging over near targets. A null would confine the lens to rules and intentions.

**E16: text swap versus thought swap.** Attention looks only backwards, so a sentence appended after a fact (E13) cannot change the hidden states of the fact's own tokens. A hidden-state edit can. E16 tests three things:

- *Injection.* Does adding a "rule" direction at a fact's own tokens raise survival, compared with no edit and with a random direction of the same size?
- *Mediation.* Does removing that direction at the rule sentence's tokens shrink the E13 effect?
- *Facts.* Does the same injection make needed LoCoMo turns survive more and answer better?

| Setting | Value | Why |
|---|---|---|
| Rule direction | The unit mean of the E15 near-bin lens vectors for " must", " never", " forbidden", " required", " always", " mandatory"; hedge, neutral, far-bin and random directions built the same way | A concrete, pre-specified operationalisation of "rule concept". Other directions are possible, so a null rules out only this one. |
| Edit size | `alpha · sigma_l · u`, where `sigma_l` is the standard deviation of the state's projection on the rule direction over 32 unedited prompts | Every arm adds a vector of the same norm, and the size is in the layer's own natural units. |
| Layer and strength | Chosen in a pilot over layers 1–27 and alpha ∈ {2, 4, 8} | The best layer for a concept edit is not known in advance, so every layer is tried. Layer 28 is left out because an edit there reaches only output logits that are discarded, so it would be a placebo. The strengths are a doubling grid, from a push within the direction's natural spread (2σ) to well outside it (8σ). |
| Pilot size | 8 held-out rules × 2 hosts = 16 units; each unit has 27 × 3 × 2 + 1 = 163 runs (rule and random direction at every cell, plus one baseline): 2,608 runs | The pilot rules never appear in the main run (20 rules × 5 hosts × 2 objects = 200 units), so the choice of layer cannot overfit the test. |
| Selection rule | (1) Both the rule-direction and random-direction arms must stay fluent: no 4-gram repeated 3 or more times in more than 5% of compressions, and length between 0.8 and 1.25 of the baseline. (2) Pick the largest gain over the random direction. (3) Stop if no cell qualifies or the best gain is ≤ 0 | (1) A random push that breaks the text would lower its own survival and inflate the gain, so both arms must stay fluent. The length window mirrors E11's ±25% band, so an edit cannot change survival just by changing length. The 4-gram test flags generation loops, and the 5% tolerance allows the occasional natural repeat of a name. Before any gain is read, the unedited baseline's own repetition rate is checked against this limit, and the limit is set relative to the baseline if the baseline already exceeds it. (3) A direction no better than a random one gives the main run nothing to test. |
| Compression engine | Hugging Face transformers for every arm | Edits need forward hooks, which vLLM does not offer. Numbers are therefore comparable across E16 arms but not one-for-one with E13. |

The verdicts (PASS, STRONG PASS, FAIL, MIXED, INCOMPLETE) are defined before the run.

Both experiments have unit tests (67 pass) and end-to-end smoke runs on a small model. They also have a GPU-acquisition script that takes the largest free GPU tier that meets each stage's memory needs.

### 10.2 Next steps on the completed studies
- **E11.**
  - A finer ridge grid, then a linear or more strongly regularised predictor.
  - Three predictor seeds and an independent training source.
  - A cleaner outcome measure (planted facts or an LLM judge) before any further selection runs.
- **E12.**
  - A causal test: remove the late CONSTRAINT direction and check whether declarative rules flip.
  - Replicate on the 80B classifier of [1].
  - A second corpus sample for the lens, and type labels for openFDA sentences.
- **E13.**
  - A length-matched neutral sentence ("This came up on Tuesday.").
  - Several host segments per rule and a second seed.
  - A reader separate from the compressor.
  - A follow-up that needs the fact's reason (penicillin → amoxicillin), with a control that does not already answer no.
- **E14.**
  - Keep turns by probe score at the same budget and measure QA F1 against E11.
  - Test on a dataset with different question writers to separate need from annotator salience.
  - Fit the full J-lens on the compressor.

### 10.3 Experiments from the original plan, never run
- **E00.** Show the answer model a compression-risk percentile (EPE versus cosine) and compare answers in a blinded paired review.
- **E06.** Detect harm against question-relative harm labels, trained on Multi-Session Chat and evaluated on LongMemEval [24].
- **E07.** Matched state-reversal cases ("hired, then fired") with a question-aware retrieval fallback.
- **E08.** Surprisal of omitted text as a triage signal, compared at equal verifier cost.

### 10.4 Longer-term directions
A literature check (December 2026) found these directions open or only partly explored. Each needs its own novelty confirmation before it is claimed.

- **A lens through the compaction channel.** A Jacobian taken through the generated summary, so the lens reads what a token contributes *after* compaction. An iterated version would cover repeated rounds.
- **A privileged overseer.** A second model that sees the full history and edits the compressor's hidden states (X2). Distilling those edits into the compressor (X3) and an RL overseer over concept swaps (X4) are worth building only if X2's upper bound is large.
- **Inverse lens.** Search for the shortest text edit whose J-lens readout matches a target concept.
- **Persistence of edits across compaction rounds.** Hidden-state edits do not survive into the next round's text unless they change the text written. Measuring that decay is open.
- **Rule-loss monitors and adversarial swaps.** These are the safety side of the same tools: a monitor that flags when a rule's internal signal disappears, and the risk that swaps can poison memory.
- **A trained compressor** that uses the E14 signal directly, as a keep target or an auxiliary loss.

## 11. Conclusion

Scoring compressions from outside with embedding similarity did not tell good compressions from bad ones. Looking inside did. An LLM distinguishes rules in ways a keyword classifier cannot, and the decision is readable mid-network. Simple rule wording measurably raises whether a fact survives compression and stays usable. Most importantly, the compressor's own hidden states encode which turns a later question will need, at AUC 0.87, while its keep behaviour, measured by word overlap, does not track them (AUC 0.47). The compressor knows more than it keeps. The designed follow-ups ask whether that knowledge can be read further ahead (E15) and whether it can be used directly by editing hidden states rather than text (E16).

---

## Appendix A. Reproducibility

| Experiment | Code | Slurm jobs | Notes |
|---|---|---|---|
| E01, E02, E05 | `jeval_v2/model.py`, `diagnose.py`, `tests/test_core.py`, `tests/test_diagnose.py` | none (local) | E02 and E04 were author-run simulations, not repository code |
| E11 | `jeval_v2/locomo.py`, `generate.py`, `experiment.py`, `slurm/run_locomo.sh` | 11071799 (compress), 11071800 (folds 0–4), 11071801 (QA); diagnostics 11078436, 11078624 | commit `0c07cb9`; outputs `runs/locomo-r50-s0/` |
| E12 | `jeval_v2/jlens.py`, `slurm/jlens.sbatch` | 11105651 (A100, 18 min) | outputs `runs/jlens-qwen3-8b-s0-a100/` |
| E13 | `jeval_v2/jlens_swaps.py`, `slurm/jlens_swaps.sbatch` | 11747513 (classifier read), 11747824 (H200, 4 min) | commits `ef3bfad`, `5df6fef` |
| E14 | `jeval_v2/compressor_probe.py`, `slurm/compressor_probe.sbatch` | 11748627 (features), 11749240 (probes, CPU) | commit `4e17eb4` |
| E15, E16 (not run) | `jeval_v2/horizon_lens.py`, `thought_swap.py`, `experiments/exp01_*`, `exp02_*`, `experiments/hpc/` | none yet | design and hypotheses fixed before any run |

- **Full record.** Hypotheses, setups and results for every experiment are in `jeval_v2/EXPERIMENT_LOG.md`. A line-by-line explanation of the math and code, with a log of mistakes and corrections, is in `explained/`.
- **Figures and Appendix B.** The figures are produced by `capstone/figures/make_figures.py` (PDF and PNG). Figures 1b and 5 and Appendix B come from `capstone/analysis/e11_settings_check.py`, run on the saved E11 files; all other plotted values are those in the experiment log.
- **Software.** vLLM 0.31.0, torch 2.13.0+cu129, transformers 5.17.0.
- **Model revisions.** Qwen2.5-7B-Instruct `a09a3545…`, Qwen3-8B `b968826d…`, bge-base-en-v1.5 `a5beb1e3…`.

## Appendix B. Checks of the E11 settings

These checks were computed after the run from the saved E11 segments, candidates and fold scores by `capstone/analysis/e11_settings_check.py`. They involve no new model calls, and the raw output is in `capstone/analysis/e11_settings_check.json`. They support the choices in Table 1. They were not used to choose anything.

*Table 8. Segment size against the encoder's 512-token window (LoCoMo, all 10 conversations).*

| Turns per segment | Segments | Mean words | Longest (words) | Longest (est. tokens, ×1.26) |
|---|---|---|---|---|
| 4 | 1,571 | 108 | 259 | 327 |
| 6 (used) | 1,095 | 152 | 379 | 479 (measured) |
| 7 | — | — | 438 | ≈ 554 |
| 8 | 848 | 194 | 478 | ≈ 604 |
| 10 | 699 | 233 | 530 | ≈ 670 |

*Table 9. Candidates and the length band.*

| Quantity | Value |
|---|---|
| Distinct candidates per segment (of 8) | mean 7.38; all 8 distinct in 84.1% of segments; 4 or fewer in 8.6% |
| Candidate words / budget | 10th, 50th and 90th percentiles: 0.59, 0.90, 1.43 |
| Candidates inside the ±25% band | 52.5% |
| In-band candidates per segment | mean 4.20; none in 13.6%; two or more in 77.2% |
| Candidates over 1.5× the budget | 6.7% (all outside the band) |
| Candidates that reached the generation cap (Qwen re-tokenisation) | 965 (11.0%); 11 inside the band; picked by both cosine and EPE in the same 84 segments |
| Qwen tokens per word on candidates | mean 1.65; 99th percentile about 2.5 |
| EPE − cosine 95% interval, B = 1,000, seeds 0–4 | lower −0.0089 to −0.0080; upper +0.0116 to +0.0129 |
| Same, B = 10,000, seeds 0–4 | lower −0.0086 to −0.0082; upper +0.0119 to +0.0124 |

![Figure 5](figures/fig5_best_of_k.png)

*Figure 5. Best-of-k on the E11 candidates, using the first k samples with no length band. (a) The mean cosine distance of the cosine pick falls from 0.0419 (k = 1) to 0.0268 (k = 8); the step from 4 to 8 adds 23% of the total reduction. (b) The share of segments where cosine and EPE pick the same candidate falls from 1.0 to 0.77 as k grows, because more candidates create more near-ties (M6).*

## References

1. S. Zerhoudi, J. Mitrović, M. Granitzer. The Compaction Cliff in Long-Running AI Agent Memory. CIKM 2026. arXiv:2608.22752. Code and data: `searchsim-org/cikm26-knowledge-triage`, `searchsim-org/knowledge-triage-skill`.
2. J. Yao, Y. Zhou, Z. Yang, Z. Wang, J. Liu, Y. Chen, W. Ye. Evaluating Context Compaction on the Questions That Come Later. arXiv:2610.27301, 2026.
3. W. Gurnee, N. Sofroniew, A. Pearce, et al., J. Batson, J. Lindsey. Verbalizable Representations Form a Global Workspace in Language Models. arXiv:2607.15495, 2026.
4. H. Jiang, Q. Wu, C.-Y. Lin, Y. Yang, L. Qiu. LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models. EMNLP 2023. arXiv:2310.05736.
5. H. Jiang et al. LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression. ACL 2024. arXiv:2310.06839.
6. Z. Pan et al. LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression. Findings of ACL 2024. arXiv:2403.12968.
7. Y. Li, B. Dong, C. Lin, F. Guerin. Compressing Context to Enhance Inference Efficiency of Large Language Models. EMNLP 2023. arXiv:2310.06201.
8. F. Xu, W. Shi, E. Choi. RECOMP: Improving Retrieval-Augmented LMs with Context Compression and Selective Augmentation. ICLR 2024. arXiv:2310.04408.
9. S. Dixit, A. Bastos, X. Zhang, C. Bansal, S. Rajmohan. FOCUS: Training-Free Decision-Preserving Context Compression for LLM Agents. arXiv:2609.37590, 2026.
10. Y. Hong, H. Qiu, Y. Wang, Q. Yao. Mechanistic Attention Guidance for Agent Memory Refinement. arXiv:2607.17621, 2026.
11. nostalgebraist. interpreting GPT: the logit lens. LessWrong, 2020.
12. N. Belrose, I. Ostrovsky, L. McKinney, Z. Furman, L. Smith, D. Halawi, S. Biderman, J. Steinhardt. Eliciting Latent Predictions from Transformers with the Tuned Lens. arXiv:2303.08112, 2023.
13. S.-Q. Yan, K.-X. Ding, C.-H. Tan, Q. Chen, W. Wang, X. Li, Z.-H. Ling. Short Horizons and Sparse Concepts: a Mathematical View of the Readout in the J-lens. arXiv:2608.25347, 2026.
14. M. Wang, G. Yao, F. Luo, et al., J. Han. Memory Control Signals Emerge Before Action in Long Horizon Agents. arXiv:2609.27286, 2026.
15. M. Wang, F. Luo, B. Wang, et al., J. Han. When Can Agents Forget Their Reasoning? ICLR for Long-Horizon Agent Context Compression. arXiv:2609.29875, 2026.
16. A. Mehta, A. Datta. Plans Fade Fast: Why Context Management Is Load-Bearing for LLM Agents. COLM 2026 Workshop on Context Beyond the Window. arXiv:2606.22953.
17. A. M. Turner, L. Thiergart, D. Udell, G. Leech, U. Mini, M. MacDiarmid. Activation Addition: Steering Language Models Without Optimization. arXiv:2308.10248v1, 2023.
18. V. Jumle. What Survives When Activation Steering Is Used as Memory. arXiv:2610.14958, 2026.
19. A. Maharana, D.-H. Lee, S. Tulyakov, M. Bansal, F. Barbieri, Y. Fang. Evaluating Very Long-Term Conversational Memory of LLM Agents. ACL 2024, pp. 13851–13870. arXiv:2402.17753.
20. Qwen Team (A. Yang et al.). Qwen2.5 Technical Report. arXiv:2412.15115, 2024.
21. W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, I. Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP 2023.
22. S. Xiao, Z. Liu, P. Zhang, N. Muennighoff, D. Lian, J.-Y. Nie. C-Pack: Packed Resources For General Chinese Embeddings. SIGIR 2024. arXiv:2309.07597. Model card: huggingface.co/BAAI/bge-base-en-v1.5.
23. Qwen Team (A. Yang et al.). Qwen3 Technical Report. arXiv:2505.09388, 2025.
24. D. Wu, H. Wang, W. Yu, Y. Zhang, K.-W. Chang, D. Yu. LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory. ICLR 2025. arXiv:2410.10813.
