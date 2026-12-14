# Chapter 3: E00 to E11, or "Is a trained predictor better than cosine?"

This chapter covers the first phase of the project: experiments E00 through E11 in
[EXPERIMENT_LOG.md](../jeval_v2/EXPERIMENT_LOG.md) and all the code behind them. That covers
cosine similarity, EPE (the trained "predictive error"), the linear diagnostic gate, the LoCoMo
best-of-N pipeline, token F1 scoring and bootstrap intervals.

**An honest note up front.** This part of the project gave a careful null result. On LoCoMo,
choosing compressions by EPE instead of cosine changed answer F1 by +0.003, with an interval
that contains zero (E11). That cosine-versus-EPE question is now a low-value side result. It
still matters, because of *why* it came out null. Cosine and EPE both measure "how similar is
the compression to the original, overall". Neither one looks at *what the model treats as
important*. That gap led to the real core of the project:

- [Chapter 1, the Jacobian lens](01_the_jacobian_lens.md), which reads what a model represents layer by layer.
- [Chapter 4, E12 to E14](04_E12_to_E14.md): the J-lens on a rule classifier, word swaps, and probes
  that show the compressor's residual stream *knows* which turns later questions need
  (AUC 0.87), while its keep decisions ignore that knowledge (AUC 0.47).

Treat this chapter as the foundation. It explains the tools (segments, candidates, folds,
F1, bootstrap) that the later experiments reuse. It also explains the negative result that
moved the project from "score the compression" to "look inside the compressor".

---

## 0. The one-screen map of the E11 pipeline

```
 locomo10.json  (10 conversations; QA in categories 1-4 = 1540 questions used)
      │
      ▼  locomo.py segment   (6 turns per window, keeps "[Session n, date]" header)
 segments.jsonl ──────────────────────────────── 1095 segments
      │
      ▼  generate.py compress   (Qwen2.5-7B-Instruct, vLLM, "compress to ~50% of words",
      │                          N=8 samples, T=0.8, top-p 0.95, seed 0)
 candidates.jsonl ────────────────────────────── 1095 × 8 = 8760 candidates
      │
      ▼  per fold k = 0..4  (Slurm array; whole conversations: 6 train / 2 val / 2 test)
 ┌──────────────────────────────────────────────────────────────────────────────┐
 │ locomo.py make-pairs → pairs.jsonl  (one row per candidate, split by conv)    │
 │ experiment.py embed  → pairs.npz    (bge-base-en-v1.5, 768-d, unit vectors)   │
 │ experiment.py train  → predictor.pt (C + MLP(C), MSE, early stop on val)      │
 │ experiment.py evaluate --split test → fold-k/scores.jsonl (cosine, epe, ...)  │
 └──────────────────────────────────────────────────────────────────────────────┘
      │  (5 test folds cover all 10 conversations exactly once → 8760 scored rows)
      ▼  locomo.py select   (per segment: only candidates within ±25% of word budget)
 selected/memories.jsonl   arms: original | first | random | cosine | epe
      │                    (one memory string per arm per conversation)
      ▼  generate.py qa     (same Qwen model, greedy, whole memory in prompt)
 predictions.jsonl ───────────────────────────── 1540 questions × 5 arms = 7700 answers
      │
      ▼  locomo.py report   (token F1, per arm & category; paired bootstrap over 10 convs)
 report.json      →   EPE 0.3416 vs cosine 0.3384 vs original 0.3781
      │
      ▼  post hoc: predictor_report.py (training curves + linear gate),
                   selection_diff.py  (where the two rules disagree),
                   inspect_run.py     (eyeball answers per fold)
```

Read top to bottom: **segment → compress N candidates → embed → predictor folds → select →
QA → score → report.**

---

## 1. The cast of characters

### 1.1 What is a "compressor"?

A long conversation (or agent session) does not fit in a reader model's context, or it fits
but costs too much. A **compressor** is a model that rewrites a chunk of text into fewer words
while trying to keep the important parts. Here the compressor is `Qwen/Qwen2.5-7B-Instruct`,
given this prompt (from [generate.py](../jeval_v2/generate.py), line 9):

> Compress the following conversation excerpt to about {budget} words. Keep every concrete
> fact: names, dates, numbers, places, events, and who said or did what. Drop filler and
> pleasantries. Keep the session header line. Output only the compressed text.

### 1.2 What is a "candidate compression"?

If you ask the compressor once with greedy decoding, you get one answer. If you **sample**
(temperature 0.8, top-p 0.95), each call gives a slightly different rewrite. Ask 8 times and you
get 8 **candidates** for the same segment. That is "best-of-N": generate N, then pick one with
some rule. The whole E11 question is which rule picks the best candidate.

```
original segment (100 words)
   ├── cand 0  (48 words)  "Caroline went to an LGBTQ support group on 7 May..."
   ├── cand 1  (55 words)  "Caroline attended a support group; Melanie..."
   ├── ...
   └── cand 7  (39 words)  "..."
              ▲
              └── which one do we keep?  cosine says #1, EPE says #1 (82% of the time they agree)
```

(The candidate texts above are made up for illustration.)

### 1.3 What is an "embedding"?

An **encoder** (`BAAI/bge-base-en-v1.5`) turns a piece of text into a vector of 768 numbers.
Texts with similar meaning get vectors pointing in similar directions. The embed step uses
`normalize_embeddings=True`, so every vector has length 1. These are *unit vectors*, which
matters a lot for the math below.

```
"Caroline went to a support group on May 7"  ──bge──►  x ∈ ℝ^768,  ||x|| = 1
"Caroline attended support group May 7"       ──bge──►  c ∈ ℝ^768,  ||c|| = 1
```

Notation used throughout:
- `x`: embedding of the **original** segment.
- `c`: embedding of a **compressed** candidate.
- `p = predictor(c)`: the predictor's guess of what `x` was. `p̂` is that guess normalized to length 1.

---

## 2. Cosine similarity and cosine distance

### 2.1 The formula

```
cos(x, c) = (x · c) / (||x|| ||c||)        and for unit vectors: cos(x, c) = x · c
cosine distance = 1 − cos(x, c)
```

`x · c` is the dot product, the sum of element-wise products. Identical directions give
cos = 1 and distance 0. Perpendicular directions give cos = 0 and distance 1.

### 2.2 Worked toy (3-D instead of 768-D)

```
x  = (0.6, 0.8, 0.0)     original
c1 = (0.8, 0.6, 0.0)     a good compression
c2 = (0.0, 0.6, 0.8)     a bad compression

x·c1 = 0.6·0.8 + 0.8·0.6 + 0 = 0.96   → distance 0.04
x·c2 = 0     + 0.8·0.6 + 0 = 0.48     → distance 0.52
```

A cosine rule picks `c1`. That is the whole "cosine arm" of E11: among a segment's candidates,
pick the one with the lowest `1 − cos(x, c)`.

### 2.3 Identity EPE equals cosine (E01)

Expand the squared distance between two unit vectors:

```
||x − c||² = x·x − 2 x·c + c·c = 1 − 2 x·c + 1 = 2 (1 − x·c) = 2 × cosine distance
```

Toy check: `||x − c1||² = (0.6−0.8)² + (0.8−0.6)² + 0² = 0.04 + 0.04 = 0.08 = 2 × 0.04`. ✓

So if your "predictor" does nothing (it predicts `p = c`), the prediction error is *exactly*
twice the cosine distance. It ranks candidates in exactly the same order, so it has the same
AUROC and makes the same best-of-N pick. This is why E01 says identity EPE is a **control,
not a competing method**. A learned predictor can only help by *changing the ranking*.

---

## 3. EPE: the trained predictive error, exactly as implemented

### 3.1 The idea in one breath

A fixed compressor probably distorts embeddings in a *systematic* way. For example, it might
always drop greetings, always shift toward a "summary-ish" style, and so on. If we learn that
systematic distortion, we can "undo" it. Whatever error is left over should then be the
*unusual* information loss, which might be the harmful kind. That leftover error is
**EPE**.

### 3.2 The predictor ([model.py](../jeval_v2/model.py))

```
       c (768, unit)
        │
        ├──────────────────────────────┐   (skip / residual path)
        ▼                              │
   Linear 768→1536                     │
        ▼                              │
      GELU                             │
        ▼                              │
   Linear 1536→768                     │
        ▼                              ▼
   MLP(c)  ──────────────(+)──────►  p = c + MLP(c)   (768, NOT unit)
                                       │
                                  normalize
                                       ▼
                                  p̂ = p / ||p||
                                       │
            EPE = ||x − p̂||²  =  2 (1 − x·p̂)
```

The last equality holds because `x` and `p̂` are both unit vectors (same algebra as 2.3).
**So EPE is also a cosine distance**: the distance from the original to a *moved* version of
the compression, rather than to the compression itself. If the MLP outputs zero, `p̂ = c` and
EPE = 2 × cosine.

### 3.3 Worked toy

Pretend the predictor learned "this compressor always tilts embeddings by (+0.1, −0.1, 0)",
so it adds `(−0.1, +0.1, 0)` to undo it:

```
c1 = (0.8, 0.6, 0.0)
p  = c1 + (−0.1, +0.1, 0) = (0.7, 0.7, 0.0)
p̂  = (0.7071, 0.7071, 0.0)
x·p̂ = 0.6·0.7071 + 0.8·0.7071 = 0.98995
EPE = 2 (1 − 0.98995) = 0.0201          vs identity value 2 × 0.04 = 0.08
```

The predictor reconstructs `x` four times better than doing nothing. Whether that changes
*which candidate wins* is a different question. If the same shift helps every candidate of a
segment equally, the ranking barely moves. E11 found exactly this.

### 3.4 Why the residual path? (E02)

The first Jeval predictor was a bottleneck 768→512→768 with no skip connection. A 512-wide
bottleneck **cannot represent the identity map** on 768-d inputs. So even a "do nothing"
compressor would produce nonzero EPE, and EPE would differ from cosine for a meaningless
reason. E02 reports a user simulation with EPE/cosine correlation of about 0.88 for the
bottleneck and about 0.999 with a residual correction. The fix is `C + MLP(C)`: if the MLP
weights are zero, the output is exactly `C`, whatever the hidden width.
[tests/test_core.py](../jeval_v2/tests/test_core.py) checks this even with hidden width 2.

### 3.5 The training objective

The training loop ([experiment.py](../jeval_v2/experiment.py) lines 152–161) minimizes

```
loss = mean over batch rows b and dimensions d of ( p̂_bd − x_bd )²
     = (1/768) × mean_b ||p̂_b − x_b||²
     = (1/768) × mean_b EPE_b
```

So the training loss is EPE divided by 768. No harm labels are used; the training signal is
only "predict the original's embedding from the compression's". The log's "validation MSE
0.000095" is in these per-element units. Multiply by 768 to get EPE units:
0.000095 × 768 = 0.0730, which is exactly the fold-0 number the log compares to the linear
gate's 0.0713.

---

## 4. Controls

| Control | What it is | Why it exists |
|---|---|---|
| **identity** | predictor `p = c`; EPE_id = 2 × cosine distance | Shows any EPE "gain" is not just rescaled cosine (E01) |
| **intercept-only** | `p = unit(c + s)` with one constant shift vector `s` for all pairs | A shift that is the same for every candidate barely reorders them; any useful transform must beat this (E05) |
| **matrix** | `p = unit(c + [c, 1] W)`, ridge regression | The simplest *non-constant* transform |
| **length** | `compression_removed_fraction = max(0, 1 − words_c / words_x)` | Shorter compressions lose more, trivially; a score must beat "just count words" |
| **random / first** arms | pick a random candidate / the lowest index | Is any score better than no score? |
| **original** arm | uncompressed memory | The reader's ceiling |
| **length band** | only candidates within ±25% of budget compete | So no score wins just by preferring longer text |

---

## 5. Ridge regression and the linear diagnostic gate (E05)

### 5.1 Ridge regression in plain words

Ordinary least squares finds `W` minimizing `||Y − D W||²`. **Ridge** adds a penalty
`λ ||W||²` that pulls coefficients toward zero. With 768×768 ≈ 590k coefficients and only a few
thousand training rows, unpenalized least squares would memorize noise. The closed-form solution:

```
W = (Dᵀ D + λ I)⁻¹ Dᵀ Y
```

### 5.2 What `diagnose.py` fits

- Design `D = [c, 1]` (n × 769: the compressed embedding plus a column of ones for the intercept).
- Target `Y = x − c` (n × 768: the *residual* the compressor introduced, matching the MLP's skip structure).
- **Group weights**: row `i` from group `g` with `n_g` rows gets weight `w_i = 1/√n_g`. In the
  normal equations the weights appear squared (`1/n_g`), so every group (conversation)
  contributes the same total weight, however many rows it has.
- **Penalty**: `λ` on all 768 slope rows, but **0 on the intercept row** (line 20: "do not
  penalize a constant compressor shift").

```
W = (Dᵀ Ω D + Λ)⁻¹ Dᵀ Ω (X − C)        Ω = diag(1/n_g),  Λ = diag(λ,…,λ, 0)
shapes:  D: n×769,  W: 769×768,  prediction: unit(c + [c,1] W)
```

Toy weighting: group A has 1 row and group B has 3 rows. Squared weights are A: 1, and B: 1/3
each, so 1/3 × 3 = 1. Both groups total 1.

**A consequence worth knowing:** after weighting, the "data size" in `DᵀΩD` is the number of
groups (6 training conversations per fold), not the number of rows. So ridge 0.01 is a strong
penalty relative to only 6 units of data. This helps explain the E11 sweep: ridge 1 collapses
the matrix to the intercept, and ridge 0.0001 lets it overfit.

### 5.3 The three predictions and the deciding statistic

```
identity :  unit(c)              = c
intercept:  unit(c + s)          s = mean over train groups of (mean of x − c in that group)
matrix   :  unit(c + [c,1] W)
error    :  Σ_d (x − pred)²     per held-out row
```

The **deciding statistic** is `intercept error − matrix error`, averaged per held-out group,
with a group bootstrap interval. Not `identity − matrix`! The research log records why: the
first version of the gate used identity-to-matrix, which rewards any constant shift. In the
E05 synthetic check (one seeded 800-row construction with a constant shift):

| | squared error |
|---|---|
| identity | 0.053397 |
| intercept | 0.000948 |
| matrix | 0.000906 |
| intercept − matrix | ~0.000042, CI [0.0000093, 0.0000766] |
| identity − matrix | ~0.05249 |

Identity-to-matrix shows a huge "gain" of 0.052, but almost all of it is the constant shift.
The matrix adds only 0.000042, and the log says even that comes from normalization making a
constant shift slightly nonlinear. The lesson: **report the size of the incremental effect, not
just whether the CI excludes zero.** The identity-input control (`compressed = original`) gave
essentially zero improvement.

---

## 6. Heteroscedastic NLL, and why it was rejected (E04)

"Heteroscedastic" means the noise level varies from example to example. The idea was to have
the predictor output a mean `μ` *and* a variance `σ²` per example, and score with the Gaussian
negative log-likelihood:

```
NLL = Σ_d [ (x_d − μ_d)² / (2σ_d²) + ½ log σ_d² ]
```

The problem is that the model can explain away big errors by predicting a big `σ²`. Illustration
(numbers made up, not from the log): a harmful pair with residual² 0.25 and predicted σ² 0.25
has normalized residual 0.25/0.25 = 1. A benign pair with residual² 0.01 and σ² 0.01 also has
normalized residual 1. The very signal you wanted, "this one lost more", gets *normalized away*.
E04 (user simulation): plain residual AUROC 1.000 versus NLL 0.598. It was never implemented in
v2.

---

## 7. Best-of-N selection

Per segment, with N = 8 candidates:

1. Budget `B = ratio × words(original)`. With ratio 0.5 and a 100-word segment, B = 50.
2. **Band**: keep candidates with `0.75 B ≤ words ≤ 1.25 B`, i.e. [37.5, 62.5].
   If none qualify, use the whole pool and count it as a "fallback".
3. Each arm picks one:
   - `first`: the lowest candidate index in the band
   - `random`: `random.Random(0).choice(band)`
   - `cosine`: argmin of `1 − cos(x, c)`
   - `epe`: argmin of `||x − p̂||²`
4. Concatenate each arm's picks for a conversation, in order, separated by blank lines. That
   string is the conversation's "memory".

Toy band (verified with the repo's `eligible` logic): candidate lengths 30, 41, 50, 62, 70 and
budget 50 → in band: 41, 50, 62; fallback = False.

A side note: since all 8 candidates are i.i.d. samples, `first` is effectively another random
pick. That is why first (0.3369) ≈ random (0.3363).

---

## 8. The LoCoMo dataset

### 8.1 Structure

`locomo10.json` is a JSON **list of 10 samples** (conversations). Each looks like:

```
{
  "sample_id": "conv-…",
  "conversation": {
      "speaker_a": "...", "speaker_b": "...",
      "session_1_date_time": "1:56 pm on 8 May, 2023",
      "session_1": [
          {"speaker": "Caroline", "dia_id": "D1:1", "text": "...",
           "blip_caption": "a photo of ..."   ← only on image turns
          }, ...
      ],
      "session_2_date_time": "...", "session_2": [...], ...
  },
  "qa": [
      {"question": "...", "answer": "...", "evidence": ["D1:3"], "category": 2},
      ...
      {"question": "...", "adversarial_answer": "...", "category": 5}   ← no "answer"
  ],
  ... (the release also has summaries/observations, unused here)
}
```

(Field names come from what the code reads: `sample_id`, `conversation`, `session_N`,
`session_N_date_time`, `speaker`, `dia_id`, `text`, `blip_caption`, `qa`, `question`,
`answer`, `category`, `evidence`. The local smoke file `~/jlens-local/smoke/locomo_smoke.json`
has the same shape.)

- **Conversation**: two speakers chatting over many sessions (days or weeks apart).
- **Session**: one sitting with a date-time stamp.
- **Turn**: one utterance; `dia_id = "D<session>:<turn>"`, e.g. `D3:11` is session 3, turn 11.
- **Evidence**: the `dia_id`s of the turns that support a question's answer.

### 8.2 QA categories

The repo uses the numbers but never names them. The mapping commonly used for `locomo10.json`
is 1 = multi-hop, 2 = temporal, 3 = open-domain / commonsense, 4 = single-hop, 5 = adversarial.
Treat that as background; the repo does not check it. What the repo *does* rely on:

- **Category 5** questions are unanswerable traps with no `answer` field (`SKIP_CATEGORY = 5`, "adversarial questions have no gold answer"). They are skipped, which leaves **1540 questions** in E11.
- **Category 1** gold answers are often comma-separated lists, so they get list-aware F1.
- **Category 3** gold answers often carry a `;`-separated explanation; only the part before `;` is scored.

### 8.3 Segmentation

`segment_sample` walks sessions in numeric order and cuts each session into windows of 6
turns. A window never crosses a session boundary, so the last window of a session can be
shorter. Each segment's text looks like:

```
[Session 3, 1:14 pm on 25 May, 2023]
Caroline: ...
Melanie: ... [shared image: a photo of a dog on a beach]
...
```

E11 got 1095 segments. The longest is 379 words / 479 encoder tokens, and 0 exceed bge's
512-token limit (which matters because `embed` refuses to silently truncate).

### 8.4 Folds by conversation

LoCoMo has only 10 conversations, and questions within one conversation are correlated, so the
**conversation** is the unit of independence. `fold_splits` sorts the conversation IDs and uses
index `i mod 5`:

```
fold k:  test       = convs with i%5 == k          (2 convs)
         validation = convs with i%5 == (k+1)%5    (2 convs)
         train      = the other 6
```

With the ten conversation IDs sorted as strings and called g0..g9:

```
fold 0: test {g0, g5}  val {g1, g6}  train rest
fold 1: test {g1, g6}  val {g2, g7}
fold 2: test {g2, g7}  val {g3, g8}
fold 3: test {g3, g8}  val {g4, g9}
fold 4: test {g4, g9}  val {g0, g5}
```

Every conversation is in a test fold exactly once, scored by a predictor that never trained on
it. This is called **cross-fitting**.

---

## 9. Token F1 scoring

### 9.1 Normalization ([locomo.py](../jeval_v2/locomo.py) 128–130)

lowercase → delete all ASCII punctuation → split on whitespace → drop `a`, `an`, `the`.

`"The Eiffel Tower, in Paris!"` → `"eiffel tower in paris"`

### 9.2 F1

```
overlap   = size of the multiset intersection of predicted and gold tokens
precision = overlap / #pred tokens,   recall = overlap / #gold tokens
F1        = 2PR / (P + R)             (0 if either side is empty or the overlap is 0)
```

Toy: prediction "in Paris, France", gold "Paris" → pred tokens [in, paris, france], gold
[paris], overlap 1, P = 1/3, R = 1, F1 = 0.5.

Token F1 is a noisy proxy. Prediction "May 7th, 2023" against gold "7 May 2023" gives tokens
[may, 7th, 2023] vs [7, may, 2023], overlap 2, F1 = **0.667** for a perfectly correct answer.
There is no stemming either (the docstring says so), so "hiking" ≠ "hike".

### 9.3 Category conventions

- **Category 1**: split the prediction on commas, split the gold on commas. For each gold part,
  take the best F1 against any prediction part, then average over gold parts.
  Toy: prediction "hiking, painting", gold "painting, hiking, pottery" → painting 1, hiking 1,
  pottery 0 → **0.667**.
- **Category 3**: gold = text before the first `;`. Gold "Likely yes; because she loves the
  outdoors", prediction "likely yes" → **1.0**.
- **Categories 2 and 4**: plain F1.

All the toy values above were computed by running the repo's own `normalize`/`f1`/`score_answer`.

---

## 10. Paired bootstrap intervals over conversations

All arms answer the **same** 1540 questions, so we compare them *paired*: per question,
`diff_q = F1_epe(q) − F1_cosine(q)`. Since questions within a conversation are correlated,
we resample **conversations**, not questions:

```
repeat 1000 times:
    draw 10 conversations with replacement, e.g. [c3, c3, c7, c0, ...]
    estimate = (sum of diff_q over the drawn convs' questions) / (number of those questions)
95% interval = 2.5th and 97.5th percentiles of the 1000 estimates
```

Toy (made-up diffs): conv A has questions with diffs [+0.5, 0], B has [−0.2], C has [0, 0, +0.1].
Point estimate = 0.4 / 6 = 0.0667. The draw [A, A, C] gives (0.5 + 0.5 + 0.1)/(2 + 2 + 3) = 1.1/7 = 0.157.
The draw [B, C, C] gives (−0.2 + 0.1 + 0.1)/(1 + 3 + 3) = 0. With 10 groups the interval is wide,
and that is the honest answer.

The same `draws` matrix is reused for every comparison, so all the comparisons see the same
resamples.

### AUROC / AUPRC (used by `evaluate`/`aggregate`, *not* in E11, which has no harm labels)

- **AUROC**: the probability that a random harmful example scores higher than a random benign one.
- **AUPRC / average precision**: the average precision at each harmful example's rank. It is more sensitive when harmful examples are rare.

Toy: labels [0, 0, 1, 0, 1], scores [0.1, 0.4, 0.35, 0.2, 0.8]. Positives 0.35 and 0.8 against
negatives 0.1, 0.4, 0.2: 5 of 6 pairs are ordered correctly → AUROC 0.833. Ranked by score: 0.8 (hit,
P = 1), 0.4 (miss), 0.35 (hit, P = 2/3) → AP = ½(1) + ½(2/3) = 0.833. (Verified with sklearn.)

---

## 11. The experiments, E00 to E11

| ID | Kind | One line |
|---|---|---|
| E00 | **Pending** | Show the answer model an EPE vs cosine *risk percentile*; compare answers blind |
| E01 | Algebra | Identity EPE = 2 × cosine distance → a control, not a method |
| E02 | User simulation | A bottleneck predictor manufactures fake divergence; use `C + MLP(C)` |
| E03 | User simulation | A *systematic* transform + harmful loss: EPE AUROC 1.000 vs cosine 0.805 |
| E04 | User simulation, rejected | Heteroscedastic NLL suppresses the signal (0.598 vs 1.000) |
| E05 | Local synthetic | The gate must be intercept-to-matrix, not identity-to-matrix |
| E06 | **Pending** | Harm-label detection on MSC → LongMemEval |
| E07 | **Pending** | Hired → fired state reversals |
| E08 | **Pending** | Surprisal fallback at equal verifier cost |
| E09 | Implemented | Benchmark manifest adapter |
| E10 | Local checks | Syntax / synthetic controls pass |
| E11 | **Real data** | LoCoMo best-of-8: EPE vs cosine selection → no detectable difference |

### E00: the original headline (pending)

**Plan:** for each LoCoMo question, build two prompts with *identical* memory and question. The
only difference is a line `Compression risk percentile: XX.X / 100`, computed from cosine in one
and from EPE in the other. A/B order is randomized, the key is hidden, and a human judges
correctness, evidence support and abstention before unblinding.
**Status:** pending. `locomo_prompt_pairs.py` renders the prompts and review sheet, but no
score-joined rows, LLM answers or judgments exist. The log already warns that if the two
percentiles are nearly identical, a null result is expected. Given E11's 82% identical picks,
that warning looks wise.

### E01: identity EPE is cosine

`||X − C||² = 2(1 − X·C)` for unit vectors (section 2.3). `tests/test_core.py` checks it on
`[[1,0],[0,1]]` vs `[[0.6,0.8],[0,1]]`. The user's simulation reported correlation 1.000. No
dataset result is needed; it is algebra.

### E02: the bottleneck manufactures divergence

User simulation: correlation with cosine of about 0.88 for 768→512→768 and about 0.999 for the
residual design. The fix (`C + MLP(C)`, hidden 1536, the `mean cos(pred, C)` diagnostic) went
into v2. **Takeaway:** divergence from cosine is not evidence of anything by itself.

### E03: a systematic transform can make EPE useful

This is an existence proof in a user simulation: an invertible synthetic transform plus extra
harmful loss gives cosine AUROC 0.805 and EPE AUROC 1.000. With unstructured loss only, both
reach 1.000 with score correlation about 0.998. **Takeaway:** EPE can only win if the compressor's
transform is learnable *and* harm sits on top of it. Real data must test that.

### E04: heteroscedastic NLL rejected

Section 6. Residual AUROC 1.000 vs NLL 0.598 (user simulation). Not implemented.

### E05: the linear diagnostic gate

Section 5. On real data it was later run inside E11 (see below).

### E06, E07, E08: pending designs

- **E06**: train EPE on MSC (Multi-Session Chat) pairs, evaluate harm detection on LongMemEval-S
  with AUPRC/AUROC, recall at fixed rejection, seeds 0–2. Nothing exists yet.
- **E07**: matched hired→fired cases. The key insight is that **harm is relative to
  (source, compression, question)**. "When was Maya hired?" survives a compression that loses
  "Maya was fired". A question-blind score has a ceiling.
- **E08**: surprisal of omitted text as a triage signal, compared at equal verifier-call budgets.

### E09: benchmark manifest adapter

[benchmarks/prepare.py](../jeval_v2/benchmarks/prepare.py) turns official LongMemEval or LoCoMo
JSON into one question per line, with evidence IDs and the conversation as `group_id`. It
creates no labels. Note that it reads `qa["answer"]` directly, which would raise a `KeyError` on
LoCoMo category 5 rows that lack `answer`. The README acknowledges this, and the E11 pipeline
doesn't use this adapter.

### E10: reproducibility checks

`compileall`, `bash -n`, `git diff --check`, and the synthetic gate and aggregation checks pass
locally. The torch/pytest suite was unavailable locally at that time. This is implementation
verification, not a result.

### E11: LoCoMo best-of-N, cosine vs EPE (the one real run)

**Setup recap:** 1095 segments, 8 candidates each (8760 in total, none empty), ratio 0.5,
5-fold cross-fitted predictor, 4 selection arms + original, the same Qwen as reader, token F1,
and a conversation bootstrap. Jobs: compress 11071799 (16 min), folds 11071800 (array 0–4,
1.5–3 min each), QA 11071801 (6.5 min). The first launch (11071627) died on an optional
`torchcodec` import that needed CUDA 13; the package was removed and nothing else changed.

**Headline results:**

| Arm | Mean F1 | Words kept |
|---|---|---|
| original | 0.3781 | 1.000 |
| EPE | 0.3416 | 0.492 |
| cosine | 0.3384 | 0.497 |
| first | 0.3369 | 0.464 |
| random | 0.3363 | 0.469 |

| Comparison | Diff | 95% interval |
|---|---|---|
| EPE − cosine | +0.0031 | [−0.0083, +0.0119] |
| EPE − random | +0.0052 | [−0.0080, +0.0153] |
| cosine − random | +0.0021 | [−0.0109, +0.0163] |
| EPE − first | +0.0046 | [−0.0094, +0.0178] |

Per category (1/2/3/4): original 0.286/0.149/0.151/0.522; EPE 0.287/0.168/0.138/0.450;
cosine 0.279/0.154/0.125/0.453. These are post hoc, with no intervals, so do not read them as findings.

**In plain language:** compression costs about 3.7 F1 points (0.3781 → 0.3416 for EPE,
→ 0.3384 for cosine). Picking the "best" of 8 candidates, by either score, recovers almost
none of that. All four compressed arms sit within 0.6 points of each other. EPE is ahead by 0.3
points, which is noise-sized.

**Why so similar? The predictor diagnostics:**

- The predictor output's cosine to its input is 0.9858–0.9896 per fold. That is a turn of about
  8–10° (arccos 0.9858 = 9.7°, arccos 0.9896 = 8.3°). It is not a no-op.
- Pooled over held-out candidates: mean cosine distance 0.0414 → identity value 2 × 0.0414 ≈ 0.0827;
  mean EPE 0.0734. EPE is **11% below identity** (0.0093/0.0827), and below identity for 67.4%
  of candidates. So the predictor reconstructs, modestly.
- But Pearson(cosine, EPE) = 0.952, and the **within-segment rank correlation is 0.891**. Inside a
  segment, the two scores almost agree on the ordering.
- The two rules choose the same candidate in 82.4% of segments (902 of 1095; they differ in 193).
  149 segments (13.6%) used the whole-pool fallback.

**Training and the gate (predictor_report.py, validation only):**

- Best epoch is 1–2 in every fold, and validation MSE then rises (early stopping saved the best).
  The best validation MSE is 9–15% below identity. Patience 5 explains "7 epochs run" (best at
  epoch 2, plus 5 stale epochs) and "6" in fold 1 (best at 1, plus 5).
- Gate at ridge 0.01, fold 0: identity 0.0818, intercept 0.0754, matrix 0.0713. So the intercept
  removes 7.8% of the identity error, the matrix 12.8%, and **about 61% of the gain is a constant
  shift**. Intercept-to-matrix is positive in all five folds (+0.0030 to +0.0046), but it is only
  about 5% of the intercept error.
- At ridge 0.001 and 0.0001, the matrix *loses* to the intercept (it overfits). The sweep 0.01 → 1
  decreases monotonically to about 0.0003 (the matrix collapses to the intercept). The peak is
  somewhere in [0.001, 0.03].
- **The MLP is no better than the ridge-0.01 linear map** (fold 0: 0.0730 vs 0.0713; the linear map
  is lower or equal in all folds). With about 650 distinct targets per fold, the MLP is
  over-parameterized.
- The per-fold bootstrap intervals are over only 2 validation conversations, so they are
  meaninglessly narrow. The consistent sign across 5 folds is the real evidence.

**Where the rules disagree (selection_diff.py, post hoc):**

- The disagreements are near-ties. The gap between cosine's top two candidates is 0.0018 on
  differing segments vs 0.0064 on agreeing ones. EPE's pick is cosine's #2 in 129 of 193 cases,
  and #2 or #3 in 171.
- EPE's picks are slightly shorter (80.8 vs 84.4 words) and keep slightly fewer distinct words
  (51.7% vs 53.8%) and capitalised words (58.2% vs 60.5%). Numbers kept are equal (92.9%).
- On questions whose evidence lies in a differing segment (422): EPE − cosine = **−0.0057**
  [−0.0231, +0.0099]. On the remaining 1118 questions, whose evidence text is *identical in both
  arms*: +0.0065. So the overall +0.0031 comes from places where the arms show the **same**
  evidence, which means **reader noise** (answers shift when unrelated memory text changes)
  is as big as the selection effect. 203 of those 1118 questions changed score anyway.

**Protocol deviations the log flags:** the predictor was trained on LoCoMo itself
(cross-fitted and label-free, but against the README rule that LoCoMo must not train the
predictor); the compressor equals the reader; token F1 is noisy; one seed; no harm labels, so
no AUROC/AUPRC.

**Takeaway, and the bridge to the rest of the project:** a predictor that maps "compressed
embedding → original embedding" mostly learns a global shift. A global shift cannot reorder
candidates of the same segment. And neither cosine nor EPE asks *what in this text matters for a
future question*. That pointed the project at looking inside models: what does the model
represent as important (J-lens, [chapter 1](01_the_jacobian_lens.md)), does wording change what
the compressor keeps (E13), and does the compressor's residual stream know which turns are
needed (E14, AUC 0.871 vs 0.470 for what it actually keeps; [chapter 4](04_E12_to_E14.md)).

---

## 12. Code walkthrough, line by line

Line numbers match the files at the commit this chapter was written against.

### 12.1 [model.py](../jeval_v2/model.py): the predictor and the two scores

```python
1  """Prediction residual and the identity-predictor cosine control."""
2  import torch
3  from torch import nn
4  from torch.nn import functional as F
```

- 1: The docstring.
- 2–4: PyTorch, `nn` (layers), and `F` (functional ops like `normalize`).

```python
7  class Predictor(nn.Module):
8      def __init__(self, dim: int, hidden: int = 1536):
9          super().__init__()
10         self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
11
12     def forward(self, compressed):
13         return compressed + self.net(compressed)
```

- 7: A PyTorch module.
- 8: `dim` = embedding size (768 for bge-base); `hidden` = 1536 = 2 × 768 by default.
- 9: Required parent init.
- 10: A 2-layer MLP. Shapes: `(B,768) → Linear → (B,1536) → GELU → (B,1536) → Linear → (B,768)`.
  Parameters: 768·1536 + 1536 + 1536·768 + 768 = 2,361,600 (about 2.4M, for about 650 distinct
  targets per fold, which is why it overfits by epoch 2).
- 12–13: **The residual path**: the output is the input plus a correction. Not normalized here.

```python
16 def scores(original, compressed, predictor):
17     original = F.normalize(original, dim=-1)
18     compressed = F.normalize(compressed, dim=-1)
19     cosine = 1 - (original * compressed).sum(dim=-1)
20     predicted = F.normalize(predictor(compressed), dim=-1)
21     residual = ((original - predicted) ** 2).sum(dim=-1)
22     return cosine, residual
```

- 17–18: Make both inputs unit length (they already are from `embed`, so this is a safety net).
- 19: Cosine distance: element-wise product summed over the last dim = dot product. Shape `(B,)`.
- 20: Predict, then normalize: `p̂`.
- 21: **EPE** = squared Euclidean distance `||x − p̂||²` = `2(1 − x·p̂)`. Shape `(B,)`.
- 22: Returns both. Passing `torch.nn.Identity()` as the predictor makes `residual == 2*cosine`
  (the E01 test).

### 12.2 [data.py](../jeval_v2/data.py): the strict pair contract

```python
5  REQUIRED = {"id", "group_id", "original", "compressed", "split"}
6  SPLITS = {"train", "validation", "test"}
```

- 5–6: Every row needs these five string fields, and the split must be one of three.

```python
9  def read_pairs(path: str):
10     rows = []
11     ids = set()
12     groups = {}
13     with Path(path).open(encoding="utf-8") as handle:
14         for line_number, line in enumerate(handle, 1):
15             if not line.strip():
16                 continue
17             item = json.loads(line)
18             missing = REQUIRED - item.keys()
19             if missing:
20                 raise ValueError(...)
21             if item["split"] not in SPLITS:
22                 raise ValueError(...)
23             if not all(isinstance(item[k], str) and item[k].strip() for k in REQUIRED):
24                 raise ValueError(...)
25             if item["id"] in ids:
26                 raise ValueError(...)
27             ids.add(item["id"])
28             group = item["group_id"]
29             if group in groups and groups[group] != item["split"]:
30                 raise ValueError(f"group {group} crosses train/validation/test boundary")
31             groups[group] = item["split"]
32             if "harm" in item and item["harm"] not in (0, 1):
33                 raise ValueError(...)
34             rows.append(item)
35     if not rows:
36         raise ValueError("empty pair file")
37     return rows
```

- 10–12: Accumulators: the rows, the IDs seen so far, and group → split.
- 14: `enumerate(..., 1)` gives 1-based line numbers for error messages.
- 15–16: Skip blank lines.
- 18: Set difference: which required keys are absent.
- 23: Every required field must be a *nonempty string* (so `group_id` must be `"conv-26"`, not an int).
- 25–27: IDs must be unique.
- 28–31: **Leakage guard**: a conversation can't appear in two splits.
- 32–33: `harm` is optional, but if present it must be 0 or 1. In E11 no row has `harm`.

### 12.3 [diagnose.py](../jeval_v2/diagnose.py): the linear gate

```python
5  def unit(x):
6      return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
```

- 6: Row-wise normalize. The `1e-12` floor avoids division by zero. `keepdims` keeps shape
  `(n,1)` so it broadcasts against `(n,768)`.

```python
9  def fit_residual_map(compressed, original, groups, ridge=1e-3):
10     """Fit x-c from c with equal total weight per training group."""
11     if ridge <= 0:
12         raise ValueError("ridge must be positive")
13     compressed, original = unit(compressed), unit(original)
14     _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
15     weights = 1 / np.sqrt(counts[inverse])
16     design = np.column_stack((compressed, np.ones(len(compressed))))
17     weighted = design * weights[:, None]
18     target = (original - compressed) * weights[:, None]
19     penalty = np.eye(design.shape[1]) * ridge
20     penalty[-1, -1] = 0  # do not penalize a constant compressor shift
21     return np.linalg.solve(weighted.T @ weighted + penalty, weighted.T @ target)
```

- 14: `np.unique` returns the unique group names, `inverse` (each row's group index) and
  `counts` (rows per group).
- 15: `counts[inverse]` is each row's group size → weight `1/√n_g`.
- 16: Design `D = [c, 1]`, shape `(n, 769)`.
- 17–18: Multiply rows by `w`; the target is the residual `x − c`, also weighted. Squaring
  happens inside `weighted.T @ weighted`, giving `1/n_g` per row (section 5.2).
- 19–20: Ridge matrix `λI` (769×769), with no penalty on the intercept (last row/col).
- 21: Solve `(DᵀΩD + Λ) W = DᵀΩY` → `W` of shape `(769, 768)`. `solve` is more stable than inverting.

```python
24 def diagnose_arrays(original, compressed, splits, groups, ridge=1e-3,
25                     split="validation", bootstrap=1000, seed=0):
26     train = splits == "train"
27     held = splits == split
28     if not train.any() or not held.any(): raise ...
30     if set(groups[train]) & set(groups[held]):
31         raise ValueError("training and held-out groups overlap")
32     if bootstrap < 1: raise ...
34     x, c = unit(original), unit(compressed)
35     coef = fit_residual_map(c[train], x[train], groups[train], ridge)
36     design = np.column_stack((c[held], np.ones(held.sum())))
37     train_names = np.unique(groups[train])
38     shift = np.mean([np.mean((x[train] - c[train])[groups[train] == name], axis=0)
39                      for name in train_names], axis=0)
40     predictions = {"identity": c[held], "intercept": unit(c[held] + shift),
41                    "matrix": unit(c[held] + design @ coef)}
42     errors = {name: np.sum((x[held] - pred) ** 2, axis=1)
43               for name, pred in predictions.items()}
44     delta = errors["intercept"] - errors["matrix"]
45     identity_delta = errors["identity"] - errors["matrix"]
```

- 26–27: Boolean masks for the training rows and the held-out rows.
- 30–31: Leakage guard again.
- 35: Fit on train only.
- 36: Held-out design `[c, 1]`.
- 38–39: **The intercept baseline**: the mean residual per training group, then the mean of those
  group means. Each group gets equal weight, consistent with the matrix fit. Shape `(768,)`.
- 40–41: Three predictions, all normalized (identity is already unit).
- 42–43: Per-row squared error summed over the 768 dims, so it is in "EPE units".
- 44: **The deciding per-row statistic**: positive means the matrix beats the intercept.

```python
46     names, inverse = np.unique(groups[held], return_inverse=True)
47     group_delta = np.array([delta[inverse == i].mean() for i in range(len(names))])
48     rng = np.random.default_rng(seed)
49     draws = rng.integers(0, len(names), size=(bootstrap, len(names)))
50     interval = np.quantile(group_delta[draws].mean(axis=1), [0.025, 0.975])
```

- 47: One number per held-out group: that group's mean delta.
- 49–50: Resample groups with replacement 1000 times, average the group means, and take the
  2.5/97.5% quantiles. **With 2 validation groups** there are only 3 possible distinct averages
  (AA, AB or BA, BB), which is why E11 warns that these intervals are not real uncertainty.

Lines 51–62 return a dict: counts, the ridge, the mean cosine between the matrix prediction and
`c`, the three mean errors, and three group-averaged reductions (identity → intercept,
identity → matrix, intercept → matrix) plus the interval.

### 12.4 [experiment.py](../jeval_v2/experiment.py): embed / diagnose / train / evaluate

**Imports (1–17).** `argparse` handles the CLI, `json` handles I/O, and `random`/`numpy`/`torch`
are seeded. `hashlib` gives SHA-256 provenance. sklearn supplies `average_precision_score`/
`roc_auc_score` (AUPRC/AUROC), `LogisticRegression`, `make_pipeline` and `StandardScaler` for the
supervised baseline. Then the repo's `read_pairs`, `diagnose_arrays`, `Predictor` and `scores`.

```python
20 def encoder_and_lengths(args):
21     from sentence_transformers import SentenceTransformer
22     rows = read_pairs(args.pairs)
23     model = SentenceTransformer(args.encoder, revision=args.encoder_revision, device=args.device)
24     max_tokens = model.max_seq_length
25     lengths = []
26     for row in rows:
27         lengths.append([len(model.tokenizer.encode(row[field], add_special_tokens=True))
28                         for field in ("original", "compressed")])
29     lengths = np.asarray(lengths)
30     return rows, model, max_tokens, lengths
```

- 21: A lazy import, so CPU-only subcommands don't need sentence-transformers.
- 23: The **pinned revision**: the exact model commit (E11: `a5beb1e…`).
- 24: 512 for bge-base.
- 27: Token count *including* `[CLS]`/`[SEP]`, per original and per compressed text. Shape `(n, 2)`.

Lines 33–40, `inspect_lengths`, print how many originals/compressions exceed the limit and the
50/95/100th percentile lengths. Run it before choosing an encoder.

```python
43 def embed(args):
44     rows, model, max_tokens, lengths = encoder_and_lengths(args)
45     if np.any(lengths > max_tokens):
46         i, field = np.argwhere(lengths > max_tokens)[0]
47         raise ValueError(...)
48     originals = model.encode([r["original"] for r in rows], batch_size=args.batch_size,
49                              convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=True)
50     compressed = model.encode([r["compressed"] for r in rows], ...normalize_embeddings=True...)
```

- 45–47: **Refuse silent truncation.** If any text is too long, stop and name the first offender.
- 48–50: Embed all originals and all compressions; unit-normalized, shape `(n, 768)` each.
  Each original is embedded 8 times (once per candidate row). That is wasteful but harmless.

```python
54     np.savez_compressed(dest, original=originals, compressed=compressed,
55                         ids=..., groups=..., splits=...,
58                         harm=np.array([r.get("harm", -1) for r in rows], dtype=np.int8),
59                         compression_ratio=np.array([len(r["compressed"].split()) / len(r["original"].split())
60                                                     for r in rows], dtype=np.float32))
61     dest.with_suffix(".metadata.json").write_text(json.dumps({... "pair_sha256": ..., ...}))
```

- 58: Missing harm → `-1` ("unknown"). In E11 every row is −1.
- 59–60: The word ratio (compressed/original), used by the length control.
- 61: A **provenance sidecar**: encoder, revision, pair file hash, max length, count.

Lines 67–71, `provenance`, load that sidecar or refuse to continue.

```python
74 def grouped_metrics(labels, groups, values, bootstrap=1000, seed=0):
77     known = labels >= 0
78     labels, groups = labels[known], groups[known]
79     if len(np.unique(labels)) != 2:
80         return None
```

- 77–80: Use only labelled rows; if there aren't both classes, there are no metrics (this is what
  happens in E11).

```python
82     unique = np.unique(groups)
83     index = [np.where(groups == group)[0] for group in unique]
85     draws = rng.integers(0, len(unique), size=(bootstrap, len(unique)))
86     resamples = [np.concatenate([index[i] for i in draw]) for draw in draws]
87     resamples = [ids for ids in resamples if len(np.unique(labels[ids])) == 2]
```

- 83: The row indices of each group.
- 85–86: Group bootstrap: each draw concatenates the rows of the resampled groups.
- 87: Drop draws that happen to contain only one class (AUROC would be undefined there).

```python
89     for name, full in values.items():
90         score = full[known]
91         result[name] = {"auprc": ..., "auroc": ...}
93         for metric, fn in (("auprc", ...), ("auroc", ...)):
94             samples = np.array([fn(labels[ids], score[ids]) for ids in resamples])
95             sampled_metrics[name, metric] = samples
96             result[name][f"group_bootstrap_{metric}_95pct"] = np.quantile(samples, [0.025, 0.975]).tolist() ...
98         for fraction in (0.05, 0.10, 0.20):
99             count = max(1, int(np.ceil(len(labels) * fraction)))
100            rank = np.argsort(-score)[:count]
101            result[name][f"harm_recall_at_{int(fraction*100)}pct_rejected"] = float(labels[rank].sum() / labels.sum())
```

- 89–96: For each score (cosine, epe, length, supervised): the point AUPRC/AUROC plus their bootstrap intervals.
- 98–101: **Recall at a fixed rejection budget**: if you flag the top 5/10/20% highest-risk
  pairs, what fraction of all harmful pairs did you catch?

```python
103    if "epe" in values and "cosine" in values:
106            differences = sampled_metrics["epe", metric] - sampled_metrics["cosine", metric]
107            paired[metric] = {"difference": ..., "group_bootstrap_95pct": np.quantile(differences, ...)}
```

- 103–107: **Paired** difference: on the same resample, EPE metric minus cosine metric.

```python
113 def diagnose(args):
114     if args.split == "test" and len(args.ridge) != 1:
115         raise ValueError("ridge sweep is validation-only; pass one preselected ridge for test")
```

- 114–115: **Anti-p-hacking rule**: you can only sweep ridge on validation.
- 116–121: Load the npz and run `diagnose_arrays` for each ridge value.

**Training (124–189):**

```python
126     random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
129     if args.device.startswith("cuda"):
130         torch.cuda.manual_seed_all(args.seed)
131         torch.backends.cudnn.deterministic = True
132         torch.backends.cudnn.benchmark = False
```

- 126–132: Seed everything; ask cuDNN for deterministic kernels.

```python
134         x = torch.from_numpy(data["compressed"].copy()).float()
135         y = torch.from_numpy(data["original"].copy()).float()
```

- 134–135: **Input x = compressed, target y = original.** (Careful: in this function `x` is the
  compressed embedding, the opposite of this chapter's notation.) Shapes `(n, 768)`.

```python
138     train_ids = np.where(splits == "train")[0]
139     valid_ids = np.where(splits == "validation")[0]
142     selection = args.selection
143     if selection == "auprc" and ...: raise ...
146     model = Predictor(x.shape[1], args.hidden).to(device)
147     optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
148     best = float("-inf")
149     stale = 0
```

- 138–139: Row indices of the train and validation conversations (in E11, about 6/10 and 2/10 of 8760).
- 142–143: `mse` (label-free, the headline) or `auprc` (label-tuned ablation; needs labels).
- 147: AdamW with lr 1e-3 and weight decay 0 by default (the research log notes that hardcoded
  weight decay was removed).
- 148–149: The best criterion seen so far, and the epochs since the last improvement.

```python
152     for epoch in range(args.epochs):
153         model.train()
154         order = np.random.permutation(train_ids)
155         for start in range(0, len(order), args.batch_size):
156             indices = order[start:start + args.batch_size]
157             prediction = torch.nn.functional.normalize(model(x[indices].to(device)), dim=-1)
158             loss = torch.nn.functional.mse_loss(prediction, y[indices].to(device))
159             optimizer.zero_grad()
160             loss.backward()
161             optimizer.step()
```

- 152: Up to 30 epochs.
- 154: Shuffle the training rows each epoch.
- 155–156: Minibatches of 128.
- 157: `p̂ = normalize(c + MLP(c))`, shape `(128, 768)`.
- 158: `mse_loss` = mean over all 128 × 768 elements = mean EPE / 768 (section 3.5).
- 159–161: The standard backprop step.

```python
162         model.eval()
163         with torch.no_grad():
165             for start in range(0, len(valid_ids), args.batch_size):
167                 val_predictions.append(torch.nn.functional.normalize(model(x[ids].to(device)), dim=-1).cpu())
168             val_prediction = torch.cat(val_predictions)
169             val_loss = torch.nn.functional.mse_loss(val_prediction, y[valid_ids]).item()
170             residuals = ((val_prediction - y[valid_ids]) ** 2).sum(-1).numpy()
171         labeled = labels[valid_ids] >= 0
172         val_auprc = (... if len(set(labels[valid_ids][labeled])) == 2 else None)
174         criterion = val_auprc if selection == "auprc" else -val_loss
175         print(json.dumps({"epoch": epoch + 1, "validation_mse": val_loss, "validation_auprc": val_auprc}))
```

- 165–169: Predict on the validation conversations; the validation MSE is in the same per-element units.
- 170: Per-row EPE (used only for AUPRC).
- 174: The criterion to *maximize*: −MSE (headline) or AUPRC.
- 175: These `{"epoch": ...}` JSON lines are what `predictor_report.py` later parses from the logs.

```python
176         if criterion > best:
177             best = criterion
178             stale = 0
179             torch.save({"state_dict": ..., "dim": ..., "hidden": ..., "seed": ..., "encoder": ...,
181                         "encoder_revision": ..., "embedding_sha256": ...,
183                         "training": {..., "selection": selection, "best_epoch": epoch + 1}}, output)
186         else:
187             stale += 1
188             if stale >= args.patience:
189                 break
```

- 176–185: **Early stopping with checkpointing.** Only an improving epoch is saved, together with
  provenance (encoder, revision, the hash of the exact npz) and training settings.
- 186–189: Stop after 5 non-improving epochs. In E11 the best epoch is 2, then epochs 3–7 are
  stale, so 7 epochs run, matching the log.

**Evaluation (192–264):**

```python
194     checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
195     if "encoder" not in checkpoint or "embedding_sha256" not in checkpoint:
196         raise ValueError("legacy checkpoint lacks provenance; retrain with this version")
197     if (checkpoint["encoder"] != metadata["encoder"] or ... or
199             checkpoint["embedding_sha256"] != hashlib.sha256(...).hexdigest()):
200         raise ValueError("checkpoint and embeddings provenance mismatch")
```

- 194: `weights_only=True` is a safe load (no arbitrary pickles).
- 195–200: **The checkpoint must belong to these exact embeddings**: same encoder, revision and file hash.

```python
207     selected = np.where(arrays["splits"] == args.split)[0]
212     cos_parts, epe_parts, pred_parts = [], [], []
213     with torch.no_grad():
214         for start in range(0, len(selected), args.batch_size):
216             originals = ...; compressed = ...
218             cosine, epe = scores(originals, compressed, model)
219             predicted = torch.nn.functional.normalize(model(torch.nn.functional.normalize(compressed, dim=-1)), dim=-1)
220             pred_cos = (predicted * torch.nn.functional.normalize(compressed, dim=-1)).sum(-1)
```

- 207: The rows of the test conversations (E11 always uses `--split test`).
- 218: Cosine and EPE per row, from `model.py`.
- 219–220: `cos(p̂, c)`, the "how far did the predictor move" diagnostic (0.9858–0.9896 in E11).
  Small inefficiency: the model's forward pass runs twice per batch (once inside `scores`, once
  here). The results are identical.

```python
225     raw_ratio = arrays["compression_ratio"][selected]
226     ratio = np.maximum(0, 1 - raw_ratio)
227     labels = arrays["harm"][selected]
228     train_mask = (arrays["splits"] == "train") & (arrays["harm"] >= 0)
230     if len(np.unique(arrays["harm"][train_mask])) == 2:
231         features = np.concatenate([arrays["original"], arrays["compressed"],
232                                    arrays["original"] - arrays["compressed"]], axis=1)
233         train_groups, inverse, counts = np.unique(...)
234         weights = 1 / counts[inverse]
235         weights *= len(weights) / weights.sum()
236         baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=args.seed))
237         baseline.fit(features[train_mask], arrays["harm"][train_mask], logisticregression__sample_weight=weights)
238         supervised = baseline.predict_proba(features[selected])[:, 1]
```

- 225–226: **The length control**: the fraction of words removed, clipped at 0 for expansions.
- 228–238: **The supervised baseline** (only when the training data has both harm classes; never in
  E11). Features `[x; c; x − c]` are 2304-d, standardized, then a logistic regression with group
  weights `1/n_g` rescaled to mean 1. The README warns that this uses a different budget and
  can overfit.

```python
241     with output.open("w", encoding="utf-8") as handle:
242         for j, idx in enumerate(selected):
243             record = {"id": ..., "group_id": ..., "split": args.split, "train_seed": ..., "train_selection": ...}
246             record.update(harm=..., cosine=..., epe=..., identity_epe=float(2 * cosine[j]),
247                           compression_removed_fraction=..., compression_word_ratio=...,
249                           prediction_cosine_to_compressed=...)
```

- 241–252: One JSON line per scored candidate: this is `fold-k/scores.jsonl`, the file `select`
  reads. `identity_epe = 2 × cosine` is written out explicitly for comparison.

```python
256     metrics = grouped_metrics(labels, arrays["groups"][selected], values, ...)
258     print(json.dumps({"mean_prediction_cosine_to_compressed": ...,
259                       "mean_absolute_epe_minus_identity": float(np.abs(epe - 2 * cosine).mean()),
260                       "metrics": metrics}, indent=2))
```

- 258–259: The two E11 diagnostics: mean `cos(p̂, c)` and mean |EPE − identity| (0.0129–0.0156 per fold).
  `metrics` is `None` in E11.

**`main` (267–316)** is plain argparse with subcommands `embed`, `inspect-lengths`, `diagnose`,
`train` and `evaluate`. Each subparser registers its flags and `set_defaults(run=fn)`, then
`args.run(args)` dispatches. The defaults that matter: `--epochs 30`, `--patience 5`,
`--batch-size 128`, `--hidden 1536`, `--lr 1e-3`, `--weight-decay 0`, `--selection mse`,
`--ridge 1e-3`; `--encoder`/`--encoder-revision` are required (no silent defaults).

### 12.5 [aggregate.py](../jeval_v2/aggregate.py): pooling training seeds

```python
10 def single(rows, field, path):
11     values = {row.get(field) for row in rows}
12     if len(values) != 1: raise ValueError(f"{path}: rows disagree on {field}")
14     value = values.pop()
15     if value is None: raise ValueError(...)
```

- This helper checks that every row in a file has the same `train_seed` (or the same `train_selection`).

```python
20 def aggregate(paths, cosine_tolerance=1e-6):
21     if len(paths) < 2: raise ...
23     if len({str(Path(path).resolve()) for path in paths}) != len(paths): raise ...
27     for path in paths:
28         rows = [json.loads(line) for line in ...]
31         keyed = {row["id"]: row for row in rows}
34         seed = single(rows, "train_seed", path)
35         selection = single(rows, "train_selection", path)
36         order = sorted(keyed)
37         signature = {key: (keyed[key]["group_id"], keyed[key]["split"], keyed[key]["harm"]) for key in order}
38         cos = np.array([keyed[key]["cosine"] for key in order])
39-46      ... the first file is the reference; others must match its signature and have cosine within 1e-6
47         labels = np.array([keyed[key]["harm"] for key in order])
48         known = labels >= 0
49         if len(set(labels[known])) != 2:
50             raise ValueError("both labeled harm classes are required")
51-56      ... per seed: EPE/cosine AUPRC and AUROC
```

- 21–23: At least two seeds, each in a different file.
- 36–46: **Same held-out set** across seeds (same IDs, groups, splits and labels) and the **same
  embeddings** (cosine doesn't depend on the predictor, so it must match to 1e-6).
- 57–63: The seeds must be distinct and share one selection method.
- 64–71: Per seed, compute EPE − cosine, then mean, sample std (`ddof=1`), min and max over seeds.

**Note:** lines 47–50 require harm labels. E11 score files have `harm = −1` everywhere, so
`aggregate.py` would **raise "both labeled harm classes are required"** on them. E11's pending
follow-up, "predictor seeds 0–2 with the existing aggregator", therefore cannot run as written. A
seed comparison for E11 would need a variant that aggregates F1 or the selection agreement instead.

### 12.6 [locomo.py](../jeval_v2/locomo.py): the CPU heart of E11

```python
12 SKIP_CATEGORY = 5  # adversarial questions have no gold answer
13 ARMS = ("first", "random", "cosine", "epe")
14 COMPARISONS = (("epe", "cosine"), ("epe", "random"), ("cosine", "random"), ("epe", "first"))
```

- 12–14: The constants: category 5 is skipped; there are four selection arms (`original` is added
  separately) and the four predeclared comparisons.

Lines 17–27, `read_jsonl`/`write_jsonl`: one JSON object per line; `ensure_ascii=False` keeps
non-ASCII characters readable. Lines 30–31, `pair_id`: `"<segment_id>#<cand>"`, e.g.
`conv-26:s3:t6#5`.

```python
34 def sessions(sample):
35     conversation = sample["conversation"]
36     numbers = sorted(int(m.group(1)) for key in conversation if (m := re.fullmatch(r"session_(\d+)", key)))
37     for number in numbers:
38         yield number, conversation.get(f"session_{number}_date_time", ""), conversation[f"session_{number}"]
```

- 36: Find keys that are *exactly* `session_<digits>` (`fullmatch` excludes `session_3_date_time`),
  parse the number, and sort **numerically** so that session_10 comes after session_9. The `:=`
  walrus needs Python ≥ 3.8.
- 38: Yield (number, date string or "", list of turns).

```python
41 def render_turn(turn):
42     text = f"{turn['speaker']}: {turn['text']}"
43     if turn.get("blip_caption"):
44         text += f" [shared image: {turn['blip_caption']}]"
45     return text
```

- 42–44: `"Speaker: text"`, plus the image caption if the turn shared a photo.

```python
48 def segment_sample(sample, turns):
49     sample_id = str(sample["sample_id"])
51     for number, date, session in sessions(sample):
52         for start in range(0, len(session), turns):
53             window = session[start:start + turns]
54             text = "\n".join([f"[Session {number}, {date}]"] + [render_turn(t) for t in window])
55             segments.append({"id": f"{sample_id}:s{number}:t{start}", "group_id": sample_id,
56                              "order": len(segments), "dia_ids": [t["dia_id"] for t in window],
57                              "original": text, "words": len(text.split())})
```

- 52–53: Non-overlapping windows of 6 turns *within* a session.
- 54: Header line + turns.
- 55–57: The ID encodes conversation, session and starting turn; `group_id` = the conversation;
  `dia_ids` link back to evidence (used by `selection_diff` and E14). `words` counts the header too.

```python
61 def fold_splits(groups, folds, fold):
63     groups = sorted(set(groups))
64     if folds < 3 or folds > len(groups): raise ...
66     if not 0 <= fold < folds: raise ...
68     return {group: ("test" if i % folds == fold else "validation" if i % folds == (fold + 1) % folds else "train")
69             for i, group in enumerate(groups)}
```

- Section 8.4. At least 3 folds are needed so that train, validation and test are all nonempty.

```python
72 def build_pairs(segments, candidates, folds, fold):
73     split = fold_splits([s["group_id"] for s in segments], folds, fold)
74     by_id = {s["id"]: s for s in segments}
76     for cand in candidates:
77         seg = by_id[cand["segment_id"]]
78         pairs.append({"id": pair_id(...), "group_id": seg["group_id"],
79                       "split": split[seg["group_id"]], "original": seg["original"], "compressed": cand["text"]})
```

- Every candidate becomes one pair row tagged with its conversation's split for this fold. All
  8760 candidates appear in every fold's pairs file; only the split labels differ.

```python
83 def eligible(pool, budget_words, tolerance):
85     low, high = budget_words * (1 - tolerance), budget_words * (1 + tolerance)
86     inside = [c for c in pool if low <= len(c["text"].split()) <= high]
87     return (inside, False) if inside else (pool, True)
```

- The length band; it returns `(pool, fell_back)`.
- Small mismatch: the compressor was told `max(5, round(ratio × words))`, but the band uses the
  unrounded `ratio × words` without the floor of 5. This doesn't matter for real segments.

```python
90 def select(segments, candidates, scores, ratio, tolerance, seed):
91     by_segment = defaultdict(list)
92     for cand in candidates: by_segment[cand["segment_id"]].append(cand)
94     rng = random.Random(seed)
95     chosen = {arm: {} for arm in ARMS}
96     fallbacks = agree = 0
97     for seg in segments:
98         pool = sorted(by_segment.get(seg["id"], []), key=lambda c: c["cand"])
101        pool, fell = eligible(pool, ratio * seg["words"], tolerance)
102        fallbacks += fell
103        for cand in pool:
104            if pair_id(seg["id"], cand["cand"]) not in scores: raise ...
107        score = lambda cand, key: scores[pair_id(seg["id"], cand["cand"])][key]
108        chosen["first"][seg["id"]] = pool[0]
109        chosen["random"][seg["id"]] = rng.choice(pool)
110        chosen["cosine"][seg["id"]] = min(pool, key=lambda c: score(c, "cosine"))
111        chosen["epe"][seg["id"]] = min(pool, key=lambda c: score(c, "epe"))
112        agree += chosen["cosine"][seg["id"]]["cand"] == chosen["epe"][seg["id"]]["cand"]
```

- 98: Sort by candidate index, so `first` is well defined.
- 101–102: Apply the band and count fallbacks (`True` adds 1).
- 103–106: Every in-band candidate must have a test score (i.e. all 5 folds ran).
- 108–111: The four rules. `min(..., key=...)` = argmin. On exact ties `min` keeps the first, i.e.
  the lowest index.
- 112: Count the agreements (82.4% in E11).

```python
113    memories = {"original": defaultdict(list)}
116    for seg in segments:  # segments are already in conversation order
117        memories["original"][seg["group_id"]].append(seg["original"])
118        for arm in ARMS:
119            memories[arm][seg["group_id"]].append(chosen[arm][seg["id"]]["text"])
120    original_words = sum(s["words"] for s in segments)
121    stats = {"segments": ..., "band_fallback_segments": fallbacks,
122             "cosine_epe_same_choice_fraction": agree / len(segments),
123             "word_ratio": {arm: sum(len(c["text"].split()) for c in chosen[arm].values()) / original_words ...}}
125    return {arm: {g: "\n\n".join(parts) for g, parts in groups.items()} for arm, groups in memories.items()}, stats
```

- 116–119: Build per-arm, per-conversation lists of segment texts in order.
- 123: The realized "words kept" (EPE 0.492, cosine 0.497, …).
- 125: Join with blank lines → `{arm: {conversation: memory_string}}`.

Lines 128–150 are the scoring code of section 9 (`normalize`, `f1`, `score_answer`). Line 134:
`Counter(pred) & Counter(ref)` is the multiset intersection (min of the counts). Line 136: it
returns 0 if either side is empty or there is no overlap, which also avoids division by zero.
Lines 145–146 handle category 3 (`split(";")[0]`) and lines 147–149 category 1 (the list-aware max
then mean). Quirk: a category-1 gold answer containing a comma that isn't a list separator (e.g. a
date like "7 May, 2023") is also split into parts.

```python
153 def report(rows, bootstrap=1000, seed=0):
154     by_arm = defaultdict(dict)
155     for row in rows: by_arm[row["arm"]][row["id"]] = row
157     arms = sorted(by_arm)
158     reference = set(by_arm[arms[0]])
159     if any(set(by_arm[arm]) != reference for arm in arms): raise ...
161     questions = sorted(reference)
162     groups = sorted({by_arm[arms[0]][q]["group_id"] for q in questions})
163     group_index = {g: i for i, g in enumerate(groups)}
165     def vector(arm): return np.array([by_arm[arm][q]["f1"] for q in questions])
168     member = np.array([group_index[...] for q in questions])
169     counts = np.bincount(member, minlength=len(groups))
170     draws = np.random.default_rng(seed).integers(0, len(groups), size=(bootstrap, len(groups)))
```

- 159: All arms must answer the same questions (pairing).
- 165: The per-question F1 vector for an arm, in a fixed question order.
- 168–169: Each question's conversation index; questions per conversation.
- 170: The bootstrap draws (1000 × 10 conversation indices), shared by all comparisons.

```python
174     for arm in arms:
175         values = vector(arm)
176         result["mean_f1"][arm] = float(values.mean())
177         result["f1_by_category"][arm] = {str(c): float(values[categories == c].mean()) ...}
178     for left, right in COMPARISONS:
181         diff = vector(left) - vector(right)
182         sums = np.bincount(member, weights=diff, minlength=len(groups))
183         samples = sums[draws].sum(1) / counts[draws].sum(1)
184         result["paired_difference"][...] = {"mean_f1_difference": float(diff.mean()),
186             "group_bootstrap_95pct": np.quantile(samples, [0.025, 0.975]).tolist()}
```

- 176: Mean F1 over *questions* (so conversations with more questions weigh more).
- 181: Paired per-question differences.
- 182: The sum of the differences per conversation (`bincount` with weights). Shape `(10,)`.
- 183: For each draw, the sum over the drawn conversations divided by their total question count.
  This is exactly the toy in section 10, vectorized: `sums[draws]` is `(1000, 10)`.

Lines 190–225 are the thin CLI runners. `run_select` (204–217) merges every fold's scores and
**refuses a pair scored in two folds** (another leakage check). It writes `memories.jsonl`
(rows `{arm, group_id, memory}`) and `selection_stats.json`. `run_report` (220–225) scores each
prediction with `score_answer` and calls `report`. Lines 228–258 are argparse; note that
`--ratio` is required for `select` and must equal the compress ratio.

### 12.7 [generate.py](../jeval_v2/generate.py): the vLLM stages

Line 9 holds `COMPRESS_PROMPT` (section 1.1). Lines 12–14 hold `QA_PROMPT`: "Conversation memory:
{memory} … write an answer in the form of a short phrase … Answer with exact words from the memory
whenever possible. Question: … Short answer:". Using the memory's exact words helps token F1.

```python
17 def load_llm(args):
18     from vllm import LLM
19     return LLM(model=args.model, revision=args.revision, max_model_len=args.max_model_len,
20                enable_prefix_caching=True, seed=args.seed)
23 def chat(llm, prompts, sampling):
24     return llm.chat([[{"role": "user", "content": prompt}] for prompt in prompts], sampling)
```

- 19–20: Load the pinned model with a 32768-token context. **Prefix caching** reuses the KV cache
  for shared prompt prefixes (important for QA, see below). `seed` seeds the engine.
- 24: Wrap each prompt as a single user message and apply the model's chat template.

```python
27 def compress(args):
29     segments = read_jsonl(args.segments)
30     budgets = [max(5, round(args.ratio * seg["words"])) for seg in segments]
31     prompts = [COMPRESS_PROMPT.format(budget=b, original=seg["original"]) for b, seg in zip(budgets, segments)]
32     sampling = [SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
33                                max_tokens=2 * b + 16) for b in budgets]
34     outputs = chat(load_llm(args), prompts, sampling)
36     for seg, output in zip(segments, outputs):
37         for cand, item in enumerate(output.outputs):
38             text = item.text.strip()
39             if text:
40                 rows.append({"segment_id": seg["id"], "cand": cand, "text": text})
```

- 30: The word budget per segment (at least 5).
- 32–33: One `SamplingParams` per segment: **n = 8 samples**, T = 0.8, top-p = 0.95, and an output
  cap of `2b + 16` *tokens*.
- 37–40: Each of the 8 outputs becomes a candidate with index 0–7; empty outputs are dropped (none in E11).
- **Caveat:** the cap is in tokens while the budget is in words (roughly 1.3 tokens per word in
  English). A candidate that overshoots about 1.5× its word budget gets **silently truncated**.
  `finish_reason` is not recorded, so truncated candidates can't be identified afterwards. They
  would mostly fall outside the ±25% band anyway.
- Seeding is only engine-level (`LLM(seed=…)`), not per request, so exact candidate texts may
  depend on vLLM's batching and version. The metadata pins the model, prompt hash and segments hash.

Lines 42–48 write `candidates.metadata.json`: model, revision, ratio, n, T, top-p, seed, the
SHA-256 of the prompt template (E11: `f4bec9f3…3f32`), the segments hash and the count (8760).

```python
51 def qa(args):
53     samples = json.loads(Path(args.locomo).read_text(encoding="utf-8"))
54     questions = [{"id": f"{s['sample_id']}:{i}", "group_id": str(s["sample_id"]), "question": q["question"],
55                   "gold": q["answer"], "category": q["category"]}
56                  for s in samples for i, q in enumerate(s["qa"]) if q.get("category") != SKIP_CATEGORY]
57     memories = read_jsonl(args.memories)
59     jobs = [(m["arm"], m["group_id"], m["memory"], q) for m in sorted(memories, key=lambda m: (m["group_id"], m["arm"]))
60             for q in questions if q["group_id"] == m["group_id"]]
61     prompts = [QA_PROMPT.format(memory=memory, question=q["question"]) for _, _, memory, q in jobs]
62     outputs = chat(load_llm(args), prompts, SamplingParams(temperature=0.0, max_tokens=args.max_answer_tokens))
63     write_jsonl(args.output, [{"arm": arm, **q, "prediction": out.outputs[0].text.strip()} ...])
```

- 54–56: Question ID = `<sample_id>:<index in the full qa list>`. The index counts category-5
  questions too, so the IDs line up with `selection_diff`'s evidence lookup. Category 5 is
  filtered out *after* numbering.
- 59–60: One job per (arm × conversation memory × that conversation's questions). Sorting by
  conversation then arm makes consecutive prompts share the long memory prefix, so prefix
  caching makes the 7700 calls fast (6.5 min).
- 62: **Greedy** (T = 0), at most 64 answer tokens.
- 63: Each prediction row carries arm, id, group_id, question, gold, category and prediction.

Lines 68–95 are argparse: `common()` adds `--model`, `--revision` (required), `--max-model-len`
and `--seed`; `compress` adds `--ratio` (required), `--n 8`, `--temperature 0.8` and
`--top-p 0.95`; `qa` adds `--locomo`, `--memories` and `--max-answer-tokens 64`.

### 12.8 [selection_diff.py](../jeval_v2/selection_diff.py): where cosine and EPE disagree

```python
16 WORD = re.compile(r"[a-z0-9']+")
19 def body(text):
21     return text.split("\n", 1)[1] if "\n" in text else text
24 def kept(original, compressed, pattern):
26     source = set(re.findall(pattern, body(original)))
27     return len(source & set(re.findall(pattern, body(compressed)))) / len(source) if source else np.nan
```

- 16: A "word" = a run of lowercase letters, digits or apostrophes (callers lowercase first).
- 19–21: Drop the first line (meant to be the `[Session n, date]` header).
- 24–27: The share of the original's *distinct* pattern matches that also appear in the compression.
- **Caveat:** `body()` drops the first line of the *compression* whether or not it is the header.
  If a candidate omitted the header, its first content line is thrown away, which biases its
  `kept` value down. The prompt asks to keep the header, so this is probably rare, but it isn't
  checked.

```python
30 def picks(segments, candidates, scores, ratio, tolerance):
36     for seg in segments:
37         pool, fell = eligible(sorted(...), ratio * seg["words"], tolerance)
38         score = lambda c, key, seg_id=seg["id"]: scores[pair_id(seg_id, c["cand"])][key]
39         cosine = min(pool, key=lambda c: score(c, "cosine"))
40         epe = min(pool, key=lambda c: score(c, "epe"))
41         gaps = sorted(score(c, "cosine") for c in pool)
42         rows.append({..., "cosine_gap": gaps[1] - gaps[0] if len(gaps) > 1 else np.nan,
44                      "epe_rank_under_cosine": sorted(pool, key=lambda c: score(c, "cosine")).index(epe), ...})
```

- 37–40: Re-run the exact E11 rule (same `eligible`, same argmin).
- 38: `seg_id=seg["id"]` as a default argument freezes the current segment inside the lambda.
  This is the classic Python late-binding fix, needed because the lambda is stored in `rows` and
  called later.
- 41–42: **The cosine top-2 gap**: how close cosine's best and second-best candidates were.
- 44: Where EPE's pick sits in cosine's ranking (0 = the same pick, 1 = cosine's #2).

`describe` (49–72) splits the segments into agree/differ and averages the gap, fallback, rank
histogram and the text features (`words`, `original_words_kept`, `capitalised_words_kept` via
`\b[A-Z][a-z]+\b`, `numbers_kept` via `\d+`) for each rule's pick on the differing segments. It
also averages each pick's cosine and EPE score. It returns the set of differing segment IDs.

```python
75 def questions(predictions, samples, segments, differing, bootstrap, seed):
77     evidence = {f"{s['sample_id']}:{i}": set(q.get("evidence", [])) for s in samples for i, q in enumerate(s["qa"])}
78     where = {(s["group_id"], d): s["id"] for s in segments for d in s["dia_ids"]}
...
84     for q in f1:
85         hit = {where.get((meta[q]["group_id"], d)) for d in evidence[q]} & differing
86         split["evidence_in_differing_segment" if hit else "evidence_elsewhere"].append(q)
...
95         draws = [np.mean([d for g in rng.choice(groups, len(groups)) for d in by_group[g]]) for _ in range(bootstrap)]
```

- 77: Question ID → its evidence `dia_id`s (same ID scheme as `generate.qa`).
- 78: (conversation, dia_id) → the segment containing that turn.
- 85–86: A question goes in "differing" if *any* evidence turn lies in a segment where the rules
  picked differently. Malformed evidence IDs map to `None` and count as "elsewhere".
- 95: The same conversation bootstrap as `report`, written as a list comprehension: resample
  conversations, pool their question diffs, take the mean. It uses a different random generator
  call than `report`, so the intervals are comparable in method but not draw-for-draw.

`main` (106–126) loads all `fold-*/scores.jsonl`, segments, candidates, predictions and the
LoCoMo JSON, and prints everything.

### 12.9 [predictor_report.py](../jeval_v2/predictor_report.py): training curves plus the gate per fold

```python
10 def curve(path):
12         return [json.loads(line) for line in handle if line.startswith('{"epoch"')]
```

- 10–12: Pull the per-epoch JSON lines printed by `train` out of a Slurm log.

```python
24     for fold in range(args.folds):
26         epochs = curve(args.fold_log.format(fold=fold))
28             best = min(epochs, key=lambda e: e["validation_mse"])
33         with np.load(f"{args.run_dir}/fold-{fold}/pairs.npz", allow_pickle=False) as data: ...
36         held = splits == "validation"
37         identity = np.mean(np.sum((unit(original[held]) - unit(compressed[held])) ** 2, axis=1)) / original.shape[1]
39         for ridge in args.ridge:
40             out = diagnose_arrays(original, compressed, splits, groups, ridge=ridge, split="validation", ...)
```

- 26: `--fold-log` is a path template with `{fold}` in it.
- 28–30: Print the number of epochs, the first/best/last validation MSE and the best epoch.
- 37: The **identity validation MSE in per-element units** (divide by 768), directly comparable to
  the training log (E11: 0.000106 vs a best of 0.000095 in fold 0).
- 39–45: The gate at each ridge (default 1e-4, 1e-3, 1e-2) **on validation conversations only**.
  These are the E11 gate numbers.

### 12.10 [inspect_run.py](../jeval_v2/inspect_run.py): eyeballing answers

- 8–10: `question_key` splits `"conv-26:17"` into `("conv-26", 17)` for natural sorting (`rsplit`
  on the last colon).
- 24–27: Score every prediction and store (F1, text) per question per arm.
- 28: Recompute this fold's train/validation/test conversations with `fold_splits`.
- 33–35: Print which conversations are in each split, with question counts.
- 37–42: For the chosen split, print the mean F1 per arm (`original` + the four arms).
- 43–45: `--only-differing` keeps only questions where the EPE and cosine F1 differ.
- 46–52: Print each question, its gold answer and every arm's answer with its F1.

It is a reading tool, with no statistics, and it is the quickest way to *see* the reader-noise
finding (identical evidence, different answers).

### 12.11 [locomo_prompt_pairs.py](../jeval_v2/locomo_prompt_pairs.py): the E00 renderer

```python
8  PROMPT = """Answer the question using the memory below. The risk percentile estimates how much source
   information the memory may have lost; it is a heuristic, not evidence. If the memory does not support an
   answer, say you do not know. Do not infer missing facts from the percentile.
10 Compression risk percentile: {risk:.1f} / 100
   ..."""
```

- The only line that differs between arms is line 10.

```python
19 def percentiles(values):
21     n = len(values)
22     return [100 * (sum(v < value for v in values) + 0.5 * sum(v == value for v in values)) / n
23             for value in values]
```

- **Midrank percentile** = 100 × (number strictly below + ½ × number equal, *including itself*) / n.
  Toy: `[0.1, 0.3, 0.3, 0.9]` → `[12.5, 50, 50, 87.5]` (verified). Ties share a value, and no value
  hits exactly 0 or 100. It is O(n²), which is fine for about 1540 rows.

```python
26 def build(rows, seed=0):
27-35   validate: unique IDs, required fields, nonempty memory
36     ranks = {arm: percentiles([float(row[arm]) for row in rows]) for arm in ("cosine", "epe")}
37     rng = random.Random(seed)
39     for i, row in enumerate(rows):
40         arms = ["cosine", "epe"]
41         rng.shuffle(arms)
42         labels = dict(zip(("A", "B"), arms))
43         for side, arm in labels.items():
44             prompts.append({"id": ..., "side": side, "prompt": PROMPT.format(risk=ranks[arm][i], ...)})
47             key.append({"id": ..., "side": side, "arm": arm, "raw_score": ..., "risk_percentile": ...})
49         review.append({"id": ..., "reference_answer": row.get("answer"), "answer_A": "", "answer_B": "",
50                        "A_correct": None, "B_correct": None, "A_supported": None, "B_supported": None, "notes": ""})
```

- 36: Each score family is percentiled separately over all questions in the run.
- 40–42: Randomly assign cosine/EPE to sides A and B per question (blinding).
- 44: The prompts file contains no arm names and no gold answer.
- 47: The key holds the mapping; keep it hidden until review is done.
- 49–50: A blank review sheet for the human judge.

`main` (55–68) writes `<prefix>.prompts.jsonl`, `.key.jsonl` and `.review.jsonl`.

---

## 13. The Slurm pipeline, end to end

[run_locomo.sh](../jeval_v2/slurm/run_locomo.sh):

```bash
set -euo pipefail                             # stop on any error / unset variable / pipe failure
: "${JEVAL_ACCOUNT:?Set JEVAL_ACCOUNT}"       # ':' is a no-op; ${VAR:?msg} aborts if VAR is unset
opts=(--parsable --export=ALL --account=... --partition=...)   # --parsable makes sbatch print just the job id
compress=$(sbatch "${opts[@]}" locomo_compress.sbatch)
folds=$(sbatch "${opts[@]}" --dependency=afterok:"${compress}" locomo_folds.sbatch)
qa=$(sbatch "${opts[@]}" --dependency=afterok:"${folds}" locomo_qa.sbatch)
```

`afterok` = start only if the previous job finished successfully. For an array job, it waits for
**all** 5 fold tasks.

```
locomo_compress.sbatch  (1 GPU, 64G, 3h)      locomo segment  →  generate compress
        │ afterok
locomo_folds.sbatch     (array 0-4, 1 GPU each)  make-pairs → embed → train → evaluate (--split test)
        │ afterok(all 5)
locomo_qa.sbatch        (1 GPU, 64G, 3h)      locomo select → generate qa → locomo report | tee report.json
```

Shared boilerplate in each sbatch: `module load python/3.13.5` (the venv needs libpython),
`cd $JEVAL_REPO_ROOT`, required-variable checks (`JEVAL_PYTHON`, `JEVAL_LOCOMO`, `JEVAL_RUN_DIR`,
`JEVAL_LLM`, `JEVAL_LLM_REVISION`, `JEVAL_RATIO`, `JEVAL_ENCODER(_REVISION)`, `JEVAL_CACHE_DIR`),
then the Hugging Face cache on scratch and `HF_HUB_OFFLINE=1` (compute nodes can't reach
huggingface.co, so models are pre-downloaded on the login node). In the folds script,
`fold="${SLURM_ARRAY_TASK_ID:?Submit as an array job}"` turns the array index into the fold number,
and every fold writes into `fold-<k>/`. Defaults: `JEVAL_TURNS=6`, `JEVAL_N=8`, `JEVAL_SEED=0`.
[watch_and_grab_locomo.sh](../jeval_v2/slurm/watch_and_grab_locomo.sh) polls `sinfo` until an
H200 or A100 node is idle or mixed, then submits the chain pinned to that GPU type. It exists
because the cluster's GPUs were contended.

Run directory after a full chain:

```
/scratch/.../runs/locomo-r50-s0/
├── segments.jsonl                 1095 rows
├── candidates.jsonl (+ .metadata.json)   8760 rows
├── fold-0/ … fold-4/
│     ├── pairs.jsonl, pairs.npz (+ .metadata.json)
│     ├── predictor.pt
│     └── scores.jsonl             test-conversation candidates only
├── selected/memories.jsonl, selection_stats.json
├── predictions.jsonl              7700 rows
└── report.json
```

---

## 14. Things in the code that are odd or worth fixing

| Where | What | Consequence |
|---|---|---|
| `aggregate.py` 47–50 | Requires both harm classes | Can't aggregate E11 seeds as the log's follow-up suggests; it needs an F1/agreement variant |
| `generate.compress` 33 | `max_tokens = 2b + 16` tokens for a budget in words; `finish_reason` not saved | Overlong candidates are silently truncated and undetectable later (mostly out of band anyway) |
| `generate.compress` | Only an engine-level seed | Exact candidate texts may not reproduce across vLLM versions or batching |
| `selection_diff.body` | Drops the first line of the compression even if it isn't the header | Under-counts `kept` for header-less candidates |
| `locomo.eligible` vs `compress` | Band uses `ratio × words`; prompt used `max(5, round(...))` | Negligible for real segments |
| `locomo.score_answer` cat 1 | Splits gold on every comma | A non-list gold answer with a comma is scored as a list |
| `locomo.normalize` | No stemming (stated) | "hike" ≠ "hiking"; F1 is noisier than the official scorer |
| `experiment.evaluate` 218–219 | Forward pass twice | Wasted compute only |
| `embed` per fold | All 8760 pairs re-embedded in each of 5 folds | 5× embed compute; identical vectors |
| `diagnose` with 2 validation groups | Bootstrap has 3 distinct outcomes | Intervals look precise but aren't (the log says so) |
| `benchmarks/prepare.py` | `qa["answer"]` on category 5 | `KeyError` on real LoCoMo; unused by E11 |
| E11 protocol | Predictor trained on LoCoMo; compressor = reader | Documented deviations; not a locked benchmark |

---

## 15. Where this led

The E11 null came with a mechanism. A predictor from "compression embedding → original embedding"
learns mostly a global shift. A global shift can't reorder the candidates of one segment, and
the reader's F1 noise is bigger than the remaining differences. More importantly, *a single
similarity number for a whole segment is blind to which sentence matters*. So the project
asked different questions:

1. What does a model internally treat as "a rule worth keeping"? (E12, the Jacobian lens,
   [chapter 1](01_the_jacobian_lens.md) and [chapter 4](04_E12_to_E14.md))
2. Does changing a fact's wording change whether the compressor keeps it? (E13: a rule sentence
   raises survival by about 9–12 points; hedging flips the classifier but not survival.)
3. Does the compressor's own residual stream know which turns later questions need, beyond what
   it keeps? (E14: a probe gets AUC 0.871; the compressor's keeping gets 0.470.)

That third result is the seed of the iterative compressor for long agent sessions. The
segments, candidates, folds-by-conversation, F1 and conversation bootstrap built here are the
infrastructure those experiments run on.
