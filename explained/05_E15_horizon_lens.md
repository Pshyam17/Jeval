# 05 · E15: the long-horizon Jacobian lens

> **Status, read this first.** E15 is **designed, pre-registered (2026-12-13), coded and unit-tested. It has
> not been run on the cluster.** There are no results yet: [results.md](../experiments/exp01_horizon_lens/results.md)
> is an empty template. The only thing that has run is the laptop smoke test (Qwen3-0.6B, synthetic
> conversations, 1,200-token contexts). That run checks that the plumbing works and nothing else; its numbers
> mean nothing ([08](08_mistakes_and_changes.md) has its story). Every number in this chapter is either a
> design constant, a count computed from the code's own formulas, or a toy example labelled as one.

Files this chapter covers:

| File | What it is |
|---|---|
| [hypothesis.md](../experiments/exp01_horizon_lens/hypothesis.md) | The question and what each answer would mean |
| [design.md](../experiments/exp01_horizon_lens/design.md) | The pre-registered design (frozen before any run) |
| [setup.md](../experiments/exp01_horizon_lens/setup.md) | How to run it, cost, outputs |
| [run.sbatch](../experiments/exp01_horizon_lens/run.sbatch) | The cluster script |
| [horizon_lens.py](../jeval_v2/horizon_lens.py) | All the code: `fit`, `read`, `report` |
| [test_horizon_lens.py](../jeval_v2/tests/test_horizon_lens.py) | The unit tests |

If the words "Jacobian lens", "VJP", "the triangle of pairs" or "attention sink" are fuzzy, read
[01](01_the_jacobian_lens.md) first, especially its sections 4.4–4.5 (the triangle and why the lens reads
"now or soon") and 5 (the vector-Jacobian product trick). This chapter builds directly on them.

---

## Contents

1. [Why E15 exists](#1-why-e15-exists)
2. [The math, one equation at a time](#2-the-math-one-equation-at-a-time)
3. [Design choices and why](#3-design-choices-and-why)
4. [The code, line by line](#4-the-code-line-by-line)
5. [The tests: what each one proves](#5-the-tests-what-each-one-proves)
6. [How to run it, and what it costs](#6-how-to-run-it-and-what-it-costs)
7. [Bugs and risks found while writing this chapter](#7-bugs-and-risks-found-while-writing-this-chapter)
8. [Cheat sheet](#8-cheat-sheet)

---

## 1. Why E15 exists

### 1.1 The standard J-lens listens to the near future

Recall the J-lens from [01](01_the_jacobian_lens.md). To read a hidden state `h_l,t` (layer `l`, position
`t`) you push it through an *average Jacobian*:

```
J_l = E[ ∂h_final,t' / ∂h_l,t ]      averaged over all pairs (t, t') with t' ≥ t
```

and then through the final norm and the unembedding. "All pairs with `t' ≥ t`" is the triangle from
[01 §4.4](01_the_jacobian_lens.md#44-counting-the-pairs-the-triangle).

Here is the important correction to a sloppy sentence that circulated in an earlier draft. **Near pairs
dominate the standard lens by SIZE, not by COUNT.** The code's docstring now says exactly this
([horizon_lens.py](../jeval_v2/horizon_lens.py) lines 3–4):

> The Jacobian lens (Gurnee et al., 2026) averages J_l = d h_final,t' / d h_l,t over all t' >= t; near pairs (the
> same-position identity path above all) carry most of its size.

and the hypothesis file ([hypothesis.md](../experiments/exp01_horizon_lens/hypothesis.md)) says:

> Near pairs carry most of the Jacobian's size, not most of the pair count: the same-position term contains the
> identity skip path, and influence decays with distance, even though in an 8,192-token context only 1.6% of
> pairs are under 64 tokens apart. So the lens mostly reads what a token contributes to the next few words.

Let us check the count claims with numbers. In a context of `T` tokens (positions `1 … T−1` used, 0 left
out), the number of pairs whose lag `τ = t' − t` is exactly `τ` is `T − 1 − τ`. Summing:

| Context length T | all pairs `(T−1)T/2` | share with lag < 64 |
|---|---|---|
| 207 (E12's average prompt) | 21,321 | **52%** |
| 8,192 (E15's contexts) | 33,550,336 | **1.6%** |

So in a long context, near pairs are a tiny minority by count. Yet the lens still "hears" mostly the near
future, because each near Jacobian is **big**:

- **The same-position term contains the identity.** The residual stream is a skip connection, so a nudge to
  `h_l,t` travels straight up to `h_final,t`: `∂h_final,t/∂h_l,t = I + (what the layers add)`. A nudge
  to `h_l,t` can only reach `h_final,t'` for `t' ≠ t` if attention actively copies it over.
- **Influence fades with distance.** Yan et al. (arXiv 2608.25347) find the lens's Jacobian energy is
  mostly short-range.
- **Extreme case, the last layer.** At `l = L`, `∂h_L,t'/∂h_L,t` is `I` when `t' = t` and `0` otherwise.
  So the all-target lens at the last layer is `(same-position pairs / all pairs)·I`. With E12's counts
  that is `206,197 / 21,412,211 ≈ 0.0096·I`. A pure scaled identity: nothing about the future at all.

The coordinator's one-line summary is worth memorising: *by count the far pairs win in long contexts; by
size the near ones win anyway.*

### 1.2 Why that matters for memory

This project is about an **iterative compressor for long agent sessions** (see the [README](README.md)).
The question that matters is: when the compressor reads a turn like

```
Caroline: I finally moved to Boston last month for the new job.
```

does its hidden state carry "Boston" *for later*? Later here means a question asked in a session thousands
of tokens downstream, perhaps after a compaction. A lens that mostly reads "what will I say in the next few
words" is the wrong instrument for that question.

### 1.3 The puzzle E15 tests

Anthropic's J-lens paper reports that its "J-space" (the span of J-lens vectors, [01 §8](01_the_jacobian_lens.md))
is **not involved in simple fact recall**. E14 ([04](04_E12_to_E14.md)) found that a linear probe on the
compressor's residual stream predicts which turns a later question needs (AUC 0.87). So the information *is*
in there. E15 asks whether "J-space does not do fact recall" is partly a **near-target bias**: maybe facts
look invisible to the lens only because the lens is mostly listening to the next few words.

The fix is conceptually simple. Instead of averaging over *all* later targets, choose targets **far** in the
future, and sort the source positions by **how far** they are from those targets. Then ask: does the
far-target lens make the answer word readable at the turns that mention it, more than the near-target
lens does?

### 1.4 The claim, as pre-registered

From [hypothesis.md](../experiments/exp01_horizon_lens/hypothesis.md):

- **H1.** Restricted to targets 512 or more tokens later, the lens on the compressor (Qwen2.5-7B-Instruct)
  makes a later question's answer word readable at the turns that mention it, beyond the word's own
  position. It does so more than the same lens restricted to targets under 64 tokens later. Measured by
  AUC over turns, in the middle half of the layers.
- **H0.** Far targets give no such advantage.

What each outcome buys you:

| Outcome | Meaning | Next step |
|---|---|---|
| H1 holds | "J-space does not do fact recall" is at least partly a near-target artefact | Build memory-shaped lenses: the channel lens (across a compaction boundary) and the iterated lens (across rounds) |
| H0 holds | The lens is a tool for rules and intentions, not facts | Stop chasing facts with lenses; use probes and attribution for facts |
| Mixed | e.g. only some layers, or only Qwen3-8B | Report the curves; build nothing on them until replicated |

**Not claimed.** This is a *readout*, not a causal test. "Readable" does not mean "used later". E16
([06](06_E16_text_vs_thought_swap.md)) and later patching experiments address use.

---

## 2. The math, one equation at a time

### 2.0 Notation in one table

| Symbol | Meaning | Real value |
|---|---|---|
| `T` | tokens in one context | 8,192 |
| `K` | size of the target window (the last `K` positions) | 128 |
| `L` | number of decoder layers | 28 (Qwen2.5-7B), 36 (Qwen3-8B) |
| `d` | hidden size | 3,584 (Qwen2.5-7B), 4,096 (Qwen3-8B) |
| `l` | layer index, `1 … L` (residual after decoder layer `l`) | |
| `t` | source position | `1 … T−1` (0 is left out) |
| `t'` | target position | in the window `W = {T−K, …, T−1}` |
| `v` | a readout token (e.g. the first token of " Boston") | ~274 of them |
| `h_l,t` | residual stream vector at layer `l`, position `t` | `d` numbers |
| `h_final,t'` | residual after the last layer, **before** the final norm (`= h_L,t'`) | |
| `γ` | the final RMSNorm's learned weight vector | `d` numbers |
| `W_U[v]` | row `v` of the unembedding matrix | `d` numbers |
| `b` | distance bin, `0 … 3` | |

### 2.1 The readout direction: `w_v = γ ⊙ W_U[v]`

The model's logit for token `v` at position `t'` is

```
logit_v(t') = W_U[v] · RMSNorm(h_final,t')
            = W_U[v] · ( γ ⊙ h_final,t' / rms(h_final,t') )
            = (γ ⊙ W_U[v]) · h_final,t'  /  rms(h_final,t')
            =        w_v      · h_final,t'  /  rms(h_final,t')
```

`⊙` is elementwise multiplication: `γ ⊙ x` multiplies number `i` of `γ` by number `i` of `x`. The trick
on the third line: `W_U[v] · (γ ⊙ h) = Σ_i W_U[v]_i γ_i h_i = (γ ⊙ W_U[v]) · h`. So the norm weight can be
folded into the unembedding row once, giving one vector `w_v` per token.

The `1/rms` factor is a single positive number per position, shared by every token `v`. E15 drops it,
exactly like E12 did ([01 §5.3](01_the_jacobian_lens.md) explains what that costs). What we differentiate is
therefore `w_v · h_final,t'`, a "logit without its norm". Toy: `d = 3`, `γ = (2, 1, 0.5)`, `W_U[v] = (1, −1, 4)`
gives `w_v = (2, −1, 2)`.

In the code this is `unembed` (section 4.11).

### 2.2 The binned gradient: `g_v(l, t)`

```
g_v(l, t) = Σ_{t' ∈ W}  ∂( w_v · h_final,t' ) / ∂h_l,t
```

In words: "if I nudge the hidden state at layer `l`, position `t`, how much does the (un-normed) logit of
`v`, summed over every position in the target window, move?" It is a `d`-vector: one number per hidden
dimension.

Two facts make it cheap:

1. **One backward pass gives all of it.** Define the scalar `F_v = Σ_{t'∈W} w_v · h_final,t'`. Then
   `g_v(l, t) = ∂F_v / ∂h_l,t` for *every* `l` and *every* `t` at once. That is one backpropagation of
   `F_v`, i.e. one vector-Jacobian product (VJP), with the "upstream gradient" (cotangent) equal to `w_v`
   at each of the `K` window positions and `0` elsewhere. ([01 §5](01_the_jacobian_lens.md) has the VJP trick
   in full.)
2. **Causality zeroes the impossible terms on its own.** A source `t` cannot affect a target `t' < t`, so
   for a source inside the window, only targets at or after it contribute. Nothing needs masking by hand.

### 2.3 The geometry: the source/target rectangle-plus-triangle

The standard lens uses the full triangle `t ≤ t'`. E15 uses only the last `K` columns. Toy: `T = 10`,
`K = 3`, so the window is `W = {7, 8, 9}`:

```
                       target t'  (only the window)
                         7     8     9
                      ┌─────┬─────┬─────┐
    source t   0      │  ×  │  ×  │  ×  │  sink: left out          n(0) = 0
                      ├─────┼─────┼─────┤
               1      │  ●  │  ●  │  ●  │                          n(1) = 3
               2      │  ●  │  ●  │  ●  │                          n(2) = 3
               3      │  ●  │  ●  │  ●  │   the RECTANGLE:          n(3) = 3
               4      │  ●  │  ●  │  ●  │   sources before the     n(4) = 3
               5      │  ●  │  ●  │  ●  │   window see all K       n(5) = 3
               6      │  ●  │  ●  │  ●  │   targets                n(6) = 3
                      ├═════╪═════╪═════┤  ← window starts at T−K = 7
               7      │  ●  │  ●  │  ●  │   the TRIANGLE:          n(7) = 3
               8      │  ·  │  ●  │  ●  │   sources inside the     n(8) = 2
               9      │  ·  │  ·  │  ●  │   window see only t'≥t   n(9) = 1
                      └─────┴─────┴─────┘
      ● counted pair    · zero by causality    × excluded (attention sink)
      total pairs = 6·3 + 3 + 2 + 1 = 24
```

### 2.4 Distance `d = (T − K) − t` and the bins

Each source position gets **one** distance: how far it is from the **start** of the target window.

```
d(t) = (T − K) − t
```

- `d > 0`: the source is before the window, `d` tokens before its first position.
- `d = 0`: the source is the window's first position.
- `d < 0`: the source is inside the window.

Bins (from [design.md](../experiments/exp01_horizon_lens/design.md)):

| Bin | Distance `d` | Name in code |
|---|---|---|
| b0 (near) | `d < 64`, **including every position inside the window** (`d ≤ 0`) | `b0_<64` |
| b1 | 64–511 | `b1_64-511` |
| b2 | 512–2047 | `b2_512-2047` |
| b3 | 2048 and up (up to 8063 at T = 8192) | `b3_2048+` |

Note one subtlety the design admits in "Known limits": the bins are relative to the **window**, not to single
target positions. A source in b1 with `d = 64` has actual pair lags `t' − t` from 64 to `64 + 127 = 191`.
The bin is a statement about the nearest target; the farthest target is always 127 tokens further.

The real layout for `T = 8192`, `K = 128` (computed with the code's own `bins_for` formula):

```
 position:  0  1 ............................... 6016 6017 ........ 7552 7553 ... 8000 8001 .. 8063 8064 ..... 8191
            │  │◄────────────── b3 ───────────────►│◄──── b2 ──────►│◄──── b1 ──►│◄──────────── b0 ─────────────────►│
            │  d = 8063 ............... d = 2048   d=2047 .. d=512  d=511..d=64  d=63 .. d=1   d=0 ......... d=−127
           sink                                                                              ▲
         (bin −1)                                                                 target window W starts here
                                                                                  (last K = 128 positions)
```

| Bin | source positions | number of sources | pair count `Σ n(t)` per context | × 32 contexts |
|---|---|---|---|---|
| b0 | 8001–8191 | 191 | 16,320 | 522,240 |
| b1 | 7553–8000 | 448 | 57,344 | 1,835,008 |
| b2 | 6017–7552 | 1,536 | 196,608 | 6,291,456 |
| b3 | 1–6016 | 6,016 | 770,048 | 24,641,536 |

Check b0 by hand: 63 sources before the window (8001–8063) each see 128 targets: `63·128 = 8,064`. The 128
sources inside the window see `128 + 127 + … + 1 = 8,256`. Sum: `16,320`. ✓

### 2.5 `n(t)`: the number of targets at or after `t`

```
n(t) = K        if t < T − K        (before the window: every target is ahead)
n(t) = T − t    if t ≥ T − K        (inside the window: only targets at or after t)
n(0) = 0                            (the sink is left out)
```

It counts the dots in row `t` of the picture in 2.3. "At or after" includes `t' = t` itself, the same-position
pair with the identity in it.

### 2.6 A worked toy: T = 10, K = 3

**With the real bin edges (64, 512, 2048)** every position has `d ≤ 6 < 64`, so everything lands in b0:

| t | d = 7 − t | bin | n(t) |
|---|---|---|---|
| 0 | 7 | −1 (sink) | 0 |
| 1 | 6 | 0 | 3 |
| 2 | 5 | 0 | 3 |
| 3 | 4 | 0 | 3 |
| 4 | 3 | 0 | 3 |
| 5 | 2 | 0 | 3 |
| 6 | 1 | 0 | 3 |
| 7 | 0 | 0 | 3 |
| 8 | −1 | 0 | 2 |
| 9 | −2 | 0 | 1 |

Pair counts per bin: **b0 = 24, b1 = 0, b2 = 0, b3 = 0.** This is exactly the setting of the main unit test
(section 5), which is worth knowing: that test never puts a source in b1–b3 (more in section 7).

**With shrunk edges (2, 4, 6), purely to see the binning work** (not a setting the code uses):

| t | d | bin | n(t) |
|---|---|---|---|
| 0 | 7 | −1 | 0 |
| 1 | 6 | 3 | 3 |
| 2 | 5 | 2 | 3 |
| 3 | 4 | 2 | 3 |
| 4 | 3 | 1 | 3 |
| 5 | 2 | 1 | 3 |
| 6 | 1 | 0 | 3 |
| 7 | 0 | 0 | 3 |
| 8 | −1 | 0 | 2 |
| 9 | −2 | 0 | 1 |

| Bin | sources | pairs `Σ n(t)` |
|---|---|---|
| b0 | 6, 7, 8, 9 | 3 + 3 + 2 + 1 = **9** |
| b1 | 4, 5 | 3 + 3 = **6** |
| b2 | 2, 3 | 3 + 3 = **6** |
| b3 | 1 | **3** |
| total | | **24** ✓ (same as the triangle picture) |

(Both tables were computed with a copy of `bins_for` in Python, not by hand.)

### 2.7 The lens vector per bin: `a_v(l, b)`

```
                Σ_contexts Σ_{t ∈ b} g_v(l, t)
a_v(l, b)  =  ─────────────────────────────────
                Σ_contexts Σ_{t ∈ b} n(t)
```

Read it as: "add up every source's gradient in this bin, over every fit context; divide by how many
(source, target) pairs went into that sum." Since `g_v(l, t)` is itself a sum over targets, the numerator is
a sum over **pairs**, and the ratio is the **average over pairs** whose source falls in bin `b`. That is the
paper's definition (average Jacobian over pairs), restricted to a bin.

`a_v(l, b)` is a `d`-vector. There is one for every token `v`, layer `l` and bin `b`. Stored as a 4-D array:

```
a : (V, L, B, d)  =  (≈274, 28, 4, 3584)   float32 on disk  ≈ 440 MB per fold
```

**A useful observation: the denominator does not affect any reported number.** Every fit context has the same
`T` and `K`, so the per-bin pair count is the same constant in every context (the table in 2.4). Dividing by it
is multiplying each bin's vector by one positive number. The readout z-scores (2.9) and the fold-agreement
cosine (2.15) are both blind to a positive rescaling. So the division is there for correctness of meaning
("average per pair"), not because it changes the outcome. It would matter if contexts of different lengths were
ever mixed.

**What happens at the last layer `l = L`.** `targets` *is* `h_L` at the window, so `∂(w_v·h_L,t')/∂h_L,t = w_v`
if `t = t'` and `0` otherwise. Therefore:

```
a_v(L, b0) = (128 · w_v) / 16,320 ≈ 0.00784 · w_v      (only the window positions contribute)
a_v(L, b1) = a_v(L, b2) = a_v(L, b3) = 0                (no path from far sources at the very top)
```

Consequences for the report (not bugs, just facts to expect): at layer `L` the b0 column equals the logit-lens
column after z-scoring, and b1–b3 read **exactly 0.5 AUC** (all-zero scores tie) with fold-agreement cosine 0.
Layer `L` is outside the gate's middle half, so the gate is unaffected.

### 2.8 Readout score: `s(t) = a_v(l, b) · h_l,t`

To read a held-out conversation, run a plain forward pass and dot each hidden state with the lens vector:

```
s_{q,l,b}(t) = a_v(l, b) · h_l,t
```

where `v` is the answer token of question `q`. High `s` means "this hidden state pushes toward `v` in the
targets of bin `b`'s kind". The **baseline** is the logit lens with the same treatment: `w_v · h_l,t`.

So for each window, each layer, each question there are **5 score columns**: b0, b1, b2, b3, logit lens.

### 2.9 Z-scoring over positions `1 … T−1`

Raw scores of different `(q, l, b)` are on different scales, so each column is standardised over the window's
positions, leaving out position 0 (the attention sink has a huge norm and would swamp the mean and std):

```
z(t) = ( s(t) − mean_{u=1..T−1} s(u) ) / ( std_{u=1..T−1} s(u) + 1e−6 )
```

Toy: a 5-token window with scores `s = (50.0, 1.0, 3.0, 2.0, 2.0)`. Position 0's 50.0 is the sink and is left
out of the statistics. Over positions 1–4: mean `= 2.0`, sample std `= sqrt(((−1)² + 1² + 0 + 0)/3) = 0.816`.
So `z = (·, −1.22, +1.22, 0, 0)`. (Position 0 still gets a `z`, a large one, but no turn ever uses it: see 2.11.)

The `+ 1e−6` keeps a constant column (like b1–b3 at the last layer) from dividing by zero: it becomes all 0.

### 2.10 Excluded positions: the word itself and the token before it

For a question whose answer word is `w = "Boston"`, we want to know if "Boston" is readable at a turn
**beyond the word's own position**. Two kinds of positions would show it trivially:

- **The word's own tokens.** The hidden state at " Boston" is literally the embedding of " Boston" plus
  context. Of course `v` is readable there.
- **The token just before it.** At position `t`, the model predicts token `t+1`. The token right before
  " Boston" is where the model is *about to say* "Boston", so `w_v · h` there is high for next-token reasons.

So both are excluded from the turn's maximum (2.11). Toy, from the unit test:

```
text:     "Caroline went to Boston. boston!"
tokens:    0:"Caroline"  1:" went"  2:" to"  3:" Boston"  4:"."  5:" boston"  6:"!"
matches of "Boston" (whole word, case-insensitive): " Boston" at chars 17–23, "boston" at 25–31
overlapping tokens: 3, 5        tokens before them: 2, 4
excluded = {2, 3, 4, 5}
```

Note that token 4 ("." right after the first Boston) is excluded only because it is *before* the second
"boston". In general the token right **after** the word is **not** excluded (section 7 discusses why that may
leak).

Matching is by **character spans**: a token is excluded if its character range overlaps a whole-word occurrence
of `w`. This catches multi-token splits (" Bost" + "on" are both excluded).

### 2.11 Turn score = the maximum

For a turn with token positions `P` (minus excluded positions, minus position 0 of the window):

```
turn_score_{q,l,b}(turn) = max_{t ∈ P} z_{q,l,b}(t)
```

The max asks "is there any spot in this turn where the word lights up?". Toy: a turn with five positions
whose z-scores are `(0.2, 1.9, −0.4, 3.1, 0.7)` and where position 4 (the 3.1) is excluded because it is
" Boston": turn score `= 1.9`.

### 2.12 M1, the visibility AUC (primary)

For one question `q`, within its conversation:

- **positives:** turns that **contain** `w` (whole word, case-insensitive),
- **negatives:** turns that do not.

```
AUC = P( random positive turn's score > random negative turn's score ),  ties count ½
```

Toy (illustrative scores): positives D1:3 = 2.1, D4:7 = 1.4; negatives 0.3, 1.4, −0.2, 0.9.

| positive | vs 0.3 | vs 1.4 | vs −0.2 | vs 0.9 | wins |
|---|---|---|---|---|---|
| 2.1 | 1 | 1 | 1 | 1 | 4 |
| 1.4 | 1 | ½ | 1 | 1 | 3.5 |

`AUC = 7.5 / (2·4) = 0.9375`. Questions with no positive or no negative turn are skipped.

M1 asks: *at turns that mention the word, but at positions other than the word itself, can the lens see it?*

### 2.13 M2, the need AUC (secondary)

Same question `q`, but among **only the turns that contain `w`**:

- **positives:** the question's **evidence** turns (that contain `w`),
- **negatives:** the other turns that contain `w` (lexical look-alikes).

Toy: D1:3 (evidence, 2.1) vs D4:7 (look-alike, 1.4): `AUC = 1.0`. This asks whether the readout picks out the
turn the question will *need*, not just any turn with the same word. The code requires positives to contain
`w` too (an evidence turn without the word is in neither group); the design's wording implies the same.

### 2.14 Aggregation: question → conversation → overall

```
AUC(l, b) for one conversation  = mean over that conversation's questions
AUC(l, b) overall                = mean over conversations
```

Averaging per conversation first means a conversation with 200 questions does not outvote one with 80. The
conversation is the unit of independence (questions in one conversation share text and speakers).

### 2.15 Bootstrap over conversations

Draw 10 conversations **with replacement** from the 10, recompute the statistic on the draw, repeat 2,000 times,
take the 2.5th and 97.5th percentiles. That is a 95% percentile interval that reflects "would this hold with a
different set of conversations?".

### 2.16 The gate statistic G

```
AUC(l, far) = ( AUC(l, b2) + AUC(l, b3) ) / 2

G = mean_{l ∈ middle half} [ AUC_M1(l, far) − AUC_M1(l, b0) ]

middle half = layers floor(L/4)+1 … floor(3L/4)
            = 8 … 21   for L = 28 (Qwen2.5-7B)        (14 layers)
            = 10 … 27  for L = 36 (Qwen3-8B)          (18 layers)
```

**PASS** iff `G ≥ 0.05` **and** the bootstrap interval's lower bound `> 0`, on Qwen2.5-7B. Qwen3-8B passing too
counts as replication. **FAIL** otherwise. The 0.05 is a judgement call made before the run (the smallest gap
worth building on), not derived.

Why the middle half, by formula? Early layers are mostly token identity and late layers are mostly next-token
prediction. The interesting "what is this for" representations tend to live in between. Choosing the range by
a formula, before seeing data, blocks the temptation to pick the layers that look best ([08](08_mistakes_and_changes.md),
change C6, is the story of how this replaced hand-picked layers).

**Toy gate**, with an imaginary `L = 8` (middle half = layers 3 … 6):

| layer | b0 | b2 | b3 | far = (b2+b3)/2 | far − b0 |
|---|---|---|---|---|---|
| 3 | 0.60 | 0.66 | 0.62 | 0.64 | +0.04 |
| 4 | 0.58 | 0.70 | 0.66 | 0.68 | +0.10 |
| 5 | 0.61 | 0.65 | 0.69 | 0.67 | +0.06 |
| 6 | 0.63 | 0.64 | 0.60 | 0.62 | −0.01 |

`G = (0.04 + 0.10 + 0.06 − 0.01)/4 = 0.0475`. **FAIL**, even if the interval were entirely above 0: an effect
that is real but smaller than 0.05 does not pass. That is the point of a pre-registered threshold.

### 2.17 Fold-agreement cosine

The lens is fitted twice, once per fold, on disjoint conversations. If the lens vectors are mostly noise, the two
folds will disagree. For each token `v`, layer `l`, bin `b`:

```
cos_v(l, b) = a⁰_v(l,b) · a¹_v(l,b) / ( ‖a⁰_v(l,b)‖ ‖a¹_v(l,b)‖ + 1e−12 )
agreement(l, b) = mean over tokens v of cos_v(l, b)
```

Near 1: both folds found the same direction. Near 0: the bin's lens is noise (or, at layer `L` for b1–b3,
exactly zero by construction, see 2.7). Expect the far bins to be noisier than b0: their gradients are smaller
and averaged over fewer "effective" paths.

### 2.18 The 2-fold cross-fit

```
       10 LoCoMo conversations ──(sorted ids, random.Random(0).shuffle, split 5/5)──┐
                                                                                    │
         ┌──────────────── fold 0 ─────────────┐   ┌──────────────── fold 1 ─────────────┐
         │ 5 conversations                     │   │ 5 conversations                     │
         └───────┬─────────────────────────────┘   └───────────────────────────┬─────────┘
                 │ fit: 32 contexts of 8192 tokens                             │ fit: 32 contexts
                 ▼                                                             ▼
           lens-fold0.npz ─────────── read on ──────────────────────►  fold 1's conversations
           lens-fold1.npz ─────────── read on ──────────────────────►  fold 0's conversations
                 │                                                             │
                 └──────────────► report: all 10 conversations, each read ◄────┘
                                  by a lens that never saw its text
```

If the ten ids are the standard locomo10 ids (`conv-26, conv-30, conv-41 … conv-50`), seed 0 gives
fold 0 = `{conv-30, conv-42, conv-44, conv-48, conv-49}` and fold 1 = `{conv-26, conv-41, conv-43, conv-47, conv-50}`
(computed with Python's `random.Random(0)`, which is stable across Python 3 versions; check the fit metadata on
the cluster to confirm). The fit uses no labels at all, so cross-fitting is about the lens not having seen the
*text* it later reads.

---

## 3. Design choices and why

| Choice | Value | Why |
|---|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct` at the E11 revision | It **is** the compressor. A Jacobian of another model says nothing about the compressor's own states. |
| Replication | `Qwen/Qwen3-8B` at `b968826…` | E12's classifier model; a second family |
| Smoke only | `Qwen/Qwen3-0.6B` | Fits a laptop; never reported |
| Data | All 10 LoCoMo conversations, plain text | One `[Session n, date]` line per session, one `Speaker: text` line per turn. **No compression prompt**: the question is about the conversation stream itself. |
| Context length | `T = 8192` | "Long-range memory" needs sources thousands of tokens before the targets. At 8192 the far bin reaches distance 8063. LoCoMo evidence can sit thousands of tokens before a question. |
| Window | `K = 128` | Enough targets to average over, small enough that "distance to the window" is meaningful (pair lags within a bin span only 127 extra tokens) |
| Bins | `<64, 64–511, 512–2047, 2048+` | Roughly ×4–×8 steps; b0 is "the next sentence", b3 is "several sessions ago" |
| Contexts | 32 per fold | Cost: one backward per readout token per context; 64 contexts ≈ 5 GPU-hours on an H200 (section 6) |
| Context end | turn boundaries, uniform (seed 0) among those with ≥ 8192 tokens before them | Targets are the end of a turn, so the window is natural text, not a cut-off mid-sentence. Contexts may overlap; their windows differ. |
| Answer-token cap | 256 unique tokens | Each token is one backward pass per context; cost scales linearly |
| Fixed sets | rule / hedge / neutral, 6 words each | Not used by E15's gate. They are fitted here so **E16** ([06](06_E16_text_vs_thought_swap.md)) can take its "rule" concept direction from this lens |
| Layers | all reported; gate on middle half by formula | No hand-picking |
| Baseline | logit lens, same exclusions and z-scoring | A "far" signal must beat a near signal and a no-Jacobian signal on the same tokens, not just chance |

The fixed sets, exactly as in the code:

```
rule:     " must", " never", " forbidden", " required", " always", " mandatory"
hedge:    " think", " maybe", " heard", " probably", " perhaps", " once"
neutral:  " table", " blue", " Tuesday", " music", " garden", " coffee"
```

All 18 are single tokens in the cached Qwen3-0.6B vocabulary (checked against its `tokenizer.json`; Qwen2.5 uses
the same byte-level BPE family, but confirm in `dropped_fixed_words` of the metadata).

**These choices were not the first plan.** An earlier plan used Qwen3-0.6B, contexts of about 300 tokens,
60 segments, and hand-picked layers 12–19. You challenged it ("why so few turns, why these layers, why this
model"), and every one of those changed: the 0.6B model is now only for smoke tests, the horizon went from ~300
to 8,192 tokens, the units went to 32 contexts per fold over all conversations, and the layers went to a formula.
[08](08_mistakes_and_changes.md) (Part C, change C6) tells that story with the reasoning.

---

## 4. The code, line by line

File: [jeval_v2/horizon_lens.py](../jeval_v2/horizon_lens.py) (460 lines). It has three sub-commands: `fit`
(GPU, backward passes), `read` (GPU, forward passes), `report` (CPU).

```
                         ┌──────────────────────────────────────────────┐
 locomo10.json ─────────►│ fit  (per fold)                              │──► lens-fold{f}.npz  a:(V,L,4,d), w, token_ids
                         │  conversation → tokens → contexts → binned_vjp│──► lens-fold{f}.metadata.json
                         └──────────────────────────────────────────────┘
                         ┌──────────────────────────────────────────────┐
 lens-fold{f}.npz ──────►│ read (other fold's conversations)            │──► read-fold{f}/rows.jsonl
                         │  windows → forward → z-scores → turn max     │──► read-fold{f}/scores.npy  (rows, L, 5) float16
                         └──────────────────────────────────────────────┘
                         ┌──────────────────────────────────────────────┐
 both read dirs ────────►│ report                                       │──► report.json
                         │  AUC per question → per conv → G, bootstrap  │
                         └──────────────────────────────────────────────┘
```

### 4.1 Docstring and imports (lines 1–26)

The docstring (lines 1–15) restates the two equations of 2.2 and 2.7, and points to the design. Lines 3–4 are the
corrected "by size" sentence quoted in 1.1.

```python
16  import argparse
17  import json
18  import random
19  import re
20  from collections import defaultdict
21  from pathlib import Path
22
23  import numpy as np
24
25  from jeval_v2.compressor_probe import STOP
26  from jeval_v2.locomo import SKIP_CATEGORY, render_turn, sessions
```

- **16 `argparse`**: builds the command line (`fit`, `read`, `report` and their flags) in `main`.
- **17 `json`**: reads `locomo10.json` and lens metadata, writes metadata and `report.json`.
- **18 `random`**: Python's seeded RNG, used for the fold shuffle, the answer-token order and choosing fit
  contexts. Python's `random.Random(seed)` is reproducible across machines.
- **19 `re`**: regular expressions for "whole word" matching.
- **20 `defaultdict`**: a dict that creates an empty list on first access; used to group rows by question.
- **21 `Path`**: file paths with `.read_text()`, `.with_suffix()`, `/`.
- **23 `numpy`**: arrays for bins, AUCs, bootstrap. Note: **torch is not imported at the top**. Each GPU function
  imports it inside, so `report` and the tests of pure functions run without torch.
- **25 `STOP`**: E14's stopword set (a `frozenset` of words like "the", "and", "think", "going"). Reusing it keeps
  "content word" consistent with E14.
- **26 `SKIP_CATEGORY`** is `5` (LoCoMo's adversarial questions, which have no gold answer). `render_turn(turn)`
  returns `"Speaker: text"` plus `" [shared image: caption]"` if the turn has an image caption. `sessions(sample)`
  yields `(number, date, list_of_turns)` for each session in numeric order.

### 4.2 Constants (lines 28–34)

```python
28  # distance d to the start of the target window; b0 also holds every position inside the window
29  BIN_EDGES = (64, 512, 2048)
30  BIN_NAMES = ("b0_<64", "b1_64-511", "b2_512-2047", "b3_2048+")
31  FIXED = {"rule": (" must", " never", " forbidden", " required", " always", " mandatory"),
32           "hedge": (" think", " maybe", " heard", " probably", " perhaps", " once"),
33           "neutral": (" table", " blue", " Tuesday", " music", " garden", " coffee")}
34  WORD = re.compile(r"[A-Za-z0-9']+")
```

- **29**: the three cut points. `np.digitize(x, (64, 512, 2048))` returns 0 for `x < 64`, 1 for `64 ≤ x < 512`,
  2 for `512 ≤ x < 2048`, 3 for `x ≥ 2048`. Exactly the four bins.
- **30**: human-readable names; also `len(BIN_NAMES) = 4` is used as "number of bins" everywhere.
- **31–33**: the fixed words, each with a **leading space**, because in byte-level BPE " must" (mid-sentence)
  and "must" (start of text) are different tokens; mid-sentence is the common form.
- **34**: a "word" is a run of letters, digits or apostrophes. Used to split the gold answer into words.

### 4.3 `conversation(sample)` (lines 39–54)

```python
39  def conversation(sample):
40      """Plain text of a LoCoMo conversation, and each turn's char span, dia_id and text."""
41      lines, turns, pos = [], [], 0
42
43      def add(line, turn=None):
44          nonlocal pos
45          if turn is not None:
46              turns.append({"dia_id": turn["dia_id"], "start": pos, "end": pos + len(line), "text": line})
47          lines.append(line)
48          pos += len(line) + 1  # the joining newline
49
50      for number, date, session in sessions(sample):
51          add(f"[Session {number}, {date}]")
52          for turn in session:
53              add(render_turn(turn), turn)
54      return "\n".join(lines), turns
```

- **41**: `lines` collects the text lines, `turns` the per-turn records, `pos` is the character offset where the
  next line will start in the final string.
- **43–48** (inner helper): append a line; if it is a turn, record where it sits. `nonlocal pos` lets the helper
  update the outer `pos`. **46**: the record holds the dialogue id (e.g. `"D3:12"`), the start and end character
  offsets (`end` is exclusive), and the rendered text. **48**: advance by the line's length plus 1 for the `"\n"`
  that `join` will put between lines.
- **50–53**: one header line per session, then one line per turn.
- **54**: join with newlines. Because offsets were tracked while building, `text[t["start"]:t["end"]] == t["text"]`
  holds by construction (a test checks it). No re-parsing of text, so no "where does this turn end" guessing.

Example output for a tiny two-session conversation:

```
[Session 1, 1 May]          ← chars 0–17
A: hi there                 ← turn D1:1, chars 18–29
B: went to Boston           ← turn D1:2, chars 30–46
[Session 2, 2 May]
A: nice                     ← turn D2:1
```

### 4.4 `turn_token_spans(offsets, turns)` (lines 57–68) and `turn_token_starts` (71–72)

The tokenizer returns, for each token, its character range `(start, end)` in the text ("offset mapping"). This
function turns each turn's **character** span into a **token** span.

```python
57  def turn_token_spans(offsets, turns):
58      """[start, end) token indices of each turn: tokens from the first one ending after the turn's first
59      character up to the first one starting at or after its last character."""
60      spans, i = [], 0
61      for turn in turns:
62          while i < len(offsets) and (offsets[i][1] <= turn["start"] or offsets[i][1] == offsets[i][0]):
63              i += 1
64          j = i
65          while j < len(offsets) and offsets[j][0] < turn["end"]:
66              j += 1
67          spans.append((i, j))
68      return spans
```

- **60**: `i` is a cursor that only moves forward (turns are in text order), so the whole thing is one pass, O(tokens).
- **62–63**: skip tokens that end at or before the turn's first character (`offsets[i][1] <= start`): they belong
  to earlier text. Also skip zero-width tokens (`end == start`), which some tokenizers emit for special pieces.
  The first token that survives is the turn's first token.
- **64–66**: from there, extend `j` while the token **starts** before the turn's end. `j` stops at the first token
  that starts at or after the turn's end (the newline, or the next session header).
- **67**: the span `[i, j)`.

This is why the last turn of a session does not swallow the next `[Session …]` header (that was bug D2 in
[08](08_mistakes_and_changes.md)). A token that straddles a boundary (rare: e.g. a merged punctuation+newline piece)
could belong to two adjacent turns; harmless here.

```python
71  def turn_token_starts(offsets, turns):
72      return [s for s, _ in turn_token_spans(offsets, turns)]
```

Just the first token index of each turn. `fit` uses these as legal context end points.

### 4.5 `folds(samples, seed)` (lines 75–80)

```python
75  def folds(samples, seed):
76      """Two folds of conversation ids from a seeded shuffle."""
77      ids = sorted(str(s["sample_id"]) for s in samples)
78      random.Random(seed).shuffle(ids)
79      half = len(ids) // 2
80      return [sorted(ids[:half]), sorted(ids[half:])]
```

- **77**: sort first, so the shuffle does not depend on the order of the JSON file.
- **78**: shuffle in place with a private RNG seeded by `seed` (0). Same seed, same folds, everywhere.
- **79–80**: first half is fold 0, second half fold 1; each sorted for readable metadata. With 10 conversations,
  5 and 5.

### 4.6 Turn texts and evidence ids (lines 85–90)

```python
85  def turn_texts(sample):
86      return {t["dia_id"]: t["text"] for t in conversation(sample)[1]}
87
88
89  def evidence_parts(question):
90      return [p for d in question.get("evidence", []) for p in re.split(r"[;,\s]+", d) if p]
```

- **85–86**: `{dia_id: rendered turn line}`. Note it is the **rendered** line, so it includes `"Speaker: "` and any
  image caption (this matters, see section 7).
- **89–90**: LoCoMo's evidence lists are sometimes messy, e.g. `["D1:3; D2:4"]` or `["D8:6 D9:17"]`. This splits
  each entry on semicolons, commas and whitespace, and drops empty pieces, giving clean ids like `["D1:3", "D2:4"]`.

### 4.7 `answer_word(question, texts)` (lines 93–103)

```python
 93  def answer_word(question, texts):
 94      """First content word of the gold answer that occurs as a whole word in an evidence turn, in its casing there."""
 95      for word in WORD.findall(str(question["answer"])):
 96          if len(word) < 3 or word.lower() in STOP:
 97              continue
 98          for dia_id in evidence_parts(question):
 99              m = re.search(rf"(?<![A-Za-z0-9']){re.escape(word)}(?![A-Za-z0-9'])", texts.get(dia_id, ""), re.IGNORECASE)
100              if m:
101                  return m.group()
102          return None  # only the first content word counts
103      return None
```

- **95**: split the gold answer into words. `str(...)` because some LoCoMo answers are numbers in the JSON.
- **96–97**: skip words shorter than 3 characters and stopwords. The first word that survives is the **first content
  word**.
- **98–99**: look for it in each evidence turn as a **whole word**, case-insensitively. The regex pieces:
  `(?<![A-Za-z0-9'])` = "not preceded by a word character" (lookbehind), `re.escape(word)` = the word literally,
  `(?![A-Za-z0-9'])` = "not followed by a word character" (lookahead). So "Boston" matches in "to Boston." but not
  in "Bostonian".
- **100–101**: return the text **as it appears in the turn** (`m.group()`), so an answer "in boston" gives
  "Boston" with the turn's capital B. That casing decides which token we read.
- **102**: if the first content word is not in any evidence turn, give up on this question. The second content word
  is never tried: "the first content word" is a fixed, simple rule.

Examples (from the test): answer "Boston" → "Boston"; "in boston" → "Boston"; "the lake" with only "I moved to
Boston last May" as evidence → `None` ("the" is a stopword, "lake" is not in the evidence, stop).

### 4.8 `single_token` (lines 106–108)

```python
106  def single_token(tokenizer, text):
107      ids = tokenizer.encode(text, add_special_tokens=False)
108      return ids[0] if len(ids) == 1 else None
```

Encode the text without BOS/EOS markers; return the id if it is exactly one token, else `None`. Used for the fixed
words only (a fixed word that is two tokens is dropped and recorded).

### 4.9 `readout_tokens(samples, tokenizer, cap, seed)` (lines 111–144)

```python
116      candidates = []
117      for s in samples:
118          texts = turn_texts(s)
119          for i, q in enumerate(s["qa"]):
120              if q.get("category") == SKIP_CATEGORY:
121                  continue
122              word = answer_word(q, texts)
123              if word:
124                  candidates.append((f"{s['sample_id']}:{i}", word))
125      random.Random(seed).shuffle(candidates)
```

- **116–124**: for every question of every conversation (all 10, both folds), skip category 5 (adversarial), find
  its answer word, and keep `("conv-26:17", "Boston")`-style pairs. The key is sample id plus the question's index
  in that conversation's `qa` list.
- **125**: shuffle with the seed so that, if the cap bites, which questions survive is random but reproducible.

```python
126      tokens, seen, questions = [], set(), {}
127      for key, word in candidates:
128          tid = tokenizer.encode(" " + word, add_special_tokens=False)[0]
129          if tid not in seen:
130              if len(seen) >= cap:
131                  continue
132              seen.add(tid)
133              tokens.append({"kind": "answer", "word": word, "id": tid})
134          questions[key] = (word, tid)
```

- **128**: the readout token is the **first token** of `" " + word` (leading space, mid-sentence form). For a
  multi-token word like " Melanie" → " Mel" + "anie", it is " Mel". (See section 7 for what this does to numbers.)
- **129–133**: a new token id is added only while fewer than `cap` (256) unique ids exist; once full, questions
  whose token is new are skipped (**131 `continue`**: not in `questions`).
- **134**: a question is kept whenever its token is in the set, including after the cap is reached if its token was
  already added. (The design says "drawn until 256 unique tokens are reached"; the code keeps scanning and also keeps
  later questions that reuse an already-chosen token. That only adds questions, never tokens. Benign.)

```python
135      dropped = []
136      for kind, words in FIXED.items():
137          for word in words:
138              tid = single_token(tokenizer, word)
139              if tid is None:
140                  dropped.append(word)
141              elif tid not in seen:
142                  seen.add(tid)
143                  tokens.append({"kind": kind, "word": word, "id": tid})
144      return tokens, questions, dropped
```

- **136–143**: append the 18 fixed words, each only if it is one token and not already present. If a fixed word is
  also an answer token (" Tuesday", " coffee"…), it stays labelled `"answer"` and is not added again. E16 looks rows
  up by **token id** (`concept` in [thought_swap.py](../jeval_v2/thought_swap.py)), so it still finds the row; only
  the `kind` label in the metadata is lost.
- **144**: `tokens` (list of `{kind, word, id}`, the row order of the lens), `questions` (`{key: (word, id)}`),
  `dropped` (fixed words that were not single tokens).

Because this function is deterministic (same samples, tokenizer, cap, seed), `read` calls it again and gets the
same `questions` that `fit` used.

### 4.10 `bins_for(T, K)` (lines 149–157)

```python
149  def bins_for(T, K):
150      """(bins, pairs): bin index of each position (-1 for position 0) and n(t), the targets at or after t."""
151      t = np.arange(T)
152      d = (T - K) - t
153      bins = np.digitize(np.maximum(d, 0), BIN_EDGES)
154      bins[0] = -1
155      pairs = np.where(t < T - K, K, T - t).astype(np.float64)
156      pairs[0] = 0
157      return bins, pairs
```

- **151**: `t = [0, 1, …, T−1]`, shape `(T,)`.
- **152**: the distance of 2.4, `d = (T−K) − t`, shape `(T,)`. Negative inside the window.
- **153**: `np.maximum(d, 0)` clamps negatives to 0 (so in-window positions count as "distance 0", bin 0), then
  `np.digitize` maps to 0–3 with the edges (64, 512, 2048).
- **154**: the sink gets bin −1, so no bin mask ever selects it.
- **155**: `n(t)` from 2.5: `K` before the window, `T − t` inside. Float64 so sums are exact.
- **156**: `n(0) = 0`.

For `T = 10, K = 3`: `bins = [−1, 0, 0, 0, 0, 0, 0, 0, 0, 0]`, `pairs = [0, 3, 3, 3, 3, 3, 3, 3, 2, 1]` (table in 2.6).

### 4.11 `binned_vjp(model, ids, w, K, batch)` (lines 160–199): the heart of the fit

```python
166      import torch
167      from jeval_v2.jlens import run_layers
168      T = ids.shape[1]
169      bins, pairs = bins_for(T, K)
170      masks = torch.zeros(len(BIN_NAMES), T, dtype=torch.float32, device=ids.device)
171      for b in range(len(BIN_NAMES)):
172          masks[b, torch.as_tensor(bins == b, device=ids.device)] = 1.0
```

- **166–167**: lazy imports. `run_layers` (from [jlens.py](../jeval_v2/jlens.py), explained in
  [02](02_code_jlens_line_by_line.md)) embeds `ids`, makes the embeddings a gradient leaf when `grad=True`, runs the
  model, and returns `hidden = {1: h_1, …, L: h_L}`: the residual after each decoder layer (captured by forward hooks),
  each of shape `(1, T, d)`, plus the logits.
- **168**: `ids` is `(1, T)`, so `T = 8192`.
- **169**: bins and `n(t)` for this `T, K`.
- **170–172**: a `(4, T)` matrix of 0/1: row `b` has a 1 at every position in bin `b`. The sink is in no row.
  Picture for the shrunk toy (edges 2,4,6, `T = 10`):

```
         t:  0 1 2 3 4 5 6 7 8 9
 mask b0:    0 0 0 0 0 0 1 1 1 1
 mask b1:    0 0 0 0 1 1 0 0 0 0
 mask b2:    0 0 1 1 0 0 0 0 0 0
 mask b3:    0 1 0 0 0 0 0 0 0 0
```

```python
173      hidden, _ = run_layers(model, ids, grad=True)
174      layers = sorted(hidden)
175      targets = hidden[layers[-1]][:, T - K:]
176      inputs = [hidden[l] for l in layers]
177      out = torch.zeros(w.shape[0], len(layers), len(BIN_NAMES), w.shape[1], dtype=torch.float64)
```

- **173**: one forward pass **with the autograd graph kept**. This is the expensive-memory step (setup.md estimates
  35–40 GB of activations at 8192 tokens for 7B).
- **174**: `[1, 2, …, L]`.
- **175**: `targets = h_L[:, T−K:]`, shape `(1, K, d) = (1, 128, 3584)`: the pre-norm final residual at the window.
- **176**: the list of all `L` hidden-state tensors we want gradients for.
- **177**: the accumulator `out[row, layer, bin, :]`, shape `(V, L, 4, d)`, float64, **on CPU** (so ~880 MB of
  float64 does not sit on the GPU).

```python
179      def reduce(grads, rows):
180          for i, g in enumerate(grads):  # g: (rows, 1, T, d)
181              out[rows, i] = torch.einsum("bt,rtd->rbd", masks, g[:, 0].float()).double().cpu()
```

- **180**: `grads` is a tuple with one tensor per layer; each `g` has shape `(R, 1, T, d)` where `R` = rows in this
  batch. `g[r, 0, t, :]` is `g_{v_r}(l, t)` from 2.2.
- **181**: `g[:, 0]` drops the batch-of-one axis → `(R, T, d)`. The einsum `"bt,rtd->rbd"` computes, for each row `r`,
  bin `b`, dimension `d`: `Σ_t masks[b, t] · g[r, t, d]`, i.e. **the sum of `g` over the positions in bin `b`**. Result
  `(R, 4, d)`. Cast to float32 first (the gradients come back in bfloat16), then float64 on CPU, written into
  `out[rows, i]`.

Shapes, for the real run with batch 8:

```
masks           (4, 8192)                  float32, GPU
g[:, 0]         (8, 8192, 3584)            bf16 → float32, GPU   (≈ 0.94 GB as float32, one layer at a time)
einsum result   (8, 4, 3584)               → float64 CPU
out[rows, i]    (8, 4, 3584)               slice of out (274, 28, 4, 3584)
```

```python
183      batched = batch > 1
184      start = 0
185      while start < w.shape[0]:
186          rows = list(range(start, min(start + (batch if batched else 1), w.shape[0])))
187          cot = w[rows].to(targets.dtype)[:, None, None, :].expand(len(rows), 1, K, w.shape[1])
```

- **183**: start in batched mode if `batch > 1`.
- **185–186**: walk through the readout rows in chunks of `batch` (8), or 1 if not batched. `rows = [start, …]`.
- **187**: the **cotangent** (the "upstream gradient"). `w[rows]` is `(R, d)` in float32; cast to bf16 to match
  `targets`; `[:, None, None, :]` makes it `(R, 1, 1, d)`; `.expand(R, 1, K, d)` repeats it across the `K` window
  positions **without copying memory**. So for row `r`, every window position gets the same upstream vector `w_{v_r}`.
  That is exactly "sum over `t' ∈ W` of `w_v · h_final,t'`": the derivative of `Σ_{t'} w·h_{t'}` with respect to
  `h_{t'}` is `w` at every `t'`.

```python
188          try:
189              grads = torch.autograd.grad(targets, inputs, grad_outputs=cot.contiguous(), retain_graph=True,
190                                          is_grads_batched=True)
191          except (RuntimeError, NotImplementedError):
192              if not batched:
193                  raise
194              batched = False  # fall back to one row per backward pass from here on
195              continue
196          reduce(grads, rows)
197          start = rows[-1] + 1
```

- **189–190**: `torch.autograd.grad(outputs, inputs, grad_outputs)` computes `Σ cotangent · ∂outputs/∂inputs` for each
  input, i.e. the VJP. Arguments:
  - `targets` `(1, K, d)`: what we differentiate.
  - `inputs`: all `L` hidden states; we get one gradient per layer back, all from **one** backward sweep.
  - `grad_outputs=cot.contiguous()`: `(R, 1, K, d)`. `.contiguous()` materialises the expanded view (some kernels
    need real memory).
  - `retain_graph=True`: keep the forward graph so the next chunk of rows can backprop through it again. Without
    this, the second call would fail ("trying to backward through the graph a second time").
  - **`is_grads_batched=True`**: tells PyTorch the **first** dimension of `grad_outputs` is a batch of `R`
    independent cotangents. Internally it uses `vmap` over the backward pass, so `R` VJPs share one traversal of the
    graph. The returned gradients then have a leading `R` dimension: `(R, 1, T, d)` per layer.
- **191–195**: if the batched backward raises (a kernel without a `vmap` rule, or out-of-memory, which is a
  `RuntimeError` subclass), switch to one row at a time and **retry the same chunk** (`continue` without advancing
  `start`). If it fails while already unbatched, re-raise.
- **196–197**: reduce into bins and move on.

**Bug, said plainly:** the fallback path still calls `autograd.grad(..., is_grads_batched=True)`, just with `R = 1`.
If the failure was caused by `vmap` itself (the main reason a batched backward fails on a fused attention kernel),
the "unbatched" retry goes through `vmap` again, fails the same way, and the job dies with that error. So the
fallback protects against out-of-memory, but **not** against the failure it is documented for in setup.md ("If
batched backward passes fail on the cluster's attention kernel"). The fix is to call, when not batched,
`torch.autograd.grad(targets, inputs, grad_outputs=cot[0].contiguous(), retain_graph=True)` and add the leading
axis back (`g[None]`). The smoke test cannot catch this: it ran on CPU in float32, where the batched path works.
Consequence on the cluster: a loud crash in the first context, not a wrong result.

```python
198      pair_sums = np.array([pairs[bins == b].sum() for b in range(len(BIN_NAMES))])
199      return out, pair_sums
```

- **198**: `Σ_{t ∈ b} n(t)` per bin: for the real run `[16320, 57344, 196608, 770048]`.
- **199**: per-bin **sums** (not yet averages) and pair counts; `fit` adds these over contexts and divides once.

### 4.12 `unembed(model, token_ids)` (lines 202–204)

```python
202  def unembed(model, token_ids):
203      gamma = model.model.norm.weight.float()
204      return model.lm_head.weight[token_ids].float() * gamma[None, :]
```

- **203**: `γ`, the final RMSNorm weight, `(d,)`.
- **204**: rows of the unembedding (`lm_head.weight`, shape `(vocab, d)`) for our tokens → `(V, d)`, times `γ`
  broadcast across rows. That is `w_v = γ ⊙ W_U[v]` from 2.1, for all `V` tokens at once. Same as `unembed_rows`
  in `jlens.py`.

### 4.13 `fit(args)` (lines 207–241)

```python
208      import torch
209      from jeval_v2.jlens_trace import load
210      tokenizer, model = load(args.model, args.revision, args.device, args.dtype)
211      samples = json.loads(Path(args.locomo).read_text(encoding="utf-8"))
212      fit_ids = folds(samples, args.seed)[args.fold]
213      tokens, _, dropped = readout_tokens(samples, tokenizer, args.cap, args.seed)
214      w = unembed(model, [t["id"] for t in tokens])
```

- **210**: `load` (in [jlens_trace.py](../jeval_v2/jlens_trace.py)) loads the tokenizer and model at the exact
  revision, in `bfloat16`, on the GPU, in eval mode, with **parameters frozen** (`requires_grad_(False)`): we only
  want gradients with respect to hidden states, never weights.
- **211**: all 10 LoCoMo conversations.
- **212**: the conversation ids of the fold we fit on.
- **213**: the readout tokens. Note: chosen from **all** conversations' questions (both folds). The lens never sees
  held-out *text*; only the choice of which tokens to fit uses held-out answers. That is not leakage of the readout
  signal.
- **214**: `w`, `(V, d)` float32 on the GPU.

```python
215      ends = []
216      encoded = {}
217      for s in samples:
218          if str(s["sample_id"]) not in fit_ids:
219              continue
220          text, turns = conversation(s)
221          enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
222          encoded[str(s["sample_id"])] = enc["input_ids"]
223          ends += [(str(s["sample_id"]), e) for e in turn_token_starts(enc["offset_mapping"], turns) if e >= args.context]
224      if not ends:
225          raise SystemExit(f"no turn boundary in fold {args.fold} has {args.context} tokens before it")
```

- **217–219**: only this fold's conversations.
- **220–222**: render, tokenize **with character offsets** (needs a "fast" tokenizer, which Qwen has), no special
  tokens (Qwen uses no BOS; position 0 is then simply the first character of `[Session 1, …]`, and it acts as the
  attention sink anyway).
- **223**: every turn's first token index `e` with at least `T = 8192` tokens before it is a legal end point. The
  context will be `ids[e − 8192 : e]`: the 8192 tokens **just before** that turn begins, so the context ends at a turn
  boundary.
- **224–225**: a clear message if nothing qualifies (bug D7 in [08](08_mistakes_and_changes.md) was the confusing
  crash this replaced).

```python
226      rng = random.Random(f"{args.seed}:{args.fold}")
227      chosen = sorted(rng.sample(ends, min(args.contexts, len(ends))))
```

- **226**: an RNG seeded with the string `"0:0"` or `"0:1"`, so the two folds draw independently but reproducibly.
- **227**: 32 end points without replacement, pooled across the fold's conversations (so a longer conversation offers
  more end points and gets more contexts on average). Sorted for tidy metadata.

```python
228      total, pairs = 0, 0
229      for n, (sid, end) in enumerate(chosen):
230          ids = torch.tensor([encoded[sid][end - args.context:end]], device=args.device)
231          sums, count = binned_vjp(model, ids, w, args.window, args.batch)
232          total, pairs = total + sums, pairs + count
233          print(f"{n + 1}/{len(chosen)} contexts", flush=True)
234      a = (total / pairs[None, None, :, None]).float().numpy()
```

- **228**: start both accumulators at the integer 0; `0 + tensor` gives the tensor, `0 + array` the array.
- **230**: the context as a `(1, 8192)` tensor.
- **231**: per-bin gradient sums `(V, L, 4, d)` and pair counts `(4,)`.
- **232**: add over contexts: the numerator and denominator of 2.7.
- **233**: progress line; `flush=True` so it shows in the Slurm log immediately.
- **234**: divide. `pairs[None, None, :, None]` reshapes `(4,)` to `(1, 1, 4, 1)` so it broadcasts over tokens, layers
  and dimensions. A torch tensor divided by a numpy array gives a torch tensor (checked), so `.float().numpy()` works.
  Result `a`: `(V, L, 4, d)` float32. **Note:** if a bin had zero pairs (contexts shorter than `2048 + K` tokens, as in
  the 1,200-token smoke run), this is `0/0 = NaN` for that bin. At `T = 8192` no bin is empty, so the real run is not
  affected (more in section 7).

```python
235      np.savez(args.output, a=a, w=w.cpu().numpy(), token_ids=np.array([t["id"] for t in tokens]))
236      meta = {"model": args.model, "revision": args.revision, "fold": args.fold, "fit_conversations": fit_ids,
237              "contexts": [list(c) for c in chosen], "context_tokens": args.context, "window": args.window,
238              "bins": BIN_NAMES, "pairs_per_bin": pairs.tolist(), "tokens": tokens, "dropped_fixed_words": dropped,
239              "cap": args.cap, "seed": args.seed, "dtype": args.dtype}
240      Path(args.output).with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
241      print(json.dumps({k: meta[k] for k in ("fold", "fit_conversations", "pairs_per_bin", "dropped_fixed_words")}))
```

- **235**: save the lens `a`, the readout directions `w` (for the logit-lens baseline in `read`), and the token ids
  (row order).
- **236–239**: everything needed to reproduce or audit the fit: model and revision, fold, which conversations, which
  `(conversation, end)` contexts, `T`, `K`, bin names, **pair counts per bin** (for the real run expect
  `[522240, 1835008, 6291456, 24641536]`), tokens with kinds, dropped fixed words, cap, seed, dtype.
- **240**: `lens-fold0.npz` → `lens-fold0.metadata.json`.
- **241**: a one-line summary on stdout.

### 4.14 `windows(starts, n_tokens, size)` (lines 246–255)

Reading needs hidden states for **every** turn of a held-out conversation, but a conversation is longer than 8192
tokens, so it is tiled into windows that are cut at turn starts.

```python
246  def windows(starts, n_tokens, size):
247      """Consecutive non-overlapping token windows of at most size tokens, cut at turn starts."""
248      cuts = [0] + [s for s in starts if 0 < s < n_tokens] + [n_tokens]
249      out, lo = [], 0
250      for prev, cut in zip(cuts, cuts[1:]):
251          if cut - lo > size and prev > lo:
252              out.append((lo, prev))
253              lo = prev
254      out.append((lo, n_tokens))
255      return [(a, min(b, a + size)) for a, b in out]
```

- **248**: candidate cut points: 0, every turn start strictly inside, and the end.
- **249**: `lo` is where the current window starts.
- **250–253**: walk consecutive cut points. If extending the current window to `cut` would make it longer than `size`
  **and** the previous cut is past `lo` (so the window is not empty), close the window at `prev` and start the next
  one there. Greedy: each window takes as many whole turns as fit.
- **254**: the last window runs to the end.
- **255**: safety clip to `size` (only bites when a single turn is longer than a window, see below).

Trace of the test case, `starts = [5, 20, 40, 41, 70, 95]`, `n = 100`, `size = 30`:

```
cuts = [0, 5, 20, 40, 41, 70, 95, 100]
(0,5)   5−0 = 5   ≤ 30                     keep going
(5,20)  20−0 = 20 ≤ 30                     keep going
(20,40) 40−0 = 40 > 30, prev 20 > 0        → window (0, 20),  lo = 20
(40,41) 41−20 = 21 ≤ 30                    keep going
(41,70) 70−20 = 50 > 30, prev 41 > 20      → window (20, 41), lo = 41
(70,95) 95−41 = 54 > 30, prev 70 > 41      → window (41, 70), lo = 70
(95,100) 100−70 = 30, not > 30             keep going
end                                        → window (70, 100)
result: [(0,20), (20,41), (41,70), (70,100)]    every window ≤ 30, contiguous, starts at turn starts
```

Edge case: `starts = [5, 50]`, `n = 100`, `size = 30` gives `[(0,5), (5,35), (50,80)]`. The turn 5–50 is 45 tokens,
longer than a window, so its tail (35–50) is never read, and likewise 80–100. With `size = 8192` and LoCoMo turns of
tens of tokens this does not happen, but the docstring's "cover everything" is only true when no turn exceeds a
window.

### 4.15 `excluded(text, offsets, word)` (lines 258–265) and `contains` (268–269)

```python
258  def excluded(text, offsets, word):
259      """Token indices overlapping a whole-word occurrence of word, and the token before each such index."""
260      spans = [m.span() for m in re.finditer(rf"(?<![A-Za-z0-9']){re.escape(word)}(?![A-Za-z0-9'])", text, re.IGNORECASE)]
261      out = set()
262      for i, (s, e) in enumerate(offsets):
263          if any(s < b and e > a for a, b in spans):
264              out.update((i, i - 1))
265      return out
```

- **260**: character spans `(a, b)` of every whole-word, case-insensitive occurrence of the word in the **whole
  conversation text**.
- **262**: `offsets` here is the window's slice of the offset mapping, so `i` is a **window-relative** token index
  while `(s, e)` are still conversation-level character offsets. That is consistent: we compare characters with
  characters and return window indices.
- **263**: interval overlap test: token `[s, e)` and match `[a, b)` overlap iff `s < b` and `e > a`.
- **264**: exclude the token and the one before it. At `i = 0` this adds `−1`, which matches no position; harmless.

```python
268  def contains(text, word):
269      return re.search(rf"(?<![A-Za-z0-9']){re.escape(word)}(?![A-Za-z0-9'])", text, re.IGNORECASE) is not None
```

The M1 label: does the turn's rendered text contain the word as a whole word, ignoring case.

### 4.16 `read(args)` (lines 272–335)

```python
273      import torch
274      from jeval_v2.jlens import run_layers
275      from jeval_v2.jlens_trace import load
276      meta = json.loads(Path(args.lens).with_suffix(".metadata.json").read_text())
277      if meta["model"] != args.model:
278          raise ValueError(f"lens was fitted for {meta['model']}, not {args.model}")
279      tokenizer, model = load(args.model, args.revision, args.device, args.dtype)
280      lens = np.load(args.lens)
281      a = torch.tensor(lens["a"], device=args.device)  # (V, L, B, d)
282      w_all = torch.tensor(lens["w"], device=args.device)  # (V, d)
283      index = {int(t): i for i, t in enumerate(lens["token_ids"])}
```

- **276–278**: refuse to read a lens with a different model (a Qwen3-8B lens on Qwen2.5 activations would be
  nonsense). Only the model name is checked, not the revision.
- **281**: the whole lens on the GPU, `(V, L, 4, d)` ≈ 440 MB float32.
- **282**: the `w_v` rows for the logit-lens baseline.
- **283**: token id → row of `a`.

```python
284      samples = json.loads(Path(args.locomo).read_text(encoding="utf-8"))
285      held_out = folds(samples, meta["seed"])[1 - meta["fold"]]
286      _, questions, _ = readout_tokens(samples, tokenizer, meta["cap"], meta["seed"])
287      out = Path(args.output_dir)
288      out.mkdir(parents=True, exist_ok=True)
289      rows, scores = [], []
```

- **285**: the **other** fold: `1 − 0 = 1` or `1 − 1 = 0`. This is the cross-fit.
- **286**: re-derive the same questions with the seed and cap the lens was fitted with (read from the metadata, not
  from command-line flags, so they cannot disagree).
- **289**: `rows` = labels per (question, turn); `scores` = their `(L, 5)` turn scores.

```python
290      for s in samples:
291          sid = str(s["sample_id"])
292          if sid not in held_out:
293              continue
294          text, turns = conversation(s)
295          enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
296          ids, offsets = enc["input_ids"], enc["offset_mapping"]
297          spans = turn_token_spans(offsets, turns)
298          starts = [st for st, _ in spans]
299          qs =[(key, *questions[key], set(evidence_parts(s["qa"][int(key.split(":")[1])])))
300                for key in sorted(questions) if key.split(":")[0] == sid and questions[key][1] in index]
301          if not qs:
302              continue
303          rows_q = torch.tensor([index[tid] for _, _, tid, _ in qs], device=args.device)
```

- **294–298**: render, tokenize with offsets, compute each turn's token span and its start.
- **299–300**: this conversation's questions as tuples `(key, word, token_id, evidence_id_set)`. `key.split(":")[1]`
  is the question's index in `s["qa"]`. The `in index` check is a guard; with the same tokenizer, cap and seed it is
  always true. (Line 299 has a cosmetic `qs =[` missing space.)
- **303**: `rows_q`, shape `(Q,)`: the lens rows of these questions' tokens (duplicates allowed: two questions with
  the same answer token share a row).

```python
304          for lo, hi in windows(starts, len(ids), args.context):
305              with torch.no_grad():
306                  hidden, _ = run_layers(model, torch.tensor([ids[lo:hi]], device=args.device), grad=False)
307              win_offsets = offsets[lo:hi]
308              win_turns = [(t, st - lo, en - lo) for t, (st, en) in zip(turns, spans) if lo <= st < hi]
```

- **304**: tile the conversation into ≤ 8192-token windows (4.14).
- **305–306**: one forward pass, no gradients. `hidden[l]` is `(1, T_w, d)` for the window's length `T_w`.
- **307**: the window's slice of the character offsets (still conversation-level characters).
- **308**: turns that **start** in this window, with token spans shifted to window-relative indices.

```python
309              # S[l]: (T, Q, B + 1), the J-lens score per bin and the logit-lens score, z-scored over positions 1..T-1
310              S = []
311              for l in sorted(hidden):
312                  h = hidden[l][0].float()
313                  lens_scores = torch.einsum("td,qbd->tqb", h, a[rows_q, l - 1].float())
314                  logit = (h @ w_all[rows_q].float().T)[:, :, None]
315                  z = torch.cat([lens_scores, logit], dim=2)
316                  body = z[1:]
317                  z = (z - body.mean(0, keepdim=True)) / (body.std(0, keepdim=True) + 1e-6)
318                  S.append(z.cpu())
319              S = torch.stack(S)  # (L, T, Q, B+1)
```

- **312**: `h` = `(T_w, d)` float32.
- **313**: `a[rows_q, l − 1]` picks, for each question, its token's lens at layer `l` (layers are 1-based in `hidden`,
  0-based in `a`): `(Q, 4, d)`. The einsum `"td,qbd->tqb"` is `s(t) = a_v(l,b) · h_l,t` (2.8) for every position,
  question and bin at once: `(T_w, Q, 4)`.
- **314**: the baseline `w_v · h_l,t`: `(T_w, d) @ (d, Q)` → `(T_w, Q)`, plus a trailing axis → `(T_w, Q, 1)`.
- **315**: five columns: `(T_w, Q, 5)` = [b0, b1, b2, b3, logit lens].
- **316–317**: z-score each `(q, column)` over positions 1…T_w−1 (2.9). `body.std` is the sample (n−1) standard
  deviation.
- **319**: stack layers: `S` is `(L, T_w, Q, 5)` on CPU. Size check: 28 × 8192 × ~150 questions × 5 × 4 bytes ≈
  0.7 GB per window. Fine on a 96 GB node.

```python
320              for qi, (key, word, tid, evidence) in enumerate(qs):
321                  skip = excluded(text, win_offsets, word)
322                  for turn, a_tok, b_tok in win_turns:
323                      pos = [p for p in range(max(a_tok, 1), min(b_tok, hi - lo)) if p not in skip]
324                      if not pos:
325                          continue
326                      scores.append(S[:, pos, qi].max(1).values.numpy().astype(np.float16))  # (L, B+1)
327                      rows.append({"conversation": sid, "question": key, "word": word, "token": tid,
328                                   "dia_id": turn["dia_id"], "contains": contains(turn["text"], word),
329                                   "evidence": turn["dia_id"] in evidence})
330          print(f"conversation {sid}: {len(rows)} rows so far", flush=True)
```

- **321**: positions to exclude for this word in this window (2.10).
- **323**: the turn's positions, skipping window position 0 (the sink; `max(a_tok, 1)`), clipping to the window,
  dropping excluded ones.
- **326**: `S[:, pos, qi]` is `(L, |pos|, 5)`; `.max(1)` takes the maximum over positions → `(L, 5)`: the turn score
  (2.11) for every layer and column. Stored as float16 to keep `scores.npy` small (it creates more exact ties; the AUC
  handles ties).
- **327–329**: the labels for M1 (`contains`) and M2 (`evidence`), plus ids for grouping.

So there is **one row per (question, turn)**, for every turn of the conversation, not only the relevant ones (the
negatives of M1 are all the other turns).

```python
331      from jeval_v2.locomo import write_jsonl
332      write_jsonl(out / "rows.jsonl", rows)
333      np.save(out / "scores.npy", np.stack(scores))
334      (out / "metadata.json").write_text(json.dumps({"lens": args.lens, "fold": meta["fold"], "held_out": held_out,
335                                                     "model": args.model, "rows": len(rows)}, indent=2))
```

- **332**: one JSON object per line.
- **333**: `scores.npy`, shape `(rows, L, 5)` float16. Row `i` of the file matches line `i` of `rows.jsonl`.
- **334–335**: a small record of what was read.

### 4.17 `auc(pos, neg)` with tie-averaged ranks (lines 340–347)

```python
340  def auc(pos, neg):
341      """Mann-Whitney AUC with ties counted as half."""
342      pos, neg = np.asarray(pos, float), np.asarray(neg, float)
343      if not len(pos) or not len(neg):
344          return np.nan
345      _, inverse, counts = np.unique(np.concatenate([pos, neg]), return_inverse=True, return_counts=True)
346      ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]  # average rank of each tie group, 1-based
347      return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
```

The Mann–Whitney identity: if you rank all `n_p + n_n` scores together (1 = smallest), then

```
AUC = ( R_pos − n_p(n_p+1)/2 ) / ( n_p · n_n )
```

where `R_pos` is the sum of the positives' ranks. Why: `R_pos − n_p(n_p+1)/2` counts, for each positive, how many
negatives are below it (the subtraction removes the ranks the positives would have among themselves). Ties get the
**average** of the ranks they span, which is the same as counting a tie as half a win.

- **345**: `np.unique` returns the sorted distinct values, `inverse` (for each element, the index of its value in that
  sorted list), and `counts` (how many times each value occurs).
- **346**: for value group `k`, `cumsum(counts)[k]` is the **last** rank of that group; a group of `c` tied values
  occupies ranks `last−c+1 … last`, whose average is `last − (c−1)/2`. Then `[inverse]` hands every element its
  group's average rank.
- **347**: the formula above.

Worked example (from the test), `pos = [2, 3]`, `neg = [1, 2]`:

```
all values       [2, 3, 1, 2]
unique           [1, 2, 3]        counts [1, 2, 1]      cumsum [1, 3, 4]
average ranks    1 → 1,  2 → 3 − (2−1)/2 = 2.5,  3 → 4
per element      [2.5, 4, 1, 2.5]
R_pos = 2.5 + 4 = 6.5;   n_p(n_p+1)/2 = 3
AUC = (6.5 − 3) / (2·2) = 0.875
```

Direct check: pairs (2 vs 1) win, (2 vs 2) half, (3 vs 1) win, (3 vs 2) win → 3.5/4 = 0.875 ✓. This replaced a
quadratic double loop (bug D1 in [08](08_mistakes_and_changes.md)).

### 4.18 `conversation_aucs(rows, scores, measure)` (lines 350–368)

```python
352      by_q = defaultdict(list)
353      for i, r in enumerate(rows):
354          by_q[(r["conversation"], r["question"])].append(i)
355      per_conv = defaultdict(list)
356      for (conv, _), idx in by_q.items():
357          if measure == "visibility":
358              pos = [i for i in idx if rows[i]["contains"]]
359              neg = [i for i in idx if not rows[i]["contains"]]
360          else:
361              pos = [i for i in idx if rows[i]["evidence"] and rows[i]["contains"]]
362              neg = [i for i in idx if rows[i]["contains"] and not rows[i]["evidence"]]
363          if not pos or not neg:
364              continue
365          L, C = scores.shape[1:]
366          per_conv[conv].append(np.array([[auc(scores[pos, l, c], scores[neg, l, c]) for c in range(C)]
367                                          for l in range(L)]))
368      return {c: np.nanmean(v, axis=0) for c, v in per_conv.items()}
```

- **352–354**: group row indices by question.
- **357–362**: the positive/negative split for M1 (2.12) or M2 (2.13).
- **363–364**: skip questions without both groups.
- **365–367**: an `(L, 5)` matrix of AUCs for this question: every layer, every column.
- **368**: per conversation, the mean over its questions → `{conv: (L, 5)}`.

### 4.19 `middle_half(L)` and `gate_stat` (lines 371–379)

```python
371  def middle_half(L):
372      return list(range(L // 4, (3 * L) // 4))  # 0-based indices of layers floor(L/4)+1 .. floor(3L/4)
```

0-based index `i` is layer `i + 1`. For `L = 28`: `range(7, 21)` = indices 7…20 = **layers 8…21**. For `L = 36`:
`range(9, 27)` = **layers 10…27**. Computed and checked by a test.

```python
375  def gate_stat(conv_auc):
376      """G = mean over middle-half layers of [ (AUC_b2 + AUC_b3)/2 - AUC_b0 ], averaged over conversations."""
377      m = np.mean(list(conv_auc.values()), axis=0)
378      mid = middle_half(m.shape[0])
379      return float(np.mean((m[mid, 2] + m[mid, 3]) / 2 - m[mid, 0]))
```

- **377**: mean over conversations → `(L, 5)`.
- **379**: columns 2 and 3 are b2 and b3, column 0 is b0. Exactly 2.16. Because averaging is linear, "mean over
  conversations then the difference" equals "the difference then the mean".

### 4.20 `bootstrap` (lines 382–386)

```python
382  def bootstrap(conv_auc, stat, n, seed):
383      rng = np.random.default_rng(seed)
384      keys = sorted(conv_auc)
385      draws = [stat({i: conv_auc[k] for i, k in enumerate(rng.choice(keys, len(keys)))}) for _ in range(n)]
386      return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
```

- **383**: NumPy's modern seeded generator.
- **384**: sorted keys so the draw is reproducible.
- **385**: `rng.choice(keys, 10)` draws 10 conversation ids **with replacement**. The new dict is keyed by draw number
  `i` (not by id), so a conversation drawn twice appears twice. Compute the statistic; repeat `n = 2000` times.
- **386**: the 2.5th and 97.5th percentiles.

### 4.21 `fold_agreement(paths)` (lines 389–393)

```python
389  def fold_agreement(paths):
390      a0, a1 = (np.load(p)["a"] for p in paths)
391      num = (a0 * a1).sum(-1)
392      den = np.linalg.norm(a0, axis=-1) * np.linalg.norm(a1, axis=-1) + 1e-12
393      return (num / den).mean(0)  # (L, B): mean over tokens
```

- **390**: both lenses, `(V, L, 4, d)` each. Rows align because both folds used the same `readout_tokens` call.
- **391–392**: dot product and norms over the last axis `d` → `(V, L, 4)`; `+ 1e−12` avoids `0/0` for zero vectors
  (layer `L`, bins 1–3).
- **393**: mean over tokens → `(L, 4)`, the formula of 2.17.

### 4.22 `report(args)` (lines 396–422)

```python
397      from jeval_v2.locomo import read_jsonl
398      rows, scores = [], []
399      for d in args.read_dir:
400          rows += read_jsonl(Path(d) / "rows.jsonl")
401          scores.append(np.load(Path(d) / "scores.npy").astype(np.float32))
402      scores = np.concatenate(scores)
403      out = {"rows": len(rows), "conversations": sorted({r["conversation"] for r in rows}),
404             "columns": list(BIN_NAMES) + ["logit_lens"]}
```

- **399–402**: stack both folds' reads. Each conversation appears in exactly one. Rows and scores stay aligned
  because they are concatenated in the same order.
- **403–404**: header info.

```python
405      for measure in ("visibility", "need"):
406          conv = conversation_aucs(rows, scores, measure)
407          mean = np.mean(list(conv.values()), axis=0)
408          entry = {"conversations": len(conv), "auc_by_layer": mean.round(4).tolist()}
409          if len(conv) >= 2:
410              g = gate_stat(conv)
411              entry["G_far_minus_near_middle_half"] = g
412              entry["G_interval_95"] = bootstrap(conv, gate_stat, args.bootstrap, args.seed)
413          out[measure] = entry
```

- **406–408**: per-conversation AUCs, the overall `(L, 5)` curve, rounded.
- **409–412**: G and its interval, computed for both measures (only M1's is used by the gate). At least two
  conversations are needed for a bootstrap to mean anything.

```python
414      v = out["visibility"]
415      if "G_interval_95" in v:
416          passed = v["G_far_minus_near_middle_half"] >= 0.05 and v["G_interval_95"][0] > 0
417          out["gate"] = "PASS" if passed else "FAIL"
418      if args.lens and len(args.lens) == 2:
419          out["fold_agreement_cosine_by_layer_bin"] = fold_agreement(args.lens).round(4).tolist()
420      text = json.dumps(out, indent=2)
421      Path(args.output).write_text(text)
422      print(text)
```

- **416**: the pre-registered rule, word for word: `G ≥ 0.05` and lower bound `> 0`.
- **418–419**: fold agreement if both lenses were passed.
- **420–422**: write and print `report.json`.

### 4.23 `main()` (lines 425–460)

```python
426      parser = argparse.ArgumentParser(description=__doc__)
427      sub = parser.add_subparsers(dest="command", required=True)
428      for name, func in (("fit", fit), ("read", read)):
429          p = sub.add_parser(name)
430          p.add_argument("--model", required=True)
431          p.add_argument("--revision", required=True)
432          p.add_argument("--locomo", required=True, help="locomo10.json")
433          p.add_argument("--device", default="cuda")
434          p.add_argument("--dtype", default="bfloat16")
435          p.add_argument("--context", type=int, default=8192, help="tokens per context or read window")
436          p.set_defaults(func=func)
```

- **426–427**: a parser whose first word must be a sub-command.
- **428–436**: `fit` and `read` share the model flags: model id, exact revision (required: no silent "latest"), data
  path, device, dtype (`bfloat16` default), and `--context` (fit context length, and read window size). `set_defaults(func=…)`
  attaches the function to call.

```python
437          if name == "fit":
438              p.add_argument("--fold", type=int, choices=[0, 1], required=True, help="fit on this fold's conversations")
439              p.add_argument("--contexts", type=int, default=32)
440              p.add_argument("--window", type=int, default=128, help="K, the target window at the context's end")
441              p.add_argument("--cap", type=int, default=256, help="most answer tokens")
442              p.add_argument("--batch", type=int, default=8, help="readout rows per batched backward pass")
443              p.add_argument("--seed", type=int, default=0)
444              p.add_argument("--output", required=True)
445          else:
446              p.add_argument("--lens", required=True, help="npz from fit; read on the other fold")
447              p.add_argument("--output-dir", required=True)
```

- **438–444**: fit-only: fold, 32 contexts, `K = 128`, cap 256, batch 8, seed 0, output path. The defaults **are** the
  registered design.
- **446–447**: read-only: the lens file and an output folder. `read` takes seed and cap from the lens metadata.

```python
448      p = sub.add_parser("report")
449      p.add_argument("--read-dir", nargs="+", required=True, help="read outputs of both folds")
450      p.add_argument("--lens", nargs="*", help="the two fold lenses, for fold agreement")
451      p.add_argument("--bootstrap", type=int, default=2000)
452      p.add_argument("--seed", type=int, default=0)
453      p.add_argument("--output", required=True)
454      p.set_defaults(func=report)
455      args = parser.parse_args()
456      args.func(args)
```

- **449–453**: one or more read folders, zero or more lens files, 2000 bootstrap draws, seed, output.
- **455–456**: parse and dispatch. **459–460** (`if __name__ == "__main__": main()`) make `python -m jeval_v2.horizon_lens …`
  work.

---

## 5. The tests: what each one proves

File: [jeval_v2/tests/test_horizon_lens.py](../jeval_v2/tests/test_horizon_lens.py). Lines 7–8 skip the
torch-dependent tests when torch or transformers is missing.

### 5.0 The helpers

- **`tiny_model` (11–16)**: a random 2-layer Qwen3 with `d = 16`, 50-word vocabulary, **float64** (so gradient
  comparisons can use tolerance `1e−8`), eval mode, frozen weights.
- **`brute` (19–31)**: the slow, obviously-correct reference. For every readout row `k` and **every single target**
  `t'` in the window, rerun the forward pass, backprop the scalar `w_k · h_final,t'`, and add each layer's gradient
  into `out[k, l]`. That is `g` computed from its definition (2.2), one target at a time, with no batching, no
  `is_grads_batched`, no masks.

### 5.1 `test_binned_vjp_matches_brute_force` (34–47), run with batch 1 and batch 3

**Proves:** for `T = 10`, `K = 3`, four readout rows, both layers: `binned_vjp`'s per-bin sums equal the brute-force
gradients summed over that bin's positions, and its pair counts equal `Σ n(t)`. Running with `batch = 3` exercises the
`is_grads_batched` path (rows 0–2 then row 3, a ragged last chunk). Running with `batch = 1` exercises the unbatched
loop.

**Does not prove:** anything about bins 1–3. With the real edges, every position of a 10-token context is in b0
(2.6), so bins 1–3 are all-zero in both the code and the reference: their equality is trivial. Nor does `batch = 1`
test the *fallback* (4.11), because nothing fails on CPU float64.

### 5.2 `test_all_bins_with_full_window_equal_the_standard_lens` (50–60)

**Proves:** with `K = T − 1` (every position after the sink is a target), summing the bins gives exactly E12's
all-target lens `vjp_sums(…, "all")` from [jlens.py](../jeval_v2/jlens.py), and the total pair count is
`5·6/2 = 15`. This ties the new code to the already-validated E12 code: the horizon lens is a **refinement** of the
standard lens, and with the window opened to the full context it collapses back to it. `permute(1, 0, 2)` reorders
`(V, L, d)` to E12's `(L, V, d)`.

### 5.3 `test_bins_and_pair_counts` (63–69)

**Proves**, at a realistic `T = 3000`, `K = 128`: the sink gets bin −1 and 0 pairs; every position with `d < 64`
(including inside the window) is bin 0; `64 ≤ d < 512` is bin 1; `512 ≤ d < 2048` bin 2; `d ≥ 2048` bin 3 (the `[1:]`
skips the sink, which also has `d ≥ 2048`); the last position before the window has 128 targets; the last position
has 1. This is where bins 1–3 are actually tested, but on `bins_for` alone.

### 5.4 `test_conversation_spans_and_token_spans` (72–87)

**Proves:** the character spans from `conversation` slice out exactly each turn's text; turns come in order across
sessions; with "every character is a token" offsets, `turn_token_spans` gives exactly the character spans; and the last
turn of session 1 does not include the `[Session 2` header (the bug D2 regression test).

### 5.5 `test_windows_cut_at_turn_starts_and_cover_everything` (90–96)

**Proves** on the trace in 4.14: first window starts at 0, last ends at 100, none longer than 30, consecutive windows
touch (no gaps, no overlap), every window starts at 0 or a turn start.

### 5.6 `test_excluded_drops_the_word_and_the_token_before_it` (99–103)

**Proves** the exclusion example of 2.10 (`{2, 3, 4, 5}`, case-insensitive) and that `contains` is whole-word and
case-insensitive ("boston" is in "She loves Boston." but "Boston" is not in "Bostonian").

### 5.7 `test_auc_with_ties_and_folds` (106–112)

**Proves:** perfect separation is 1.0, perfect reversal 0.0, all ties 0.5, and the mixed tie case 0.875 (4.17). Also
that `folds` splits 10 ids into two disjoint halves of 5.

### 5.8 `test_middle_half_and_gate_stat` (115–120)

**Proves:** the middle half is layers 8–21 for 28 layers and 10–27 for 36 (matches design.md), and that with b0 = 0.5
and b2 = b3 = 0.6 at every layer, `G = 0.1`.

### 5.9 `test_answer_words_and_readout_tokens` (123–149)

Uses a fake `WordTokenizer` where each space-prefixed word is one token (regex `" ?\S+"`, bug D9 in
[08](08_mistakes_and_changes.md) was a version that split the space off).

**Proves:** `answer_word` returns the turn's casing ("in boston" → "Boston"), only the first content word is tried
("the lake" → `None`); `readout_tokens` with `cap = 1` keeps one answer token and one question, skips the category-5
question, and adds all three fixed kinds with nothing dropped.

### 5.10 What the tests do not cover

- The batched/unbatched **fallback** branch (never triggered).
- Nonzero **bins 1–3 inside `binned_vjp`**. A cheap fix: `monkeypatch.setattr(horizon_lens, "BIN_EDGES", (2, 4, 6))`
  in the brute-force test; `bins_for` reads the module global at call time, so all four bins would then hold sources
  (the shrunk table in 2.6).
- `read` and `report` end to end (covered only by the laptop smoke run, see [07](07_hpc_grab_and_smoke_tests.md)).
- Real tokenizer behaviour on answer words (section 7, risk 2).

---

## 6. How to run it, and what it costs

### 6.1 `run.sbatch`, line by line

```bash
 1  #!/bin/bash
 2  #SBATCH --job-name=jeval-e15-horizon-lens
 3  #SBATCH --gres=gpu:1
 4  #SBATCH --cpus-per-task=8
 5  #SBATCH --mem=96G
 6  #SBATCH --time=12:00:00
 7  #SBATCH --output=jeval-e15-horizon-lens-%j.log
 8  # E15: fit the long-horizon lens on each fold, read it on the other fold, report. A rerun skips finished stages.
 9  set -euo pipefail
```

- **1**: run with bash.
- **2–7**: `#SBATCH` lines are read by Slurm, ignored by bash. Job name; **one GPU** (`--gres=gpu:1`); 8 CPU cores;
  **96 GB host RAM** (the lens accumulators, the `S` tensors in `read`, and model loading); **12 hours** wall clock
  (≈ 5 GPU-hours estimated, with margin); log file named with the job id (`%j`).
- **9**: `-e` stop on the first failing command; `-u` treat unset variables as errors; `-o pipefail` a pipeline fails
  if any part fails (the lesson of bug D12 in [08](08_mistakes_and_changes.md), where `| tail` hid a crash).

```bash
10  # the venv python needs libpython from this module on compute nodes
11  module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
12  : "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
13  cd "${JEVAL_REPO_ROOT}"
14  : "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
15  : "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the output directory for this run}"
16  : "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
17  : "${JEVAL_LOCOMO:?Set JEVAL_LOCOMO to locomo10.json}"
18  : "${JEVAL_LENS_MODEL:?Set JEVAL_LENS_MODEL (primary: the E11 compressor, Qwen/Qwen2.5-7B-Instruct)}"
19  : "${JEVAL_LENS_REVISION:?Set JEVAL_LENS_REVISION to the exact model commit}"
```

- **11**: load the cluster's Python module (default `python/3.13.5`, overridable), because the venv's interpreter
  links against its `libpython`.
- **12–19**: the idiom `: "${VAR:?message}"`. `:` is the do-nothing command; `${VAR:?message}` expands to `VAR`'s
  value, or, if unset or empty, **aborts the script** with `message`. So each line is "this variable must be set".
  **13** moves into the repo so `python -m jeval_v2…` finds the package (with `-m`, the current directory is on the
  import path).

```bash
20  export HF_HOME="${JEVAL_CACHE_DIR}/hf"
21  export HF_HUB_CACHE="${HF_HOME}/hub"
22  # compute nodes have no route to huggingface.co; models are pre-downloaded
23  export HF_HUB_OFFLINE=1
24  mkdir -p "${JEVAL_RUN_DIR}"
```

- **20–21**: Hugging Face cache on scratch (home quotas are small; 7B weights are ~15 GB).
- **23**: never try the network; load only from the cache (the model at the exact revision must be pre-downloaded).
- **24**: create the run folder.

```bash
25  model=(--model "${JEVAL_LENS_MODEL}" --revision "${JEVAL_LENS_REVISION}" --locomo "${JEVAL_LOCOMO}"
26         --context "${JEVAL_CONTEXT:-8192}")
```

- **25–26**: a bash **array** of the shared flags. `"${model[@]}"` later expands to each element as its own argument,
  so paths with spaces survive (bug D10 in [08](08_mistakes_and_changes.md) was zsh not word-splitting a string).
  `${JEVAL_CONTEXT:-8192}` means "use `JEVAL_CONTEXT` if set, else 8192".

```bash
27  for fold in 0 1; do
28    [ -s "${JEVAL_RUN_DIR}/lens-fold${fold}.npz" ] || "${JEVAL_PYTHON}" -m jeval_v2.horizon_lens fit "${model[@]}" \
29      --fold "${fold}" --contexts "${JEVAL_CONTEXTS:-32}" --window "${JEVAL_WINDOW:-128}" --cap "${JEVAL_CAP:-256}" \
30      --batch "${JEVAL_VJP_BATCH:-8}" --seed "${JEVAL_SEED:-0}" --output "${JEVAL_RUN_DIR}/lens-fold${fold}.npz"
31  done
```

- **28**: `[ -s file ]` is true if the file exists and is non-empty. `A || B` runs `B` only if `A` is false. So: "fit
  this fold unless its lens already exists". That is the resume-after-timeout mechanism.
- **28–30**: the fit, with every design constant overridable by an environment variable for smoke tests.

```bash
32  for fold in 0 1; do
33    # the lens fitted on fold f is read on the other fold's conversations
34    [ -s "${JEVAL_RUN_DIR}/read-fold${fold}/scores.npy" ] || "${JEVAL_PYTHON}" -m jeval_v2.horizon_lens read "${model[@]}" \
35      --lens "${JEVAL_RUN_DIR}/lens-fold${fold}.npz" --output-dir "${JEVAL_RUN_DIR}/read-fold${fold}"
36  done
```

- **34–35**: read each lens on the other fold, unless `scores.npy` exists. (`read-fold0` holds fold 1's
  conversations read by fold 0's lens.)

```bash
37  "${JEVAL_PYTHON}" -m jeval_v2.horizon_lens report --read-dir "${JEVAL_RUN_DIR}/read-fold0" "${JEVAL_RUN_DIR}/read-fold1" \
38    --lens "${JEVAL_RUN_DIR}/lens-fold0.npz" "${JEVAL_RUN_DIR}/lens-fold1.npz" --seed "${JEVAL_SEED:-0}" \
39    --output "${JEVAL_RUN_DIR}/report.json"
```

- **37–39**: the report always runs (it is cheap), over both reads and both lenses, 2000 bootstrap draws by default.

### 6.2 Environment and the three runs

From [setup.md](../experiments/exp01_horizon_lens/setup.md): set the usual `jeval_v2/slurm` variables plus
`JEVAL_LOCOMO`, `JEVAL_LENS_MODEL`, `JEVAL_LENS_REVISION`, `JEVAL_RUN_DIR`. Optional overrides (`JEVAL_CONTEXT`,
`JEVAL_CONTEXTS`, `JEVAL_WINDOW`, `JEVAL_CAP`, `JEVAL_VJP_BATCH`, `JEVAL_SEED`) exist for smoke tests only; the
defaults are the registered design.

```bash
# 1. cluster smoke test: Qwen3-0.6B, 1 context per fold, 8 answer tokens, 1 hour
JEVAL_LENS_MODEL=Qwen/Qwen3-0.6B JEVAL_LENS_REVISION=c1899de289a04d12100db370d81485cdf75e47ca \
JEVAL_RUN_DIR=/scratch/$USER/runs/e15-smoke JEVAL_CONTEXTS=1 JEVAL_CAP=8 \
sbatch --account="$JEVAL_ACCOUNT" --partition="$JEVAL_GPU_PARTITION" --time=01:00:00 experiments/exp01_horizon_lens/run.sbatch

# 2. primary: Qwen2.5-7B-Instruct at the E11 revision
JEVAL_LENS_MODEL=Qwen/Qwen2.5-7B-Instruct JEVAL_LENS_REVISION=<E11 commit> \
JEVAL_RUN_DIR=/scratch/$USER/runs/e15-horizon-qwen25-7b-s0 \
sbatch --account="$JEVAL_ACCOUNT" --partition="$JEVAL_GPU_PARTITION" experiments/exp01_horizon_lens/run.sbatch

# 3. replication: the same with Qwen/Qwen3-8B and its own run directory
```

The cluster smoke test is worth doing even though the laptop smoke passed: it is the first time the code meets
bfloat16, CUDA attention kernels and `is_grads_batched` together (see bug 1 below). In practice the job is meant to be
submitted by the GPU-grabbing watcher with [stages_e15_e16.sh](../experiments/hpc/stages_e15_e16.sh) and
[stages_e15_replication.sh](../experiments/hpc/stages_e15_replication.sh); [07](07_hpc_grab_and_smoke_tests.md) explains
that machinery.

### 6.3 Cost (estimates from setup.md, H200; to be checked against the smoke run)

| Stage | What runs | Estimate |
|---|---|---|
| Fit | per context: 1 forward with graph + 1 backward per readout token (≈ 274 = 256 answer + 18 fixed) | ≈ 1 s per 7B backward at 8k → ≈ 5 min per context → 32 × 2 = 64 contexts ≈ **5 GPU-hours** |
| Fit memory | activations kept for the backward passes | ≈ 35–40 GB |
| Read | forward passes only, ≈ 30 windows in total | minutes |
| Report | CPU | minutes |
| Request | | 12 h, 96 GB host RAM |
| Disk | two fold lenses | ≈ 450 MB each (`274 × 28 × 4 × 3584 × 4 bytes ≈ 440 MB`) |

The arithmetic: 274 backward passes × 1 s ≈ 4.6 min per context; 64 contexts ≈ 4.9 h. Batching 8 rows per backward
shares graph traversal but not FLOPs, so the FLOP cost is the same either way.

### 6.4 Outputs

| File | Contents |
|---|---|
| `lens-fold{0,1}.npz` | `a` (tokens × layers × 4 bins × d), `w`, `token_ids` |
| `lens-fold{0,1}.metadata.json` | fit conversations, contexts, pair counts per bin, tokens, dropped words |
| `read-fold{0,1}/rows.jsonl`, `scores.npy` | per (question, turn): labels, and turn scores per layer for 4 bins + logit lens |
| `report.json` | M1 and M2 AUC curves, `G` and its interval, the gate, fold agreement |

Copy `report.json` and the two metadata files back for [results.md](../experiments/exp01_horizon_lens/results.md).
Sanity checks to do first when the results arrive: `pairs_per_bin` should be `[522240, 1835008, 6291456, 24641536]`
per fold; at layer `L` the b1–b3 columns should be exactly 0.5 and the b0 column should equal the logit-lens column
(2.7).

---

## 7. Bugs and risks found while writing this chapter

> **Update: what was fixed after this chapter was written (before any cluster run).** Line numbers and some
> quoted code above show the earlier version.
> - **Fallback (bug 1): fixed.** Once unbatched, `binned_vjp` runs a plain backward pass (`grad_outputs=cot[0]`,
>   no `is_grads_batched`) and adds the row axis back. It prints a line to the job log when it falls back.
>   The batch=1 test now exercises this path.
> - **Numbers and multi-token words (bug 2): fixed.** An answer word is used only if `" " + word` is a single
>   token; years and other multi-token words are skipped. A test with a digit-splitting tokenizer checks it.
> - **Empty bins (bug 3): fixed.** `auc` returns NaN when any score is NaN, so the 2048+ column of the smoke
>   run is now missing (null in `report.json`) instead of a fake 0.5, and a gate that needs it reads
>   `INCOMPLETE`.
> - **Speaker prefix (bug 4): fixed.** `contains` and `answer_word` look at the turn without `Speaker: `
>   (new helper `content`); the image caption is kept.
> - **Token after the word (bug 5): fixed.** `excluded` drops the word's tokens and the tokens just before and after.
> - **Far-bin tests (bug 6): fixed.** A new test shrinks `BIN_EDGES` to (2, 4, 6) and checks all four bins
>   against the brute-force Jacobian, batched and unbatched.
> - **Half-written lens, revision check (bug 7): fixed.** `fit` writes `*.partial.npz` and renames it at the
>   end; `read` refuses a lens fitted on another model revision.
> - Still as described: the 10-conversation bootstrap, the fixed-word label overlap.
> The design file ([design.md](../experiments/exp01_horizon_lens/design.md)) records these changes as made
> before any run.

None of these has been seen on the cluster, because nothing has run there. Ordered by how much they could hurt.

1. **The `is_grads_batched` fallback is not a real fallback** (lines 186–195). After a failure it retries with one
   row but still passes `is_grads_batched=True`, so a `vmap`-related failure repeats and the job crashes. It only
   helps with out-of-memory errors. The laptop smoke test ran on CPU/float32 where the batched path works, so it
   could not catch this. Fix: when unbatched, call `autograd.grad` with `grad_outputs=cot[0].contiguous()` and no
   `is_grads_batched`, then restore the leading axis. Consequence if unfixed: a loud crash in the first context, not a
   wrong number. The 1-hour cluster smoke run would reveal it.
2. **Numeric answer words read the space token.** Qwen's pre-tokenizer splits digits one at a time with no leading
   space (pattern `\p{N}`; verified in the cached Qwen3-0.6B `tokenizer.json`, where `Ġ2` is not even in the
   vocabulary). So `" 2022"` tokenizes as `" "`, `"2"`, `"0"`, `"2"`, `"2"`, and `encode(" " + word)[0]` is the bare
   space token for every numeric answer word ("2022", "1999", …). All such questions then share one meaningless
   readout row whose `word` is whichever number came first. Answers whose first content word is a year exist in
   LoCoMo's temporal category. Fix: skip answer words whose first token decodes to whitespace (or require the word to
   start with a letter), and record how many were skipped. Related, smaller: multi-token words are read by their first
   piece (" Mel" for "Melanie" is also " Mel" for "Melbourne"); this is by design but worth knowing.
3. **An empty bin gives a NaN lens** (line 234: `0/0`). Not reachable at `T = 8192`. It is what happened in the
   1,200-token laptop smoke run for the 2048+ bin. The "exactly 0.5" that bin showed is an artefact: NaN scores, which
   recent NumPy's `np.unique` collapses into one tie group, so every AUC is a 0.5 tie. The fold-agreement cosine for
   that bin would be NaN. Harmless for the real run; misleading if someone ever runs shorter contexts.
4. **Speaker names and image captions are part of the "turn text".** `contains` and `answer_word` look at the rendered
   `"Speaker: text [shared image: …]"` line. If an answer word is a speaker's name, every turn by that speaker becomes
   an M1 positive, and the speaker-name tokens are excluded from it, so M1 would partly measure speaker identity. Likely
   rare (LoCoMo questions are *about* the two speakers, answers are usually other things), but it is not filtered.
5. **The token right after the word is not excluded.** Previous-token attention heads copy a token's identity into
   the next position, so `"."` right after " Boston" may carry "Boston" without any memory-like signal. This inflates
   M1 for every column (b0, far bins, logit lens) alike, so the gate (a difference) is less affected, but absolute M1
   values will look better than "readable beyond the word's own position" deserves.
6. **The tests never put a gradient into bins 1–3 of `binned_vjp`** (5.1, 5.10). The bin assignment is tested
   separately, so a real bug is unlikely, but monkeypatching `BIN_EDGES` to `(2, 4, 6)` would close the gap for free.
7. **The bootstrap has only 10 conversations.** Percentile intervals from 10 units tend to be too narrow. The design
   accepts this; read the interval as approximate.
8. **Resume relies on "file non-empty".** If the job is killed while `np.savez` is writing, a truncated
   `lens-fold*.npz` is non-empty, the rerun skips the fit, and `read` crashes on the corrupt file (or on the missing
   metadata, which is written after the npz). Fix by hand: delete the partial file. Same for `scores.npy`.
9. **Small things.** `read` checks the model name but not the revision. If a measure has zero usable conversations,
   `np.mean([])` gives NaN and `report.json` contains a bare `NaN` (not strict JSON). A fixed word that is also an
   answer token loses its `rule/hedge/neutral` label in the metadata (E16 matches by id, so it still works). Line 299
   is missing a space (`qs =[`).
10. **Precision.** The backward runs in bfloat16 through 28 layers; per-bin sums are then done in float32/float64.
    Far-bin gradients are small, so bf16 rounding is a larger *relative* error there than in b0. The fold-agreement
    cosine is the check: if far bins agree poorly across folds, this (or plain noise) is why.

---

## 8. Cheat sheet

```
w_v        = γ ⊙ W_U[v]                                       (norm weight folded into the unembedding row)
g_v(l,t)   = Σ_{t'∈W} ∂(w_v · h_final,t') / ∂h_l,t              (one VJP per token, cotangent w_v on the window)
d(t)       = (T − K) − t                                      (distance to the window start)
bins       = d<64 (incl. inside W) | 64–511 | 512–2047 | 2048+ ;   t = 0 excluded
n(t)       = K before W,  T − t inside W,  0 at t = 0
a_v(l,b)   = Σ_ctx Σ_{t∈b} g_v(l,t)  /  Σ_ctx Σ_{t∈b} n(t)      (average over pairs in the bin)
s(t)       = a_v(l,b) · h_l,t   (and w_v · h_l,t for the logit lens), z-scored over positions 1..T−1
turn score = max over the turn's positions, minus the word's tokens and the token before each
M1         = AUC(turns containing w  vs  turns not containing w)        per question
M2         = AUC(evidence turns with w  vs  other turns with w)         per question
aggregate  = mean over questions in a conversation, then mean over conversations
G          = mean_{l = ⌊L/4⌋+1 … ⌊3L/4⌋} [ (AUC_b2 + AUC_b3)/2 − AUC_b0 ]     (M1)
PASS       ⇔ G ≥ 0.05  and  bootstrap 95% lower bound > 0   (Qwen2.5-7B; Qwen3-8B = replication)

T = 8192, K = 128, 32 contexts/fold, ≤ 256 answer tokens + 18 fixed, 2 folds × 5 conversations
pairs per context per bin: 16,320 | 57,344 | 196,608 | 770,048
Near pairs dominate the standard lens by SIZE (identity path, decay), not by COUNT (1.6% at T = 8192).
Status: not run. No results yet.
```
