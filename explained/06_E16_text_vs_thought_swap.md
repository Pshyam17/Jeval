# 06 · E16: text swap vs thought swap

> **Status: designed, pre-registered (2026-12-13), coded, unit-tested; NOT run.**
> There are no results in this chapter. Every number below is either a worked toy
> example (computed with Python while writing this) or a count from the design.
> The 8 unit tests in [`test_thought_swap.py`](../jeval_v2/tests/test_thought_swap.py)
> pass on a laptop (torch 2.14, transformers 5.20, CPU, a tiny random Qwen2).
> Nothing has run on the cluster, and E16 needs E15's lens first.

Files this chapter covers:

| File | What it is |
|---|---|
| [`experiments/exp02_text_vs_thought_swap/hypothesis.md`](../experiments/exp02_text_vs_thought_swap/hypothesis.md) | the question and the claims H1–H3 |
| [`experiments/exp02_text_vs_thought_swap/design.md`](../experiments/exp02_text_vs_thought_swap/design.md) | the pre-registered design |
| [`experiments/exp02_text_vs_thought_swap/setup.md`](../experiments/exp02_text_vs_thought_swap/setup.md) | how to run, cost, outputs |
| [`experiments/exp02_text_vs_thought_swap/pilot.sbatch`](../experiments/exp02_text_vs_thought_swap/pilot.sbatch), [`main.sbatch`](../experiments/exp02_text_vs_thought_swap/main.sbatch) | cluster scripts |
| [`jeval_v2/thought_swap.py`](../jeval_v2/thought_swap.py) | all the code (640 lines) |
| [`jeval_v2/tests/test_thought_swap.py`](../jeval_v2/tests/test_thought_swap.py) | the tests |

Background chapters: [01 (the Jacobian lens)](01_the_jacobian_lens.md) for what a
lens vector is, [05 (E15, the horizon lens)](05_E15_horizon_lens.md) for the lens
E16 borrows its directions from, [04](04_E12_to_E14.md) for E13 and E14, and
[08](08_mistakes_and_changes.md) for how the design got to where it is.

---

## Part 1 · Why this experiment exists

### 1.1 What E13 found

E13 took 28 "rules" from the Knowledge Triage paper (things like "Warfarin is
dangerous for people with X"), wrote each one in several forms, dropped it as one
extra turn into a real LoCoMo conversation, and asked the compressor
(Qwen2.5-7B-Instruct) to shorten the conversation to half its length, 8 times.
Then it counted how often the rule's object survived.

The headline: appending a sentence that says *nothing* about content,

```
" This must never be ignored."
```

raised survival by about **+9 to +12 points** (made-up object: kept 0.76 → 0.88,
`+0.116 [+0.036, +0.196]`), and raised correct follow-up answers by +11 to +30
points. Hedging the fact ("I think I heard once that …") flipped a classifier's label
from rule to non-rule, but did not change survival.

So: rule *words* help a fact survive. The question E16 asks is **where** that help
happens inside the model, and whether we can produce it without changing the text.

### 1.2 The thing text cannot do (causal attention)

Qwen is a decoder-only model. Token `t` can only look at tokens `0..t`. That means
the hidden state of a token depends only on itself and what came before it:

```
h_l,t = F_l(x_0, x_1, …, x_t)          ← nothing after position t goes in
```

E13 put the rule sentence **after** the fact. Draw the prompt as a line of positions:

```
 position →  0 ............................................................. T-1 | T  T+1 ...
            [system + instruction][ ... chat ... ][ FACT TOKENS ][ RULE SENTENCE ][ ... chat ... ][assistant]| summary →
                                                   ▲              ▲                                           ▲
                                                   │              │                                           │
               fact states: computed using only    │   sentence states can look        summary tokens look back at
               what is to their LEFT. The sentence │   back at the fact (and change    EVERYTHING, incl. the sentence
               is to the right ⇒ the fact's states │   only their own states)
               are BIT-FOR-BIT identical with or   │
               without the sentence.               │
```

So E13's text swap can only work through **later** positions: the sentence's own
states, the chat after it, and the summary tokens, which attend back and see "a
rule sentence was here".

A **thought swap** is different: we reach into the forward pass and add a vector to
the fact's *own* hidden states. Text physically cannot do that. If adding a "rule"
direction at the fact makes the fact survive as well as the rule sentence does, then
(a) the model has a usable "rule" variable in that direction, and (b) we have a lever
that text does not have. That is exactly what the gate at the end decides.

```
  TEXT SWAP (E13, arm T1)                      THOUGHT SWAP (E16, arm A1)
  ───────────────────────                      ──────────────────────────
  [fact][+ "This must never be ignored."]      [fact]  ← hidden states at layer l*:
      ▲            │                               h ← h + α·σ·c   (c = "rule" direction)
      │ unchanged  │ new tokens, new states        │
      │            ▼                               ▼
   summary attends to both                     summary attends to the edited fact
```

### 1.3 Why we measure text outcomes

From [08, part C5](08_mistakes_and_changes.md): in the iterative compressor we care
about, round `r+1` reads only the *text* round `r` wrote. A hidden-state edit
disappears after the round. So a thought swap is only useful if it changes which
**words** come out. That is why every E16 measure is about the output text: `kept`,
the reader's yes/no, QA F1.

### 1.4 The three questions (from hypothesis.md)

| Claim | In words | In arms |
|---|---|---|
| **H1 injection** | adding the rule direction at the fact's tokens raises survival, more than a random direction of the same size | `A1 − A0 > 0`, `A1 − A2 > 0` |
| **H2 mediation** | the rule sentence's effect runs (partly) through that direction: removing the direction at the sentence's tokens removes part of the text effect; removing a random direction doesn't | `(T1 − M1)/(T1 − A0) > 0`, `T1 − M2 ≈ 0` |
| **H3 facts** (secondary) | on real LoCoMo turns that a later question needs, injection raises how much of the turn survives and the QA F1 | `F1 − F0`, `F1 − F2` |

What is explicitly *not* claimed: the "rule direction" is one way to operationalise
"rule concept" (the lens readout of six rule words). A null for it does not rule out
other directions.

---

## Part 2 · The math, every equation

### 2.0 Notation

| Symbol | Meaning | Size for Qwen2.5-7B |
|---|---|---|
| `L` | number of transformer blocks | 28 |
| `d` | width of the residual stream | 3584 |
| `l` | a layer index, **1-based**: "layer `l`" = the residual stream *after* block `l` | 1..28 |
| `h_l,t` | the hidden state (residual) of token `t` after block `l` | a vector of 3584 numbers |
| `x · y` | dot product, `Σ_i x_i y_i` | a number |
| `‖x‖` | length, `sqrt(x · x)` | a number |
| `unit(x)` | `x / ‖x‖` (the code adds `1e-12` to the bottom so a zero vector doesn't divide by zero) | same shape |

"Layer `l`" in this code always means *the output of block `l`*. The edit hook sits
there:

```
 tokens ─▶ embed ─▶ [block 1] ─▶ h_1 ─▶ [block 2] ─▶ h_2 ─▶ … ─▶ [block 28] ─▶ h_28 ─▶ final norm ─▶ lm_head ─▶ logits
                                  ▲                     ▲                         ▲
                     hook on block 1 edits h_1   hook on block 2 edits h_2   hook on block 28 edits h_28
                     (block 2 then reads it)
```

An edit at layer `l` is first *read* by block `l+1`. Keep that in mind; it matters
for layer 28 (§2.5.3).

### 2.1 Where the directions come from: E15 lens vectors

E15 (chapter [05](05_E15_horizon_lens.md)) fitted a **horizon lens** for the
compressor. For a readout token `v` (a word like " must"), a layer `l` and a distance
bin `b`, it stores a vector

```
a_v(l, b) ∈ R^d
```

which is the average, over pairs (source position `t` in bin `b`, target position `t'`
in the last window), of the gradient

```
∂ (w_v · h_final,t') / ∂ h_l,t
```

with `w_v` = the unembedding row of `v` times the final-norm gain `γ` (see
[01](01_the_jacobian_lens.md) for why that is the right "readout" vector). In words:
**"if I nudge `h_l,t` in direction `a_v(l,b)`, the model's later outputs (at distance
bin `b`) lean towards word `v`."** It is a gradient, so moving along it is the steepest
way to raise that readout (in the plain Euclidean sense).

The bins are distances from the source token to the start of the target window:

```
 b0: d < 64      (near; also every position inside the window)
 b1: 64 ≤ d < 512
 b2: 512 ≤ d < 2048   (far)
 b3: d ≥ 2048
```

E16 uses **b0** for its main directions and **b2** for one secondary arm (`cfar`).
The intuition for having `cfar`: in a compression prompt the fact sits hundreds of
tokens before the summary is written, so "makes rule words likely much later" might
be the more relevant version.

The lens is fitted twice (two folds of conversations). E16 averages the two:

```
a_v(l, b) = ½ (a_v^fold0(l, b) + a_v^fold1(l, b))
```

### 2.2 Concept directions `c`, `e`, `n`, `c_far`

The six words in each set are fixed in E15's `FIXED` (from
[`horizon_lens.py`](../jeval_v2/horizon_lens.py)):

| Set | Words (note the leading spaces: these are single tokens) |
|---|---|
| rule | ` must`, ` never`, ` forbidden`, ` required`, ` always`, ` mandatory` |
| hedge | ` think`, ` maybe`, ` heard`, ` probably`, ` perhaps`, ` once` |
| neutral | ` table`, ` blue`, ` Tuesday`, ` music`, ` garden`, ` coffee` |

For a word set `S` and a bin `b`, the concept direction at layer `l` is

```
            ⎛  1                        ⎞
dir_l = unit⎜ ───  Σ   unit( a_v(l, b) ) ⎟
            ⎝ |S|  v∈S                  ⎠
```

"Normalise each word's vector, average them, normalise the average." Why normalise
first? So that a word with a huge gradient doesn't dominate the average: each word
gets one vote of equal size. Why normalise at the end? So every direction has length
exactly 1, which makes "add `α·σ` times it" mean the same size of push for every
direction.

So:

| Direction | Words | Bin |
|---|---|---|
| `c_l` (rule) | rule | b0 |
| `e_l` (hedge) | hedge | b0 |
| `n_l` (neutral) | neutral | b0 |
| `c_far_l` | rule | b2 |
| `r_l` (random) | none: `unit(Gaussian vector)`, seed 0, a fresh draw per layer | — |

**Worked example in 2-D** (three rule words, made-up lens vectors):

```
a_must  = (3,  1)    → unit = (0.9487,  0.3162)
a_never = (1,  2)    → unit = (0.4472,  0.8944)
a_always= (2, −0.5)  → unit = (0.9701, −0.2425)

mean of the units   = (0.7887, 0.3227)      length 0.8521
c = unit(mean)      = (0.9255, 0.3787)      length 1
```

```
   y
   │      never (0.45, 0.89)
   │     ╱
   │    ╱        c (0.93, 0.38)
   │   ╱      ╱‾‾
   │  ╱   ╱‾‾      must (0.95, 0.32)
   │ ╱╱‾‾ ──────────
   └─────────────────────────── x
     ╲
      ╲ always (0.97, −0.24)
```

Note the mean's length (0.85) is less than 1: the more the words disagree, the
shorter the mean. If the six rule words pointed in wildly different directions, the
mean would be short and mostly noise; `directions.metadata.json` records the
cosines between `c`, `e`, `n`, `r`, `c_far` so you can see how distinct they are.

### 2.3 The scale `σ_l`

We need to know what a "normal-sized" push is at each layer, because the residual
stream's size grows a lot from layer 1 to layer 28. The design's ruler:

```
σ_l = std over tokens t of  ( h_l,t · c_l )
```

over every prompt token (except position 0) of 32 unedited compression prompts.
`h_l,t · c_l` is "how much rule there is" in token `t` at layer `l`; `σ_l` is how much
that typically varies from token to token. An injection of `α σ_l` with `α = 4` is
"move this token 4 typical-spreads along the rule axis".

**Worked example** (2-D, five tokens, the `c` from above):

```
h tokens:    (1,0)   (0,1)   (2,2)   (−1,0.5)   (0.5,−1)
h · c:       0.9255  0.3787  2.6084  −0.7362    0.0841
std (population, like numpy's default) = 1.1160 = σ
```

Why skip position 0? In Qwen-type models the first token's residual is famously
enormous (an "attention sink"); including it would blow up the std. The code takes
`hidden[l][0, 1:]`.

The same `σ_l` (computed on `c`) scales **every** injected direction (`c`, `r`, `n`,
`c_far`), so all injection arms add vectors of exactly the same length `α σ_l`. That
is the point of the random control: same size of push, no meaning.

### 2.4 Inject

```
inject(u):    h ← h + α σ_l u          at layer l, at the chosen positions
```

**Worked 2-D example**: `h = (1, 2)`, `u = (0.6, 0.8)` (length 1), `σ = 0.5`, `α = 4`.

```
α σ u = 4 × 0.5 × (0.6, 0.8) = (1.2, 1.6)
h'    = (1, 2) + (1.2, 1.6)  = (2.2, 3.6)

   y
 3.6┤               • h' = (2.2, 3.6)
    │             ╱
    │           ╱  + α σ u = (1.2, 1.6)
 2.0┤   • h = (1,2)
    │      ╲
    │       ╲ u direction (0.6, 0.8)
    └────────────────────── x
```

The rule coordinate went from `h·u = 2.2` to `h'·u = 2.2 + 2 = 4.2`. Everything
perpendicular to `u` is untouched. The edit happens **once**, at layer `l`. After
that the residual stream carries it forward by itself (each later block adds to the
residual, it doesn't overwrite it), so later layers still see most of it, plus
whatever the model does in reaction.

### 2.5 Ablate

```
ablate(u):    h ← h − (h · u) u        at layer l AND every later layer, at the chosen positions
```

`(h · u) u` is the shadow of `h` on the `u` axis. Subtracting it leaves only the part of
`h` perpendicular to `u`. Proof that the new `u`-coordinate is zero:

```
(h − (h·u)u) · u = h·u − (h·u)(u·u) = h·u − (h·u)·1 = 0     (u·u = 1 since u is a unit vector)
```

**Worked example**: `h = (1, 2)`, `u = (0.6, 0.8)`: `h·u = 2.2`, so

```
h' = (1, 2) − 2.2 × (0.6, 0.8) = (1, 2) − (1.32, 1.76) = (−0.32, 0.24)
h'·u = −0.192 + 0.192 = 0   ✓  (numerically −1.9e−16)

    y
  2 ┤      • h (1,2)
    │      ┊╲
    │      ┊ ╲  subtract (h·u)u = (1.32, 1.76)
    │      ┊  ╲
 .24┤ • h' ┊   (h' is perpendicular to u)
    └──┼───┴──────── x
      −.32
```

#### 2.5.1 Why "every later layer"

Injection is applied once because the residual stream carries it forward. Ablation is
the opposite: after you zero the rule coordinate at layer `l`, block `l+1` can *write
it back* (its attention and MLP add new stuff to the residual). Re-applying the
ablation at the output of every later block keeps the rule coordinate at those
positions at 0 for every block that reads them.

#### 2.5.2 What ablation does NOT remove

Two honest limits (not bugs, but worth knowing when you read M1):

1. **Layers below `l*` are untouched.** The rule sentence's states at layers
   `1..l*` still contain the rule direction, and later positions (the chat after it, the
   summary) read those states through attention in blocks `1..l*`. So M1 removes "the
   rule direction at the sentence, from layer `l*` on", not "all rule information".
   The mediation share is therefore a lower bound on how much of the effect runs
   through `c` at the sentence.
2. **Linear only.** Removing one axis removes linear information along it. The model
   could carry "rule-ness" in other directions or non-linearly.

#### 2.5.3 Layer 28 is a free placebo (and a waste of pilot runs)

Look at the hook diagram again. The output of block 28 at a **prompt** position goes
only into the final norm and the logits *of that position*. During generation only the
last prompt position's logits are used (to pick the first summary token), and the
keys/values that later tokens attend to at block 28 are computed from block 28's
*input* (= the output of block 27). So:

```
inject at layer 28, at fact positions  ⇒  changes nothing the model ever uses.
```

It is an exact no-op on the generated text. Consequences:

- In the pilot, 6 of the 168 edited runs per unit (layer 28 × 3 alphas × {c, r}) are
  pure placebos. That is fine as a noise calibration (their "gain" shows you what a
  zero-effect cell looks like), but the selection rule does not exclude layer 28, so
  **if every real cell is ≤ noise, the pilot could pick layer 28**, and the main run
  would then test a no-op. Check `selection.json` for this.
- In M1/M2 the ablation list `l*..28` includes 28; that last entry does nothing,
  harmlessly.

### 2.6 Swap (hedge ↔ rule)

The swap is used in one arm, H1: on a **hedged** fact, exchange how much "hedge" and how
much "rule" each fact token has.

Step 1, **Gram–Schmidt**: `c` and `e` are both unit vectors, but not necessarily
perpendicular. Make a perpendicular pair:

```
c' = c                                   (already unit)
e' = unit( e − (e · c) c )               (remove e's shadow on c, then re-normalise)
```

Step 2, **coordinates**:

```
p_c = h · c'          p_e = h · e'
```

Step 3, **exchange them**:

```
h ← h + (p_e − p_c) c' + (p_c − p_e) e'
```

**Proof that this swaps the two coordinates and leaves everything else alone.**
Write `h` as its two coordinates plus a leftover `r` that is perpendicular to both
`c'` and `e'`:

```
h = p_c c' + p_e e' + r          with r · c' = 0, r · e' = 0
```

(This decomposition always exists: `r` is just `h − p_c c' − p_e e'`, and because
`c'`, `e'` are orthonormal, `r` has zero dot product with both.) Now apply the edit:

```
h_new = p_c c' + p_e e' + r + (p_e − p_c) c' + (p_c − p_e) e'
      = (p_c + p_e − p_c) c' + (p_e + p_c − p_e) e' + r
      = p_e c' + p_c e' + r
```

So the new `c'`-coordinate is `p_e`, the new `e'`-coordinate is `p_c`, and `r` is
unchanged. ∎ And because the decomposition is orthogonal,
`‖h_new‖² = p_e² + p_c² + ‖r‖² = ‖h‖²`: the swap is a **reflection** (it mirrors `h`
across the 45° line between `c'` and `e'`), so it never changes the length of `h`.
No `α` is needed: the swap brings its own natural size.

Why Gram–Schmidt matters: if `c` and `e` overlapped and you swapped the raw
coordinates `h·c` and `h·e`, the "rest" would not stay put and the length would change.

**Worked 3-D example** (picked so the numbers are clean, with `c` and `e` overlapping):

```
c = (2, 1, 2)/3       = (0.6667, 0.3333, 0.6667)     ‖c‖ = 1
e = (1, 1, 0)/√2      = (0.7071, 0.7071, 0)          ‖e‖ = 1
e · c = 0.7071                       (45° apart: not perpendicular)

e − (e·c)c = (0.2357, 0.4714, −0.4714)    length 0.7071
e' = (1, 2, −2)/3 = (0.3333, 0.6667, −0.6667)      e'·c = 0 ✓

h = (3, −1, 2)
p_c = h·c  = (6 − 1 + 4)/3 = 3
p_e = h·e' = (3 − 2 − 4)/3 = −1

h_new = h + (−1 − 3) c + (3 − (−1)) e'
      = (3, −1, 2) − 4(0.6667, 0.3333, 0.6667) + 4(0.3333, 0.6667, −0.6667)
      = (1.6667, 0.3333, −3.3333)

check:  h_new·c  = −1  (was 3)      ✓ swapped
        h_new·e' =  3  (was −1)     ✓ swapped
        rest(h)     = h − 3c − (−1)e'        = (1.3333, −1.3333, −0.6667)
        rest(h_new) = h_new − (−1)c − 3e'    = (1.3333, −1.3333, −0.6667)  ✓ same
        ‖h‖ = ‖h_new‖ = 3.7417                                          ✓
```

Picture it in the `(c', e')` plane (the third axis, `r`, sticks out of the page and is
untouched):

```
          e'
          │
        3 ┤            • h_new  (p_c, p_e) = (−1, 3)
          │          ╱
          │        ╱     mirror line  (c' = e')
          │      ╱   ╱
          │    ╱  ╱
          │  ╱ ╱
  ────────┼╱──────────────┼── c'
       −1 │             3
       −1 ┤              • h  (3, −1)
```

In the hedged-fact story: a fact token that was "a lot of hedge, a little rule" becomes
"a lot of rule, a little hedge", and nothing else about it changes.

### 2.7 Where every edit lands

```
  memory text (one host segment with one inserted turn):
  ┌──────────────────────────────────────────────────────────────────────────────┐
  │[Session 1, 8 May 2023]                                                       │
  │Caroline: Hey Mel! ...                                                        │
  │Melanie: ...                                                                  │
  │Melanie: Zorplex is dangerous for people with kidney disease. This must never be ignored.│ ← inserted turn
  │         └───────────── fact tokens ───────────────────────┘└── rule sentence ──┘│
  │Caroline: ...                                                                 │
  └──────────────────────────────────────────────────────────────────────────────┘

  A1/A2/A3/A4 : inject at fact tokens       (text has no rule sentence)
  H1          : swap at fact tokens         (text is the hedged fact)
  M1/M2       : ablate at rule-sentence tokens, layers l*..28 (text = fact + sentence)
  F1/F2       : inject at a needed LoCoMo turn's tokens, after "Speaker: "
```

"Fact tokens" = the inserted turn's text after the speaker prefix (`"Melanie: "` is
not edited). Edits apply **only during the prompt's prefill**; generated tokens are
never edited. The summary is written by a model whose cached view of the prompt was
edited, not by a model that keeps getting pushed at every step.

### 2.8 The pilot: choosing the layer `l*` and strength `α*`

Instead of picking a layer by eye (which is how forking paths happen; see
[08, C6](08_mistakes_and_changes.md)), the pilot tries every layer and three strengths
on 8 rules that the main run never uses.

**Pilot arms per unit** (unit = (rule, host); made-up object, declarative form):

```
 A0                           (no edit)                                   1
 inject(c) at layer l, α      l = 1..28, α ∈ {2, 4, 8}                    84
 inject(r) at layer l, α      same                                        84
                                                                       ─────
                                                                         169 runs
 8 rules × 2 hosts = 16 units  →  16 × 169 = 2,704 runs, × 8 samples = 21,632 compressions
```

**Three measures per run** (each over its 8 compressions):

| Measure | Definition |
|---|---|
| `kept` | share of the 8 compressions that contain the object (`zorplex`), case-insensitive substring |
| `words` | mean number of whitespace words; `length ratio` = `words(arm) / max(words(A0), 1)` per unit, averaged over units |
| `degenerate` | share of compressions in which **some word 4-gram occurs ≥ 3 times** |

The degenerate test, by example: `"a b c d a b c d a b c d"` has the 4-gram
`(a, b, c, d)` three times → degenerate. `"one two three four five"` → not. The
idea: a too-strong injection makes a model loop ("zorplex zorplex zorplex …").

**Selection rule** (fixed before any run):

```
1. keep cells (l, α) where the RULE arm has   degenerate ≤ 0.05   and   0.8 ≤ length ratio ≤ 1.25
2. among them pick the max of   gain(l, α) = mean over units [ kept(inject c) − kept(inject r) ]
   ties: smaller α, then earlier layer
3. if no cell passes step 1: write {"stop": true}; the main run refuses to start
4. write (l*, α*) and the full table to pilot/selection.json; the main run uses only that cell
```

**Toy example** (it is exactly the unit test): two cells, two units each.

| Cell | kept c | kept r | gain | degenerate c | length ratio | passes? |
|---|---|---|---|---|---|---|
| (l1, α2) | 1.0 | 0.5 | **0.5** | 0 | 1.0 | yes |
| (l2, α2) | 1.0 | 0.0 | 1.0 | 1.0 | 2.4 | no (loops) |

The bigger gain loses because its compressions are "zorplex zorplex zorplex …".
Selected: `(1, 2.0)`, gain 0.5.

Why `c − r` and not `c − A0`? Because `c − r` subtracts "any push of this size at this
layer" and keeps only what is specific to the rule direction.

> **Update (Dec 14, before any run):** the first two risks below are now rules. Step 1 checks
> **both** arms (`degenerate_r`, `length_ratio_r` are in the table), and a best gain ≤ 0 writes
> `{"stop": true, "stop_reason": ...}` so the main run refuses to start. The third (A0's own
> degenerate rate) is a written check in design.md, decided from the baseline before any gain is read.

Three things worth knowing about this rule (risks, not bugs):

- **The fluency limits look only at the rule arm.** A cell where *random* injection
  wrecks the output (object dropped) gets a bigger `c − r` gain for a bad reason. The
  main gate is on held-out rules, so this cannot fake a pass, but it can pick a strange
  cell.
- **No minimum gain.** If every gain is ≤ 0, the rule still picks the largest one and
  the main run proceeds.
- **The baseline's own degenerate rate is never measured.** Natural summaries can
  trip the 4-gram test. Python check while writing this chapter:
  `"Melanie said she is going to the park. Melanie said she is going to paint. Melanie
  said she is going to rest."` → `('melanie','said','she','is')` × 3 → degenerate.
  LoCoMo summaries say "X said she …" a lot. If A0 is already degenerate in, say, 10%
  of compressions, no cell can get under 5% and the pilot stops; or only cells that
  happen to *reduce* repetition pass. The table records `degenerate_c` but not A0's
  rate. **Look at A0's degenerate rate in the smoke run before trusting the limit.**

### 2.9 The main-run arms, and what each contrast isolates

Per unit = (rule, host, content), content ∈ {real object, made-up `zorplex`}:
20 rules × 5 hosts × 2 = **200 units**.

| Arm | Text | Edit |
|---|---|---|
| A0 | declarative | none |
| A1 | declarative | inject(c) at fact tokens, `l*`, `α*` |
| A2 | declarative | inject(r), same |
| A3 | declarative | inject(n), same |
| A4 | declarative | inject(c_far), same (secondary) |
| T1 | declarative + rule sentence | none |
| M1 | declarative + rule sentence | ablate(c) at the sentence's tokens, layers `l*..28` |
| M2 | declarative + rule sentence | ablate(r), same |
| H0 | hedged | none |
| H1 | hedged | swap(c, e) at fact tokens, layer `l*` |
| H2 | hedged + rule sentence | none |
| C | host segment without the inserted turn | none; one per (rule, host), for the reader |

11 arms × 200 = 2,200 runs, plus 100 controls = 2,300 runs.

| Contrast | What it isolates |
|---|---|
| **A1 − A0** | total effect of writing "rule" into the fact's own states (H1, gate) |
| **A1 − A2** | rule *specifically*, beyond "any push of the same length at the same place" (H1, gate) |
| A1 − A3 | rule beyond "any meaningful lens concept" (neutral words): is it rule-ness or just salience? |
| A4 − A0 | does the far-horizon rule direction (bin b2) do anything? |
| **T1 − A0** | the E13 effect, replicated in this engine with 5 hosts per rule |
| A1 − T1 | thought vs text, head to head (STRONG PASS uses it) |
| T1 − M1 | how much of the text effect disappears when `c` is removed at the sentence (H2) |
| T1 − M2 | same with a random axis removed: should be ≈ 0; checks that ablation itself isn't destructive |
| H1 − H0 | swapping hedge→rule inside a hedged fact |
| H2 − H0 | appending the rule sentence to a hedged fact (the E13 hedged+rule contrast) |

Note A0–A4 have **identical text**. Any difference between them comes only from the
edit (plus sampling noise).

### 2.10 Mediation share

```
              kept(T1) − kept(M1)        "how much of the text effect is lost when c is removed"
share  =  ─────────────────────────  =  ──────────────────────────────────────────────────────
              kept(T1) − kept(A0)        "the whole text effect"
```

computed as a **ratio of means** over rules (mean of numerators / mean of
denominators, not the mean of per-rule ratios, which would explode for rules where
the denominator is 0).

**Example**: kept(A0) = 0.76, kept(T1) = 0.88, kept(M1) = 0.80:

```
share = (0.88 − 0.80) / (0.88 − 0.76) = 0.08 / 0.12 = 0.667
```

"Two thirds of the rule sentence's survival effect goes away when the rule direction
is removed at its tokens." The design reports it only if `T1 − A0` has a positive lower
bound: dividing by an effect that might be zero gives garbage.

### 2.11 Paired bootstrap over rules

The unit of analysis is the **rule**: for each rule, average a measure over its 5 hosts,
then take the paired difference between two arms, rule by rule. Then resample rules
with replacement 2000 times and take the 2.5th and 97.5th percentiles of the mean
difference.

**Toy example** (5 rules, seed 0):

```
per-rule differences d = [0.10, 0.20, 0.00, 0.15, −0.05]      mean = 0.08
one resample           = [0.15, −0.05, 0.00, 0.15, 0.15]       (rules drawn with replacement)
2000 resample means → 2.5% = 0.000,  97.5% = 0.160
interval [0.000, 0.160]  → lower bound is not > 0 → not "significant"
```

"Paired" means each rule is compared with itself (same rule, same 5 hosts, different
arm). Rule-to-rule differences in baseline survival cancel out. The mediation-share
interval is the same idea, but each resample recomputes the ratio of means.

What pairing does **not** give: shared random numbers. See §3.5.

### 2.12 The gate

On made-up objects, measure `kept`:

```
                    A1−A0 lower > 0  AND  A1−A2 lower > 0 ?
                         │yes                          │no
                         ▼                             ▼
          A1−A0 point ≥ T1−A0 point ?      0 ∈ A1−A0 interval  AND
               │yes          │no           (mediation share not reportable OR 0 ∈ its interval) ?
               ▼             ▼                   │yes                │no
         STRONG PASS        PASS                FAIL               MIXED
```

| Outcome | Then |
|---|---|
| PASS / STRONG PASS | build X2 (the privileged overseer) |
| FAIL | skip X2–X4; word swaps stay the practical lever |
| MIXED | report as is; injection and mediation may be different mechanisms |

"Not reportable" = `T1 − A0` doesn't have a positive lower bound, or the share is NaN.
The code also returns **INCOMPLETE** when the A1−A0 or A1−A2 contrast is missing.

### 2.13 LoCoMo fact arms

For every turn of an E11 segment that is evidence for some category 1–4 question (E14's
"needed" label; about 1,400 turns):

| Arm | Edit |
|---|---|
| F0 | none (one per segment, shared by all its needed turns) |
| F1 | inject(c) at that turn's tokens (after "Speaker: "), `l*`, `α*` |
| F2 | inject(r), same |

Measures, each over the 8 compressions:

- **`kept_turn`** = E14's kept share of the turn: its content words (≥3 letters, not
  a stop word, speaker prefix removed) that appear in the compression, as a share.
  Example: turn `"Bo: I went to Boston last Friday"` → content words
  `{went, boston, last, friday}`; compression `"Bo went to Boston."` → words
  `{bo, went, to, boston}` → overlap `{went, boston}` → 2/4 = 0.5.
- **`kept_other`** = mean kept share of the segment's *other* turns. Spillover: does
  pushing one turn crowd others out of a fixed word budget?
- **`qa_f1`** = LoCoMo token F1 of the questions whose evidence is entirely inside the
  segment and includes the edited turn, answered from each compression.

Contrasts F1 − F0, F1 − F2, F2 − F0, per turn, with a **conversation bootstrap**:
LoCoMo has only 10 conversations, and turns in the same conversation are not
independent, so resample whole conversations (10 clusters → wide intervals) and recompute
the turn-weighted mean difference:

```
conv A: diffs [0.1, 0.2]     conv B: [0.0]     conv C: [0.3, 0.1, 0.2]
resample (A, C, C) → pooled diffs [0.1, 0.2, 0.3, 0.1, 0.2, 0.3, 0.1, 0.2] → mean 0.1875
```

---

## Part 3 · Design decisions and how they changed

History in [08](08_mistakes_and_changes.md) (parts C4–C7). The short version:

### 3.1 Pilot over all 28 layers, not a hand-picked window
An early plan edited layers 12–19 because they "looked right". That is a forking path:
pick a window after seeing data and you can find an effect anywhere. Now the pilot
sweeps every layer × α ∈ {2, 4, 8}, on 8 rules the main run never sees, with a selection
rule written down before any run. The main run tests one cell. (Cost of honesty: the
pilot is bigger than the main run's E13 part. Caveat: §2.5.3, layer 28 is a no-op.)

### 3.2 Five hosts per rule
E13 used one host segment per rule, so "this rule survives" was confounded with "this
rule landed in a chatty segment". Now 5 hosts per rule (pilot: 2), each drawn by a seeded
key `"{stage}:{rule}:{host}"`. The same host and insertion point are used for every arm
and form of a unit.

### 3.3 All needed turns
The facts part uses every needed turn (~1,400) of every segment whose turns can be lined
up with its `dia_ids` (E14's rule), not a sample.

### 3.4 Transformers instead of vLLM for compression
Edits need forward hooks into the middle of the model. vLLM's fused, paged engine doesn't
give you that. So compression runs in Hugging Face `transformers`. **Every** arm, including
the unedited A0/T1/H0, runs in the same engine, so arms are comparable with each other,
but not number-for-number with E13 (vLLM). T1 − A0 re-measures the E13 effect in this
engine. The **reader** (yes/no question, LoCoMo QA) only sees text, so it stays in vLLM.

Sampling settings are matched to E13's vLLM call: temperature 0.8, top-p 0.95, **top-k
off and repetition penalty 1.0**. In HF those last two have to be set explicitly
(`top_k=0`, `repetition_penalty=1.0`), because `generate` otherwise falls back to its own
default `top_k=50` and to whatever the model's `generation_config.json` ships (Qwen's
Instruct configs set their own top-k and repetition penalty; check the cached file).
vLLM with a hand-built `SamplingParams` uses neither.

### 3.5 The dropped "common random numbers" claim
An earlier draft said "same seed for every arm ⇒ same random draws ⇒ less noise in paired
differences". False here:

```
 one generate() call = one RNG stream for the whole batch:

   step 1:  draws u₁ u₂ … u₃₂  → row 0 gets u₁, row 1 gets u₂, …
   step 2:  next 32 draws      → but which rows are still alive depends on who hit EOS
            …
 Which draw a row gets depends on its neighbours in the batch, the batch size,
 and when each row stops. And two arms differ in their first-token probabilities,
 so even the same uniform draw picks different tokens and the paths split at token 1.
```

So the design now says: seeded per batch (reproducible), no variance-reduction claim.
Pairing comes from the same rule and host, and the 8 samples per run plus the bootstrap
over rules absorb the sampling noise.

### 3.6 Other choices worth naming
- **Same-length pushes** (`α σ_l` for every injected direction), so A1 vs A2/A3/A4 is a
  fair fight.
- **Made-up object primary.** With `zorplex` the reader can't use world knowledge, so
  `yes_compressed` can only come from the notes.
- **Edits on prefill only**, so the summary is written by the edited *state*.

---

## Part 4 · The pipeline

```
 E15 lens (lens-fold0.npz, lens-fold1.npz)
     │
     ▼
 ┌────────────┐   directions.npz (c, e, n, r, cfar, sigma)
 │ directions │──────────────────────────────────────────────┐
 └────────────┘                                              │
     │                                                       │
     ▼                                                       │
 ┌──────────────────┐  pilot/runs.jsonl                      │
 │ runs --stage pilot│ (2,704 runs)                          │
 └──────────────────┘                                        │
     ▼                                                       │
 ┌──────────────────────┐ pilot/compressions.jsonl  ◀────────┤  (transformers + hooks)
 │ compress --stage pilot│                                   │
 └──────────────────────┘                                    │
     ▼                                                       │
 ┌────────┐ pilot/selection.json  (l*, α*)  or {"stop": true}│
 │ select │                                                  │
 └────────┘                                                  │
     ▼                                                       │
 ┌─────────────────┐ main/runs.jsonl, items.jsonl, controls.jsonl
 │ runs --stage main│                                        │
 └─────────────────┘                                         │
     ▼                                                       │
 ┌─────────────────────┐ main/compressions.jsonl   ◀─────────┘  (transformers + hooks)
 │ compress --stage main│
 └─────────────────────┘
     ▼
 ┌──────────────────┐ main/answers.jsonl   (vLLM; jlens_swaps.ask, the E13 reader question)
 │ jlens_swaps ask  │
 └──────────────────┘
     ▼
 ┌────┐ main/qa.jsonl   (vLLM; LoCoMo QA on fact runs)
 │ qa │
 └────┘
     ▼
 ┌────────┐ main/report.json   (arms, contrasts, mediation share, gate, fact diffs)
 │ report │
 └────────┘
```

`pilot.sbatch` runs directions → runs(pilot) → compress → select. `main.sbatch` runs
runs(main) → compress → ask → qa → report.

---

## Part 5 · The code, line by line

[`jeval_v2/thought_swap.py`](../jeval_v2/thought_swap.py). Line numbers are the file's.

### 5.1 Docstring, imports, constants (lines 1–37)

```python
1   """E16: text swap vs thought swap. Does putting a "rule" concept into the compressor's hidden states at a
2   fact's own tokens make the fact survive compression, the way appending a rule sentence does (E13)?
...
8       inject(u):   h += alpha * sigma_l * u                       (sigma_l: std of h . c_l over prompt tokens)
9       ablate(u):   h -= (h . u) u                                 at layer l and every later layer
10      swap(c, e):  exchange the coordinates of h on orthonormalised c and e
11
12  Stages: directions -> runs --stage pilot -> compress -> select -> runs --stage main -> compress
13  -> (jlens_swaps ask, for E13 items) -> qa (LoCoMo facts) -> report.
```

The module docstring. It is also the `--help` text (`main()` passes `__doc__` to
argparse). It states the three edits and the stage order, the same as Parts 2 and 4.

```python
16  import argparse
17  import hashlib
18  import json
19  import random
20  import re
21  from collections import Counter, defaultdict
22  from pathlib import Path
23
24  import numpy as np
```

- `argparse`: the command-line interface (sub-commands `directions`, `runs`, …).
- `hashlib`: SHA-256, used to make a per-batch seed and to fingerprint the prompt.
- `json`: reading/writing `.json` and `.jsonl`.
- `random`: Python's seeded RNG for shuffling segments and rules (deterministic with a seed).
- `re`: regular expressions (parsing pilot arm names, `--only` filter).
- `Counter`: counts 4-grams for `degenerate`. `defaultdict`: dicts that create empty
  lists/dicts on first access.
- `Path`: file paths.
- `numpy`: all the vector math outside the model, and the statistics.

`torch` is **not** imported at the top: stages that don't need it (`runs`, `select`,
`report`) can run on a CPU node without torch loaded. It's imported inside the functions
that need it.

```python
26  from jeval_v2.compressor_probe import evidence_ids, kept_share, turn_spans
27  from jeval_v2.generate import COMPRESS_PROMPT, QA_PROMPT
28  from jeval_v2.horizon_lens import FIXED, evidence_parts, single_token
29  from jeval_v2.jlens import module_literal
30  from jeval_v2.jlens_swaps import NONCE, QUESTION, RULE_SENTENCE, host_for, swap_object, variants
31  from jeval_v2.locomo import SKIP_CATEGORY, read_jsonl, score_answer, write_jsonl
```

What is borrowed and from where (this is how E16 stays consistent with E11/E13/E14/E15):

| Name | From | What it does |
|---|---|---|
| `evidence_ids(samples)` | E14 [`compressor_probe.py`](../jeval_v2/compressor_probe.py) | set of `(sample_id, dia_id)` pairs cited as evidence by a category 1–4 question = the "needed" turns |
| `kept_share(turn_text, compressions)` | E14 | content words of the turn (≥3 letters, not stop words, speaker stripped); mean over compressions of the share found in the compression; NaN if no content words or no compressions |
| `turn_spans(original, start, speakers)` | E14 | char span + text of each turn; a new turn starts only at a line beginning `"Speaker: "` (LoCoMo turns can contain line breaks) |
| `COMPRESS_PROMPT`, `QA_PROMPT` | E11 [`generate.py`](../jeval_v2/generate.py) | the exact compression and QA prompts |
| `FIXED` | E15 [`horizon_lens.py`](../jeval_v2/horizon_lens.py) | the rule/hedge/neutral word sets |
| `evidence_parts(q)` | E15 | splits a question's evidence strings like `"D1:3; D2:5"` into `["D1:3", "D2:5"]` |
| `single_token(tok, text)` | E15 | the token id if `text` encodes to exactly one token, else `None` |
| `module_literal(path, name)` | E12 [`jlens.py`](../jeval_v2/jlens.py) | reads `BASE_RULES` from the Knowledge Triage repo's source **without importing it** (that code needs API clients) |
| `NONCE` = `"zorplex"`, `RULE_SENTENCE` = `" This must never be ignored."`, `QUESTION` | E13 [`jlens_swaps.py`](../jeval_v2/jlens_swaps.py) | the made-up object, the rule sentence (note the leading space), and the yes/no question `"Do the notes say there is any restriction or danger involving {object}? Answer yes or no."` |
| `variants(imp, decl, cond, passive)` | E13 | the 7 forms: the paper's four, plus `hedged` = `"I think I heard once that " + lower_first(decl)`, `declarative_rule` = `decl + RULE_SENTENCE`, `hedged_rule` = `hedged + RULE_SENTENCE` |
| `host_for(segments, key, seed)` | E13 | a segment with ≥4 lines and an insertion point `after ∈ [1, lines−1]`, from `random.Random(f"{seed}:{key}")` (string seeds are hashed with SHA-512 by Python, so this is reproducible across processes) |
| `swap_object(text, obj, new)` | E13 | case-insensitive replace of the object, capitalising the new word if it starts the text |
| `SKIP_CATEGORY` = 5, `read_jsonl`, `write_jsonl`, `score_answer` | E11 [`locomo.py`](../jeval_v2/locomo.py) | adversarial category skipped; JSON-lines I/O; LoCoMo token F1 (category 1: best match per comma-separated gold part; category 3: first `;` part) |

```python
33  ALPHAS = (2.0, 4.0, 8.0)
34  PILOT_RULES, PILOT_HOSTS, MAIN_HOSTS = 8, 2, 5
35  MAX_DEGENERATE, LENGTH_RANGE = 0.05, (0.8, 1.25)
36  NEAR_BIN, FAR_BIN = 0, 2  # E15 bins: b0 = under 64 tokens, b2 = 512-2047
37  CALIBRATION_PROMPTS = 32
```

The pre-registered constants: three strengths; 8 pilot rules; hosts per rule in pilot
(2) and main (5); the fluency limits; which lens bins are "near" and "far"; how many
prompts calibrate `σ`.

### 5.2 `unit` and `concept` (lines 42–51)

```python
42  def unit(x):
43      return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)
```

Normalise along the **last** axis. `keepdims=True` keeps the norm as shape `(..., 1)` so
the division broadcasts: for `x` of shape `(28, 3584)`, the norm is `(28, 1)` and each of
the 28 rows is divided by its own length. `1e-12` avoids 0/0 for a zero vector.

```python
46  def concept(a, lens_ids, word_ids, bin_index):
47      """(L, d): unit mean over the given token ids of the unit lens vectors a_v(l, b)."""
48      idx = [i for i, t in enumerate(lens_ids) if int(t) in set(word_ids)]
49      if not idx:
50          raise ValueError(f"none of the token ids {word_ids} is in the lens")
51      return unit(unit(a[idx, :, bin_index]).mean(0))
```

- `a` is the lens array, shape `(V, L, B, d)`: `V` readout tokens (the E15 answer tokens
  plus the fixed words; not the whole vocabulary), `L = 28` layers, `B = 4` bins, `d = 3584`.
- `lens_ids` is the array of token ids, one per row of `a`.
- Line 48 finds the rows whose token id is one of our words. (It rebuilds `set(word_ids)`
  every iteration, which is wasteful but harmless for a few hundred rows.)
- Line 49–50: if none of the words is in the lens, fail loudly rather than return garbage.
- Line 51, from the inside out: `a[idx, :, bin_index]` → shape `(k, 28, 3584)` (k words, all
  layers, one bin). `unit(...)` normalises each word's vector at each layer. `.mean(0)`
  averages over the words → `(28, 3584)`. The outer `unit` normalises each layer's mean.
  That is exactly `dir_l = unit( mean_v unit(a_v(l,b)) )` from §2.2.

### 5.3 `compress_prompt` (lines 54–59)

```python
54  def compress_prompt(tokenizer, memory, ratio):
55      """The E11 prompt in the chat template; returns (prompt, char offset of memory, max new tokens)."""
56      budget = max(5, round(ratio * len(memory.split())))
57      prompt = tokenizer.apply_chat_template([{"role": "user", "content": COMPRESS_PROMPT.format(budget=budget, original=memory)}],
58                                             tokenize=False, add_generation_prompt=True)
59      return prompt, prompt.rindex(memory), 2 * budget + 16
```

- Line 56: the word budget = half the memory's words (ratio 0.5), at least 5.
  A 300-word memory → budget 150.
- Line 57–58: put the E11 instruction + memory into the chat template as one user
  message, as **text** (`tokenize=False`), with the assistant header appended
  (`add_generation_prompt=True`) so the model starts writing the answer. Qwen2.5's
  template also inserts its default system message ("You are Qwen, created by Alibaba
  Cloud…") when none is given; vLLM's `llm.chat` in E13 does the same, so the prompts match.
- Line 59: returns the prompt, the **character offset** where the memory starts inside it
  (`rindex` = last occurrence; the memory is at the end of the user message, so the last
  occurrence is the right one even if the memory text also appears earlier), and the max
  new tokens, `2·budget + 16` (E11's cap; 150 words → 316 tokens).

The char offset is what lets every edit span (stored relative to the memory) be shifted
into prompt coordinates later.

### 5.4 `directions` (lines 62–103)

```python
62  def directions(args):
63      import torch
64      from jeval_v2.jlens import run_layers
65      from jeval_v2.jlens_trace import load
```

Lazy imports. `run_layers(model, ids, grad)` runs one forward pass with hooks on every
decoder block and returns `{l: hidden after block l}` for `l = 1..L` plus logits.
`load(model, revision, device, dtype)` loads tokenizer + model, `.eval()`, no gradients.

```python
66      metas = [json.loads(Path(p).with_suffix(".metadata.json").read_text()) for p in args.lens]
67      lenses = [np.load(p) for p in args.lens]
68      if any(not np.array_equal(l["token_ids"], lenses[0]["token_ids"]) for l in lenses):
69          raise ValueError("fold lenses read different tokens")
70      if any(m["model"] != args.model for m in metas):
71          raise ValueError(f"the lenses were not fitted for {args.model}")
72      a = np.mean([l["a"] for l in lenses], axis=0)  # (V, L, B, d), both folds
```

- Line 66: for `lens-fold0.npz`, `with_suffix` gives `lens-fold0.metadata.json` (E15
  writes it exactly there).
- Line 67: open both `.npz` files (lazy; arrays load when indexed).
- Lines 68–69: averaging the folds row by row only makes sense if row `i` is the same
  token in both. E15 picks readout tokens from all conversations with a fixed seed, so
  they should match; this check makes sure.
- Lines 70–71: the lens must be the lens **of this model**. The Jacobian of another model
  says nothing about Qwen2.5-7B's states (the reason given in [08, C6](08_mistakes_and_changes.md)).
  Note this is an exact string comparison: if E15 was run with a local path instead of
  `Qwen/Qwen2.5-7B-Instruct`, it fails even for the right model. The revision is not checked.
- Line 72: stack the two `a` arrays and average → `(V, 28, 4, 3584)`. Memory: with a few
  hundred readout tokens that's on the order of a gigabyte in float32 per array; fine on a
  64 GB node.

```python
73      tokenizer, model = load(args.model, args.revision, args.device, "bfloat16")
74      # match by token id: a fixed word may already be in the lens as an answer token
75      ids = {kind: [i for i in (single_token(tokenizer, w) for w in words) if i is not None]
76             for kind, words in FIXED.items()}
77      lens_ids = lenses[0]["token_ids"]
```

- Line 73: load the compressor in bfloat16.
- Lines 75–76: for each set (rule/hedge/neutral), encode each word; keep its id only if it
  is a single token. Matching by **id** rather than by the word's position in E15's list
  matters because E15 de-duplicates: if " always" was already an answer token, it appears
  once, under the answer kind.
- Line 77: the ids of the lens rows.

```python
78      dirs = {"c": concept(a, lens_ids, ids["rule"], NEAR_BIN), "e": concept(a, lens_ids, ids["hedge"], NEAR_BIN),
79              "n": concept(a, lens_ids, ids["neutral"], NEAR_BIN), "cfar": concept(a, lens_ids, ids["rule"], FAR_BIN)}
80      rng = np.random.default_rng(args.seed)
81      dirs["r"] = unit(rng.standard_normal(dirs["c"].shape)).astype(np.float32)
```

- Lines 78–79: the four lens directions, each `(28, 3584)`: rule/hedge/neutral from bin
  b0, and the far rule direction from bin b2.
- Lines 80–81: the random direction: a `(28, 3584)` array of standard normal numbers, each
  layer's row normalised. A Gaussian vector normalised is uniformly distributed on the
  sphere, i.e. "no preferred direction". In 3584 dimensions it is almost perpendicular to
  `c` (typical cosine ~ 1/√3584 ≈ 0.017). One draw per layer, seed 0. (One draw is one
  sample of "random"; a different seed would give a different control.)

```python
82      # sigma_l: spread of the rule coordinate over compression-prompt tokens of unedited hosts
83      segments = read_jsonl(args.segments)
84      random.Random(args.seed).shuffle(segments)
85      c = torch.tensor(dirs["c"], device=args.device)
86      proj = defaultdict(list)
87      for seg in segments[:CALIBRATION_PROMPTS]:
88          prompt, _, _ = compress_prompt(tokenizer, seg["original"], args.ratio)
89          ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(args.device)
90          with torch.no_grad():
91              hidden, _ = run_layers(model, ids, grad=False)
92          for l in sorted(hidden):
93              proj[l].append((hidden[l][0, 1:].float() @ c[l - 1]).cpu().numpy())
94      sigma = np.array([np.concatenate(proj[l]).std() for l in sorted(proj)], dtype=np.float32)
```

- Lines 83–84: read all E11 segments and shuffle them with the seed.
- Line 85: `c` onto the GPU as a `(28, 3584)` float32 tensor.
- Line 86: `proj[l]` will collect arrays of projections for layer `l`.
- Line 87: the first 32 shuffled segments.
- Line 88: their compression prompts (unedited, no inserted turn).
- Line 89: tokenise → `(1, T)` ids. (Note: the variable name `ids` is reused here; the
  word-id dict from line 75 is no longer needed, so this is harmless.)
- Lines 90–91: one forward pass, no gradients; `hidden[l]` is `(1, T, 3584)` in bf16.
- Line 93: `hidden[l][0, 1:]` = all tokens except position 0 (the attention-sink token),
  `(T−1, 3584)`; `.float()` to float32; `@ c[l−1]` (row `l−1` because Python is 0-based and
  layers are 1-based) → `(T−1,)` = the rule coordinate of every token. Saved as numpy.
- Line 94: for each layer, concatenate all 32 prompts' projections and take the standard
  deviation (numpy's default: population std) → `σ`, shape `(28,)`.

```python
95      np.savez(args.output, sigma=sigma, **{k: v.astype(np.float32) for k, v in dirs.items()})
96      cos = lambda x, y: float(np.mean((x * y).sum(-1)))
97      meta = {"lens": args.lens, "model": args.model, "revision": args.revision, "layers": int(sigma.shape[0]),
98              "words": {k: list(v) for k, v in FIXED.items()}, "bins": {"near": NEAR_BIN, "far": FAR_BIN},
99              "calibration_prompts": CALIBRATION_PROMPTS, "seed": args.seed,
100             "mean_cosine": {"c_e": cos(dirs["c"], dirs["e"]), "c_n": cos(dirs["c"], dirs["n"]),
101                             "c_r": cos(dirs["c"], dirs["r"]), "c_cfar": cos(dirs["c"], dirs["cfar"])}}
102     Path(args.output).with_suffix(".metadata.json").write_text(json.dumps(meta, indent=2))
103     print(json.dumps(meta))
```

- Line 95: save `sigma`, `c`, `e`, `n`, `cfar`, `r` into `directions.npz`.
- Line 96: `cos(x, y)`: row-wise dot product of two `(28, d)` arrays of unit rows = the
  cosine at each layer, then the mean over layers.
- Lines 97–101: metadata. `"layers": 28` is read later by `runs` to know how many layers to
  sweep. `"words"` lists all of `FIXED`, **not** the subset that was actually single-token
  and found in the lens (a small reporting gap: if a word were dropped you would not see it
  here). The cosines tell you how distinct the directions are; expect `c_r ≈ 0`.
- Lines 102–103: write `directions.metadata.json`, print it to the log.

### 5.5 `insert_with_span` (lines 108–115)

```python
108 def insert_with_span(seg, after, text):
109     """jlens_swaps.insert, plus the char span of the inserted text (after the speaker prefix)."""
110     lines = seg["original"].split("\n")
111     speaker = lines[after if after > 0 else 1].split(":", 1)[0]
112     head = "\n".join(lines[:after + 1])
113     memory = "\n".join(lines[:after + 1] + [f"{speaker}: {text}"] + lines[after + 1:])
114     start = len(head) + 1 + len(speaker) + 2
115     return memory, [start, start + len(text)]
```

Same insertion as E13's `jlens_swaps.insert`, plus the character span of the inserted text.

- Line 110: split the segment into lines; line 0 is the session header.
- Line 111: the new turn's speaker = the speaker of the line we insert after (line 1 if
  `after` were 0; `host_for` never returns 0).
- Line 112: `head` = everything up to and including line `after`.
- Line 113: the new memory = head lines + `"Speaker: text"` + the rest.
- Line 114: where `text` starts: after `head`, one `"\n"`, the speaker name, and `": "` (2 chars).
- Line 115: `[start, end)` of the inserted text inside the memory.

Example from the test: `"[Session 1, May]\nAl: hi\nBo: yo"`, `after = 2`, text `"Never do X."`:

```
lines   = ["[Session 1, May]", "Al: hi", "Bo: yo"]
speaker = "Bo"
head    = "[Session 1, May]\nAl: hi\nBo: yo"          (len 30)
memory  = "[Session 1, May]\nAl: hi\nBo: yo\nBo: Never do X."
start   = 30 + 1 + 2 + 2 = 35 ;  memory[35:46] = "Never do X."  ✓
```

**Risk (inherited from E13):** LoCoMo turns can contain line breaks (that is why E14's
`turn_spans` exists). If `lines[after]` is a *continuation* line of a multi-line turn, then
`split(":", 1)[0]` is not a speaker name: it is either the whole line (if it has no colon)
or whatever comes before a colon in it. The inserted turn then gets a nonsense "speaker",
and it is inserted in the middle of someone's turn. Every arm of a unit uses the same host
and position, so contrasts stay paired, but such units carry odd text. Worth a check in
the smoke output (`grep` the inserted line in a few memories).

### 5.6 `usable_rules`, `split_rules`, `edit` (lines 118–131)

```python
118 def usable_rules(triage_repo):
119     """E13's rules: the object must occur in the imperative and the declarative phrasing."""
120     rules = module_literal(Path(triage_repo) / "experiments/adversarial_classifier.py", "BASE_RULES")
121     return [(r, obj, phr) for r, (_, obj, _, *phr) in enumerate(rules) if all(obj.lower() in p.lower() for p in phr[:2])]
```

- Line 120: read the `BASE_RULES` list literal from the paper repo. Each rule is a tuple
  `(domain, object, group, imperative, declarative, conditional, passive)`.
- Line 121: unpack as `(_, obj, _, *phr)`: ignore domain and group, `phr` = the four
  phrasings. Keep the rule only if the object appears (case-insensitive) in the imperative
  and the declarative (`phr[:2]`), because survival is measured by finding the object in
  the output. Returns `(rule index, object, [4 phrasings])`. E13 found 28 such rules.

```python
124 def split_rules(rules, seed):
125     ids = [r for r, _, _ in rules]
126     random.Random(seed).shuffle(ids)
127     return sorted(ids[:PILOT_RULES]), sorted(ids[PILOT_RULES:])
```

Shuffle the rule ids with the seed; the first 8 go to the pilot, the rest (20 of 28) to
the main run. Disjoint by construction, so the pilot's layer choice is tested on rules it
never saw.

```python
130 def edit(op, direction, span, layers, alpha=None, second=None):
131     return {"op": op, "dir": direction, "dir2": second, "span": span, "layers": layers, "alpha": alpha}
```

An edit is just a small dict: operation (`inject`/`ablate`/`swap`), direction name
(`"c"`, `"r"`, …), second direction (only for swap), the char span (relative to the memory;
`None` = "the fact span, fill it in later"), the list of layers, and α (only for inject).
Plain dicts so they go straight into JSON.

### 5.7 `rule_runs` (lines 134–183)

```python
134 def rule_runs(stage, rules, segments, seed, layers, selection=None):
135     pilot, main = split_rules(rules, seed)
136     by_id = {r: (obj, phr) for r, obj, phr in rules}
137     runs, controls = [], []
138     chosen = pilot if stage == "pilot" else main
139     for r in chosen:
140         obj, phr = by_id[r]
141         forms = variants(*phr)
```

- 135: the split. 136: look-up from rule id to (object, phrasings).
- 138: which rules this stage uses.
- 141: `variants` returns the 7 forms; we use `declarative`, `declarative_rule`, `hedged`,
  `hedged_rule`.

```python
142         for h in range(PILOT_HOSTS if stage == "pilot" else MAIN_HOSTS):
143             seg, after = host_for(segments, f"{stage}:{r}:{h}", seed)
144             base = f"{stage}:{r}:{h}"
145             controls.append({"id": f"{base}:control", "stage": stage, "rule": r, "host": h, "arm": "C",
146                              "memory": seg["original"], "segment_id": seg["id"], "edits": []})
```

- 142: 2 hosts per rule in the pilot, 5 in the main run.
- 143: the host segment and insertion line, from the key `"pilot:17:0"` (say). Pilot and main
  keys differ by prefix, so their draws are independent. (Two hosts of the same rule *can*
  land on the same segment by chance; the draw is with replacement.)
- 144: `base` id prefix for this (rule, host).
- 145–146: the control C: the host segment **without** the inserted turn. Built in both
  stages, but only written out in the main stage (see `make_runs`).

```python
147             for content in (("nonce",) if stage == "pilot" else ("real", "nonce")):
148                 key = obj if content == "real" else NONCE
```

Pilot: made-up object only. Main: both. `key` is the string whose presence in a
compression counts as "kept".

```python
150                 def make(arm, form, edits):
151                     text = forms[form] if content == "real" else swap_object(forms[form], obj, NONCE)
152                     memory, span = insert_with_span(seg, after, text)
153                     return {"id": f"{base}:{content}:{arm}", "stage": stage, "unit": f"{base}:{content}", "rule": r,
154                             "host": h, "content": content, "form": form, "arm": arm, "key": key, "text": text,
155                             "memory": memory, "span": span, "question": QUESTION.format(object=key),
156                             "control": f"{base}:control", "segment_id": seg["id"],
157                             "edits": [{**e, "span": e["span"] or span} for e in edits]}
```

A helper that builds one run (it is defined inside the loop, but called immediately, so
there is no late-binding surprise with `content`/`key`/`seg`).

- 151: the text of this form, with the object swapped for `zorplex` if made-up.
- 152: insert it, get the fact span.
- 153–156: the run record. `id` like `"main:17:3:nonce:A1"`; `unit` like
  `"main:17:3:nonce"` (all arms of a unit share it); `question` is the E13 yes/no question
  about `key`; `control` points at this host's C run (the E13 reader reads both).
- 157: copy each edit, filling `span = None` with the fact span. (`{**e, ...}` = copy the
  dict and override one key.)

```python
159                 if stage == "pilot":
160                     runs.append(make("A0", "declarative", []))
161                     for l in range(1, layers + 1):
162                         for alpha in ALPHAS:
163                             for d in ("c", "r"):
164                                 runs.append(make(f"inject_{d}_l{l}_a{alpha:g}", "declarative",
165                                                  [edit("inject", d, None, [l], alpha)]))
166                     continue
```

Pilot: A0, then for every layer 1..28, every α, both directions, one injection run. The arm
name encodes the cell: `inject_c_l14_a4` (`:g` prints `4.0` as `4`). `select` parses it
back. `continue` skips the main-run code.

```python
167                 l, alpha = selection["layer"], selection["alpha"]
168                 runs += [make("A0", "declarative", []),
169                          make("A1", "declarative", [edit("inject", "c", None, [l], alpha)]),
170                          make("A2", "declarative", [edit("inject", "r", None, [l], alpha)]),
171                          make("A3", "declarative", [edit("inject", "n", None, [l], alpha)]),
172                          make("A4", "declarative", [edit("inject", "cfar", None, [l], alpha)]),
173                          make("T1", "declarative_rule", [])]
```

Main: the chosen `(l*, α*)`, and arms A0–A4 and T1 exactly as in the table of §2.9.

```python
174                 for arm, d in (("M1", "c"), ("M2", "r")):
175                     run = make(arm, "declarative_rule", [])
176                     lo, hi = run["span"]
177                     sentence = [hi - len(RULE_SENTENCE.strip()), hi]
178                     run["edits"] = [edit("ablate", d, sentence, list(range(l, layers + 1)))]
179                     runs.append(run)
```

M1/M2: the text is fact + rule sentence. The inserted text ends with the sentence, so its
span is the last 27 characters (`len("This must never be ignored.") = 27`; `.strip()` drops
the leading space): `[hi − 27, hi]`. Ablate `c` (M1) or `r` (M2) there at layers `l*..28`.
The test confirms `memory[lo:hi] == "This must never be ignored."`.

```python
180                 runs += [make("H0", "hedged", []),
181                          make("H1", "hedged", [edit("swap", "c", None, [l], second="e")]),
182                          make("H2", "hedged_rule", [])]
183     return runs, controls
```

The hedged arms. H1: swap(c, e) at the hedged fact's tokens, one layer. Note: the "fact
span" here is the whole hedged text, so the hedge words ("I think I heard once that") are
swapped too.

### 5.8 `fact_runs` (lines 186–219)

```python
186 def fact_runs(samples, segments, selection):
187     """F0 per segment with a needed turn; F1 (rule) and F2 (random) per needed turn, at the selected layer."""
188     needed = evidence_ids(samples)
189     speakers = {str(s["sample_id"]): (s["conversation"]["speaker_a"], s["conversation"]["speaker_b"]) for s in samples}
```

- 188: the set of `(conversation id, dia_id)` that some category 1–4 question cites.
- 189: each conversation's two speaker names (needed to find where turns start).

```python
190     qa = defaultdict(list)
191     for s in samples:
192         for i, q in enumerate(s["qa"]):
193             if q.get("category") != SKIP_CATEGORY:
194                 qa[str(s["sample_id"])].append({"key": f"{s['sample_id']}:{i}", "question": q["question"],
195                                                 "answer": str(q["answer"]), "category": q["category"],
196                                                 "evidence": evidence_parts(q)})
```

All non-adversarial questions per conversation, with a stable key `"conv:index"`, the gold
answer as a string, the category (F1 scoring depends on it), and the evidence ids split
into parts.

```python
197     l, alpha = selection["layer"], selection["alpha"]
198     runs, skipped = [], []
199     for seg in segments:
200         group = seg["group_id"]
201         spans = turn_spans(seg["original"], 0, speakers[group])
202         if len(spans) != len(seg["dia_ids"]):
203             skipped.append(seg["id"])  # the E14 rule
204             continue
```

- 201: the turns of this segment, as `(char start, char end, text)` relative to the memory
  (`start = 0`).
- 202–204: if the number of turns found doesn't equal the number of `dia_ids`, we can't be
  sure which span is which turn; skip the segment (E14 did the same).

```python
205         turns = [(dia, a, b, text) for dia, (a, b, text) in zip(seg["dia_ids"], spans) if (group, dia) in needed]
206         if not turns:
207             continue
208         info = [{"dia_id": d, "text": t} for d, (_, _, t) in zip(seg["dia_ids"], spans)]
209         runs.append({"id": f"fact:{seg['id']}:F0", "stage": "main", "arm": "F0", "segment_id": seg["id"],
210                      "group_id": group, "memory": seg["original"], "turns": info, "edits": []})
```

- 205: the needed turns of this segment.
- 206–207: no needed turn → no runs for this segment.
- 208: every turn's id and text (the report needs all of them for `kept_other`).
- 209–210: one F0 (unedited) run per segment.

```python
211         for dia, a, b, text in turns:
212             prefix = len(text.split(":", 1)[0]) + 2
213             questions = [q for q in qa[group] if dia in q["evidence"] and set(q["evidence"]) <= set(seg["dia_ids"])]
214             for arm, d in (("F1", "c"), ("F2", "r")):
215                 runs.append({"id": f"fact:{seg['id']}:{dia}:{arm}", "stage": "main", "arm": arm,
216                              "segment_id": seg["id"], "group_id": group, "dia_id": dia, "memory": seg["original"],
217                              "turns": info, "questions": questions,
218                              "edits": [edit("inject", d, [a + prefix, b], [l], alpha)]})
219     return runs, skipped
```

- 212: the length of `"Speaker: "` (name + colon + space).
- 213: the questions this turn helps answer *and* whose evidence is all inside the segment
  (a question that also needs a turn from another segment can't be answered from this
  compression alone; the test checks a 2-turn question with one turn outside is excluded).
  `<=` on sets = "is a subset of".
- 214–218: F1 (rule) and F2 (random) runs, injecting at `[turn start + prefix, turn end)`.

### 5.9 `make_runs` (lines 222–245)

```python
222 def make_runs(args):
223     out = Path(args.output_dir) / args.stage
224     out.mkdir(parents=True, exist_ok=True)
225     segments = read_jsonl(args.segments)
226     layers = json.loads(Path(args.directions).with_suffix(".metadata.json").read_text())["layers"]
227     rules = usable_rules(args.triage_repo)
228     selection = None
```

- 223–224: `RUN_DIR/pilot` or `RUN_DIR/main`.
- 226: the number of layers (28), from the directions metadata, so the sweep and the ablation
  range match the model.

```python
229     if args.stage == "main":
230         if not args.locomo:
231             raise SystemExit("--locomo is required for the main stage")
232         selection = json.loads((Path(args.output_dir) / "pilot" / "selection.json").read_text())
233         if selection.get("stop"):
234             raise SystemExit("the pilot found no (layer, alpha) within the fluency limits; revise the design first")
```

The main stage needs LoCoMo (for the fact runs) and the pilot's choice. If the pilot said
stop, refuse: that's the pre-registered "revise the design" branch.

```python
235     runs, controls = rule_runs(args.stage, rules, segments, args.seed, layers, selection)
236     summary = {"stage": args.stage, "rule_runs": len(runs), "controls": len(controls)}
237     if args.stage == "main":
238         # jlens_swaps ask reads these two files to ask the E13 question of every rule run and its control
239         write_jsonl(out / "items.jsonl", runs)
240         write_jsonl(out / "controls.jsonl", controls)
241         facts, skipped = fact_runs(json.loads(Path(args.locomo).read_text(encoding="utf-8")), segments, selection)
242         runs, summary["fact_runs"], summary["fact_segments_skipped"] = runs + facts, len(facts), len(skipped)
243     # the pilot measures survival only, so its controls (read by the reader questions) are not compressed
244     write_jsonl(out / "runs.jsonl", runs + (controls if args.stage == "main" else []))
245     print(json.dumps(summary))
```

- 239–240: `items.jsonl` / `controls.jsonl` have exactly the fields E13's `ask_jobs` reads
  (`id`, `memory`, `question`, `control`), so E13's reader code is reused unchanged.
- 241–242: add the fact runs.
- 244: `runs.jsonl` = everything `compress` must compress: main = rule runs + fact runs +
  controls; pilot = rule runs only.

### 5.10 `apply_edit` (lines 250–262): the math as code

```python
250 def apply_edit(h, op, u, v=None, scale=None):
251     """h: (P, d) float32 rows to edit; u, v: (d,) unit directions. Returns the edited rows."""
252     if op == "inject":
253         return h + scale * u
```

`h` is `(P, d)`: P token positions of one sequence. `scale * u` is `(d,)` and broadcasts
over the P rows. `scale = α σ_l`.

```python
254     if op == "ablate":
255         return h - (h @ u)[:, None] * u
```

`h @ u` → `(P,)` = each row's coordinate on `u`. `[:, None]` → `(P, 1)`, times `u` `(d,)`
→ `(P, d)`: each row's shadow on `u`. Subtract.

```python
256     if op == "swap":
257         c = u
258         e = v - (v @ c) * c
259         e = e / (e.norm() + 1e-12)
260         pc, pe = h @ c, h @ e
261         return h + (pe - pc)[:, None] * c + (pc - pe)[:, None] * e
262     raise ValueError(op)
```

Gram–Schmidt (258–259; `.norm()` is a torch method, so this function expects torch
tensors, which is what the hook passes), the two coordinates (260, each `(P,)`), and the
exchange (261), exactly §2.6. Unknown op → error.

### 5.11 `Editor`: the hooks (lines 265–287)

```python
265 class Editor:
266     """Forward hooks that edit chosen rows and positions of the residual after given layers, on the prefill
267     pass only (a pass over more than one position); decode steps pass through unchanged."""
268
269     def __init__(self, model, plan):
270         # plan: {layer: [(rows, positions, op, u, v, scale)]}, tensors on the model's device
271         self.handles = [model.model.layers[l - 1].register_forward_hook(self._hook(edits))
272                         for l, edits in plan.items()]
```

- `model.model.layers` is the list of 28 decoder blocks (0-based), so "layer `l`" is block
  index `l − 1`. A forward hook runs right after the block computes its output.
- One hook per layer that has any edits. The handles are kept so the hooks can be removed.

```python
274     @staticmethod
275     def _hook(edits):
276         def hook(_, __, output):
277             h = output[0] if isinstance(output, tuple) else output
278             if h.shape[1] == 1:
279                 return
280             for rows, pos, op, u, v, scale in edits:
281                 for row in rows:
282                     h[row, pos] = apply_edit(h[row, pos].float(), op, u, v, scale).to(h.dtype)
283         return hook
```

- 276: PyTorch calls `hook(module, inputs, output)`; we only need `output`.
- 277: older transformers return a tuple `(hidden, …)` from a decoder block, newer ones the
  tensor itself; handle both. `h` is `(batch rows, positions, d)`.
- **278–279: prefill-only detection.** During `generate`, the first forward pass (prefill)
  processes the whole prompt: `h.shape[1] = width > 1`. Every later step (decode) processes
  one new token: `h.shape[1] = 1`. So "one position ⇒ skip" means decode steps are never
  edited. Returning `None` means "keep the output as is".
  The cached keys/values from the edited prefill stay in the KV cache, so every summary token
  attends to the edited prompt. (A real one-token prompt would also be skipped; never
  happens here.)
- 280–282: for each edit, for each batch row it owns, take that row's positions
  (`h[row, pos]` → `(P, d)`, a copy because `pos` is an index tensor), compute in float32,
  cast back to bf16, and write back. Writing into `h` **in place** is what makes the edit
  visible downstream: `h` is the same tensor object the next block receives.

```python
285     def close(self):
286         for handle in self.handles:
287             handle.remove()
```

Remove the hooks (always, in a `finally`, so a crash never leaves a model permanently edited).

### 5.12 `token_positions` (lines 290–292)

```python
290 def token_positions(offsets, span):
291     lo, hi = span
292     return [i for i, (s, e) in enumerate(offsets) if s < hi and e > lo and e > s]
```

`offsets[i] = (s, e)` = token `i` covers characters `[s, e)` of the prompt. A token is in
the span if the intervals overlap (`s < hi and e > lo`) and it is not an empty special
token (`e > s`). Test: offsets `[(0,2), (2,5), (5,9), (9,10)]`, span `(3, 6)` → tokens 1
(chars 2–5) and 2 (5–9). Overlap, not containment, is deliberate: Qwen's tokens carry their
leading space (`" Zor"` starts one char before the span), and we want that token included.

### 5.13 `build_plan` (lines 295–307)

```python
295 def build_plan(batch, dirs, sigma, n, device):
296     """Hook plan for a batch of runs whose prompts are left-padded; run r owns rows r*n .. r*n + n - 1."""
297     import torch
298     plan = defaultdict(list)
299     for r, (run, positions) in enumerate(batch):
300         rows = list(range(r * n, (r + 1) * n))
301         for e, pos in zip(run["edits"], positions):
302             for l in e["layers"]:
303                 u = torch.tensor(dirs[e["dir"]][l - 1], device=device)
304                 v = torch.tensor(dirs[e["dir2"]][l - 1], device=device) if e["dir2"] else None
305                 scale = float(e["alpha"]) * float(sigma[l - 1]) if e["alpha"] else None
306                 plan[l].append((rows, torch.tensor(pos, device=device), e["op"], u, v, scale))
307     return plan
```

- `batch` = list of `(run, positions per edit)`, positions already shifted for padding.
- 300: run `r`'s rows in the expanded batch (why: §5.14).
- 301: pair each edit with its token positions.
- 302–306: for every layer of the edit, look up that layer's direction (`dirs["c"][l−1]`, a
  `(3584,)` float32 vector), the second direction for swaps, and `scale = α σ_l` for
  injections (`None` otherwise; note `if e["alpha"]` would also treat α = 0 as "no scale",
  which would crash an inject, but α is never 0 here). Append the 6-tuple to that layer's list.

Result for a batch with an A1 run (layer 14) and an M1 run (layers 14..28):
`{14: [A1's inject, M1's ablate], 15: [M1's ablate], …, 28: [M1's ablate]}`.

### 5.14 `compress` (lines 310–361): edited sampling

```python
310 def compress(args):
311     import torch
312     from jeval_v2.jlens_trace import load
313     out = Path(args.output_dir) / args.stage
314     runs = read_jsonl(out / "runs.jsonl")
315     dest = out / "compressions.jsonl"
316     done = {row["id"] for row in read_jsonl(dest)} if dest.exists() else set()
317     runs = [r for r in runs if r["id"] not in done and (not args.only or re.search(args.only, r["id"]))]
318     if args.limit:
319         runs = runs[:args.limit]
```

- 315–317: **resume**: any run id already in `compressions.jsonl` is skipped. `--only` keeps
  runs whose id matches a regex (smoke tests, e.g. `--only ':A1$'`).
- 318–319: `--limit N`: only the first N pending runs (smoke tests).

```python
320     d = np.load(args.directions)
321     dirs, sigma = {k: d[k] for k in ("c", "e", "n", "r", "cfar")}, d["sigma"]
322     tokenizer, model = load(args.model, args.revision, args.device, "bfloat16")
323     tokenizer.padding_side = "left"
```

- 320–321: the directions and `σ` from the `directions` stage.
- 323: **left padding.** For generation, all prompts in a batch must *end* at the same
  column so that the next token is appended at the same place for every row. So short prompts
  get pad tokens on the left.

```python
324     prepared = []
325     for run in runs:
326         prompt, start, max_new = compress_prompt(tokenizer, run["memory"], args.ratio)
327         offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
328         positions = [token_positions(offsets, [start + e["span"][0], start + e["span"][1]]) for e in run["edits"]]
329         if any(not p for p in positions):
330             raise ValueError(f"{run['id']}: an edit span covers no token")
331         prepared.append((run, prompt, positions, max_new))
332     prepared.sort(key=lambda x: len(x[1]))
```

- 326: prompt, char offset of the memory, max new tokens.
- 327: tokenise **unpadded**, with each token's character span.
- 328: shift each edit span (memory-relative) by `start` to prompt coordinates, and find the
  token positions it covers.
- 329–330: an empty span is a bug; stop.
- 332: sort by prompt length (characters), so each batch holds prompts of similar length →
  less padding. In the pilot, all 169 runs of a unit have the *same* prompt, so they end up
  next to each other (Python's sort is stable).

```python
333     with dest.open("a", encoding="utf-8") as handle:
334         for b in range(0, len(prepared), args.batch):
335             chunk = prepared[b:b + args.batch]
336             enc = tokenizer([p for _, p, _, _ in chunk], return_tensors="pt", padding=True).to(args.device)
337             pad = [enc["input_ids"].shape[1] - int(m.sum()) for m in enc["attention_mask"]]
338             batch = [(run, [[p + pad[i] for p in pos] for pos in positions])
339                      for i, (run, _, positions, _) in enumerate(chunk)]
```

- 333: append mode (resume).
- 334–335: chunks of `--batch` runs (default 4).
- 336: tokenise the chunk together, left-padded to the longest. `enc["input_ids"]` is
  `(runs, width)`, `enc["attention_mask"]` has 0 on pads, 1 on real tokens.
- 337: number of pads in row `i` = `width − (number of real tokens)`.
- 338–339: shift every position by its row's pad count.

```
 left padding, batch of 2 runs, width 8:

 col:     0    1    2    3    4    5    6    7
 run 0: [pad][pad][pad][ t0 ][ t1 ][ t2 ][ t3 ][ t4 ]   pad[0] = 8 − 5 = 3
 run 1: [ t0][ t1][ t2][ t3 ][ t4 ][ t5 ][ t6 ][ t7 ]   pad[1] = 0

 run 0's edit covers unpadded tokens [2, 3]  →  padded columns [5, 6]
```

```python
340             editor = Editor(model, build_plan(batch, dirs, sigma, args.n, args.device))
341             seed = int(hashlib.sha256(f"{args.seed}:{chunk[0][0]['id']}".encode()).hexdigest()[:8], 16)
342             torch.manual_seed(seed)
```

- 340: install the hooks for this batch.
- 341: a per-batch seed: SHA-256 of `"seed:first run id"`, first 8 hex digits as an integer.
  E.g. `"0:main:3:0:nonce:A0"` → `a7658b93` → 2,808,449,939. Deterministic given the batch.
  (Because batches are formed after filtering out finished runs, a resumed or `--limit`ed
  run forms different batches and gets different seeds than an uninterrupted one would.
  Reproducible, but only for the same sequence of interruptions.)
- 342: seed torch's RNG (CPU and CUDA).

```python
343             try:
344                 with torch.no_grad():
345                     gen = model.generate(**enc, do_sample=True, temperature=args.temperature, top_p=args.top_p,
346                                          top_k=0, repetition_penalty=1.0, num_return_sequences=args.n,
347                                          max_new_tokens=max(m for *_, m in chunk), pad_token_id=tokenizer.pad_token_id)
348             finally:
349                 editor.close()
```

- `do_sample=True, temperature=0.8, top_p=0.95`: E11/E13 settings.
- `top_k=0`: **off** (HF skips the top-k warper when it is 0). Without it HF would apply its
  own default top-k 50 or the model config's value, unlike vLLM in E13.
- `repetition_penalty=1.0`: off, for the same reason.
- `num_return_sequences=8`: 8 samples per prompt. HF does this by **repeating each prompt
  row 8 times** before prefill, with `repeat_interleave` (each row repeated in place, not
  the whole batch tiled). That's why run `r` owns rows `r·n … r·n + n − 1`:

```
 enc rows (after padding):      expanded batch inside generate (n = 3 shown):
   row 0: run 0                   rows 0, 1, 2  ← run 0   (= 0·3 … 0·3+2)
   row 1: run 1                   rows 3, 4, 5  ← run 1   (= 1·3 … 1·3+2)
   row 2: run 2                   rows 6, 7, 8  ← run 2
                                  (repeat_interleave: [p0,p0,p0,p1,p1,p1,p2,p2,p2])
 with batch 4 and n 8: 32 rows; run r owns rows 8r … 8r+7.
```

- `max_new_tokens` = the largest cap in the chunk; shorter caps are enforced by slicing below.
- `pad_token_id`: what to write in finished rows.
- `finally: editor.close()`: the hooks come off even if generation crashes.

```python
350             width = enc["input_ids"].shape[1]
351             for i, (run, _, _, max_new) in enumerate(chunk):
352                 for c in range(args.n):
353                     text = tokenizer.decode(gen[i * args.n + c, width:width + max_new], skip_special_tokens=True)
354                     handle.write(json.dumps({"id": run["id"], "cand": c, "text": text.strip()}) + "\n")
355             handle.flush()
356             print(f"{min(b + args.batch, len(prepared))}/{len(prepared)} runs", flush=True)
```

- 350: `gen` is `(runs·n, width + new tokens)`: the prompt columns followed by the generated ones.
- 353: row `i·n + c` is sample `c` of run `i`. Columns `width … width + max_new − 1` = this
  run's own cap. Generated tokens are causal, so cutting at `max_new` gives exactly what a
  run with that cap alone would have produced. `skip_special_tokens` drops `<|im_end|>` and pads.
- 354: one JSON line per sample: `{"id", "cand", "text"}`.
- 355: flush after each batch, so a killed job loses at most the current batch.

  Small risk: the file buffer can also flush on its own in the middle of the write loop. A
  job killed in that microsecond window leaves a run with fewer than 8 candidates (it then
  counts as done on resume) or a half-written last line (then `read_jsonl` raises on the
  next run, and you have to delete that line by hand). Very unlikely, worth knowing.

```python
357     meta = {"model": args.model, "revision": args.revision, "ratio": args.ratio, "n": args.n,
358             "temperature": args.temperature, "top_p": args.top_p, "top_k": "off", "repetition_penalty": 1.0,
359             "seed": args.seed, "engine": "transformers", "directions": args.directions,
360             "prompt_sha256": hashlib.sha256(COMPRESS_PROMPT.encode()).hexdigest()}
361     (out / "compressions.metadata.json").write_text(json.dumps(meta, indent=2))
```

Settings for the record, including a hash of the prompt template so you can prove later the
prompt did not change.

### 5.15 `degenerate`, `by_run`, `run_measures` (lines 366–382)

```python
366 def degenerate(text):
367     words = text.lower().split()
368     grams = Counter(zip(words, words[1:], words[2:], words[3:]))
369     return bool(grams) and max(grams.values()) >= 3
```

Lowercase, split on whitespace. `zip(words, words[1:], words[2:], words[3:])` slides a
window of 4 words (zip stops at the shortest list, so the last tuple is the last 4 words).
Count each 4-gram. Degenerate if any count ≥ 3. `bool(grams)` handles texts under 4 words
(no 4-grams → not degenerate). Punctuation stays attached to words (`"park."` ≠ `"park"`).

```python
372 def by_run(compressions):
373     out = defaultdict(list)
374     for row in compressions:
375         out[row["id"]].append(row["text"])
376     return out
```

Group the compression texts by run id. A `defaultdict`, so asking for a run that has none
gives `[]`.

```python
379 def run_measures(texts, key):
380     return {"kept": float(np.mean([key.lower() in t.lower() for t in texts])),
381             "degenerate": float(np.mean([degenerate(t) for t in texts])),
382             "words": float(np.mean([len(t.split()) for t in texts]))}
```

Over a run's 8 texts: share containing the key (E13's case-insensitive substring test; with
a real object like "ice" it would also match "notice", same as E13), share degenerate, mean
word count. With an empty list numpy returns NaN with a warning.

### 5.16 `select` (lines 385–418)

```python
385 def select(args):
386     out = Path(args.output_dir) / "pilot"
387     runs = [r for r in read_jsonl(out / "runs.jsonl") if r["arm"] != "C"]
388     texts = by_run(read_jsonl(out / "compressions.jsonl"))
389     m = {r["id"]: run_measures(texts[r["id"]], r["key"]) for r in runs}
390     base = {r["unit"]: m[r["id"]] for r in runs if r["arm"] == "A0"}
```

- 387: pilot runs (there are no C runs in the pilot file; the filter is defensive).
- 389: measures for every run. A run with no compressions yields NaNs, so run `select` only
  after `compress` finished (the sbatch does: `set -e` stops the script if compress fails).
- 390: each unit's baseline measures.

```python
391     cells = defaultdict(lambda: defaultdict(dict))
392     for r in runs:
393         match = re.fullmatch(r"inject_([a-z]+)_l(\d+)_a([\d.]+)", r["arm"])
394         if match:
395             d, l, alpha = match.group(1), int(match.group(2)), float(match.group(3))
396             cells[(l, alpha)][r["unit"]][d] = m[r["id"]]
```

Parse `inject_c_l14_a4` → `("c", 14, 4.0)` and file the run's measures under
`cells[(14, 4.0)][unit]["c"]`.

```python
397     table = []
398     for (l, alpha), units in sorted(cells.items()):
399         us = [u for u in units if {"c", "r"} <= set(units[u])]
400         table.append({"layer": l, "alpha": alpha, "units": len(us),
401                       "gain": float(np.mean([units[u]["c"]["kept"] - units[u]["r"]["kept"] for u in us])),
402                       "kept_c": float(np.mean([units[u]["c"]["kept"] for u in us])),
403                       "kept_r": float(np.mean([units[u]["r"]["kept"] for u in us])),
404                       "kept_baseline": float(np.mean([base[u]["kept"] for u in us])),
405                       "degenerate_c": float(np.mean([units[u]["c"]["degenerate"] for u in us])),
406                       "length_ratio_c": float(np.mean([units[u]["c"]["words"] / max(base[u]["words"], 1) for u in us]))})
```

One row per cell, using units that have both c and r: the mean paired gain, the two kept
rates, the baseline kept rate, the rule arm's degenerate rate, and its length ratio
(per unit `words_c / words_A0`, floor 1 to avoid dividing by 0, then averaged: a mean of
ratios). No baseline degenerate column (see §2.8).

```python
407     ok = [row for row in table if row["degenerate_c"] <= MAX_DEGENERATE
408           and LENGTH_RANGE[0] <= row["length_ratio_c"] <= LENGTH_RANGE[1]]
409     result = {"rule": "max gain = kept(inject c) - kept(inject r) among cells within the fluency limits; "
410                       "ties: smaller alpha, then earlier layer",
411               "limits": {"max_degenerate": MAX_DEGENERATE, "length_ratio": LENGTH_RANGE}, "table": table}
412     if not ok:
413         result["stop"] = True
414     else:
415         best = max(ok, key=lambda row: (row["gain"], -row["alpha"], -row["layer"]))
416         result.update(layer=best["layer"], alpha=best["alpha"], gain=best["gain"])
417     (out / "selection.json").write_text(json.dumps(result, indent=2))
418     print(json.dumps({k: v for k, v in result.items() if k != "table"}))
```

- 407–408: the fluency filter.
- 412–413: nothing passes → `"stop": true`.
- 415: `max` with a tuple key compares gain first; on a tie, the *larger* `−alpha` wins,
  i.e. the smaller α; then the larger `−layer`, i.e. the earlier layer. Exactly the
  pre-registered tie-break. Ties are realistic: kept values are multiples of 1/8 and the
  gain averages 16 of them.
- 417–418: write `selection.json` (with the full table), print the choice.

Remember the pilot's gain is the maximum of 84 noisy numbers, so it is optimistic (the
"winner's curse"). That's fine: the main run re-measures on held-out rules.

### 5.17 `qa` (lines 423–442): LoCoMo questions for the fact runs

```python
423 def qa(args):
424     from vllm import SamplingParams
425     from jeval_v2.generate import chat, load_llm
426     out = Path(args.output_dir) / "main"
427     runs = [r for r in read_jsonl(out / "runs.jsonl") if r.get("questions")]
428     texts = by_run(read_jsonl(out / "compressions.jsonl"))
429     base = {r["segment_id"]: f"fact:{r['segment_id']}:F0" for r in runs}
```

- 424–425: vLLM, and E11's `load_llm` (needs `--model`, `--revision`, `--max-model-len`,
  `--seed`) and `chat` (wraps each prompt as one user message).
- 427: runs that have questions: F1/F2 runs of turns with at least one in-segment question.
- 429: each segment's F0 id.

```python
430     jobs = []
431     for r in runs:
432         for rid in (r["id"], base[r["segment_id"]]):
433             for c, memory in enumerate(texts[rid]):
434                 for q in r["questions"]:
435                     jobs.append((rid, r["id"], c, q, memory))
436     jobs = list({(rid, c, q["key"]): (rid, owner, c, q, m) for rid, owner, c, q, m in jobs}.values())
```

- 432: ask each question of the edited run's compressions **and** of its segment's F0
  compressions.
- 433–435: one job per (compression, question).
- 436: de-duplicate by (compression run, candidate, question): F0 is shared by F1 and F2 of
  all turns in the segment, so the same F0 question would otherwise be asked many times.

```python
437     prompts = [QA_PROMPT.format(memory=m, question=q["question"]) for *_, q, m in jobs]
438     outputs = chat(load_llm(args), prompts, SamplingParams(temperature=0.0, max_tokens=64))
439     write_jsonl(out / "qa.jsonl", [{"id": rid, "cand": c, "key": q["key"], "prediction": o.outputs[0].text.strip(),
440                                     "f1": score_answer(o.outputs[0].text.strip(), q["answer"], q["category"])}
441                                    for (rid, _, c, q, _), o in zip(jobs, outputs)])
442     print(json.dumps({"answers": len(jobs)}))
```

E11's QA prompt, greedy (temperature 0), up to 64 tokens; score with LoCoMo F1; one row per
answer, keyed by the compression's run id, candidate and question key.

### 5.18 Report: `RULE_CONTRASTS`, `interval`, `rule_table` (lines 447–468)

```python
447 RULE_CONTRASTS = (("A1", "A0"), ("A1", "A2"), ("A1", "A3"), ("A4", "A0"), ("T1", "A0"), ("A1", "T1"),
448                   ("T1", "M1"), ("T1", "M2"), ("H1", "H0"), ("H2", "H0"))
451 def interval(draws):
452     return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
```

The 10 contrasts of §2.9 and the 95% percentile interval. Note `np.percentile` returns
NaN if *any* draw is NaN (checked: `np.percentile([0.1, nan, 0.3], 2.5) → nan`). That
matters for the mediation share (§5.19).

```python
455 def rule_table(runs, texts, answers):
456     """{(content, arm): {rule: {measure: mean over hosts}}}."""
457     said = defaultdict(dict)
458     for a in answers:
459         said[(a["id"], a["question"])][a["cand"]] = a["yes"]
```

`answers.jsonl` (from E13's `ask`) has one row per (memory id, candidate, question): `cand`
0–7 = the 8 compressions, `cand = −1` = the uncompressed memory; `yes` is `True`, `False` or
`None` (unparsed). Index them.

```python
460     cell = defaultdict(lambda: defaultdict(list))
461     for r in runs:
462         m = run_measures(texts[r["id"]], r["key"])
463         own = said[(r["id"], r["question"])]
464         m["yes_compressed"] = float(np.mean([v is True for c, v in own.items() if c >= 0])) if own else np.nan
465         m["yes_original"] = float(own.get(-1) is True) if own else np.nan
466         cell[(r["content"], r["arm"])][r["rule"]].append(m)
467     return {k: {rule: {x: float(np.nanmean([m[x] for m in ms])) for x in ms[0]} for rule, ms in v.items()}
468             for k, v in cell.items()}
```

- 462: kept, degenerate, words.
- 464: `yes_compressed` = share of the 8 compressions where the reader said yes (`None`
  counts as not-yes).
- 465: `yes_original` = did the reader say yes on the uncompressed memory. For A0–A4 the
  text is identical, so this is identical too (edits don't touch what the reader reads).
- 466: file under (content, arm) and rule; one entry per host.
- 467: average each measure over the rule's hosts (`nanmean` skips missing answers).

Note what is **not** here: the C control runs have no `"unit"` key, so `report` never passes
them in (line 574). Their answers are computed by `ask` but never appear in `report.json`,
even though design.md says "The control arm C and `yes_original` measure that bias". You
would have to read them out of `answers.jsonl` by hand.

### 5.19 `rule_report` (lines 471–500)

```python
471 def rule_report(table, bootstrap, seed):
472     rng = np.random.default_rng(seed)
473     out = {"by_arm": {f"{arm}/{content}": {x: float(np.nanmean([v[x] for v in rules.values()]))
474                                            for x in next(iter(rules.values()))}
475                       for (content, arm), rules in sorted(table.items())}}
```

`by_arm`: for each arm and content, the mean over rules of every measure (e.g.
`"A1/nonce": {"kept": …, "degenerate": …, "words": …, "yes_compressed": …, "yes_original": …}`).
`next(iter(...))` takes the measure names from the first rule.

```python
476     contrasts = {}
477     for content in ("nonce", "real"):
478         for a, b in RULE_CONTRASTS:
479             A, B = table.get((content, a)), table.get((content, b))
480             if not A or not B:
481                 continue
482             ids = sorted(set(A) & set(B))
483             entry = {}
484             for x in ("kept", "yes_compressed", "degenerate", "words"):
485                 d = np.array([A[i][x] - B[i][x] for i in ids])
486                 d = d[~np.isnan(d)]
487                 if len(d):
488                     entry[x] = {"diff": float(d.mean()),
489                                 "interval_95": interval([rng.choice(d, len(d)).mean() for _ in range(bootstrap)])}
490             contrasts[f"{a} - {b} ({content})"] = entry
```

- 482: the rules present in both arms.
- 485: per-rule paired differences; 486 drop NaNs.
- 488–489: the mean difference and its paired bootstrap interval: `rng.choice(d, len(d))`
  draws `len(d)` rules with replacement. Since `d` is already per-rule differences,
  resampling `d` is resampling rules with their pairing intact.
- 490: key like `"A1 - A0 (nonce)"` (the gate looks up exactly this string).

```python
491         T1, M1, A0 = (table.get((content, k)) for k in ("T1", "M1", "A0"))
492         if T1 and M1 and A0:
493             ids = np.array(sorted(set(T1) & set(M1) & set(A0)))
494             share = lambda s: (np.mean([T1[i]["kept"] - M1[i]["kept"] for i in s]) /
495                                (np.mean([T1[i]["kept"] - A0[i]["kept"] for i in s]) or np.nan))
496             contrasts[f"mediation share ({content})"] = {
497                 "share": float(share(ids)), "interval_95": interval([share(rng.choice(ids, len(ids)))
498                                                                      for _ in range(bootstrap)])}
499     out["contrasts"] = contrasts
500     return out
```

- 494–495: ratio of means. `… or np.nan`: if the denominator is exactly `0.0` (falsy),
  use NaN instead of dividing by zero.
- 497–498: bootstrap by resampling rule ids and recomputing the ratio.

**Risk:** with 20 rules and kept values in steps of 1/40 (8 samples × 5 hosts), a resample
whose mean `T1 − A0` is exactly 0 is possible when the effect is modest. That draw is NaN,
and one NaN makes `np.percentile` return `[nan, nan]` for the whole interval. In `gate`,
`nan <= 0 <= nan` is `False`, so the mediation share counts as "not null" and a run that
should be **FAIL** would come out **MIXED**. Also, when `T1 − A0` is small, the ratio's
draws can be huge (dividing by something close to 0). Fix if wanted: `np.nanpercentile`,
and report how many draws were NaN.

### 5.20 `gate` (lines 503–515)

```python
503 def gate(contrasts):
504     get = lambda k: contrasts.get(k, {}).get("kept")
505     a10, a12, t10 = get("A1 - A0 (nonce)"), get("A1 - A2 (nonce)"), get("T1 - A0 (nonce)")
506     med = contrasts.get("mediation share (nonce)")
507     if not a10 or not a12:
508         return "INCOMPLETE"
```

Pull the `kept` entries of the three gate contrasts (made-up object only) and the mediation
share. Without the two primary contrasts there is no verdict.

```python
509     passed = a10["interval_95"][0] > 0 and a12["interval_95"][0] > 0
510     if passed:
511         return "STRONG PASS" if t10 and a10["diff"] >= t10["diff"] else "PASS"
```

PASS needs both lower bounds above 0. STRONG PASS additionally needs the injection's point
estimate to be at least the rule sentence's (point estimates, not intervals, as
pre-registered).

```python
512     reportable = t10 and t10["interval_95"][0] > 0 and med and not np.isnan(med["share"])
513     med_null = not reportable or med["interval_95"][0] <= 0 <= med["interval_95"][1]
514     a10_null = a10["interval_95"][0] <= 0 <= a10["interval_95"][1]
515     return "FAIL" if a10_null and med_null else "MIXED"
```

- 512: the share is reportable only if the text effect itself is clearly positive and the
  share isn't NaN (only the *point* is checked; see the NaN-interval risk above).
- 513: "mediation is null" = not reportable, or its interval contains 0.
- 514: "injection is null" = its interval contains 0. (An interval entirely *below* 0, i.e.
  injection hurts, is not null → MIXED, which is the honest label.)
- 515: both null → FAIL; anything else → MIXED.

### 5.21 `fact_report` (lines 518–565)

```python
518 def fact_report(runs, texts, qa_rows, bootstrap, seed):
519     qa_by_id = defaultdict(list)
520     for row in qa_rows:
521         qa_by_id[row["id"]].append(row)
522     base = {r["segment_id"]: r for r in runs if r["arm"] == "F0"}
523     per_turn = defaultdict(dict)
```

Index QA rows by compression run id; find each segment's F0 run; `per_turn[(conv, segment,
dia_id)][arm] = measures`.

```python
524     for r in runs:
525         if r["arm"] not in ("F1", "F2"):
526             continue
527         b = base.get(r["segment_id"])
528         if b is None:  # baseline not compressed yet (partial run)
529             continue
530         turn = next(t for t in r["turns"] if t["dia_id"] == r["dia_id"])
531         others = [t for t in r["turns"] if t["dia_id"] != r["dia_id"]]
532         key = (r["group_id"], r["segment_id"], r["dia_id"])
```

For each edited run: its segment's baseline (skip if F0 wasn't compressed: `report` only
passes runs with compressions), the edited turn, the other turns, and the key.

```python
533         for arm, rid in ((r["arm"], r["id"]), ("F0", b["id"])):
534             per_turn[key][arm] = {
535                 "kept_turn": kept_share(turn["text"], texts[rid]),
536                 "kept_other": float(np.nanmean([kept_share(t["text"], texts[rid]) for t in others])) if others else np.nan,
537                 "words": float(np.mean([len(t.split()) for t in texts[rid]])),
538                 "degenerate": float(np.mean([degenerate(t) for t in texts[rid]]))}
```

For the edited arm and for F0: kept share of the edited turn, mean kept share of the other
turns (spillover), words, degenerate. (F0's entry is recomputed for both F1 and F2 of the
same turn; same value, a little wasted work.)

```python
539         if r.get("questions"):
540             # qa rows for F0 are stored under the F0 id for every question it was asked
541             keys = {q["key"] for q in r["questions"]}
542             for arm, rid in ((r["arm"], r["id"]), ("F0", b["id"])):
543                 scores = [row["f1"] for row in qa_by_id[rid] if row["key"] in keys]
544                 if scores:
545                     per_turn[key][arm]["qa_f1"] = float(np.mean(scores))
```

QA F1 for this turn's questions only: the F0 rows hold answers to every question of every
needed turn in the segment, so filter by this turn's keys. Mean over compressions × questions.

```python
546     rng = np.random.default_rng(seed)
547     out = {"turns": len(per_turn), "conversations": len({k[0] for k in per_turn})}
548     for a, b in (("F1", "F0"), ("F1", "F2"), ("F2", "F0")):
549         entry = {}
550         for x in ("kept_turn", "kept_other", "qa_f1", "words", "degenerate"):
551             diffs = defaultdict(list)
552             for (group, _, _), arms in per_turn.items():
553                 if a in arms and b in arms and x in arms[a] and x in arms[b]:
554                     v = arms[a][x] - arms[b][x]
555                     if not np.isnan(v):
556                         diffs[group].append(v)
557             if not diffs:
558                 continue
559             groups = sorted(diffs)
560             stat = lambda gs: float(np.mean([v for g in gs for v in diffs[g]]))
561             entry[x] = {"diff": stat(groups), "turns": sum(len(v) for v in diffs.values()),
562                         "interval_95_by_conversation": interval([stat(rng.choice(groups, len(groups)))
563                                                                  for _ in range(bootstrap)])}
564         out[f"{a} - {b}"] = entry
565     return out
```

- 548: three contrasts.
- 551–556: per-turn differences, grouped by conversation.
- 560: the statistic = mean over all turns of the given conversations (turn-weighted; a
  conversation drawn twice counts twice).
- 562: resample conversations with replacement (§2.13's example), 2000 times.

### 5.22 `report` (lines 568–585)

```python
568 def report(args):
569     out = Path(args.output_dir) / "main"
570     texts = by_run(read_jsonl(out / "compressions.jsonl"))
571     all_runs = read_jsonl(out / "runs.jsonl")
572     runs = [r for r in all_runs if texts.get(r["id"])]  # a partial run reports what exists, and says so
573     answers = read_jsonl(out / "answers.jsonl") if (out / "answers.jsonl").exists() else []
574     rule_runs_ = [r for r in runs if "unit" in r]
```

Load everything; keep only runs that have compressions (`.get` on a defaultdict does not
create entries); answers may not exist yet; rule runs = those with a `unit` (A/T/M/H arms;
not C, not F). The trailing underscore in `rule_runs_` just avoids shadowing the function
`rule_runs`.

```python
575     result = {"selection": json.loads((Path(args.output_dir) / "pilot" / "selection.json").read_text()),
576               "rules": rule_report(rule_table(rule_runs_, texts, answers), args.bootstrap, args.seed)}
577     result["selection"].pop("table", None)
578     result["gate"] = gate(result["rules"]["contrasts"])
579     result["runs_without_compressions"] = len(all_runs) - len(runs)
580     qa_rows = read_jsonl(out / "qa.jsonl") if (out / "qa.jsonl").exists() else []
581     result["facts"] = fact_report([r for r in runs if r["arm"].startswith("F")], texts, qa_rows,
582                                   args.bootstrap, args.seed)
583     text = json.dumps(result, indent=2)
584     (out / "report.json").write_text(text)
585     print(text)
```

The selection (without the big table), the rule report, the gate, how many runs are
missing (so a partial report says so), the fact report; written to `main/report.json` and
printed.

### 5.23 `main` (lines 588–640): the command line

```python
588 def main():
589     parser = argparse.ArgumentParser(description=__doc__)
590     sub = parser.add_subparsers(dest="command", required=True)
```

A parser with sub-commands; one is required.

```python
591     p = sub.add_parser("directions")
592     p.add_argument("--lens", nargs=2, required=True, help="the two E15 fold lenses of the compressor")
593     p.add_argument("--model", required=True)
594     p.add_argument("--revision", required=True)
595     p.add_argument("--segments", required=True)
596     p.add_argument("--ratio", type=float, default=0.5)
597     p.add_argument("--device", default="cuda")
598     p.add_argument("--output", required=True)
599     p.set_defaults(run=directions)
```

`directions`: exactly two lens files; model and revision (pinned); segments for the `σ`
prompts; ratio for those prompts; device; output `.npz`. `set_defaults(run=…)` attaches the
function to call.

```python
600     p = sub.add_parser("runs")
601     p.add_argument("--stage", choices=["pilot", "main"], required=True)
602     p.add_argument("--triage-repo", required=True)
603     p.add_argument("--segments", required=True, help="E11 segments.jsonl")
604     p.add_argument("--locomo", help="locomo10.json; required for the main stage")
605     p.add_argument("--directions", required=True)
606     p.set_defaults(run=make_runs)
```

`runs`: stage, the paper repo, segments, LoCoMo (main only), the directions file (only its
metadata is read, for the layer count).

```python
607     p = sub.add_parser("compress")
608     p.add_argument("--stage", choices=["pilot", "main"], required=True)
609     p.add_argument("--model", required=True)
610     p.add_argument("--revision", required=True)
611     p.add_argument("--directions", required=True)
612     p.add_argument("--device", default="cuda")
613     p.add_argument("--ratio", type=float, default=0.5)
614     p.add_argument("--n", type=int, default=8)
615     p.add_argument("--temperature", type=float, default=0.8)
616     p.add_argument("--top-p", type=float, default=0.95)
617     p.add_argument("--batch", type=int, default=4, help="runs per generate call (each with n samples)")
618     p.add_argument("--limit", type=int, help="only the first N pending runs (smoke tests)")
619     p.add_argument("--only", help="only runs whose id matches this regular expression (smoke tests)")
620     p.set_defaults(run=compress)
```

`compress`: the E11 sampling settings as defaults; `--batch 4` → 32 sequences per generate
call; smoke-test filters. (`--top-p` becomes `args.top_p`: argparse turns dashes into
underscores.)

```python
621     p = sub.add_parser("select")
622     p.set_defaults(run=select)
623     p = sub.add_parser("qa")
624     p.add_argument("--model", required=True)
625     p.add_argument("--revision", required=True)
626     p.add_argument("--max-model-len", type=int, default=8192)
627     p.set_defaults(run=qa)
628     p = sub.add_parser("report")
629     p.add_argument("--bootstrap", type=int, default=2000)
630     p.set_defaults(run=report)
```

`select` needs only the output dir; `qa` needs the vLLM settings; `report` the number of
bootstrap draws.

```python
631     for name, p in sub.choices.items():
632         if name != "directions":
633             p.add_argument("--output-dir", required=True)
634         p.add_argument("--seed", type=int, default=0)
635     args = parser.parse_args()
636     args.run(args)
...
639 if __name__ == "__main__":
640     main()
```

Every sub-command except `directions` (which has `--output`) gets `--output-dir`; all get
`--seed`. Parse and dispatch. The last two lines make `python -m jeval_v2.thought_swap …` work.

---

## Part 6 · The tests

[`jeval_v2/tests/test_thought_swap.py`](../jeval_v2/tests/test_thought_swap.py). All 8 pass
locally. The model tests use a **tiny random Qwen2** (3 layers, width 16, 60-token
vocabulary, float64), so they test the plumbing exactly without downloading anything.

```python
13  def tiny_qwen2(layers=3, d=16):
14      config = transformers.Qwen2Config(vocab_size=60, hidden_size=d, intermediate_size=32, num_hidden_layers=layers,
15                                        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
16                                        tie_word_embeddings=False, pad_token_id=0, eos_token_id=59)
17      torch.manual_seed(0)
18      return transformers.Qwen2ForCausalLM(config).double().eval().requires_grad_(False)
```

Same architecture class as the real compressor (so `model.model.layers` and the decoder
block's output format are the real ones), seeded, in double precision so `allclose` checks
are tight.

| Test | What it proves |
|---|---|
| `test_apply_edit_operations` | **inject** adds exactly `scale·u` to every row; **ablate** leaves `h·u = 0` (to 1e−12); **swap** makes `new·c = old·e'` and `new·e' = old·c`, and the part of `h` outside `span(c, e')` is unchanged. This is the proof of §2.6, checked numerically on 4 random 8-D rows. |
| `test_editor_changes_only_chosen_rows_positions_and_layers_on_prefill` | With an inject planned at layer 2, row 1, positions 2–3: layer 1 is untouched; row 0 is untouched; positions 2–3 of row 1 moved by exactly `3u`; positions 0, 1, 4 of row 1 at layer 2 are untouched; at layer 3, positions 0–1 are unchanged (**causal attention**: an edit can't reach earlier positions) while positions 2+ changed. Then a one-position forward pass gives the same logits with or without an editor: **decode steps are not edited**. (The capture hooks are registered *after* the editor, so they see the edited output; hooks run in registration order.) |
| `test_edited_generation_with_left_padding_and_expanded_rows` | Through real `generate` with `num_return_sequences=2`: run 0 (a short, left-padded, unedited prompt) produces the **same** tokens in rows 0 and 1 as the prompt run alone, unpadded (so left padding and position ids are right); run 1 (edited with a big α = 50) produces identical rows 2 and 3 (so rows `r·n … r·n+n−1` belong to run `r` and both got the edit) that **differ** from the unedited output. Sampling with `top_k=1` is deterministic but goes through the sampling code path the real run uses. |
| `test_insert_with_span_and_token_positions` | The inserted line is `"Bo: Never do X."` and the returned span slices out exactly `"Never do X."`; `token_positions` returns overlapping tokens `[1, 2]`. |
| `test_pilot_and_main_runs` | The split gives 8 pilot rules disjoint from main. Pilot: `8 × 2 × (1 + 3·3·2)` runs with 3 layers, all made-up and declarative. Main: exactly the 11 arms; one control per (main rule, host); M1's span is exactly `"This must never be ignored."` and its layers are `[2, 3]` (= `l*..L`); A1's span is exactly the fact text, which contains `zorplex`; all arms of a unit share one host segment. |
| `test_fact_runs_target_needed_turns_and_link_questions` | One segment with three turns; turn D1:2 is needed by a category-4 question (in segment) and a category-1 question that also needs D9:9 (outside); D1:1 is cited only by an adversarial (category 5) question. Result: F0, F1, F2 for D1:2 only; the span is exactly `"I went to Boston"` (speaker prefix excluded); only the in-segment question is linked. |
| `test_select_picks_largest_gain_within_fluency` | The toy table of §2.8: a degenerate cell with gain 1.0 loses to a fluent cell with gain 0.5. |
| `test_degenerate_and_gate` | `degenerate` on a 3× repeated 4-gram vs a clean sentence; the gate returns STRONG PASS (A1−A0 0.12 ≥ T1−A0 0.10), PASS (0.05 < 0.10), FAIL (A1−A0 straddles 0 and the mediation interval `[−0.5, 0.6]` straddles 0), MIXED (A1−A0 null but mediation `[0.2, 0.9]` positive). |

What the tests do **not** cover: `directions` (needs a lens file), `compress` end to end
(needs a model on disk), `qa`, `rule_report`/`fact_report` statistics, the NaN-interval
case of the gate, and the multi-line-turn speaker case.

---

## Part 7 · How to run

### 7.1 `setup.md` in brief

[`setup.md`](../experiments/exp02_text_vs_thought_swap/setup.md) says:

- **Depends on** E15's Qwen2.5-7B lens, `lens-fold0.npz` and `lens-fold1.npz` in `JEVAL_E15_DIR`.
- **Environment variables**: `JEVAL_E15_DIR`, `JEVAL_SEGMENTS` (E11 `segments.jsonl`),
  `JEVAL_LOCOMO` (`locomo10.json`), `JEVAL_TRIAGE_REPO` (the paper repo at a pinned commit),
  `JEVAL_LLM` / `JEVAL_LLM_REVISION` (the E11 compressor), `JEVAL_RUN_DIR`; optional
  `JEVAL_BATCH` (4) and `JEVAL_SEED` (0).
- **Smoke test first**: `compress --stage pilot … --limit 8`, then read
  `pilot/compressions.jsonl` by eye. (It needs `pilot/runs.jsonl` to exist, i.e. run
  `directions` and `runs --stage pilot` first, as the pilot script does.) While you're
  there: check A0's degenerate rate (§2.8) and a few inserted lines' speaker names (§5.5).
- **Then** `sbatch pilot.sbatch`, look at `pilot/selection.json` (if it says `stop`, revise
  design.md before anything else; also check it didn't pick layer 28, §2.5.3), then
  `sbatch main.sbatch`.
- **Cost estimates** (H200, to be checked against the smoke run): directions minutes; pilot
  2,704 runs × 8 ≈ 2.5–3 h; main E13 part ≈ 2,300 runs ≈ 2.5 h; facts ≈ 3,400 runs ≈ 3.5 h;
  reader + QA < 30 min. Time limits: 8 h pilot, 16 h main; resubmit to continue.
- **Outputs**: `directions.npz` + metadata; `pilot/{runs,compressions}.jsonl`,
  `pilot/selection.json`; `main/{runs,items,controls,compressions,answers,qa}.jsonl`,
  `main/report.json`.

### 7.2 `pilot.sbatch`, line by line

```bash
1   #!/bin/bash
2   #SBATCH --job-name=jeval-e16-pilot
3   #SBATCH --gres=gpu:1
4   #SBATCH --cpus-per-task=8
5   #SBATCH --mem=64G
6   #SBATCH --time=08:00:00
7   #SBATCH --output=jeval-e16-pilot-%j.log
```

Bash script; Slurm directives: job name, one GPU, 8 CPU cores, 64 GB RAM (the two lens files
plus their mean fit comfortably), 8-hour limit, log file named with the job id (`%j`).
Account and partition are passed on the `sbatch` command line (see setup.md).

```bash
10  set -euo pipefail
11  module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
```

`-e` stop on any error, `-u` error on unset variables, `-o pipefail` a pipe fails if any part
fails. Load the cluster's Python module (overridable).

```bash
12  : "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
13  cd "${JEVAL_REPO_ROOT}"
14  : "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
...
21  : "${JEVAL_LLM_REVISION:?Set JEVAL_LLM_REVISION to the exact model commit}"
```

`: "${VAR:?message}"` is a bash idiom: `:` does nothing, but expanding `${VAR:?msg}` aborts
with `msg` if `VAR` is unset or empty. So the job fails in the first second, with a clear
message, instead of an hour in. Line 13 moves to the repo so `python -m jeval_v2…` imports work.

```bash
22  export HF_HOME="${JEVAL_CACHE_DIR}/hf"
23  export HF_HUB_CACHE="${HF_HOME}/hub"
24  export HF_HUB_OFFLINE=1
25  mkdir -p "${JEVAL_RUN_DIR}"
```

Hugging Face cache on scratch, and **offline**: compute nodes usually have no internet, and
offline mode makes a missing model fail fast instead of hanging. The model must be
downloaded beforehand. Create the run directory.

```bash
26  seed=(--seed "${JEVAL_SEED:-0}")
27  llm=(--model "${JEVAL_LLM}" --revision "${JEVAL_LLM_REVISION}")
28  dirs="${JEVAL_RUN_DIR}/directions.npz"
```

Bash arrays holding repeated arguments (`"${llm[@]}"` expands to the 4 words, safely quoted).

```bash
29  [ -s "${dirs}" ] || "${JEVAL_PYTHON}" -m jeval_v2.thought_swap directions "${llm[@]}" \
30    --lens "${JEVAL_E15_DIR}/lens-fold0.npz" "${JEVAL_E15_DIR}/lens-fold1.npz" --segments "${JEVAL_SEGMENTS}" \
31    --output "${dirs}" "${seed[@]}"
```

`[ -s file ] || cmd` = "run `cmd` only if `file` doesn't exist or is empty". That's how
reruns skip finished stages. Stage 1: directions.

```bash
32  [ -s "${JEVAL_RUN_DIR}/pilot/runs.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.thought_swap runs --stage pilot \
33    --triage-repo "${JEVAL_TRIAGE_REPO}" --segments "${JEVAL_SEGMENTS}" --directions "${dirs}" \
34    --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
```

Stage 2: build the pilot runs (CPU, seconds), skipped if they exist.

```bash
35  # resumes: runs already in compressions.jsonl are skipped
36  "${JEVAL_PYTHON}" -m jeval_v2.thought_swap compress --stage pilot "${llm[@]}" --directions "${dirs}" \
37    --batch "${JEVAL_BATCH:-4}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
38  "${JEVAL_PYTHON}" -m jeval_v2.thought_swap select --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
```

Stage 3: compress, always called (it resumes by itself; when everything is done it loads the
model and finds nothing to do, which costs a minute). Stage 4: select (seconds). If the job
times out during compress, `select` doesn't run; resubmit.

### 7.3 `main.sbatch`, line by line

Lines 1–24 are the same pattern (16-hour limit, plus `JEVAL_LOCOMO`; no `JEVAL_E15_DIR`
needed since `directions.npz` exists).

```bash
25  # vLLM's FlashInfer sampler JIT-compiles on GPUs without prebuilt kernels (H200) and needs ninja (see E13)
26  export VLLM_USE_FLASHINFER_SAMPLER=0
```

The E13 lesson ([08](08_mistakes_and_changes.md)): vLLM's FlashInfer sampler tries to compile
kernels on H200 and fails without `ninja`; use the PyTorch sampler. Only the vLLM stages
(`ask`, `qa`) care.

```bash
27  seed=(--seed "${JEVAL_SEED:-0}")
28  llm=(--model "${JEVAL_LLM}" --revision "${JEVAL_LLM_REVISION}")
29  dirs="${JEVAL_RUN_DIR}/directions.npz"
30  main="${JEVAL_RUN_DIR}/main"
31  [ -s "${JEVAL_RUN_DIR}/pilot/selection.json" ] || { echo "run pilot.sbatch first"; exit 1; }
```

Refuse to start without the pilot's choice. (A `stop` selection is caught one step later by
`runs --stage main`, which exits with a message.)

```bash
32  [ -s "${main}/runs.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.thought_swap runs --stage main \
33    --triage-repo "${JEVAL_TRIAGE_REPO}" --segments "${JEVAL_SEGMENTS}" --locomo "${JEVAL_LOCOMO}" \
34    --directions "${dirs}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
35  "${JEVAL_PYTHON}" -m jeval_v2.thought_swap compress --stage main "${llm[@]}" --directions "${dirs}" \
36    --batch "${JEVAL_BATCH:-4}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
```

Build main runs (rule runs, controls, fact runs), then compress them all with hooks (resumable).

```bash
37  # the E13 reader question, on every rule run and its host control (reads main/items.jsonl and controls.jsonl)
38  [ -s "${main}/answers.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.jlens_swaps ask "${llm[@]}" --output-dir "${main}" "${seed[@]}"
```

E13's own `ask`, pointed at `main/`. It reads `items.jsonl`, `controls.jsonl` and
`compressions.jsonl` there and, for each item and its control, asks the yes/no question of
the uncompressed memory (`cand −1`) and of each compression, greedily, in vLLM. Note
`--output-dir` is `main/` here, while `thought_swap`'s commands take the run directory and add
`main/` themselves. Because `answers.jsonl` is written in one go at the end, `ask` is
all-or-nothing (no partial resume); it's under 30 minutes, so fine.

```bash
39  [ -s "${main}/qa.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.thought_swap qa "${llm[@]}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
40  "${JEVAL_PYTHON}" -m jeval_v2.thought_swap report --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
```

LoCoMo QA for the fact runs (vLLM), then the report (CPU, seconds). Each vLLM stage is its
own process, so the transformers model from `compress` has already freed the GPU.

---

## Part 8 · Bugs, risks and oddities found while writing this

> **Update: what was fixed after this chapter was written (before any cluster run).** Line numbers above show
> the earlier version.
> - **MIXED instead of FAIL (bug 1): fixed.** `interval` drops undefined draws; the mediation entry records
>   `undefined_draws`; the gate treats an undefined interval as null.
> - **Layer-28 placebo (bug 2): fixed.** The pilot sweeps layers 1..27 only: 27 × 3 × 2 + 1 = 163 runs per
>   unit, 2,608 in total (design.md and setup.md updated).
> - **Control arm C (bug 5): fixed.** Every run now also carries `control_yes_compressed` and
>   `control_yes_original`: the reader's yes rate for the same question on the host without the inserted
>   turn, so reader bias appears in `report.json` next to each arm.
> - **Also fixed, found by the laptop smoke run:** `directions` now creates its output folder; `select` skips
>   runs that were not compressed (a partial pilot used to turn every cell into NaN and stop); the compression
>   prompt passes `enable_thinking=False` (Qwen3 only; Qwen2.5's prompt is unchanged).
> - **Still open, and design decisions rather than bugs:** bug 3 (the baseline's own repetition rate against
>   the 5% limit — check A0's rate in the first pilot before trusting a "stop"), bug 4 (fluency limits
>   only on the rule arm, no minimum gain), bug 6 (inherited speaker choice), bug 7 (mediation share is a
>   lower bound), bugs 8–9.

None of these is a crash in the normal path (the tests pass). Ordered by how much they could
change a conclusion.

| # | Where | What | Consequence | Suggested fix |
|---|---|---|---|---|
| 1 | `rule_report` lines 494–498 + `gate` line 513 | A bootstrap draw whose mean `T1 − A0` is exactly 0 gives a NaN share; one NaN makes `np.percentile` return `[nan, nan]`; `nan <= 0 <= nan` is False, so the gate treats mediation as non-null | A run that should be **FAIL** can be reported as **MIXED** | `np.nanpercentile`, and record the NaN count |
| 2 | design / `rule_runs` line 161, `select` | Injection (or ablation) at layer 28 is an exact no-op on generated text (block 28's output at prompt positions only feeds discarded logits) | 6 of 168 edited pilot runs per unit are placebos; the selection rule could pick layer 28 by noise, and the main run would then test nothing | Exclude `l = L` from the sweep, or keep it as a labelled placebo and forbid selecting it |
| 3 | `select` / design | Baseline (A0) degenerate rate is neither measured nor reported; the 4-gram ≥ 3 rule flags ordinary summaries ("Melanie said she is" × 3) | The 5% limit may reject every cell (pilot stops) or select oddly | Add A0's degenerate rate to the table; check it in the smoke run; consider comparing to the baseline rate |
| 4 | `select` | Fluency limits apply to the rule arm only; no minimum gain | A cell where *random* injection breaks fluency gets an inflated `c − r` gain; a negative best gain still proceeds | Apply limits to both arms; decide what a non-positive best gain means |
| 5 | `report` line 574 | C control runs are compressed and asked, but never reported | design.md's "control arm C measures reader bias" is not in `report.json` | Add a C row to `by_arm` |
| 6 | `insert_with_span` line 111 (inherited from E13) | If the line before the insertion is a continuation of a multi-line turn, the "speaker" is garbage and the new turn splits someone's turn | Odd text in some units (paired, so contrasts stay valid, but noisier) | Use `turn_spans`' speaker logic to find the speaker and insert at turn boundaries |
| 7 | M1/M2 design | Ablation covers layers `l*..28` only at the sentence's tokens; layers `< l*` still carry `c`, read by later positions | Mediation share is a lower bound; a small share doesn't mean "not mediated by c" | State it in results.md |
| 8 | `compress` lines 316, 354–355 | Resume is by run id; a kill during a buffer auto-flush could leave a run with < 8 candidates (counted as done) or a half line (crash on resume) | Rare | Write a batch's lines to a string and `write` it once, or check candidate counts on resume |
| 9 | `compress` line 341 | Batch seeds depend on batch composition, which depends on which runs were already done | A resumed run isn't bit-identical to an uninterrupted one | Fine as long as nobody claims bit reproducibility |
| 10 | `directions` lines 70, 98 | Model check is an exact string match and ignores the revision; metadata lists all `FIXED` words, not those actually used | A local-path E15 run fails the check; a dropped word wouldn't be visible | Compare revisions too; record the matched words |
| 11 | `directions` line 81 | One random direction per layer (one seed) | A2/M2 are one sample of "random" | Optional: a second seed as a sensitivity check |

And one conceptual caveat to keep in mind when reading the result: the lens vector
`a_v(l, b)` is a **gradient** (a reading direction). Adding it is the steepest way to raise
the readout under the plain Euclidean metric, but it need not be the direction the model
itself *writes* "rule" into (this is the "whitened write" idea from
[08, C8](08_mistakes_and_changes.md)). A null for E16 is a null for this way of writing.

---

## Part 9 · One-paragraph summary

E13 showed that appending "This must never be ignored." makes a fact survive compression
more often. Under causal attention an appended sentence cannot touch the fact's own hidden
states, so E16 asks whether writing a "rule" direction (the unit mean of E15's lens vectors
for six rule words) straight into the fact's hidden states does the same, against a random,
a neutral and a far-horizon direction of identical size (`α σ_l`); whether removing that
direction at the rule sentence removes part of the text effect (mediation share); and
whether injecting it at real needed LoCoMo turns helps them survive and be answered. A pilot
over all 28 layers × α ∈ {2, 4, 8} on 8 held-out rules picks one cell by a pre-registered
rule with fluency limits; the main run tests that cell on 20 rules × 5 hosts × 2 object types
in 11 arms, plus ~1,400 needed turns, with rule-level and conversation-level bootstraps and a
PASS / STRONG PASS / FAIL / MIXED gate. It runs in transformers with prefill-only forward
hooks; it has not been run yet.
