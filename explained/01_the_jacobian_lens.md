# 01 · The Jacobian lens from zero

> **What this chapter is for.** By the end you should be able to read
> [jlens.py](../jeval_v2/jlens.py), [jlens_trace.py](../jeval_v2/jlens_trace.py) and
> [horizon_lens.py](../jeval_v2/horizon_lens.py) and know what every line computes and why,
> and say exactly what the E12 and E15 numbers can and cannot mean.
>
> **How it is built.** Each idea comes as: the equation, what each symbol is, then a small example with
> real numbers worked by hand (and checked with a Python run). The toy numbers are made up to be easy
> to follow. They are **not** from any model.

Contents

1. [The residual stream: what a transformer actually carries around](#1-the-residual-stream)
2. [The logit lens: the crude first guess](#2-the-logit-lens)
3. [Derivatives and Jacobians, for a five-year-old who likes tables](#3-derivatives-and-jacobians)
4. [The J-lens definition](#4-the-j-lens-definition)
5. [The vector-Jacobian product trick (jlens.py)](#5-the-vector-jacobian-product-trick)
6. [The full-matrix version (jlens_trace.py)](#6-the-full-matrix-version)
7. [Variants used in this project, and what E12 found](#7-variants-used-in-this-project)
8. [J-space and concept swaps (from the literature notes)](#8-j-space-and-concept-swaps)
9. [The long-horizon lens (E15)](#9-the-long-horizon-lens-e15)
10. [What the lens is NOT](#10-what-the-lens-is-not)
11. [Cheat sheet](#11-cheat-sheet)

---

## 1. The residual stream

### 1.1 The picture

A decoder-only transformer (Qwen3-8B, Qwen2.5-7B, and so on) reads a row of tokens and, at **every**
position, keeps one vector of numbers. That vector is the **residual stream** at that position. Each
layer reads the vectors, computes a correction, and **adds** it. Nothing is ever overwritten. Layers
just keep adding notes to a shared notepad, one notepad per position.

```
 tokens:        "The"      "cat"      "sat"      "on"       "the"
 positions t:     0          1          2          3          4
                  │          │          │          │          │
 embed (lookup)   ▼          ▼          ▼          ▼          ▼
 h_0,t         [ h_0,0 ]  [ h_0,1 ]  [ h_0,2 ]  [ h_0,3 ]  [ h_0,4 ]     each box = d numbers
                  │   ╲      │   ╲      │   ╲      │   ╲      │
 layer 1          ▼    ╲──►  ▼    ╲──►  ▼    ╲──►  ▼    ╲──►  ▼          attention looks LEFT only
 h_1,t         [ h_1,0 ]  [ h_1,1 ]  [ h_1,2 ]  [ h_1,3 ]  [ h_1,4 ]
                  │          │          │          │          │
                 ...        ...        ...        ...        ...
 layer L          ▼          ▼          ▼          ▼          ▼
 h_L,t         [ h_L,0 ]  [ h_L,1 ]  [ h_L,2 ]  [ h_L,3 ]  [ h_L,4 ]     h_L = "h_final"
                                                              │
 final RMSNorm, then W_U                                      ▼
 logits over the vocabulary, softmax → P(next token | "The cat sat on the")
```

### 1.2 The equations

**Embedding.** Token id `x_t` at position `t` is looked up in the embedding table `E`:

```
h_0,t = E[x_t]                      (a row of E, length d)
```

- `t` : position in the prompt, `0, 1, …, T−1`. `T` is the prompt length in tokens.
- `d` : hidden size, the number of numbers in each residual vector. Qwen3-8B has `d = 4096`; the toy below uses `d = 3`.
- `E` : the embedding matrix, one row per vocabulary entry.

**One layer.** For layer `l = 1 … L` (Qwen3-8B has `L = 36`, Qwen2.5-7B has `L = 28`), at every position:

```
m_l,t = h_l−1,t + Attn_l( norm1(h_l−1,0 … h_l−1,t) )[t]      ← attention may read positions ≤ t only
h_l,t = m_l,t   + MLP_l( norm2(m_l,t) )                        ← the MLP only looks at its own position
```

Written loosely, as in the brief: `h_l = h_l−1 + attn + mlp`. Two things matter for everything that follows:

- **The `h + …` (the "residual" or "skip" connection).** Each layer's output is its input *plus*
  something. So if you nudge `h_l−1,t`, that nudge reaches `h_l,t` unchanged, plus whatever the
  attention and MLP do with it. This "identity path" shows up again in section 4.5.
- **Attention looks left only (causal masking).** Position `t` can read positions `0 … t`, never
  `t+1 …`. So information flows rightward and upward, never leftward.

(`norm1`, `norm2` are RMSNorms inside each layer. They are not the final norm below.)

In the code, `h_l,t` for `l = 1 … L` is what the forward hooks in `Residuals` capture: "the residual
stream after every decoder layer (index l = after layer l)" ([jlens.py](../jeval_v2/jlens.py)).
`h_L` is the output of the last decoder layer, **before** the final norm. The code calls it `final`.

**Final RMSNorm.** Before reading out words, the last residual is normalised:

```
rms(x)  = sqrt( (x_1² + x_2² + … + x_d²) / d  + ε )
norm(x) = γ ⊙ x / rms(x)
```

- `x` : a length-`d` vector (here `h_L,t`).
- `rms(x)` : the root-mean-square, "typical size" of the numbers in `x`. One positive number.
- `ε` : a tiny constant (like 1e-6) so we never divide by zero. Ignore it in the toy.
- `γ` (gamma) : a learned length-`d` vector of per-dimension weights (`model.model.norm.weight` in the code).
- `⊙` : element-wise multiplication: `(a ⊙ b)_i = a_i · b_i`.

**Unembedding and softmax.**

```
logits_t = W_U · norm(h_L,t)                (length V: one score per vocabulary entry)
P(next token = k) = softmax(logits_t)_k = exp(logits_t,k) / Σ_j exp(logits_t,j)
```

- `W_U` : the unembedding matrix, `V × d` (`model.lm_head.weight`). Row `W_U[k]` is "the direction
  that means word `k`".
- `V` : vocabulary size (about 151k for Qwen; 5 in the toy).
- `logits_t,k = W_U[k] · norm(h_L,t)` : a dot product, so a big logit means "the normalised residual
  points along word `k`'s direction".

### 1.3 Toy example (d = 3, five words)

Vocabulary and unembedding (made up):

| k | word | `W_U[k]` |
|---|---|---|
| 0 | cat | ( 1,  0,  1) |
| 1 | dog | ( 1,  0, −1) |
| 2 | sat | ( 0,  1,  0) |
| 3 | mat | ( 0, −1,  1) |
| 4 | the | (−1,  0,  0) |

Final-norm weight `γ = (1, 0.5, 2)`. Say the last layer produced `h_L,t = (2, −1, 1)`.

Step 1, rms:

```
rms = sqrt( (2² + (−1)² + 1²) / 3 ) = sqrt(6/3) = sqrt(2) ≈ 1.4142
```

Step 2, norm:

```
γ ⊙ h        = (1·2, 0.5·(−1), 2·1) = (2, −0.5, 2)
norm(h)      = (2, −0.5, 2) / 1.4142 ≈ (1.4142, −0.3536, 1.4142)
```

Step 3, logits (dot each row of `W_U` with `norm(h)`):

```
cat:  1·1.4142 + 0·(−0.3536) + 1·1.4142 =  2.8284
dog:  1·1.4142 + 0           − 1·1.4142 =  0
sat:  0        + 1·(−0.3536) + 0        = −0.3536
mat:  0        − 1·(−0.3536) + 1·1.4142 =  1.7678
the: −1·1.4142                          = −1.4142
```

Step 4, softmax: `exp` of each is `16.92, 1.000, 0.702, 5.858, 0.243`; the sum is `24.72`; so

| word | cat | dog | sat | mat | the |
|---|---|---|---|---|---|
| P | **0.684** | 0.040 | 0.028 | 0.237 | 0.010 |

The model says "cat" with 68%. That is the whole forward pass, minus the actual thinking.

---

## 2. The logit lens

### 2.1 The idea

The final readout `softmax(W_U · norm(h_L))` was trained to work on `h_L`. The **logit lens** just
pretends it also works on any earlier layer:

```
logit-lens readout at layer l, position t:   softmax( W_U · norm(h_l,t) )
```

Same `γ`, same `W_U`, just a different `h`. Because each layer only *adds* to the residual stream,
`h_l` and `h_L` live in the same `d`-dimensional space, so the multiplication at least makes sense.

### 2.2 Toy

Say at some middle layer `h_l,t = (1, 1, 0.5)`.

```
rms     = sqrt( (1 + 1 + 0.25) / 3 ) = sqrt(0.75) ≈ 0.8660
γ ⊙ h   = (1, 0.5, 1)
norm    = (1, 0.5, 1) / 0.8660 ≈ (1.1547, 0.5774, 1.1547)
logits  = cat 2.3094, dog 0, sat 0.5774, mat 0.5774, the −1.1547
softmax = cat 0.674, dog 0.067, sat 0.119, mat 0.119, the 0.021
```

### 2.3 Why it is crude

The logit lens assumes "whatever is in `h_l` is already written in the final layer's vocabulary
directions". That is only true if layers `l+1 … L` do nothing to it except add more stuff. In
reality, later layers **transform** what is there: they read a direction at position `t` and write a
different one, often at a *later* position (via attention). A middle-layer representation of "this
is a rule" might sit in a direction that `W_U` does not map to the word "CONSTRAINT" at all, and only
becomes that word after ten more layers move it. The logit lens then reads noise, or reads the most
generic token.

In one sentence: **the logit lens ignores everything layers `l+1 … L` will do.** The J-lens tries to
account for it, to first order. In E12 you can see the difference as a lag: the logit lens agreed
with the classifier's final label only from about layer 30, several layers after the J-lens
(section 7.4).

There is a formal relationship: the logit lens is the J-lens with `J_l = I` (identity), as the
literature notes record from the paper. Hold that thought.

---

## 3. Derivatives and Jacobians

### 3.1 One number, one number

A derivative answers: "if I nudge the input a tiny bit, how much does the output move, per unit of nudge?"

```
f(x) = 3x      →   df/dx = 3       nudge x by 0.01, f moves by 0.03
f(x) = x²      →   df/dx = 2x      at x = 5, nudge by 0.01, f moves by about 0.10
```

The second one matters: **the derivative can depend on where you are**. At `x = 5` the slope is 10; at
`x = 0` it is 0. Keep that in mind for "why we average" in section 4.

### 3.2 Many numbers in, many numbers out: the Jacobian table

Now the input is a vector `a = (a_1 … a_d)` and the output is a vector `b = (b_1 … b_d)`. The
**Jacobian** `∂b/∂a` is a `d × d` table:

```
                     nudge a_1    nudge a_2    nudge a_3
                   ┌────────────┬────────────┬────────────┐
 how much b_1 moves│ ∂b_1/∂a_1  │ ∂b_1/∂a_2  │ ∂b_1/∂a_3  │
 how much b_2 moves│ ∂b_2/∂a_1  │ ∂b_2/∂a_2  │ ∂b_2/∂a_3  │
 how much b_3 moves│ ∂b_3/∂a_1  │ ∂b_3/∂a_2  │ ∂b_3/∂a_3  │
                   └────────────┴────────────┴────────────┘
   row i = output number i,  column j = input number j
```

Entry `(i, j)` = "nudge input number `j` by a tiny `ε`; output number `i` moves by (entry) × `ε`".

The useful consequence: for a small nudge vector `δa`, the output moves by

```
δb ≈ (∂b/∂a) · δa          (matrix times vector)
```

That "≈" is the **first-order** (linear) approximation. It is exact for linear functions and good for
small nudges otherwise.

### 3.3 Toy: a two-layer, d = 2 "network", one position

```
layer 1:  h1 = h0 + ( h0_1 · h0_2 ,  0 )          (a little nonlinear "MLP")
layer 2:  h2 = h1 + ( 0 ,  2 · h1_1 )             (a linear one)
```

Jacobian of each layer, by differentiating each output component by each input component:

```
∂h1/∂h0 = [ 1 + h0_2    h0_1 ]          ∂h2/∂h1 = [ 1  0 ]
          [ 0           1    ]                    [ 2  1 ]
```

(The `1`s on the diagonal are the residual skip path: `h + …` always contributes the identity.)

**Chain rule.** Nudges pass through layer 1, then layer 2, so the Jacobians **multiply**, last layer on the left:

```
∂h2/∂h0 = (∂h2/∂h1) · (∂h1/∂h0)
```

At the input `h0 = (1, 2)`:

```
∂h1/∂h0 = [ 3  1 ]       ∂h2/∂h0 = [ 1 0 ] [ 3 1 ]  =  [ 3  1 ]
          [ 0  1 ]                 [ 2 1 ] [ 0 1 ]     [ 6  3 ]
```

Check by actually nudging. Forward at `h0 = (1, 2)`: `h1 = (1 + 2, 2) = (3, 2)`, `h2 = (3, 2 + 6) = (3, 8)`.
Now nudge `h0_1` by 0.01, so `h0 = (1.01, 2)`: `h1 = (1.01 + 2.02, 2) = (3.03, 2)`,
`h2 = (3.03, 2 + 6.06) = (3.03, 8.06)`. The output moved by `(0.03, 0.06)`, which divided by 0.01 is
`(3, 6)`: exactly the first column of the table. The table is right.

At a *different* input `h0 = (0, −1)`:

```
∂h1/∂h0 = [ 0  0 ]       ∂h2/∂h0 = [ 0  0 ]
          [ 0  1 ]                 [ 0  1 ]
```

A completely different table. Same network, different prompt, different Jacobian. This is why the
J-lens has to average (section 4.3).

For a real model, `∂h_L/∂h_l` chains `L − l` layers of this, each a `d × d` table, and each layer's
table depends on the prompt. Nobody multiplies these out by hand. PyTorch's backward pass does it
(section 5).

### 3.4 Positions: the Jacobian has a "where" as well as a "what"

In a transformer, the output at position `t'` can depend on the input at position `t`. So we write
the Jacobian with **both** positions:

```
∂h_L,t' / ∂h_l,t       "nudge layer l at position t; how does the final layer at position t' move?"
```

- `t` : the **source** position (where we nudge).
- `t'` : the **target** position (where we watch).
- It is still a `d × d` table for each `(t, t')` pair.

**Causality makes half of these zero.** Attention only reads leftward, so a nudge at position `t`
cannot reach any position `t' < t`:

```
∂h_L,t' / ∂h_l,t = 0      whenever t' < t
```

Toy with `d = 1`, two positions, one "attention" layer that copies half of the previous position forward:

```
h_L,1 = h_l,1
h_L,2 = h_l,2 + 0.5 · h_l,1

                     source t=1   source t=2
 target t'=1     [      1            0     ]   ← t' < t: position 2 can't reach position 1
 target t'=2     [     0.5           1     ]
```

The zero in the top right is causality. The `1`s on the diagonal are the skip path again. The `0.5`
is attention carrying information forward. The code relies on this: the comment in `vjp_sums` reads
"causality zeroes every t' < t term on its own", so it never has to mask anything by hand.

---

## 4. The J-lens definition

Source: "Verbalizable Representations Form a Global Workspace in Language Models" (Gurnee, Sofroniew,
…, Lindsey; Anthropic, July 2026; arXiv 2607.15495), as cited in [jlens.py](../jeval_v2/jlens.py) and in
the literature notes. (The notes read only about the first 30% of the paper text; see section 8.)

### 4.1 The equation

```
J_l  =  E_{prompts}  E_{t, t' ≥ t}  [ ∂h_L,t' / ∂h_l,t ]          (a d × d matrix, one per layer l)

J-lens readout of h_l,t  =  softmax( W_U · norm( J_l · h_l,t ) )
```

Symbol by symbol:

- `J_l` : the **Jacobian lens matrix** for layer `l`. One fixed `d × d` matrix.
- `E_{prompts}` : average over a corpus of prompts (about 1,000 "pretraining-like" prompts in the paper,
  per the notes; 1,000 unlabelled corpus lines in E12).
- `E_{t, t' ≥ t}` : average over all (source `t`, target `t'`) pairs in a prompt with `t' ≥ t`. The
  pair `t' = t` (same position) is included.
- `∂h_L,t' / ∂h_l,t` : the per-pair Jacobian table from section 3.4. `h_L` is the residual before the
  final norm (the code's `final`).
- `J_l · h_l,t` : move the layer-`l` vector into "final-layer coordinates".
- `norm`, `W_U`, `softmax` : exactly the final readout from section 1.

How the averaging is actually done in the code: sum all the pair Jacobians over all prompts, divide by
the total number of pairs. Each pair counts once, so long prompts (which have many more pairs) weigh more.

```
J_l = ( Σ_prompts Σ_{t ≥ 1} Σ_{t' ≥ t} ∂h_L,t' / ∂h_l,t )  /  ( Σ_prompts  number of pairs )
```

### 4.2 What it means in words

`J_l` answers: "on average, if this layer-`l` vector gets a little more of direction `δ`, how does the
final layer's vector change, now **or at any later position**?" Then the readout asks which word that
final change would push the model to say.

So the J-lens readout of `h_l,t` is roughly: **"what is this vector pushing the model to say, here or
soon?"** The logit lens instead asks "what would this vector say if it were already the final vector?".

Setting `J_l = I` (the identity matrix) gives `softmax(W_U · norm(h_l,t))`: the logit lens. So the
logit lens is the special case "assume later layers do nothing".

### 4.3 Why averaging makes it one fixed linear map

The per-prompt Jacobian depends on the prompt (section 3.3: `(1, 2)` gave one table, `(0, −1)` gave
another). If you used the per-prompt Jacobian, you would need a backward pass for every single thing
you want to read. The J-lens averages them all into **one** matrix per layer, computed once:

```
toy, averaging the two tables from section 3.3:

  ½ · ( [ 3 1 ]  +  [ 0 0 ] )  =  [ 1.5  0.5 ]
        [ 6 3 ]     [ 0 1 ]       [ 3    2   ]
```

Then the lens is the map `h ↦ J_l · h`. It is **linear** (double `h`, double the output) and it does
**not** depend on the prompt you are reading. You can apply it to any hidden state from any prompt
with one matrix multiplication, no gradients needed. That is the whole engineering appeal, and also
the main caveat (section 10.2).

### 4.4 Counting the pairs: the triangle

Take a prompt of `T = 5` tokens, positions `0 … 4`. This project always leaves position 0 out (it is
the attention sink, section 7.2). The pairs with `1 ≤ t ≤ t' ≤ 4`:

```
                       target t'
                  1     2     3     4
              ┌─────┬─────┬─────┬─────┐
  source t  1 │  ●  │  ●  │  ●  │  ●  │   4 pairs
              ├─────┼─────┼─────┼─────┤
            2 │  ·  │  ●  │  ●  │  ●  │   3 pairs
              ├─────┼─────┼─────┼─────┤
            3 │  ·  │  ·  │  ●  │  ●  │   2 pairs
              ├─────┼─────┼─────┼─────┤
            4 │  ·  │  ·  │  ·  │  ●  │   1 pair
              └─────┴─────┴─────┴─────┘
   ● = counted pair (t' ≥ t)        · = t' < t, zero by causality
   total = 4 + 3 + 2 + 1 = 10
```

In general, with positions `1 … T−1` (that is, `T − 1` positions):

```
number of pairs = (T−1) + (T−2) + … + 1 = (T−1)·T / 2
```

For `T = 5`: `4·5/2 = 10`. ✓. This is exactly `pairs = (T - 1) * T // 2` in `vjp_sums` and
`jacobian_sums`, and the unit test checks `pairs == 15` for a 6-token prompt (`5·6/2 = 15`).

### 4.5 Why the lens mostly reads "now or soon"

Look at the triangle by **lag** `τ = t' − t` (how far ahead the target is):

```
lag τ = 0  (diagonal):     4 pairs     ████
lag τ = 1:                 3 pairs     ███
lag τ = 2:                 2 pairs     ██
lag τ = 3:                 1 pair      █
```

There are `T − 1 − τ` pairs at lag `τ`, so **every lag gets fewer pairs than the one before**. How
lopsided the total is depends on the prompt length:

| Prompt length T | total pairs | share at lag 0 | share at lag < 8 | share at lag < 64 |
|---|---|---|---|---|
| 5 (toy) | 10 | 40% | 100% | 100% |
| 207 (about E12's average, see below) | 21,321 | 1.0% | 7.6% | 52% |
| 8192 | 33,550,336 | 0.02% | 0.2% | 1.6% |

(E12's average prompt length comes from its logged pair counts: the `last` variant has `T − 1` pairs per
prompt and logged 206,197 over 1,000 prompts, so the average `T − 1` is about 206.)

So the **count** only favours near pairs strongly for short prompts. The bigger reason is **size**: the
near-pair Jacobians are much larger than the far ones.

- **The diagonal has an identity in it.** For `t' = t`, the skip path carries any nudge straight up to
  the top, so `∂h_L,t / ∂h_l,t = I + (what the layers add)`. For `t' ≠ t` there is no skip path;
  the only route is through attention, which has to actively copy the information over.
- **The literature agrees.** Yan et al. (arXiv 2608.25347, read partially in the notes) report that
  Jacobian "energy" concentrates in a few source-target pairs and decays with depth, which they read
  as "short-horizon" predictions.

A neat consequence you can check: at the last layer `l = L`, `∂h_L,t'/∂h_L,t` is `I` when `t' = t` and
`0` otherwise. So

```
J_L (all targets) = (number of diagonal pairs / number of all pairs) · I
                  = Σ(T−1) / Σ(T−1)T/2 · I
                  ≈ (206,197 / 21,412,211) · I ≈ 0.0096 · I        (E12's counts)
```

A scaled identity. After the norm, the J-lens at the last layer equals the logit lens. This is why E12's
agreement table reaches exactly 1.00 at layer 36 for every lens. For the `last` variant, the unit test
`test_last_layer_last_target_is_the_unembedding_row` checks the same identity property.

**Bottom line.** The J-lens is a mixture of "what does this vector make the model say at this very
position" (heavily weighted) and "what does it make the model say a bit later" (less weighted). Things
that matter thousands of tokens later barely register. E15 (section 9) is built to fix exactly that.

---

## 5. The vector-Jacobian product trick

### 5.1 The problem

`J_l` is `d × d`. For Qwen3-8B that is `4096 × 4096 ≈ 16.8` million numbers per layer, and computing it
takes one backward pass **per row** (section 6). But E12 only ever wanted to read **five** words: the
labels `CONSTRAINT, PROCEDURAL, BELIEF, PREFERENCE, EPISODIC`. Do we really need the whole matrix to
read five words? No.

### 5.2 The algebra, one step at a time

The J-lens logit for word `k` at layer `l`, position `t` (write `h = h_l,t` and `x = J_l · h`):

```
logit_k = W_U[k] · norm(x)
        = W_U[k] · ( γ ⊙ x / rms(x) )                       definition of norm
        = (1 / rms(x)) · ( W_U[k] · (γ ⊙ x) )                1/rms(x) is one number; pull it out
        = (1 / rms(x)) · ( (γ ⊙ W_U[k]) · x )                Σ_i W_U[k]_i γ_i x_i, just regrouped
        = (1 / rms(x)) · ( w_k · J_l h )                     name w_k = γ ⊙ W_U[k]
        = (1 / rms(x)) · ( (J_lᵀ w_k) · h )                  u · (A v) = (Aᵀ u) · v
        = (1 / rms(x)) · ( a_k · h )                         name a_k = J_lᵀ w_k
```

The docstring of [jlens.py](../jeval_v2/jlens.py) is this derivation compressed into two lines:
"label k scores as `a_k . h` with `a_k = J_l^T (gamma * W_U[k])`".

New symbols:

- `w_k = γ ⊙ W_U[k]` : "word `k`'s direction in the **pre-norm** residual stream". Code: `unembed_rows`
  (`model.lm_head.weight[ids] * gamma`).
- `a_k = J_lᵀ w_k` : the **lens vector** for word `k` at layer `l`. One `d`-vector per (layer, word).
  The `.npz` file `lens-{all,last}.npz` saves these as `a`, shape (layers, labels, d).
- `score_k = a_k · h` : what the code actually computes when reading (`torch.einsum("ltd,lkd->ltk", H, a)` in `read`).

### 5.3 Why `1/rms(x)` may be dropped, and what that costs

`1/rms(x)` depends on `x = J_l h`, which is the same for every word `k`. It is a single positive
number shared by all five labels at this `(l, t)`. Multiplying all scores by the same positive number:

- does **not** change which label is biggest (the argmax),
- does **not** change the ordering,
- scales every difference (like a margin) by that same factor.

So comparing labels **at one layer and one position**, `a_k · h` tells you everything the ranking
needs. And you never have to compute `J_l h` itself, so you never need `J_l`.

What it costs: `rms(J_l h)` differs between layers (and between positions), so the dropped factor
differs too. **A score of 3.0 at layer 20 and a score of 3.0 at layer 28 are not the same amount of
evidence.** The docstring says it plainly: "Scores are therefore comparable across labels at one
layer and position, not as absolute logits across layers." That is why E12 compares labels by argmax
agreement or by within-item z-scores (section 7.3) and never compares raw scores across layers. It
also means you cannot softmax the five scores into probabilities: the missing factor works like an
unknown temperature.

### 5.4 Toy: check the trick with numbers

Reuse the toy vocabulary, `γ = (1, 0.5, 2)` and `h = (1, 1, 0.5)` from section 2. Make up a lens matrix:

```
J = [ 1.5   0    0.5 ]
    [ 0     1    0   ]
    [ 0.5  −0.5  1   ]
```

**The long way (full matrix).**

```
J h   = ( 1.5·1 + 0·1 + 0.5·0.5 ,  0 + 1·1 + 0 ,  0.5·1 − 0.5·1 + 1·0.5 )
      = ( 1.75, 1, 0.5 )
rms   = sqrt( (3.0625 + 1 + 0.25) / 3 ) = sqrt(1.4375) ≈ 1.1990
norm  = (1·1.75, 0.5·1, 2·0.5) / 1.1990 = (1.75, 0.5, 1) / 1.1990 ≈ (1.4596, 0.4170, 0.8341)
logits: cat 2.2937, dog 0.6255, sat 0.4170, mat 0.4170, the −1.4596
```

**The short way (VJP), for "cat" and "dog".**

```
w_cat = γ ⊙ W_U[cat] = (1·1, 0.5·0, 2·1)  = (1, 0,  2)
w_dog = γ ⊙ W_U[dog] = (1·1, 0.5·0, 2·−1) = (1, 0, −2)

Jᵀ = [ 1.5  0   0.5 ]
     [ 0    1  −0.5 ]
     [ 0.5  0   1   ]

a_cat = Jᵀ w_cat = (1.5·1 + 0 + 0.5·2,  0 + 0 − 0.5·2,  0.5·1 + 0 + 1·2) = (2.5, −1, 2.5)
a_dog = Jᵀ w_dog = (1.5 + 0 − 1,        0 + 0 + 1,      0.5 + 0 − 2)     = (0.5,  1, −1.5)

score_cat = a_cat · h = 2.5·1 − 1·1 + 2.5·0.5 = 2.75
score_dog = a_dog · h = 0.5·1 + 1·1 − 1.5·0.5 = 0.75
```

Put the dropped factor back: `2.75 / 1.1990 = 2.2937` ✓ and `0.75 / 1.1990 = 0.6255` ✓. Same numbers
as the long way.

All five scores are `(2.75, 0.75, 0.5, 0.5, −1.75)`, each exactly `1.199×` the true logits. The ranking
is identical. The point is: we computed `a_cat` and `a_dog` **once**, and now reading any new `h` costs
two dot products.

(The toy shows mechanics only. Here the J-lens and the logit lens both pick "cat"; that says nothing
about real models.)

### 5.5 How `a_k` is actually computed: pull the question backwards

We need `a_k = J_lᵀ w_k` with `J_l` the average of Jacobians we never write down. Backpropagation does
exactly this kind of product. Take the scalar

```
S_k = Σ_{t' in targets}  w_k · h_L,t'          ("how much does the final layer say word k, summed over targets")
```

and call `.backward()` on it. Autograd fills `h_l,t.grad` with

```
∂S_k / ∂h_l,t = Σ_{t'}  (∂h_L,t' / ∂h_l,t)ᵀ  w_k        ← one Jacobian-transpose times a vector, for free
```

That is a **vector-Jacobian product** (VJP). Picture it as asking a question at the top and pulling it
backwards through the network:

```
   forward (left to right, bottom to top)          backward (the question flows down and left)

   h_L,1  h_L,2  h_L,3  h_L,4        ask:  "how much word k?"  w_k  w_k  w_k  w_k   (at targets)
     ▲      ▲      ▲      ▲                                     │    │    │    │
    ...    ...    ...    ...                                    ▼    ▼    ▼    ▼
     ▲      ▲      ▲      ▲                                    ...  ...  ...  ...
   h_l,1  h_l,2  h_l,3  h_l,4        answer at layer l:      g_1  g_2  g_3  g_4
                                     g_t = Σ_{t'≥t} (∂h_L,t'/∂h_l,t)ᵀ w_k
                                     (because of causality, g_t only collects targets at or right of t)
```

`vjp_sums` does this for each label `k`:

```python
(final[0, targets].to(w.dtype) @ w[k]).sum().backward(retain_graph=...)   # S_k
sums[l - 1, k] = hidden[l].grad[0, 1:].double().sum(0)                   # Σ over sources t ≥ 1
```

- `targets` is `slice(1, T)` for `all` or `slice(T-1, T)` for `last`.
- `hidden[l].grad[0, 1:]` is `g_t` for every source `t ≥ 1`. Summing over `t` gives
  `Σ_t Σ_{t'≥t} (∂h_L,t'/∂h_l,t)ᵀ w_k`. Pairs with `t' < t` add zero by causality.
- One backward pass gives this for **all layers at once**, since autograd fills every `hidden[l].grad`.
- So: 5 backward passes per prompt (one per label), not 4096.

`fit` adds these sums over all prompts and divides by the total pair count:
`a = total / pairs` = `J_lᵀ w_k` with `J_l` the pair average. The test
`test_vjp_sums_match_brute_force_jacobian` checks it against an explicitly built Jacobian on a tiny
random Qwen3.

---

## 6. The full-matrix version

[jlens_trace.py](../jeval_v2/jlens_trace.py) wants the readout for the **whole vocabulary**, to list the
top-k words at every layer and token in an HTML trace. Five lens vectors will not do; it needs the
whole `J_l`.

### 6.1 One backward per row

Row `i` of `J_l` answers "which layer-`l` directions push final dimension `i`?". That is a VJP with
`w = e_i`, the one-hot vector with a 1 in slot `i`:

```
row i of Σ J = Σ_{t, t'} (∂h_L,t'/∂h_l,t)ᵀ e_i         (read as a row: output dim i, all input dims)
```

`d` rows means `d` backward passes per prompt. For `d = 4096` that is why the docstring says it "needs a
GPU for anything but tiny models".

### 6.2 The batching trick: copies of the prompt

`jacobian_sums(model, ids, batch)` runs the prompt as a batch of `batch` identical copies
(`ids.expand(batch, -1)`). Copy `b` gets its own question, one-hot row `rows[b]`:

```
copy 0:  "The cat sat on"   ← backprop e_{start+0}  at every target position
copy 1:  "The cat sat on"   ← backprop e_{start+1}
copy 2:  "The cat sat on"   ← backprop e_{start+2}
 ...
```

```python
pick[:len(rows)] = eye[rows]                                  # copy b gets one-hot row rows[b]
(final[:, 1:] * pick[:, None, :]).sum().backward(...)         # targets: all positions ≥ 1
sums[l - 1, rows] = hidden[l].grad[:len(rows), 1:].sum(1)     # sum over sources ≥ 1
```

The copies do not interact (batch items never see each other), so a single `.sum().backward()` gives
each copy the gradient for its own row. One backward pass gives `batch` rows at once, and `d / batch`
passes give the whole matrix. Pair count: `(T − 1)·T / 2`, the same triangle as `all`.

`fit_full` sums over prompts and divides by pairs: `J = total / pairs`, shape (layers, d, d).

### 6.3 The readout here keeps `1/rms`

`readout` in jlens_trace.py computes the honest full readout, norm and all:

```python
v = h @ J[l - 1].T                                   # J_l h
z = gamma * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + eps)   # norm(J_l h), with 1/rms
probs = (z @ W.T).softmax(-1)                         # softmax over the full vocabulary
```

Because it has the whole `J_l`, it can afford `rms(J_l h)`, so these are real probabilities. The
logit lens column is the same code with `v = h`. There is a test,
`test_full_jacobian_sums_agree_with_label_row_sums`, that checks the full matrix and the five-label
VJP version agree.

| | jlens.py (`vjp_sums`) | jlens_trace.py (`jacobian_sums`) | horizon_lens.py (`binned_vjp`) |
|---|---|---|---|
| stores | `a_k = J_lᵀ w_k`, a few `d`-vectors | the whole `J_l`, `d × d` | `a_v(l, b)` per distance bin |
| backward passes per prompt | one per label (5) | `d / batch` | one per readout token, batched |
| keeps `1/rms`? | no (scores, not probabilities) | yes (softmax probabilities) | no |
| used in | E12 | HTML traces on small models | E15 (designed, not run) |

---

## 7. Variants used in this project

### 7.1 `all` versus `last` (E12)

```
all:   targets t' ∈ {1, …, T−1}, t' ≥ t        → the paper's lens, (T−1)·T/2 pairs per prompt
last:  targets t' = T−1 only (the answer slot)  → T−1 pairs per prompt
```

In E12 the prompt ends with `TYPE:`, so position `T − 1` is where the model is about to write the
label. `last` asks a sharper question: "what does this vector push the model to say **at the answer
slot**?" `all` asks "at any later position, on average", which is mostly "right here or soon"
(section 4.5).

E12 pair totals over 1,000 prompts: `all` 21,412,211 pairs; `last` 206,197 pairs.

```
 all (triangle)                last (one column)
        t'→ 1 2 3 4                 t'→ 1 2 3 4
  t 1      ● ● ● ●            t 1            ●
    2        ● ● ●              2            ●
    3          ● ●              3            ●
    4            ●              4            ●
```

### 7.2 Position 0 is left out

From `vjp_sums`: "Position 0 is left out as source and target: it is an attention sink with an
outsized norm." Many heads park their attention on the first token when they have nothing better to
do. Its residual vector gets very large, and including it would let one weird position dominate the
averages. In code: sources are `hidden[l].grad[0, 1:]` (start at 1), targets start at 1. E15 does the
same (`bins[0] = -1`, `pairs[0] = 0` in `bins_for`). That is why the pair count is `(T−1)·T/2` and not
`T·(T+1)/2`.

### 7.3 Label margin and within-item z-scores

**Margin.** From `margin` in jlens.py:

```
margin_CONSTRAINT = s_CONSTRAINT − (s_PROCEDURAL + s_BELIEF + s_PREFERENCE + s_EPISODIC) / 4
```

"How much more does this token push toward CONSTRAINT than toward the average other label?" Subtracting
the others' mean also cancels anything that pushes every label equally.

Toy (numbers made up), scores at one token:

```
CONSTRAINT 2.0, PROCEDURAL 0.5, BELIEF 1.0, PREFERENCE −0.5, EPISODIC 0.0
mean of others = (0.5 + 1.0 − 0.5 + 0.0) / 4 = 0.25
margin = 2.0 − 0.25 = 1.75
```

**Within-item z-score.** The margin is still in the dropped-`1/rms` units, which change with the layer
and the item. So for each item at each layer, E12 standardises across that item's tokens:

```
z_i = (m_i − mean(m)) / (std(m) + 1e-6)        over the tokens i of one item, one layer
```

The code comment: "within-item z-score: lens scale differs by layer and item". After this, a `z` of
`+1` means "this token is one standard deviation more CONSTRAINT-ish than the average token of the
same item", which is comparable across items and layers. Toy: margins over a 4-token item
`(1.75, 0.25, −0.5, 0.5)` have mean `0.5` and (population) std `0.8101`, so the z-scores are
`(1.543, −0.309, −1.234, 0.0)`. The first token stands out.

(E12 also has a second z-scoring: the answer-position margin, z-scored over the 200 hand-written rules
per layer, to compare phrasing forms.)

### 7.4 What E12 found (from [EXPERIMENT_LOG.md](../jeval_v2/EXPERIMENT_LOG.md), E12)

Setup in one line: Qwen3-8B as the Knowledge Triage type classifier, 900 items, lens fitted on 1,000
unlabelled corpus lines; real-model run, one model, one seed, exploratory, no intervals.

Agreement of the lens's top label at the answer position with the model's final label:

| Layer (of 36) | 20 | 24 | 25 | 26 | 28 | 30 | 32 | 34 | 36 |
|---|---|---|---|---|---|---|---|---|---|
| J-lens `last` | 0.69 | **0.93** | 0.88 | 0.89 | 0.88 | 0.89 | 0.86 | 0.94 | 1.00 |
| J-lens `all` | 0.08 | 0.09 | 0.53 | 0.72 | 0.72 | **0.92** | 0.81 | 0.92 | 1.00 |
| logit lens | 0.04 | 0.06 | 0.15 | 0.20 | 0.34 | 0.78 | 0.80 | 0.95 | 1.00 |

How to read it, as the log does:

- Before about layer 20, no lens tracks the label. Values like 0.69 equal the overall label shares
  (CONSTRAINT is 68.8% of decisions), meaning "one label for every item". The 0.69 for `last` at layer
  20 is that kind.
- The `last` lens reads the label from **layer 24**. The paper's `all` lens reads it from about
  **layer 30**. The logit lens trails the `all` lens by 2–4 layers.
- Layer 36 is 1.00 for everyone because at the last layer every lens is the final readout
  (section 4.5).

Why `last` gets there earlier than `all` makes sense now: `all` is dominated by "say at this position or
soon", and the label is only said at one slot. `last` aims the question directly at that slot.

The log also reports a word-level pattern on the hand-written rules: rule words (`not`, `must`,
`forbidden`, …) lead the CONSTRAINT margin around layers 16–20, and content words naming a risk take
over from layer 24. The log flags this as a hypothesis about mechanism with a post hoc 9-word rule set
and no causal test, not a finding.

---

## 8. J-space and concept swaps

> **Read level.** Everything in this section comes from the project's literature notes,
> [lenses_interpretability.md](../research_notes/Novel%20ideas%20for%20lens%20guided%20compression/lenses_interpretability.md)
> and [lens_math_variants.md](../research_notes/Thought%20swap%20training%20experiments/lens_math_variants.md)
> (plus a few lines in sibling notes). The notes themselves say the workspace paper was read only
> partially ("first ~100k of ~336k characters", "only the first ~30%"), and several follow-ups only at
> abstract or snippet level. Treat these as "what the notes say the papers say", not as checked facts.

### 8.1 J-lens vectors and J-space

For every vocabulary word `v` and layer `l` there is a J-lens vector, the same object as section 5's
`a_k`, but for any word:

```
a_v(l) = J_lᵀ (γ ⊙ W_U[v])        "the layer-l direction that, on average, makes the model say v (now or later)"
```

Per the notes, the paper defines **J-space** as the set of **sparse, nonnegative combinations** of these
vectors:

```
h  ≈  Σ_v  c_v · a_v(l)        with   c_v ≥ 0,   at most about 25 of the c_v nonzero
```

found by "gradient pursuit" (a greedy sparse-fitting method). In words: describe a hidden state as "a
bit of `Soccer`, a bit of `goal`, a lot of `Rugby`", using only positive amounts of a handful of words.

Toy (made up, `d = 3`): suppose `a_Soccer = (1, 0, 1)` and `a_Rugby = (0, 1, 1)`, and
`h = (2, 0.5, 2.5)`. Then `h = 2·a_Soccer + 0.5·a_Rugby` exactly: `2·(1,0,1) + 0.5·(0,1,1) = (2, 0.5, 2.5)`.
Coefficients `c_Soccer = 2`, `c_Rugby = 0.5`, both nonnegative, two nonzero. That is a J-space
description of `h`. (Real J-lens vectors are not orthogonal, which is why a sparse fit is needed and
not just dot products.)

### 8.2 The "workspace" claims

According to the notes, the paper claims:

- J-space is **workspace-like only in a middle band of layers**, "roughly one-third depth to near the
  output" (another note gives ~L38 to ~L92 on a 0–100 reindexed depth scale).
- It has **limited capacity**, about "tens of concepts".
- It is "broadcast more widely through downstream weights than other directions".
- The question asked changes what is loaded into J-space. "Think about X" loads X; "ignore X" still
  loads it, less often (a "white bear" effect).
- **Ablation:** projecting out the top-10 J-lens directions across layer bands hurts multi-hop
  reasoning, summarization and translation, while classification, extractive QA and fluent next-token
  prediction stay largely intact.

### 8.3 The Soccer ↔ Rugby swap

Per the notes: subtract the hidden state's Soccer component and add an equal-sized Rugby component
(at all positions). The model then **reports** "Rugby". A 14-category version reliably moves the
implanted item to the top of the output distribution; pure J-lens vectors put the target in the top 5
on 88% of trials, versus 59% for the J-space part of concept vectors and 5% for the non-J-space part.

As a formula (one reading of "subtract the projection, add an equal-magnitude one"; the exact recipe
is in the paper, which was not checked here):

```
c = (component of h along Soccer)
h_new = h − c · â_Soccer + c · â_Rugby          (â = the vector normalised to length 1)
```

Toy with the section 8.1 vectors, using the J-space coefficients rather than projections, for
simplicity: `h = 2·a_Soccer + 0.5·a_Rugby`. Swap the two coefficients: `h_new = 0.5·a_Soccer + 2·a_Rugby
= (0.5, 2, 2.5)`. Now Rugby dominates the description. This is the "concept swap" idea the
thought-swap experiments build on.

A caveat recorded in the notes: a VLA follow-up (arXiv 2611.41640, snippet level) found swaps flip what
a model *reports* but not what it *does* ("says left, reaches right").

### 8.4 "J-space is not involved in simple fact recall"

[attribution_influence.md](../research_notes/Novel%20ideas%20for%20lens%20guided%20compression/attribution_influence.md)
records: "Anthropic says J-space is *not* involved in most of what an LM does, including fluent speech
and simple fact recall." The ablation result in 8.2 (extractive QA intact) is in the same spirit.
[adversarial_and_risks.md](../research_notes/Thought%20swap%20training%20experiments/adversarial_and_risks.md)
says this claim "was not re-verified here". Treat it as reported, not checked.

Why it matters to this repo: LoCoMo questions are mostly fact recall ("where did Caroline move?"). If
J-space does not carry facts, a J-lens may simply not see them. E15's hypothesis is that part of this
is a **near-target bias** of the averaging (section 4.5), which is exactly what section 9 tests.

### 8.5 The "~10% of variance" figure — unverified

The notes say a follow-up, "A Mathematical Theory of the Jacobian Lens" (Ostrow et al., arXiv
2610.31955), "states that J-space captures never more than about 10% of activation variance".
[adversarial_and_risks.md](../research_notes/Thought%20swap%20training%20experiments/adversarial_and_risks.md)
says this figure came from a brief and was "not fetched here", and lens_math_variants.md read that
paper only to about 100k characters without repeating the number. **Do not cite it without checking.**
If true, it means most of what is in a hidden state lives outside J-space, so a J-lens readout can
look unchanged while plenty else changed.

### 8.6 Related formal results mentioned in the notes

From lens_math_variants.md (partial reads, marked there):

- Ostrow et al. write the lens as a uniform average over lags `1 … H` and generalise it to
  frequency-weighted "ω-J-lenses" with weights `e^{−iωτ}`. The plain J-lens is the zero-frequency case.
- Yan et al. (2608.25347) build a lens from only the top-energy position pairs; selection is by energy,
  not distance. The notes found no paper using a long-range-only window, which is E15's angle.

---

## 9. The long-horizon lens (E15)

> **Status:** designed and pre-registered on 2026-12-13; code and tests written; **not run**. No results
> exist. Design: [design.md](../experiments/exp01_horizon_lens/design.md). Code:
> [horizon_lens.py](../jeval_v2/horizon_lens.py). The line-by-line code walkthrough is chapter 05 of
> this folder (written separately).

### 9.1 The idea

The standard lens averages over every target `t' ≥ t`, and near targets dominate (section 4.5). For
agent memory we care about something different: what a token contributes to a prediction **thousands
of tokens later**, such as a question in a later session. So:

1. Fix the targets to a **window** `W` of the last `K` positions of a long context (`K = 128`,
   `T = 8192`).
2. Sort every source position `t` into a **distance bin** by how far it is from the start of the window.
3. Build one lens per bin.

The far bins' lenses then only contain (source, target) pairs that are far apart, so they answer: "what
does this vector push the model to say **far in the future**?"

```
 position:  1 ............................................. T−K−1 │ T−K ........ T−1
            ◄───── b3: d ≥ 2048 ────►◄─ b2 ─►◄ b1 ►◄b0│            │◄── window W (K targets) ──►
                                                       │            │   (b0 also holds every position
            d = (T−K) − t, distance to the window start              │    inside the window)
```

### 9.2 The equations

```
d(t) = (T − K) − t                                         distance from source t to the window start

bin(t):  b0 if d < 64 (including d ≤ 0, inside the window)
         b1 if 64 ≤ d ≤ 511
         b2 if 512 ≤ d ≤ 2047
         b3 if d ≥ 2048           (for T = 8192, K = 128 this means 2048 … 8063)

w_v = γ ⊙ W_U[v]                                           readout token v's pre-norm direction (1/rms dropped)

g_v(l, t) = Σ_{t' ∈ W}  ∂( w_v · h_L,t' ) / ∂h_l,t           a d-vector: one VJP per token v

n(t) = number of targets at or after t
     = K        if t < T − K        (all K targets are later)
     = T − t    if t ≥ T − K        (inside the window, only the rest of it)

a_v(l, b) = Σ_contexts Σ_{t ∈ b} g_v(l, t)  /  Σ_contexts Σ_{t ∈ b} n(t)
```

Symbols:

- `W` : the target window, positions `T−K … T−1`.
- `v` : a readout token (answer words from LoCoMo questions, plus fixed rule/hedge/neutral words).
- `g_v(l, t)` : what autograd leaves in `h_l,t.grad` after backpropagating `Σ_{t'∈W} w_v · h_L,t'`.
  It sums over every target in the window. Targets left of `t` contribute zero by causality.
- `n(t)` : how many (t, t') pairs source `t` actually has. This is what "average over pairs" divides by.
- `a_v(l, b)` : the lens vector for token `v`, layer `l`, bin `b`. It is the pair-average of
  `(∂h_L,t'/∂h_l,t)ᵀ w_v`, but only over pairs whose source is in bin `b`. Same idea as section 5's
  `a_k`, restricted by distance.

In code, `bins_for(T, K)` returns the bin of every position (`-1` for position 0) and `n(t)`, and
`binned_vjp` does the backward passes, then sums `g` per bin with a mask:
`torch.einsum("bt,rtd->rbd", masks, g)`.

### 9.3 Toy: bins and pair counts

Small version: `T = 10`, `K = 3`, and pretend bin edges `(2, 4)` instead of `(64, 512, 2048)`. The window
is positions `7, 8, 9`.

| t | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| d = 7 − t | 7 | 6 | 5 | 4 | 3 | 2 | 1 | 0 | −1 | −2 |
| bin | sink | far | far | far | mid | mid | near | near | near | near |
| n(t) | 0 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 | 1 |

(Computed with the real `bins_for` logic: positions 1–3 bin 2, 4–5 bin 1, 6–9 bin 0.) Pairs per bin:
far `3+3+3 = 9`, mid `3+3 = 6`, near `3+3+2+1 = 9`.

Tiny averaging example, `d = 1` so each `g` is one number (made up): far-bin `g` values
`0.3, 0.1, 0.2`. Then `a_v(l, far) = (0.3 + 0.1 + 0.2) / 9 = 0.0667`. Each `g` already sums over 3
targets, so dividing by the 9 pairs gives the per-pair average.

The real sizes for one context (`T = 8192`, `K = 128`):

| bin | distance d | source positions | pairs |
|---|---|---|---|
| b0 | < 64 (and the window) | 191 | 16,320 |
| b1 | 64–511 | 448 | 57,344 |
| b2 | 512–2047 | 1,536 | 196,608 |
| b3 | 2048–8063 | 6,016 | 770,048 |

Every source outside the window has exactly `K = 128` pairs, so the far bins have plenty of pairs. The
question is whether their signal (Jacobians across thousands of tokens are small) is above the noise.

### 9.4 Why this isolates "contribution to the far future"

In the standard lens, a far pair is one tiny term among many big near ones (section 4.5), so it
cannot show up. In `a_v(l, b3)`, **every** pair has source and target at least 2048 tokens apart; the
near pairs simply are not in the sum. Whatever that vector reads is, by construction, about influence
over at least 2048 tokens.

Things to keep straight:

- The distance is to the **start** of a 128-token window, not to each target. The design lists this
  under known limits.
- The test (unit test `test_all_bins_with_full_window_equal_the_standard_lens`): with `K = T − 1`, the
  bins summed together equal E12's `all` lens. So the horizon lens is a split of the standard lens, not
  a new object.
- E15's measures (visibility AUC over turns, the gate `G` on the middle half of the layers) are in the
  design and in chapter 05.

---

## 10. What the lens is NOT

### 10.1 Readable is not used

If the J-lens reads "Boston" at a turn, that means: on average, nudging along that direction pushes the
model toward saying "Boston" later. It does **not** mean this model, on this prompt, will use it. The
E15 design says it directly: "Readability is not use. A word that can be read at a turn need not be used
by the model later." Use requires a causal test (ablate or patch the direction and watch the output),
which E12 lists as not done and E15 leaves to E16 and later.

### 10.2 An average linear map is not this prompt's gradient

`J_l` averages Jacobians over 1,000 prompts and all pairs. For your specific prompt the real Jacobian
can be very different (section 3.3: two inputs, two completely different tables, and their average
`[[1.5, 0.5], [3, 2]]` equals neither). The lens is deliberately context-independent; per-example
methods (attribution patching, which the notes mention) answer the "this prompt" question, at the cost
of a backward pass per example. The notes also record a critique that the lens's "off-manifold"
extension can change the readout arbitrarily (2611.34986, abstract level).

### 10.3 First order only

A Jacobian describes the response to **small** nudges. Big changes (swapping a whole concept, deleting
a sentence) can trigger nonlinear effects (attention switching targets, an MLP neuron turning on)
that no Jacobian sees. Concepts that only matter through interactions ("A and B together") are
invisible to a first-order lens; the notes mention a second-order "H-lens" attempt that did not find
J-like structure.

### 10.4 Smaller print

- Scores with `1/rms` dropped are **not comparable across layers** (section 5.3).
- Single-token words only. "New York" is not one lens vector; the paper's multi-token extension is in an appendix (per the notes).
- Fit-corpus dependence: E12 used one corpus sample and one seed; E15 uses two folds to measure how
  stable the lens vectors are.

---

## 11. Cheat sheet

```
──────────────────────────────────────────────────────────────────────────────────────────────
 SHAPES AND INDICES
 t, t'        source position, target position (0 … T−1); position 0 = attention sink, left out
 T            prompt / context length in tokens
 l            layer, 1 … L (h_l = residual after layer l); h_0 = embeddings
 L            number of layers (Qwen3-8B 36, Qwen2.5-7B 28)
 d            hidden size (Qwen3-8B 4096; toy 3)
 V            vocabulary size
 k, v         a readout word / token (E12: the 5 labels; E15: answer + rule/hedge/neutral words)
 τ = t' − t   lag between source and target

 RESIDUAL STREAM AND READOUT
 h_l,t        residual vector at layer l, position t (length d)
 h_L = final  residual after the last layer, BEFORE the final norm
 h_l = h_l−1 + attn + mlp           (attention reads positions ≤ t only)
 rms(x)       sqrt(mean(x²) + ε)
 γ            final RMSNorm weight (model.model.norm.weight)
 norm(x)      γ ⊙ x / rms(x)
 W_U          unembedding, V × d (model.lm_head.weight); W_U[k] = row for word k
 logits       W_U · norm(h_L,t);  P = softmax(logits)

 LENSES
 logit lens   softmax(W_U · norm(h_l,t))                        = J-lens with J_l = I
 J_l          E_prompts E_{t ≥ 1, t' ≥ t} [ ∂h_L,t' / ∂h_l,t ]   d × d, one per layer
 J-lens       softmax(W_U · norm(J_l · h_l,t))
 pairs        all: (T−1)·T/2 per prompt      last: T−1 per prompt
 causality    ∂h_L,t'/∂h_l,t = 0 for t' < t

 VJP TRICK (jlens.py)
 w_k          γ ⊙ W_U[k]                     word k's pre-norm direction (unembed_rows)
 a_k          J_lᵀ w_k                       lens vector (saved as "a")
 score_k      a_k · h_l,t  =  rms(J_l h) · (true J-lens logit)
              → compare labels at ONE layer & position only; not across layers
 backward     grad of Σ_{t'} w_k·h_L,t' w.r.t. h_l,t  =  Σ_{t'} (∂h_L,t'/∂h_l,t)ᵀ w_k

 FULL MATRIX (jlens_trace.py)
 row i of J   VJP with w = e_i;  d/batch backward passes using batch copies of the prompt

 E12 VARIANTS AND STATISTICS
 all / last   targets t' ≥ t / only t' = T−1 (answer slot)
 margin       s_CONSTRAINT − mean(other four)
 z            (m − mean) / (std + 1e-6) over one item's tokens, per layer
 finding      label readable from layer ~24/36 (last), ~30 (all); logit lens 2–4 layers behind all

 E15 HORIZON LENS (designed, not run)
 W, K         target window = last K positions (K = 128, T = 8192)
 d(t)         (T − K) − t
 bins         b0 < 64 (incl. window) | b1 64–511 | b2 512–2047 | b3 ≥ 2048
 g_v(l,t)     Σ_{t'∈W} ∂(w_v · h_L,t') / ∂h_l,t
 n(t)         K if t < T−K, else T−t   (0 for t = 0)
 a_v(l,b)     Σ_{t∈b} g_v(l,t) / Σ_{t∈b} n(t)   (summed over contexts)

 J-SPACE (literature notes, partial reads)
 J-space      h ≈ Σ_v c_v a_v(l), c_v ≥ 0, ≤ ~25 nonzero; middle layers; "tens of concepts"
 swap         Soccer ↔ Rugby coordinates → model reports Rugby
 caveats      "not involved in simple fact recall" (reported, not re-verified)
              "~10% of activation variance" (UNVERIFIED)

 NOT
 readable ≠ used · average map ≠ this prompt's Jacobian · first order only
──────────────────────────────────────────────────────────────────────────────────────────────
```
