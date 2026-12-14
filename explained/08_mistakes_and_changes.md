# 08 — Mistakes, corrections and changes of plan

Research has a lot of "oops, that was wrong," and this chapter collects all of it.
For each item it gives:

- **what we thought**,
- **why it was wrong**, with the math when there is math,
- **what we changed**,
- **where the change lives**: a file, a commit or a log entry.

The chapter has four parts:

| Part | Covers | Sources |
|---|---|---|
| A | The early EPE work and E11 | the experiment log |
| B | E12–E14 | the log and git history |
| C | Design corrections made while planning E15/E16 | the design discussions |
| D | Code bugs caught before anything ran on the cluster, plus infrastructure lessons | the code and tests |

Parts C and D come from this working session. They are not in `EXPERIMENT_LOG.md` yet, because E15/E16 have not run.

A note on honesty: some items below are things *the assistant* got wrong while
helping you, and you caught them. They are listed the same way as the rest.

---

## Part A — The EPE era (E00–E11)

### A1. "EPE is a new signal." It isn't, unless it is trained (E01)

**What we thought:** the embedding prediction error,

```
EPE = ‖ X − P(C) ‖²
```

could detect harmful compression where cosine can't. Here:

- `X` is the original's unit embedding,
- `C` is the compression's unit embedding,
- `P` is a predictor.

**Why it was wrong (for an untrained predictor):** suppose the predictor is the identity, `P(C) = C`. Both vectors have length 1, so:

```
‖X − C‖² = X·X − 2 X·C + C·C
         = 1 − 2 X·C + 1
         = 2 (1 − cos(X, C))
```

That is just cosine distance, doubled.

**Toy numbers.** Take `X = (1, 0)` and `C = (0.8, 0.6)`, both of length 1:

- `cos = 0.8`;
- `‖X − C‖² = 0.2² + 0.6² = 0.04 + 0.36 = 0.40`;
- `2(1 − 0.8) = 0.40`. ✓

Doubling a number never changes a ranking. So an identity "EPE" ranks candidates exactly like cosine does.

**Change:** the identity predictor became a *control*, not a competitor. Any EPE win has to come from a *learned* `P`. `tests/test_core.py` asserts the identity.

### A2. The bottleneck predictor could fake a difference (E02)

**What we thought:** a 768→512→768 MLP predictor was fine.

**Why it was wrong:** a 512-dimensional middle layer cannot represent the
768-dimensional identity map. A matrix that squeezes through 512 dimensions has rank ≤ 512, and the identity needs rank 768.

So even a "perfect" predictor distorts every vector. EPE then differs from cosine
because of that distortion, not because it learned anything about harm. Your simulation showed this: correlation with cosine was about 0.88 with the bottleneck and about 0.999 with a residual fix.

**Change:** the predictor became residual:

```
P(C) = C + MLP(C)
```

Zeroing the MLP gives back the identity exactly. A test checks this even for a narrow hidden layer.

### A3. Heteroscedastic NLL was rejected (E04)

**Idea:** predict a variance `σ²` along with the mean, and score with the negative log-likelihood:

```
NLL = ‖X − μ‖² / (2σ²) + (d/2) log σ²
```

**Why it was rejected:** the model can "explain away" a big error by predicting a big `σ²`. Dividing by `σ²` then normalises away exactly the signal you want, the unusual loss.

In your simulation, the plain residual reached AUROC 1.000 and the NLL only 0.598. The NLL was never implemented in v2.

### A4. The wrong gate: identity → matrix instead of intercept → matrix (E05)

**What we thought:** if a learned linear map beats the identity, the predictor learned something useful.

**Why it was wrong:** most of the improvement over the identity can come from a *constant shift*. "Compressions always drift a bit in direction b" is one example. A constant shift moves every candidate of a segment by the same `b`, so it barely changes which candidate ranks first. To see why, write it out:

```
score(C) = ‖X − (C + b)‖²
         = ‖X − C‖² − 2 b·(X − C) + ‖b‖²
```

- The term `‖b‖²` is the same for every candidate.
- The term `b·X` is the same for every candidate of the segment.
- Only `+2 b·C` changes from candidate to candidate.

So the shift reorders candidates only through their projection on `b`. That effect is small when the candidates are near-duplicates.

Synthetic numbers from the log:

| Comparison | Gain |
|---|---|
| identity → matrix | 0.0525 (big, but almost all of it is the shift) |
| intercept → matrix | 0.000042 (the part that could reorder candidates) |

**Change:** the gate now compares a *matrix* map against an *intercept-only* map, with a group bootstrap ([diagnose.py](../jeval_v2/diagnose.py)).

### A5. E11: a clean null with protocol deviations, and a suspect that was cleared

The result: EPE − cosine = +0.0031 F1, with interval [−0.0083, +0.0119]. The two rules picked the same candidate for 82.4% of segments.

Mistakes and deviations the log records:

- **Protocol deviation 1.** The predictor was trained on LoCoMo's own conversations (cross-fitted, and without QA labels). The README had said LoCoMo must never train the predictor. So E11 cannot count as a locked benchmark result.
- **Protocol deviation 2.** The compressor and the reader are the same model, Qwen2.5-7B.
- **First suspect: dilution.** The theory was that the 82% identical picks hide a real effect. A post-hoc test restricted to questions whose evidence lies in the differing segments gave −0.006 [−0.023, +0.010]. Dilution was not the explanation.
- **The surprising part.** Questions whose evidence text was *identical* in both arms still changed score 203 times. The reader's answers move with unrelated memory text. That noise is as large as the effect being measured.
- **Why the predictor couldn't help.** About 60% of its gain is a constant shift (see A4). The MLP is no better than a ridge-0.01 linear map.

**The bigger change this caused:** you moved away from "score the compression from outside with an embedding." The new question is "what does the compressor's own brain know?" That led to E12–E14. Your later judgement: cosine/EPE is a low-value side line, so it should not be the centre of the work.

---

## Part B — E12 to E14

### B1. E12 implementation choices (choices, not bugs, but they cause misreadings)

**The `1/rms` factor is dropped.** The true readout is:

```
logit_k = W_U[k] · (γ ⊙ h / rms(h))
```

Here `rms(h) = sqrt(mean(h²))`. The code computes `a_k · h`, where `a_k = J_lᵀ (γ ⊙ W_U[k])`.

Within one layer and one position, `1/rms` is the same positive number for every label `k`. Multiplying every score by the same positive number does not change which label wins. Across layers, though, `rms` differs. **So raw lens scores cannot be compared between layers.** That is why E12 uses within-item z-scores and margins.

**Position 0 is excluded.** The first token is an "attention sink" with huge activations. It would dominate the average Jacobian.

**`all` vs `last`.** The paper's lens averages over every later target `t' ≥ t`. Counting the source/target pairs for a T-token prompt:

- `all`: `T(T−1)/2`, which is 21.4 million pairs in E12;
- `last`: about `T`, which is 206 thousand pairs (answer position only).

The `all` lens mostly reads "what am I about to say *soon*." That is not because near pairs are the majority. At E12's average length (about 207 tokens), pairs less than 64 tokens apart are about 52% of all pairs, and at 8,192 tokens they are only 1.6%. It is because near Jacobians are *large*: the same-position term carries the identity skip path, and influence fades with distance. At the last layer the effect is extreme. There, `∂h_final,t'/∂h_L,t` is `I` when `t' = t` and `0` otherwise, so the `all` lens is just `(same-position pairs / all pairs)·I`, which is 206,197 / 21,412,211 ≈ 0.0096·I in E12. *(Correction: an earlier draft of this chapter, and of the E15 hypothesis, said near pairs dominate by count.)* For a classifier whose answer sits at one position, `last` tracked the final label from layer 24 (0.93). `all` only caught up around layer 30.

**This was the seed of E15:** if the target set shapes what the lens sees, a lens aimed at *far* targets might see memory.

**Post-hoc word set.** `RULE_WORDS` was written after the first report. The log says so, and calls the "two signals" story a hypothesis, not a finding.

### B2. E13: the vLLM FlashInfer sampler crashed (commit `5df6fef`)

- **What happened:** the first swaps job, 11747513, finished the classifier read. It then died while vLLM was JIT-compiling its FlashInfer sampling kernel on the node.
- **Fix:** set `VLLM_USE_FLASHINFER_SAMPLER=0`, so vLLM uses the plain PyTorch sampler. Also make every stage skip itself if its output already exists, so the rerun didn't redo finished work.
- **Carried forward:** E16's `main.sbatch` sets the same variable.

### B3. E14: LoCoMo turns contain line breaks (commit `4e17eb4`)

- **What happened:** the probe found each turn's token span by splitting the segment text at line breaks. Some LoCoMo turn texts contain line breaks *inside* the turn. One turn then became two "turns," and the spans no longer lined up with the dialogue IDs.
- **Fix:** split at **speaker lines** (a line that starts with a known speaker name followed by a colon) instead of at every newline. The run then reports "5882 turns, none skipped for span mismatch."
- **Carried forward:** E15's `turn_token_spans` builds spans from character offsets recorded while the text is assembled. It never re-parses text, so this class of bug can't happen there.

### B4. E14: the job was killed by an idle-GPU reaper

- **What happened:** job 11748627 held an H200 for a stage that used only the CPU (ridge probes). After about an hour, root cancelled it, probably an idle-GPU reaper. Feature extraction had already finished in two minutes.
- **Fix:** rerun only the probe stage on the CPU `short` partition (job 11749240), from the saved features.
- **Lesson carried forward:** do not hold a GPU through CPU-only stages. E16's pilot and main jobs still run their small CPU stages (selection, report) inside the GPU job. Those take seconds, not an hour, so the risk is low but not zero.

### B5. E14's honest deflation: layer 0 already gets 0.835

The headline is that the probe reads needed turns at AUC 0.871 while `kept` is at 0.470. The caveat: mean-pooled *input embeddings* (layer 0, before any thinking) already reach 0.835. Most of the signal is "what kind of content is this turn" (dates, plans, names), not deep reasoning about the future.

**Change:** E15 adds a logit-lens column and compares distance bins. A "far-future" signal therefore has to beat a near-target signal on the same tokens, not merely beat chance.

---

## Part C — Design corrections made while planning E15/E16

### C1. "Directions that move the answer" was not well defined (you caught this)

**What the assistant first proposed:** find directions in hidden space that "move the answer," and compress along them.

**Your objection:** move it *how*? Embedding similarity is exactly what failed in E11.

**The fix in the math:** use a **signed scalar** that measures the answer.

```
f = log p(correct answer | memory)
```

The quantity to attribute is then:

```
∂f / ∂h_l,t · Δh   (how much nudging this hidden state changes the log-prob of the correct answer)
```

"Moves the answer" now has a direction: up is good, down is bad. It also has units, nats of log-probability.

### C2. Influence functions in parameter space were the wrong object

You asked about influence functions combined with the J-lens.

The classic influence function asks how a *training example* changed the *weights* (Koh & Liang):

```
I(z, z_test) = −∇_θ L(z_test)ᵀ H_θ⁻¹ ∇_θ L(z)
```

- `θ` are the parameters;
- `H_θ` is their Hessian, a P×P matrix with P ≈ 7 billion.

We never train on the conversation. The memory enters the model through **activations**, not weights. So the right object is activation-space attribution:

- gradient × activation;
- or, better and causal, *ablation*: remove a turn and re-measure `f`, as in ContextCite.

Ablation is expensive. It works as an offline "teacher" that labels which turns matter, and a cheap online signal (a probe or a lens) is then trained to imitate it.

### C3. Summing attribution over layers double-counts

**The trap:** compute `∂f/∂h_l · h_l` at every layer `l` and add the results up as "total importance."

**Why it's wrong:** the residual stream is cumulative.

```
h_l = h_0 + Δ_1 + Δ_2 + … + Δ_l        (Δ_k = what layer k writes)
```

So `h_2` already contains `Δ_1`. Attributing to `h_1` and to `h_2` counts `Δ_1` twice.

**Toy (1-D, f = h_final, so every gradient is 1):** take `h_0 = 2`, `Δ_1 = 1`, `Δ_2 = −0.5`.

| Layer | `h_l` | gradient × activation |
|---|---|---|
| 0 | 2 | 2 |
| 1 | 3 | 3 |
| 2 | 2.5 | 2.5 |
| **sum** | | **7.5** |

But the true `f = 2.5`.

**The fix:** attribute to the *writes* `Δ_l`, not to the states `h_l`:

```
f = h_0 + Δ_1 + Δ_2
  = 2 + 1 + (−0.5)
  = 2.5 ✓
```

Each layer's contribution is counted once.

### C4. Causal attention: an appended sentence cannot change the fact's own hidden states

This one reshaped X1, which became E16.

In a decoder-only model, the hidden state of token `t` depends only on tokens `0..t`:

```
h_l,t = F_l(x_0, x_1, …, x_t)        ← nothing after t goes in
```

E13 appended a rule sentence *after* a fact. The fact's tokens sit at positions `t ≤ t_fact`. So **every hidden state of the fact is bit-for-bit identical with or without the appended sentence.**

```
 positions →   [ ... fact tokens ... ][ appended rule sentence ][ compression output ... ]
 fact states:   computed here, frozen ─┘          │                    ▲
                                                  │ attends back ───────┘
 the sentence can only change what LATER positions compute when they look back
```

So E13's text swap works only through later positions. The compression tokens attend back and see "a rule sentence was here."

A **thought swap** is the only way to change what the fact's *own* positions hold: add a "rule" direction to `h_l,t` for `t` inside the fact. E16 compares the two routes. Its mediation arms M1/M2 ask whether the text swap's effect runs through the concept direction at the sentence's tokens.

### C5. Latent edits do not persist across compression rounds

In an iterative compressor, round `r+1` reads only the **text** produced in round `r`. A hidden-state edit in round `r` changes that round's output tokens, and then the edit is gone:

```
 round r:   memory_r ──[compressor + thought swap]──▶ text_{r+1}
 round r+1: text_{r+1} ──[compressor]──▶ text_{r+2}      ← no hidden state carried over
```

So a thought swap is useful only to the extent that it changes *which words survive*. That is why E16 measures text outcomes (`kept`, the reader's yes/no, QA F1), not hidden-state outcomes. It is also why "soft-token memory" (version C in the earlier discussion) needs a different architecture: the memory itself would have to be vectors.

### C6. Wrong model, too few turns, hand-picked layers (you caught this: "why so few turns, why these layers, why this model")

| Choice | First plan (assistant) | Why it was weak | New plan |
|---|---|---|---|
| Model | Qwen3-0.6B (cheap) | The lens must be the lens **of the compressor**, Qwen2.5-7B. The Jacobian of a different model says nothing about the compressor's own states. | Qwen2.5-7B-Instruct at the E11 revision. Qwen3-8B as replication (it is E12's model). 0.6B only for smoke tests. |
| Horizon | Contexts of about 300 tokens | "Long-range memory" at 300 tokens is not long range. A LoCoMo question can sit thousands of tokens after its evidence. | 8,192-token contexts. Distance bins `<64`, `64–511`, `512–2047`, `2048+`. |
| Layers | Hand-picked 12–19 | Chosen by eye, which invites forking paths. | E15's gate uses a formula: the middle half, `floor(L/4)+1 … floor(3L/4)` (layers 8–21 for L = 28). E16's pilot searches **all 28 layers** × alpha {2, 4, 8}, with a pre-registered selection rule. |
| Units | 60 segments, 1–2 hosts per rule | Underpowered, and rule effects are confounded with one host sentence. | 5 hosts per rule. All ~1,400 needed turns. 32 contexts per fold. |

### C7. "Common random numbers" was claimed and then removed

**Claim:** the same seed for arm A and arm B gives the same random draws, so paired differences have less noise.

**Why it's false here:** with batched sampling in HF `generate`, one RNG stream feeds the whole batch. Which draw a given row receives depends on everything else in the batch: which rows are in it, their lengths, when each one stops. On top of that, two arms differ in their first token probabilities, so their sampled paths split at the first token anyway.

**Change:** the design now says the seeding is per batch and reproducible, and makes no variance-reduction claim. Pairing comes from the same rule and the same host, not from shared randomness.

### C8. The J-lens itself is not sacred

You pushed on this ("don't treat the J-lens and J-space as a constant"). The assistant then proposed eight changes to the lens's math:

- horizon (target window);
- channel;
- Lyapunov;
- binding;
- conditional;
- whitened write;
- J-SAE;
- cross-model.

The horizon lens was chosen first because it is the smallest change with a clear test:

```
standard: average over ALL later targets t' ≥ t          (near targets dominate by size)
horizon:  average over targets in a far WINDOW, split by source distance
```

[05](05_E15_horizon_lens.md) has the math in full.

---

## Part D — Code bugs caught before the cluster, and infrastructure lessons

All of these were caught by the unit tests (67 pass now), the laptop smoke run, or reading the code again. D16–D26 were found by the chapter writers while explaining the code line by line, which turned out to be a good code review.

| # | Bug | Consequence if it had shipped | Fix |
|---|---|---|---|
| D1 | The AUC handled ties with a quadratic double loop | Correct, but O(n²): slow on thousands of turns | Average ranks via `np.unique(..., return_inverse, return_counts)` (Mann–Whitney with tie-averaged ranks). A test covers ties. |
| D2 | A turn's token range ran into the next **session header** | Header tokens counted as part of the last turn of a session, so the "contains word w" tests were wrong | `turn_token_spans` built from exact character spans |
| D3 | Fixed readout words (`must`, `never`, …) matched by **string** | A fixed word can also be an answer token, and string matching picked the wrong row of the lens | Match by **token id** (`concept(...)` in `thought_swap.py`) |
| D4 | The pilot wrote "control" items that nothing read | Wasted compute and a confusing output folder | Pilot writes no controls |
| D5 | Content-word regex | Mismatched E14's definition of a content word | Fixed to `[a-z]+` with E14's rules |
| D6 | `fact_report` looked items up by linear search | Fine on the laptop, slow on 1,400 turns × arms | Indexed by id |
| D7 | E15 with zero usable contexts crashed with a `TypeError` deep inside | Confusing failure on the cluster | Clear `SystemExit("no turn boundary has N tokens before it")` |
| D8 | A test used greedy decoding with `num_return_sequences > 1` | HF rejects this combination | The test uses `do_sample=True, top_k=1` (effectively greedy) |
| D9 | The fake test tokenizer split off the leading space | A test bug, not a code bug, but it hid answer-word matching | Regex `" ?\S+"` keeps the space with the word |
| D10 | The smoke command used `$M` word-splitting in zsh | zsh does not split unquoted variables, so the arguments arrived as one string | Moved to a bash script with arrays ([smoke.sh](../experiments/smoke/smoke.sh)) |
| D11 | Synthetic conversations were shorter than the smoke context | No context could be built | Generate 5 sessions × 60 turns |
| D12 | The laptop (8 GB) was killed running E15 at 2,600 tokens, batch 4 | Out of memory, because backprop through every layer stores activations | Smoke uses 1,200 tokens and batch 2. The `2048+` bin is then empty and reads 0.5 by construction. **Correction the assistant owed you:** it first read the run as "exited 0," but the 0 came from the outer pipe (`... | tail`). The script itself had died. |
| D13 | Smoke files lived in the scratchpad, which a session restart wiped | Lost work | Moved into the repo under `experiments/smoke/` |
| D14 | The fake `sbatch` in the watcher's dry run never counted down its "starts later" answers | The test looked like a watcher bug, but it was a stub bug | Fixed the stub. The watcher logic was right. |
| D15 | `thought_swap directions` saved to `…/e16/directions.npz` without creating the `e16/` folder (found by the laptop smoke run) | `FileNotFoundError` after the whole calibration pass. On the cluster `pilot.sbatch` runs `mkdir -p` on the run folder first, so it would not have fired there. | `directions` now creates the parent folder before saving |
| D16 | E15 fallback still passed `is_grads_batched=True` when retrying one row at a time | If the batched backward failed for any reason other than memory, the retry failed the same way and the job crashed | Plain backward for one row; logged |
| D17 | E15 read an answer word by the first token of `" " + word` | Qwen splits numbers into digits, so every year answer was read as a bare space token; " Mel" stood for Melanie and Melbourne | Only single-token answer words are used |
| D18 | An empty distance bin gave NaN scores, which `np.unique` treats as ties | The smoke run's 2048+ column showed exactly 0.5, which looked like a result | NaN AUC → null in the report; gate `INCOMPLETE` |
| D19 | "Turn contains the word" looked at `Speaker: text` | An answer that is a speaker's name would mark every one of their turns positive | Prefix stripped (`content`) |
| D20 | E15 excluded the word and the token before it, not the token after | The token after can carry the word's identity, which inflates M1 in every column | Token after excluded too |
| D21 | E16 pilot swept layer 28 | Block 28's output at the fact's positions only feeds discarded logits, so those cells were placebos that could still be selected by noise | Sweep layers 1..27 (163 runs per unit) |
| D22 | E16 mediation interval with an undefined draw (T1 − A0 = 0 in a resample) | `np.percentile` gave `[nan, nan]`, which the gate read as "not null", so MIXED instead of FAIL | NaN-safe interval and gate |
| D23 | E16 control arm C was compressed and asked but never reported | No reader-bias number in the report | Control yes-rates reported for every run |
| D24 | E16 `select` with some runs not yet compressed | One NaN cell mean made the whole table NaN, so the pilot "stopped" | Uncompressed runs skipped |
| D25 | Compression prompt left Qwen3's thinking on | The smoke model spent its whole budget inside `<think>` | `enable_thinking=False` (Qwen2.5's prompt unchanged) |
| D26 | Watcher: one failed `squeue` ended the wait; restarting could submit a duplicate; an impossible memory minimum waited forever without a word | Watcher quits mid-job; two jobs writing one folder; a silent hang | All three fixed and dry-run tested (see [07](07_hpc_grab_and_smoke_tests.md)) |
| D27 | E16 pilot selection: fluency limits checked only the concept arm, and no minimum gain (the smoke run picked a cell with gain −0.33) | A random push that wrecks the text inflates `c − r`; a negative-gain cell would still go to the main run | Both arms must pass the limits; best gain ≤ 0 stops E16 with a reason. Two tests added; design.md marked "changed before any run" |

### Infrastructure lesson: "idle or mixed" does not mean "a GPU is free"

The old watcher ([watch_and_grab_locomo.sh](../jeval_v2/slurm/watch_and_grab_locomo.sh)) submitted when a node was `idle` or `mix`. A `mix` node can have every GPU taken and only some CPUs free.

The new watcher computes `free = GRES total − GresUsed` per node. It then asks Slurm `sbatch --test-only` whether the job would *start now*, submits, and cancels the job if it is still pending after a short grace period. It walks down the ladder H200 → H100 → A100 → L40S → A6000 and stops at the job's minimum memory. On a CUDA out-of-memory error it moves *up* the ladder. [07](07_hpc_grab_and_smoke_tests.md) has the details.

---

## Smoke-test status at the time of writing

This is the laptop run with Qwen3-0.6B on synthetic data. It only proves the plumbing works; the numbers mean nothing.

- **E15:**
  - both folds fitted;
  - each fold's lens read on the other fold;
  - the report written, with 6,000 rows over 4 conversations;
  - the `2048+` bin reads exactly 0.5 at every layer, as expected for a 1,200-token context.
- **E16:** after fixes D15, D24 and D25, every stage ran end to end and printed `SMOKE-OK`: `directions`, pilot `runs` (2,608), pilot `compress` for one cell, `select`, main `runs` (2,200 rule runs, 100 controls, 60 fact runs), main `compress` for one unit, its control and one fact segment (15 runs), and `report`. The gate reads `INCOMPLETE`, as it should with one unit and no reader answers (the vLLM stages are skipped on the laptop).
- **What the smoke run says about the open selection-rule question:** the 0.6B model's cell was chosen with a *negative* gain (−0.33), because the rule has no minimum gain. On the real pilot, decide before the run whether a best gain ≤ 0 should stop the experiment.
- **One more smoke-script bug:** `grep … | head -1` under `set -o pipefail` ended the script silently once `grep` got a broken pipe. Replaced with a single Python lookup.
