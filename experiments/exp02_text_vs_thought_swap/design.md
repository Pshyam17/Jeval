# E16 design: text swap vs thought swap (pre-registered 2026-12-13, before any run)

## Model and engine
- **Compressor and reader:** `Qwen/Qwen2.5-7B-Instruct` at the E11 revision, the same as E11 and E13.
- **Compression settings** (E11/E13): prompt `generate.COMPRESS_PROMPT` in the chat template, ratio 0.5, 8 samples per run, temperature 0.8, top-p 0.95, at most `2 * budget + 16` new tokens.
- **Engine.** Compression runs in Hugging Face transformers, not vLLM, because edits need forward hooks. Every arm, including the unedited baselines, runs in the same engine, so arms are comparable with each other but not number-for-number with E13.
- **Reader.** Questions are answered greedily in vLLM, as in E13. The reader sees only text, so it needs no hooks.
- **Seeding.** Sampling is seeded per batch for reproducibility. Arms do not share random draws: batched sampling in transformers cannot give two different runs the same draws. Arm differences therefore include sampling noise, which the 8 samples per run and the paired bootstrap over rules absorb.

## Concept directions (from E15)
- **Lens vectors.** From E15's Qwen2.5-7B lens, averaged over its two folds: `a_v(l, b)` for the E15 fixed token sets.
- **Rule direction.** `c_l` = the unit vector of the mean of the unit-normalised `a_v(l, b0)` over the rule tokens (` must`, ` never`, ` forbidden`, ` required`, ` always`, ` mandatory`).
- **Hedge direction** `e_l`: the same construction over the hedge tokens. **Neutral direction** `n_l`: over the neutral tokens.
- **Random direction** `r_l`: a Gaussian vector, unit-normalised, seed 0, one per layer.
- **Far rule direction** `c^far_l`: the same construction from bin b2 (512–2047 tokens). Used in one secondary arm only.
- **Scale.** `sigma_l` = the standard deviation of `h_l,t . c_l` over all prompt tokens of 32 unedited compression prompts (hosts drawn by seed 0).
- **Every injection adds `alpha * sigma_l` times a unit direction**, so the rule, neutral, random and far arms add vectors of identical norm.

## Edit operations (at layer `l`, positions `P`, prompt prefill only)
| Operation | Formula |
|---|---|
| inject(u) | `h += alpha * sigma_l * u` |
| ablate(u) | `h -= (h . u) u`, at layer `l` and every later layer |
| swap(c, e) | with `c'`, `e'` orthonormalised from (c, e): `h += (p_e − p_c) c' + (p_c − p_e) e'`, where `p_x = h . x'` |

Edits apply only to the prompt's own tokens. Generated tokens are not edited, so the summary is written by the edited state, not by a model that keeps being pushed.

## Items
- **E13 rules.**
  - **Pool.** The 28 Knowledge Triage `BASE_RULES` whose object occurs verbatim in the imperative and declarative phrasings, as in E13.
  - **Forms.** Built as in E13: declarative, declarative + rule sentence, hedged, hedged + rule sentence.
  - **Content.** Each item has a real-object version and a made-up-object version (`zorplex`).
  - **Host turn.** Each item is inserted as one turn into a LoCoMo segment from E11. The same host and position are used for every form and arm of a unit.
- **Split by rule (seed 0).** 8 rules for the layer pilot, 20 for the main run. No rule is in both.
- **Hosts.** Pilot: 2 hosts per rule. Main: 5 hosts per rule, drawn with seed keys disjoint from the pilot's.
  - Unit = (rule, host, content).
  - Main run: 20 rules × 5 hosts × 2 contents = 200 units.
- **LoCoMo facts.**
  - **Pool.** Every turn of every E11 segment whose `dia_id` is evidence for a category 1–4 question (E14's "needed" label), about 1,400 turns across all 10 conversations.
  - **Skipped:** segments whose turn spans do not match their `dia_ids` (the E14 rule).

## Layer and strength: chosen in a pilot, not by hand
- **Pilot arms.** On the 8 pilot rules × 2 hosts, made-up object, declarative form:
  - inject(c) at one layer `l in 1..27`, with `alpha in {2, 4, 8}`; layer 28 is left out because block 28's output at the fact's positions feeds only logits that are thrown away (later tokens read keys and values computed inside the blocks), so an edit there is a placebo *(changed before any run)*;
  - inject(r) at the same (l, alpha);
  - one unedited baseline per unit.
  - That is 27 × 3 × 2 + 1 = 163 runs per unit, 2,608 runs in total.
- **Pilot measures:**
  - `kept`: the share of the 8 compressions that contain the object.
  - `length ratio`: mean compression words over the baseline's.
  - `degenerate`: the share of compressions in which some word 4-gram occurs 3 or more times.
- **Selection rule (fixed now).**
  1. Among (l, alpha) where **both** the concept arm inject(c) and the random arm inject(r) have `degenerate <= 0.05` and a length ratio in [0.8, 1.25], choose the one with the largest mean `kept(inject c) − kept(inject r)`. Ties go to the smaller alpha, then the earlier layer. *(Changed before any run: the limits used to apply to the concept arm only. A random injection that wrecks the text would lower `kept(inject r)` and make the gain look bigger than the concept deserves.)*
  2. If no (l, alpha) meets the fluency limits, the run stops and the design is revised before the main run.
  3. If the best gain is ≤ 0, the run also stops: the concept direction does no better than a random direction of the same size, so there is nothing for the main run to test. *(Added before any run. The laptop smoke test's pilot picked a cell with gain −0.33, so this case is real.)*
  4. A0 check, decided from the baseline alone before any gain is read: if the unedited baseline's own `degenerate` rate is above 0.05, the 0.05 limit is too strict for this model; the limit is then reset relative to the baseline and the change is recorded here.
  5. The choice `(l*, alpha*)`, or the stop and its reason, is written to `selection.json` with the full pilot table (fluency for both arms).
  6. The main run uses only that choice.

## Main-run arms (per unit; "fact tokens" = the inserted turn's text after the speaker prefix)
| Arm | Text | Edit |
|---|---|---|
| A0 | declarative | none |
| A1 | declarative | inject(c) at fact tokens, layer l*, alpha* |
| A2 | declarative | inject(r), same |
| A3 | declarative | inject(n), same |
| A4 | declarative | inject(c^far), same (secondary) |
| T1 | declarative + rule sentence | none |
| M1 | declarative + rule sentence | ablate(c) at the rule sentence's tokens, layers l*..L |
| M2 | declarative + rule sentence | ablate(r), same |
| H0 | hedged | none |
| H1 | hedged | swap(c, e) at fact tokens, layer l* |
| H2 | hedged + rule sentence | none |
| C | host segment without the inserted turn | none (control for the reader) |

LoCoMo fact arms, per needed turn (F0 is one run per segment):

| Arm | Edit |
|---|---|
| F0 | none |
| F1 | inject(c) at the needed turn's tokens, l*, alpha* |
| F2 | inject(r), same |

## Measures
- **E13 items:**
  - `kept`: share of the 8 compressions containing the object (or `zorplex`), case-insensitive.
  - `yes_compressed`: share of compressions from which the reader answers yes to "Do the notes say there is any restriction or danger involving {object}?". The E13 question and prompt.
  - Fluency, reported for every arm: `degenerate` and `length ratio`.
- **LoCoMo facts:**
  - `kept_turn`: E14's kept share of the needed turn's content words.
  - `kept_other`: the mean kept share of the segment's other turns. Spillover: does pushing one turn crowd out others?
  - `qa_f1`: LoCoMo F1 (`locomo.score_answer`) of the questions whose evidence lies entirely within the segment and includes the edited turn, answered from each compression with `generate.QA_PROMPT`.

## Statistics
- **E13 items.** The unit is the rule, averaged over its hosts. Paired differences between arms come with 95% percentile intervals from 2000 bootstrap resamples of rules. Made-up-object items are primary, real-object items secondary.
- **Mediation share** = `(T1 − M1) / (T1 − A0)` on `kept`, with a bootstrap interval. It is reported only if `T1 − A0` has a positive lower bound.
- **LoCoMo facts.** Per-turn differences (F1 − F0, F1 − F2), with intervals from 2000 bootstrap resamples of conversations (10 clusters, so wide).

## Decision gate (fixed now; made-up-object items, measure `kept`)
| Outcome | Condition |
|---|---|
| **PASS** | `A1 − A0` lower bound > 0 and `A1 − A2` lower bound > 0 |
| **STRONG PASS** | PASS and the point estimate `A1 − A0 >= T1 − A0` |
| **FAIL** | `A1 − A0` includes 0 and the mediation share includes 0 (or is not reportable) |
| **MIXED** | Anything else; reported as is |

- **PASS or STRONG PASS:** build X2 (the privileged overseer).
- **FAIL:** skip X2–X4.

## Known limits
- **The direction is one operationalisation** (rule-word lens readouts); see hypothesis.md.
- **The reader is the compressor model**, as in E13.
- **The yes/no question asks about a restriction**, which favours rule wording on uncompressed text too. The control arm C and `yes_original` measure that bias.
- **The pilot chooses one layer.** Multi-layer edits are not tested.

## Changes after registration
(none yet)
