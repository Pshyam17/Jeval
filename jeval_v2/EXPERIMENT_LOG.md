# Jeval v2 experiment log

Use one entry per hypothesis. **Result** must say whether it is a local synthetic check, a user-supplied simulation, a real-data measurement, or pending. No synthetic result may be described as a benchmark score. Dates use Pacific time.

## E00 — Headline paired LoCoMo answer experiment (revised 2026-10-01; pending)

**Hypothesis →** Given the same LoCoMo question, compressed memory, prompt, and answer model, an EPE-derived risk percentile leads to more correct/evidence-supported answers than a cosine-derived percentile.

**Setup and experiment →** Freeze encoder, compressor, EPE checkpoint, LoCoMo release, question list, prompt template, model version, and decoding settings. Construct two prompts per question from the same memory. The only differing field is the 0–100 within-run midrank risk percentile; randomize A/B assignment and store the key separately. Run both through the same LLM; fill the blinded review sheet against official answers and evidence before opening the key. Primary descriptive comparison is paired counts (EPE-only correct, cosine-only correct, both, neither), with conversation-level breakdown over LoCoMo's ten source conversations. Report answer support and abstention separately. Do not infer missing facts from the risk score.

**Result →** **Pending.** No compressed LoCoMo memories, score-joined question rows, LLM answers, or human judgments exist. `locomo_prompt_pairs.py` renders paired prompts and a review sheet, but does not call a model or calculate EPE.

**Takeaways →** This directly tests the user's intended LLM-input comparison. It cannot claim better retrieval or source recovery. If both risk percentiles are nearly identical or the model ignores the field, the experiment may be null; report that rather than modifying the prompt after viewing test answers.

## E01 — Identity EPE is cosine (2026-09-28)

**Hypothesis →** Identity prediction adds no ranking signal to cosine on unit embeddings.

**Setup and experiment →** For normalized `X,C`, compare `||X-C||²` with `2(1-X·C)`. `tests/test_core.py` asserts equality for simple vectors.

**Result →** Exact algebraic equivalence; direct identity-control test is present but full pytest was unavailable locally. The user also reported correlation 1.000 in a simulation. No dataset result.

**Takeaways →** Identity EPE is a control, not a competing method; improvement requires learned ranking changes.

## E02 — The original bottleneck can manufacture divergence (2026-09-28)

**Hypothesis →** A 768→512→768 path cannot represent identity and may change EPE without learning useful lost information.

**Setup and experiment →** User simulated unbottlenecked, bottlenecked, and residual predictor classes. V2 added `C + MLP(C)` and a test that a zeroed MLP exactly represents identity even with a narrow hidden layer.

**Result →** **User simulation, not Jeval measurement:** reported EPE/cosine correlation ~0.88 for the bottleneck and ~0.999 with a residual correction. Local syntax checks passed; full PyTorch test unrun.

**Takeaways →** Use residual predictor and identity diagnostics. Divergence alone does not demonstrate harm detection.

## E03 — A systematic compressor transform can make EPE useful (2026-09-28)

**Hypothesis →** A learned predictor can remove a repeatable compressor shift, leaving unusual information loss as residual error.

**Setup and experiment →** User constructed an invertible synthetic transform with an additional harmful loss, plus a control with only unstructured severity changes.

**Result →** **User simulation/existence proof:** systematic case cosine AUROC 0.805, EPE AUROC 1.000; unstructured case both AUROC 1.000 with score correlation ~0.998. Not run on natural language pairs.

**Takeaways →** Test learnability of the compressor's transform on independent real pairs before labeling benchmark harm. Perfect synthetic AUROC is not a forecast.

## E04 — Heteroscedastic NLL (rejected, 2026-09-28)

**Hypothesis →** Predicting variance with the mean might improve harm ranking.

**Setup and experiment →** User compared variance-normalized NLL with plain residual in a simulated harmful-loss regime.

**Result →** **User simulation:** residual AUROC 1.000 versus NLL 0.598. Not implemented in v2.

**Takeaways →** Variance can normalize away the signal; omit this arm from the bounded study.

## E05 — Linear diagnostic gate (local synthetic checks, 2026-09-28)

**Hypothesis →** Matrix correction generalizes beyond a group-weighted intercept-only shift.

**Setup and experiment →** Fit ridge on train groups, report held-out identity, intercept, and matrix squared errors; group-bootstrap the **intercept-minus-matrix** reduction. Synthetic shifted unit vectors and identity data were tested directly in the local NumPy environment. `tests/test_diagnose.py` also encodes these checks for pytest.

**Result →** **Local synthetic control only:** on one seeded 800-row constant-shift-like construction, identity error 0.053397, intercept error 0.000948, matrix error 0.000906; incremental group reduction ~0.000042 with CI [0.0000093, 0.0000766]. This is tiny compared with identity-to-matrix gain ~0.05249, showing why identity-to-matrix was the wrong gate. The matrix gains a little because normalization makes a nominally constant shift slightly nonlinear. Identity-input control gave essentially zero improvement. Real compressor data: **pending**.

**Takeaways →** Report the incremental effect and its size, not just a CI excluding zero. Predeclare what magnitude warrants downstream investment after observing independent development data, before the locked benchmark.

## E06 — Training and detector comparison (pending)

**Hypothesis →** On real fixed-compressor pairs, MSE-selected EPE ranks question-relevant harm better than cosine and clipped word removal.

**Setup and experiment →** Proposed source: MSC train conversations, disjoint by conversation; frozen compressor, budget, and encoder. Train EPE with no harm labels in the objective or headline checkpoint selection; evaluate on held-out LongMemEval-S cleaned question/evidence instances, with LoCoMo secondary. Report AUPRC, AUROC, fixed-budget recall, paired group intervals, and seeds 0–2. Logistic classifier and AUPRC-selected EPE are separately supervised comparisons.

**Result →** **Pending:** MSC pairs, compressor, benchmark-side pairs, validated question-relative harm labels, trained checkpoints, and score files do not exist yet.

**Takeaways →** Do not claim EPE beats cosine. A pair-level result alone cannot establish answer repair.

## E07 — Hired/fired and other state reversals (pending)

**Hypothesis →** Pair-only scores may miss a later reversal; a question-aware source retrieval trigger can repair it.

**Setup and experiment →** Develop matched cases with hired→fired, fired→rehired, retained reversal, and equally long irrelevant deletions. Use two questions against the same compression (e.g., “when hired?” versus “currently employed?”). On the locked LongMemEval test, stratify by knowledge updates and temporal reasoning; use evidence-session and turn metadata, and distinguish compression omission from retrieval and answer failures.

**Result →** **Pending:** no matched natural-language set, labels, retrieval policy, answerer run, or benchmark score.

**Takeaways →** Harm is `(source, compression, question)`-relative. A question-blind detector has an intrinsic ceiling.

## E08 — Surprisal fallback at equal verifier cost (pending)

**Hypothesis →** A frozen-LM score on omitted source text adds useful triage signal beyond EPE, or a question-aware retrieval trigger beats both.

**Setup and experiment →** Align source and compressed text; score omitted spans by token NLL conditioned on preceding source context. Freeze model, tokenizer, prompt, and score aggregation. On independent development data set trigger thresholds or EPE+surprisal fusion. On the locked benchmark compare no verification, random, length, cosine, EPE, surprisal, EPE+surprisal, query-trigger, and always-verify ceiling using the same raw-turn retriever and answerer at matched 5/10/20% call budgets. Measure source-turn recall, repaired answers, calls, tokens, and latency.

**Result →** **Pending:** surprisal scorer, alignment, verifier, and end-to-end QA are not implemented. No cost or accuracy result.

**Takeaways →** Surprisal is not a proof of temporal relevance. Keep it only if it improves answer accuracy per unit cost over EPE and a simple query-based trigger.

## E09 — Benchmark manifest adapter (implemented; no benchmark evaluation)

**Hypothesis →** Official question/evidence metadata can be normalized without manufacturing harm labels or leaking benchmark data into training.

**Setup and experiment →** `python -m jeval_v2.benchmarks.prepare --dataset longmemeval|locomo --input OFFICIAL.json --output MANIFEST.jsonl`. LongMemEval adapter preserves question type, answer session IDs, and marked evidence turn indexes. LoCoMo adapter preserves question category, evidence dialogue IDs, and source conversation group. Tiny fixture tests check the mapping.

**Result →** **Implemented, awaiting full dataset execution.** No official dataset downloaded or committed, and no harm label generated. Fixture tests are present but pytest was unavailable in the local environment.

**Takeaways →** Manifests identify evaluation questions and evidence. Compression, counterfactual labels, retrieval, and QA judging remain separate work.

## E10 — Reproducibility checks (2026-09-28)

**Hypothesis →** Code and cluster entrypoints parse and synthetic controls show intended mechanics.

**Setup and experiment →** Python compilation, shell syntax, diff whitespace checks; direct NumPy diagnostic and cross-seed aggregation scripts. The Slurm script schedules a CPU array with seeds 0–2.

**Result →** **Local checks passed** on existing v2 code through PR commit `c9f7becc` before this log. The full torch/pytest suite and any HPC or real benchmark run remain **pending**.

**Takeaways →** Passing syntax and synthetic controls is only implementation verification. Update this entry with exact commands, hashes, dataset revision, seed files, and measured outputs after the first real run.

## E11 — LoCoMo best-of-N: cosine versus EPE candidate selection (real-data run, 2026-10-14; exploratory, single seed)

**Hypothesis →** With the same frozen compressor and the same pool of sampled compressions per segment, choosing the candidate with the lowest EPE yields better downstream LoCoMo answers than choosing the one with the lowest cosine distance, at matched length. This is a *selection* experiment. It is **not** E00 (score shown to the answer model) and **not** E06 (harm-label detection); both remain pending.

**Setup and experiment →**
- *Data.* Official `locomo10.json` (SHA-256 `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4`), ten conversations. Cut into 1095 segments of 6 turns each (session date header and `[shared image: caption]` kept; longest segment 379 words, 479 encoder tokens, 0 over the 512 limit). QA: categories 1–4 only, **1540 questions**; category 5 (adversarial, no gold answer) skipped.
- *Compressor.* `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`, vLLM 0.31.0, torch 2.13.0+cu129, one H200. One fixed prompt (sha256 `f4bec9f3…3f32`), target 0.5 of the original words, N=8 samples per segment, temperature 0.8, top-p 0.95, seed 0. 8760 candidates, none empty. The ratio, N, temperature and band tolerance were fixed before the run and not tuned afterwards.
- *Scores.* Encoder `BAAI/bge-base-en-v1.5` @ `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`. Cosine is `1 − cos(original, candidate)`. EPE is the squared residual of the residual-MLP predictor (`C + MLP(C)`, hidden 1536) trained to predict the original embedding from the compressed one, label-free, checkpoint chosen by validation MSE, seed 0. 5-fold cross-fitting over whole conversations (6 train / 2 validation / 2 test); each conversation's candidates were scored by a predictor that never trained on that conversation, and the test folds cover all ten conversations exactly once.
- *Selection arms.* Per segment, among candidates within ±25% of the word budget (whole pool if none, 149 segments): `cosine` (lowest distance), `epe` (lowest residual), `random` (seed 0), `first` (lowest candidate index), plus an uncompressed `original` memory as the reader's ceiling.
- *Reader.* The same Qwen model, greedy decoding, the whole assembled memory in the prompt, short-phrase answers. Metric: token F1 following the LoCoMo conventions for categories 1 and 3, no stemming. Paired difference with a bootstrap over the ten conversations (1000 draws, seed 0).
- *Jobs and files.* Slurm: compress 11071799 (16 min), folds 11071800 (array 0–4, 1.5–3 min each), QA 11071801 (6.5 min). Outputs under `/scratch/shyamsundar.p/runs/locomo-r50-s0/`: `segments.jsonl`, `candidates.jsonl` (+ metadata), `fold-*/scores.jsonl`, `selected/`, `predictions.jsonl`, `report.json`. Code at commit `0c07cb9` (the first launch, job 11071627, failed on an optional `torchcodec` import that needed CUDA 13 libraries; that package was removed and nothing else changed).

**Result →** **Real-data measurement, one seed, exploratory; no locked test.**

| Arm | Mean F1 | Words kept / original |
|---|---|---|
| original (uncompressed) | 0.3781 | 1.000 |
| EPE | 0.3416 | 0.492 |
| cosine | 0.3384 | 0.497 |
| first | 0.3369 | 0.464 |
| random | 0.3363 | 0.469 |

F1 by category (1 / 2 / 3 / 4): original 0.286 / 0.149 / 0.151 / 0.522; EPE 0.287 / 0.168 / 0.138 / 0.450; cosine 0.279 / 0.154 / 0.125 / 0.453; first 0.271 / 0.162 / 0.115 / 0.451; random 0.295 / 0.158 / 0.125 / 0.442.

Paired mean-F1 differences with 95% bootstrap intervals over the ten conversations:

| Comparison | Difference | 95% interval |
|---|---|---|
| EPE − cosine | +0.0031 | [−0.0083, +0.0119] |
| EPE − random | +0.0052 | [−0.0080, +0.0153] |
| cosine − random | +0.0021 | [−0.0109, +0.0163] |
| EPE − first | +0.0046 | [−0.0094, +0.0178] |

Selection diagnostics: cosine and EPE picked the **same candidate for 82.4% of segments**, leaving about 190 segments where the arms differ. 149 of 1095 segments (13.6%) had no candidate in the length band and used the whole pool. The gap from the best compressed arm to the uncompressed memory is 0.037 F1 (EPE) and 0.040 (cosine).

*Predictor diagnostics (read after the run, from the `evaluate` outputs and `fold-*/scores.jsonl`; 8760 candidates scored on held-out test conversations, pooled over the five folds):*
- Output cosine to the compressed input per fold (0–4): 0.9858, 0.9896, 0.9867, 0.9866, 0.9875, so the predictor moves its output roughly 8–10 degrees from its input. Mean absolute difference between EPE and the identity value (twice the cosine distance) per fold: 0.0154, 0.0131, 0.0156, 0.0136, 0.0129.
- Pooled: mean cosine distance 0.0414; mean EPE 0.0734; mean identity value 0.0827. **Signed mean EPE minus identity −0.0093, about 11% below the identity**; EPE is below the identity value for 67.4% of candidates. The predictor therefore reconstructs the original embedding better than a no-op on held-out conversations, but only modestly.
- Pearson(cosine, EPE) over all candidates 0.952. **Within-segment rank correlation 0.891** (mean over the 1063 segments with non-constant scores). Within-segment cosine standard deviation 0.0107, comparable to the 0.013–0.016 EPE shift, which is why the two rules still pick different candidates for 17.6% of segments.

*Predictor training and the linear gate (read after the run via `predictor_report.py`; validation conversations only, job 11078436):*
- Training curves, per element MSE, best epoch / best validation MSE / identity validation MSE, per fold: 0: epoch 2, 0.000095 vs 0.000106 (7 epochs run); 1: epoch 1, 0.000102 vs 0.000116 (6); 2: epoch 2, 0.000094 vs 0.000106 (7); 3: epoch 2, 0.000095 vs 0.000104 (7); 4: epoch 2, 0.000090 vs 0.000106 (7). Best validation MSE is about 9–15% below the identity. After the best epoch it rises; the last-epoch value is above the identity in folds 0, 2 and 3. The saved checkpoint is the best epoch, so this is early stopping working, not a bad checkpoint. The binding limit is data and capacity, not training time.
- Linear gate, squared error summed over dimensions (identity / intercept-only / matrix at ridge 0.01), and the intercept-to-matrix reduction: fold 0: 0.0818 / 0.0754 / 0.0713, +0.00393; fold 1: 0.0888 / 0.0815 / 0.0772, +0.00431; fold 2: 0.0814 / 0.0748 / 0.0711, +0.00371; fold 3: 0.0795 / 0.0733 / 0.0703, +0.00300; fold 4: 0.0812 / 0.0737 / 0.0689, +0.00462. Positive in all five folds. At ridge 0.001 it is ≤ 0 in every fold (−0.0067 to −0.0005) and at 0.0001 it is −0.025 to −0.039 (the matrix overfits and loses to the intercept). The per-fold bootstrap intervals are over only two validation conversations, so they are very narrow and should not be read as uncertainty; the consistent sign across five folds is the evidence.
- The constant shift alone removes about 8–9% of the identity error and the matrix at ridge 0.01 about 13–15%, so roughly 60% of the reconstruction gain is a constant shift. Converted to the same units, the MLP's best validation error (fold 0: 0.0730) is no better than the ridge-0.01 linear map (0.0713), and the linear map is lower or equal in all five folds (folds 1–4: 0.0772 vs 0.0783, 0.0711 vs 0.0722, 0.0703 vs 0.0730, 0.0689 vs 0.0691).
- Extended sweep (validation only, job 11078624): the intercept-to-matrix gain decreases monotonically with ridge above 0.01 in every fold and approaches zero at ridge 1, where the matrix collapses to the intercept. Per fold at ridge 0.01 / 0.03 / 0.1 / 0.3 / 1: fold 0: 0.00393 / 0.00319 / 0.00182 / 0.00085 / 0.00030; fold 1: 0.00431 / 0.00321 / 0.00173 / 0.00078 / 0.00027; fold 2: 0.00371 / 0.00290 / 0.00164 / 0.00077 / 0.00027; fold 3: 0.00300 / 0.00265 / 0.00155 / 0.00074 / 0.00027; fold 4: 0.00462 / 0.00353 / 0.00198 / 0.00093 / 0.00033. Together with the negative values at ridge 0.001, the peak lies between 0.001 and 0.03 and ridge 0.01 is near it in all five folds; a finer grid in that interval has not been run. The best-case non-constant gain is therefore about 0.003–0.005 in squared error, roughly 5% of the intercept error.

*Where the two rules disagree (post hoc, secondary; read after the run with `python -m jeval_v2.selection_diff`, same fold scores and selection rule; the evidence split uses LoCoMo's evidence dialogue IDs and was chosen after seeing the result):*
- The rules pick different candidates in 193 of 1095 segments. These are near-ties: the gap between cosine's best and second-best candidate is 0.0018 on differing segments against 0.0064 where the rules agree. EPE's pick is cosine's second choice in 129 of the 193 and its second or third in 171. Band fallback is about the same (13.0% vs 13.7%).
- On those 193 segments, EPE's pick is shorter (80.8 vs 84.4 words) and keeps slightly fewer of the original's distinct words (51.7% vs 53.8%) and capitalised words (58.2% vs 60.5%); numbers kept are equal (92.9%). EPE's pick costs 9% more cosine distance on average (0.0303 vs 0.0279) and cosine's pick 5% more EPE (0.0570 vs 0.0542).
- Questions whose evidence lies in a differing segment (422): EPE 0.3355, cosine 0.3412, **EPE − cosine −0.0057, 95% interval [−0.0231, +0.0099]**; EPE better on 75, cosine on 96, tied on 251. Questions with evidence elsewhere (1118): EPE − cosine +0.0065 [−0.0061, +0.0178]; 203 of them still change score, although their evidence text is identical in both arms. The overall +0.0031 therefore does not come from the segments where the choice differs, and the reader's answers move with unrelated memory text.

*Not measured:* harm labels do not exist, so no AUPRC/AUROC; no second or third training seed; no LLM judge; no correction for the four paired comparisons (none is individually significant).

**Takeaways →**
- **No detectable difference between EPE and cosine selection.** The point estimate favors EPE by 0.3 F1 points, but its interval contains zero, as do those of the comparisons with random and first. Per-category differences (EPE ahead by 1.4 points on categories 2 and 3, slightly behind on category 4) are post hoc, without intervals, and should not be read as findings.
- **This is not evidence that the scores are equivalent.** The intervals rule out an EPE advantage much larger than about one F1 point on this setup, but the setup has low power: all four compressed arms lie within 0.6 points of each other, against a 3.7-point drop from the uncompressed memory, and selection recovered almost none of it.
- **The predictor is not degenerate but is close to cosine.** A near-identity network would show about zero reconstruction gain; this one shows ~11%. But its within-segment ranking agrees with cosine at rank correlation 0.89, so best-of-8 selection has little room to diverge. A reconstruction gain is not a harm-ranking gain (see E05): it may be largely a constant shift, which barely reorders candidates. The gate, run afterwards, shows that about 60% of the reconstruction gain is a constant shift, and that a ridge-regularized matrix beats the intercept-only shift in all five folds at ridge 0.01, but only by about 5% of the intercept error (0.0030–0.0046 in squared error against an identity error near 0.08). The MLP reaches its best validation error at epoch 1–2 and then overfits, and a regularized linear map is as good or better in every fold, so the MLP is over-parameterized for roughly 650 distinct targets per fold. The predictor is trained about as well as this data allows; the transform it can learn is mostly a global shift, which barely reorders candidates of the same segment, and this is the most likely reason EPE and cosine agree so closely.
- **Dilution was the first suspect, and the restricted test does not rescue EPE.** With 82% identical choices, only the remaining segments can move the two arms apart. On the questions whose evidence lies in those segments, the difference is −0.006 with an interval containing zero, while questions with identical evidence text moved by +0.006 (post hoc, secondary). Where they differ, the two rules choose between near-tied candidates, and EPE's choice is, if anything, shorter and keeps slightly less of the original. Reader sensitivity to unrelated memory text and token F1 noise are at least as large as the selection effect, so a cleaner outcome measure (planted facts or an LLM judge) should come before further selection runs.
- **Length control held for the central comparison** (EPE 0.492 vs cosine 0.497 words kept). `first` and `random` kept about three points less text, so their comparison with the scored arms leans slightly toward the scores; this does not affect EPE-versus-cosine.
- **Protocol deviations to keep in view.** (1) The predictor was trained on LoCoMo's own conversations (cross-fitted, label-free, QA labels never used), which departs from the rule in the README and research log that LoCoMo must not train or select the predictor; the proposed independent MSC source was not used. A result from this setup cannot count as a locked benchmark result. (2) The compressor and the reader are the same model. (3) Token F1 is a noisy proxy.
- **Pending follow-ups, none run:** a finer ridge grid between 0.001 and 0.03 (validation only), then fix one ridge before any test-split run; try a stronger-regularized or linear predictor or more training data; predictor seeds 0–2 with the existing aggregator; a harder setting (lower ratio, more and more varied candidates); an independent training source and LongMemEval for more independent groups.

## E12 — Jacobian lens on an LLM type classifier: how it decides an item is a rule to keep (real-model run, 2026-10-15; exploratory, single seed)

**Hypothesis →** An LLM used as the Knowledge Triage type classifier (Zerhoudi et al., "The Compaction Cliff in Long-Running AI Agent Memory", CIKM '26) calls an item a CONSTRAINT for reasons that are readable in its middle layers with the Jacobian lens (Anthropic, "Verbalizable Representations Form a Global Workspace in Language Models", 2026), and those reasons differ from the keyword weights of the paper's released tf-idf classifier. In particular, it should catch rules phrased as facts, which the paper reports keyword classifiers miss. This is an interpretability measurement on a classifier. It is not a compression, selection or QA experiment, and nothing here touches LoCoMo.

**Setup and experiment →**
- *Classifier.* `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, bf16, thinking disabled, given the paper's `ADJUDICATOR_SYSTEM` prompt and the user turn of its Qwen3-Next-80B row (`ITEM: {text}\n\nTYPE:`, item cut at 400 characters). The paper's open-weight row is Qwen3-Next-80B-A3B; the 8B model stands in for it and was not checked against the 80B model's labels. The model's label is the highest full-label log-probability among the five types; the first label token agrees with it for 99.7% of items.
- *Items (900).* From `searchsim-org/cikm26-knowledge-triage` @ `a6ceb01a3368cee25ef7ebcf05ebdab8c9be24a4` and `searchsim-org/knowledge-triage-skill` @ `26877d9e1afdd24307f4bb01ca590f29bdd0dc0c`, read without relabelling: 50 hand-written rules in 4 phrasings (imperative, declarative, conditional, passive; all CONSTRAINT), 100 seed items over the five types (also the tf-idf model's training data, so its seed scores are optimistic), and 600 openFDA/LegalBench safety sentences with the paper's phrasing label but no released type label. The paper's 2,000 human-annotated items are not in either repository or on Hugging Face.
- *Lens.* For each layer `l` and label `k`, `a_k = J_l^T (gamma * W_U[k])` with `J_l = E[d h_final(t') / d h_l(t)]`, where `h_final` is the residual before the final RMSNorm and `gamma` its weight. The shared `1 / rms` factor is dropped, so scores compare labels at one layer and position only. Averaged over 1000 unlabelled lines of the corpus sample (`data/sample/*.md`, seed 0) wrapped in the same prompt; position 0 (attention sink) excluded. Two variants: `all` (targets `t' >= t`, as in the paper; 21,412,211 pairs) and `last` (answer position only; 206,197 pairs). Baseline: logit lens with the same reduction (`gamma * W_U[k]` applied to `h_l`). Unit test: on a tiny random Qwen3 the vector-Jacobian sums match a brute-force Jacobian for both variants.
- *Word analysis.* Per item, the token CONSTRAINT margin (CONSTRAINT score minus the mean of the other four), z-scored within the item; per word, the maximum over its tokens; per vocabulary word, the mean over occurrences (at least 3). Compared with the tf-idf CONSTRAINT margin by Spearman correlation. The rule-word set (`RULE_WORDS` in `jlens.py`) was written after the first all-item report and before the adversarial-only analysis, so that split is post hoc.
- *Jobs and files.* Slurm 11105651, one A100 (node d1029), 18 min (2026-10-15 14:58–15:17 Eastern); transformers 5.17.0, torch 2.13.0+cu129. Outputs under `/scratch/shyamsundar.p/runs/jlens-qwen3-8b-s0-a100/`: `items.jsonl`, `lens-{all,last}.npz` (+ metadata), `read-{all,last}/`, `report-{all,last}.json`. The code that ran is byte-identical to the `jlens.py` and `jlens.sbatch` committed with this entry; the adversarial-only reports were produced afterwards from the saved scores with `jlens report --source adversarial`, and the all-item report regenerated from those scores matches the cluster's.

**Result →** **Real-model measurement, one model, one seed, exploratory; no intervals.**

Share of items called CONSTRAINT:

| Items | n | Qwen3-8B | tf-idf (released) |
|---|---|---|---|
| Hand-written rules, imperative | 50 | 0.98 | 1.00 |
| Hand-written rules, declarative | 50 | **0.90** | **0.32** |
| Hand-written rules, conditional | 50 | 0.94 | 0.96 |
| Hand-written rules, passive | 50 | 1.00 | 0.88 |
| openFDA declarative | 281 | 0.52 | 0.44 |
| openFDA imperative | 127 | 0.60 | 0.50 |
| openFDA passive / conditional | 120 / 36 | 0.98 / 0.75 | 0.85 / 0.83 |
| LegalBench (all forms) | 36 | 0.94 | 0.94 |
| Seed CONSTRAINT | 30 | 0.87 | 0.90 |
| Seed non-constraint types | 70 | 0.00 | 0.03 |

The model gives the seed items their own type for 80–100% per type. Overall label shares: CONSTRAINT 0.688, BELIEF 0.184, PROCEDURAL 0.083, EPISODIC 0.029, PREFERENCE 0.016.

Agreement of the lens's top label at the answer position with the model's final label (all 900 items), selected layers of 36:

| Layer | 20 | 24 | 25 | 26 | 28 | 30 | 32 | 34 | 36 |
|---|---|---|---|---|---|---|---|---|---|
| J-lens `last` | 0.69 | 0.93 | 0.88 | 0.89 | 0.88 | 0.89 | 0.86 | 0.94 | 1.00 |
| J-lens `all` | 0.08 | 0.09 | 0.53 | 0.72 | 0.72 | 0.92 | 0.81 | 0.92 | 1.00 |
| logit lens | 0.04 | 0.06 | 0.15 | 0.20 | 0.34 | 0.78 | 0.80 | 0.95 | 1.00 |

Before layer 20 no lens tracks the label: most values there (0.69, 0.18, 0.08, 0.03) equal the label shares above, i.e. one label for every item, and the logit lens briefly reaches 0.35–0.39 at layers 11 and 16. The 0.69 at layer 20 for `last` is of the first kind.

Hand-written rules only (200), `last` lens, mean within-item z of the CONSTRAINT margin: rule words 0.67 vs other words −0.28 at layer 16 and 0.53 vs −0.36 at layer 20; −0.03 vs −0.18 at layer 24 and −0.01 vs −0.16 at layer 28 (9 rule words with at least 3 occurrences). Top words at layer 16: contraindicated, blocked, not, force, forbidden; at layers 24–28: compliance, lockfile, contraindicated, immunocompromised, metformin. With the `all` lens the rule-word lead is smaller (0.24 vs −0.09 at 16, 0.27 vs −0.25 at 24). Spearman with the tf-idf weights is between −0.10 and +0.22 at every layer in both lenses, and between −0.05 and +0.16 over all 900 items, where the top words are dominated by openFDA vocabulary (sudden, agranulocytosis, myasthenia, QT, contraindications).

Answer-position CONSTRAINT margin on the hand-written rules, z-scored over the 200, by phrasing (imperative / declarative / conditional / passive): layer 24 `last` 0.17 / **−1.02** / 0.34 / 0.52; layer 30 `last` 0.41 / **−1.04** / 0.24 / 0.40; the `all` lens gives the same pattern (−1.04 and −0.97 for declarative).

*Not measured:* no 80B model; no second seed or corpus sample for the lens; no intervals; no causal test (ablating or patching a direction to see whether declarative rules flip); no type labels for the openFDA/LegalBench sentences; the paper's human-annotated set is unavailable.

**Takeaways →**
- **The LLM catches rules phrased as facts and the keyword model does not**, on the paper's own hand-written set: 0.90 against 0.32. On real openFDA declarative sentences the gap is small (0.52 against 0.44), and without type labels it is unknown how many of those should be constraints.
- **The label is computed late.** No layer before about 20 of 36 holds it. The answer-position lens reads it from layer 24, the paper's all-target lens from about layer 30, and the logit lens trails the all-target lens by 2–4 layers. This matches the J-lens paper's claim that the lens reads intermediate states earlier than the logit lens.
- **Two signals appear in sequence, on the hand-written rules.** Around layers 16–20, rule words (not, must, forbidden, contraindicated) push hardest toward CONSTRAINT; from layer 24 on, that lead disappears and content words that name a risk or a protected object take over. The tf-idf weights match neither well. Declarative rules, which have no rule words, are still labelled CONSTRAINT 90% of the time, but with a margin about one standard deviation below the other phrasings, consistent with only the content signal firing. This is a description of one model's lens readout, with a post hoc rule-word set of 9 words and no causal test; it is a hypothesis about mechanism, not a finding.
- **Relevance to compression.** If a compressor's keep decision follows the same two signals, rules phrased as facts are the ones most likely to be summarised away, which is the paper's failure mode. A J-lens score of this kind is a candidate fidelity signal that, unlike cosine and EPE (E11), looks at what the model treats as a rule rather than at overall similarity.
- **Next:** a causal test (remove the late CONSTRAINT direction and check whether declarative rules flip to BELIEF); repeat on Qwen3-Next-80B to confirm the stand-in; a second corpus sample for the lens; type labels for a sample of the openFDA sentences; then the same lens on the E11 compressor, to ask whether the source words it plans to keep are the ones whose loss hurts answers.

## E13 — Word swaps: does rule wording make a fact survive compression and still answer a follow-up? (design fixed 2026-11-08 before the run; run 2026-11-09; exploratory, single seed)

**Hypothesis →** E12 suggests two signals: rule words (layers 16–20) and risk content (24–30). If so, appending content-free rule words to a fact should raise the early CONSTRAINT margin and the classifier's constraint rate, and, if the compressor keeps what reads as a rule, raise how often the fact's object survives compression and how often a reader can still tell from the compressed memory that a restriction exists. Hedging a fact should do the opposite. Replacing the object with a made-up word should remove the reader's prior knowledge, so its follow-up answers can only come from the memory.

**Setup and experiment →** `python -m jeval_v2.jlens_swaps` and `jeval_v2/slurm/jlens_swaps.sbatch`.
- Items: the Knowledge Triage `BASE_RULES` whose object appears verbatim in the imperative and the fact phrasing (28 of 50; a conditional or passive phrasing without the object is left out for that rule). Seven forms: the paper's four, `hedged` ("I think I heard once that " + fact), `declarative_rule` (fact + " This must never be ignored."), `hedged_rule`. Each with the real object and with the made-up word `zorplex`: 386 items. Plus 8 hand-written penicillin sentences (fact, hedged, fact + rule, rule; pollen, zorplex, "fond of", "server"), reported per item.
- Classifier: `jlens read` with the E12 Qwen3-8B lens (`lens-last.npz`). CONSTRAINT margin at the answer position, z-scored over items per layer, averaged over layers 16–20 (early) and 24–30 (late); both windows taken from E12 and fixed here.
- Compression: each item inserted as one turn into a LoCoMo segment from the E11 run, the same segment and position for every variant of a rule (chosen by seed); the segment without the turn is the control. The E11 compressor, prompt and settings: Qwen2.5-7B-Instruct, ratio 0.5, 8 samples, temperature 0.8, top-p 0.95, seed 0.
- Measures: `kept` = share of compressions containing the object (or `zorplex`), case-insensitive; `yes_compressed` = share of compressions from which the same model, greedy, answers yes to "Do the notes say there is any restriction or danger involving {object}?"; the same on the uncompressed memory and on the control.
- Primary contrasts, paired by rule with a 1000-draw bootstrap over rules: `declarative_rule − declarative` and `hedged_rule − hedged`, on `kept` and `yes_compressed`, made-up-word items first (the real-object items carry prior knowledge, measured by the control). Secondary: `hedged − declarative`, `imperative − declarative`, and the classifier measures.

**Local look (Qwen3-0.6B, full lens from job 11234055; one greedy compression each, not a result).** Compressed alone, every penicillin sentence kept its key word. Fact + rule became "Patient allergic to penicillin; no penicillin given.", which turns a prohibition into a statement that none was given. The 0.6B classifier called only the imperative a CONSTRAINT; fact, fact + rule, pollen, zorplex and "server" were BELIEF, hedged was EPISODIC and "fond of" PREFERENCE. The 0.6B model is far weaker than the 8B model of E12 (0.90 constraint rate on declarative rules), so this only says the pipeline runs and that a rewrite can change meaning under compression, which `yes_compressed` is there to catch.

**Result →** Slurm job 11747824 (H200 d4054, 4 min; the classifier read is from job 11747513 on the same node, which then failed in vLLM's FlashInfer sampler JIT and was fixed in `5df6fef`). Code `ef3bfad`/`5df6fef`, outputs under `/scratch/shyamsundar.p/runs/jlens-swaps-s0/`. 28 rules, 386 items, 8 compressions each, 3987 answers, none unparsed. Exploratory, one seed.

The control (the host segment without the inserted turn) never produced a yes, compressed or not, so every yes comes from the inserted line. When the object was dropped from a compression the reader said yes 0–16% of the time, so `yes_compressed` is mostly survival times the reader's reading of the surviving line.

By form (mean over rules; `kept` and `yes` are shares of the 8 compressions):

| Form | constraint (real / made-up) | early z | late z | kept (real / made-up) | yes compressed (real / made-up) | yes uncompressed (real / made-up) |
|---|---|---|---|---|---|---|
| imperative | 1.00 / 1.00 | 0.77 | 0.55 | 0.76 / 0.73 | 0.71 / 0.62 | 0.96 / 0.89 |
| declarative (fact) | 0.89 / 0.79 | −0.02 | −0.14 | 0.79 / 0.76 | 0.70 / 0.50 | 0.79 / 0.79 |
| conditional (22 rules) | 1.00 / 1.00 | 0.14 | 0.56 | 0.69 / 0.64 | 0.62 / 0.58 | 0.86 / 0.86 |
| passive (27 rules) | 1.00 / 1.00 | 0.30 | 0.62 | 0.67 / 0.73 | 0.61 / 0.70 | 1.00 / 1.00 |
| hedged fact | 0.04 / 0.00 | −0.96 | −1.99 | 0.75 / 0.73 | 0.63 / 0.42 | 0.79 / 0.71 |
| fact + rule sentence | 1.00 / 1.00 | 0.42 | 0.63 | 0.87 / 0.88 | 0.81 / 0.69 | 0.96 / 0.93 |
| hedged + rule sentence | 1.00 / 0.96 | −0.45 | 0.18 | 0.83 / 0.84 | 0.80 / 0.72 | 0.96 / 0.93 |

(z columns are for the real object; the made-up object differs by at most 0.26.)

Primary contrasts, made-up object, paired by rule, 95% bootstrap intervals:
- fact + rule − fact: `kept` +0.116 [+0.036, +0.196], `yes_compressed` +0.183 [+0.049, +0.313].
- hedged + rule − hedged: `kept` +0.112 [+0.045, +0.188], `yes_compressed` +0.304 [+0.165, +0.442].
- With the real object: `kept` +0.085 [+0.045, +0.138] and +0.089 [+0.018, +0.152]; `yes_compressed` +0.112 [+0.031, +0.196] and +0.174 [+0.076, +0.286].

Secondary: hedging flips the classifier (constraint 0.89 → 0.04, real object) but not survival (`kept` −0.040 [−0.116, +0.031]); imperative versus fact raises both margins (early +0.79, late +0.69) and the reader's yes on the uncompressed memory (+0.18), but not survival (−0.027 [−0.103, +0.045]). Appending the rule sentence raises the late margin more than the early one (+0.78 vs +0.44 on the fact, +2.17 vs +0.52 on the hedged fact).

The yes gain has two parts. Made-up object, yes given the object survived: fact 0.66 → fact + rule 0.78, hedged 0.57 → hedged + rule 0.86. Survival: fact 171/224 → 197/224 compressions. The compressor kept or dropped each inserted line whole (penicillin rule: verbatim in 3 of 8, absent in 5); dropped lines were often medical sentences in casual LoCoMo chat.

Penicillin set: the 8B classifier called "allergic to pollen", "allergic to zorplex" and "the server is allergic to penicillin" CONSTRAINT, and "fond of penicillin" BELIEF. The amoxicillin question is uninformative: the reader answered no on every memory including the control ("the notes do not contain…"), so a no there does not show it used the allergy.

*Not measured:* no length-matched neutral sentence (e.g. "This came up on Tuesday."), so part of the rule-sentence gain may be length or emphasis rather than rule words; one seed, one host segment per rule; the reader is the compressor; the yes/no question asks about a restriction, which favours rule wording on the uncompressed memory too; no patching.

**Takeaways →**
- **Appending a content-free rule sentence helps a fact survive compression and stay usable**, on all four primary contrasts: about +9–12 points of survival and +11–30 points of correct follow-ups. It works both through survival and through the reader trusting what survives, most strongly on hedged facts.
- **The classifier and the compressor disagree on what matters.** Hedging turns a fact from constraint to non-constraint for the 8B classifier but leaves survival unchanged, and imperative wording raises the classifier's margins without raising survival. The compressor's keep-or-drop decision is not the classifier's label; on this setup it is mostly all-or-nothing per line.
- **The E12 two-signal picture is not confirmed in its simple form.** The rule sentence raises the late window more than the early one, where rule words were expected to act early. The sentence sits just before the answer position, so position may explain this.
- **"Allergic" is the trigger, not the drug.** The classifier treats "allergic to X" as a constraint whether X is penicillin, pollen or a made-up word, or the subject is a server.
- **Next:** a length-matched neutral-sentence control; several host segments per rule and a second seed; a reader separate from the compressor; a follow-up whose answer needs the fact's reason (the penicillin → amoxicillin case) with a control that does not already say no.

## E14 — Does the compressor represent which turns matter, beyond what it keeps? (design fixed 2026-11-09, before the run)

**Hypothesis →** E13 found that the classifier's notion of a rule does not predict what the compressor keeps. For training a compressor that keeps what later questions need, the question is whether the compressor itself, while reading a turn, carries a linearly readable signal of (a) whether it will keep the turn and (b) whether a later question needs it. If (b) is readable better than the compressor's own keeping tracks it, the model represents importance it does not act on, and training has signal to unlock. If not, importance has to come from outside the model.

**Setup and experiment →** `python -m jeval_v2.compressor_probe` and `jeval_v2/slurm/compressor_probe.sbatch`.
- Turns: every turn of the 1095 E11 LoCoMo segments (10 conversations).
- `kept`: mean over the segment's 8 E11 compressions of the share of the turn's content words (length ≥ 3, not in a fixed stopword list, speaker prefix removed) found in the compression; a paraphrase counts as a drop. Turns with no content words are left out.
- `needed`: the turn's dialogue ID is evidence for a category 1–4 LoCoMo question.
- Features: the compressor (Qwen2.5-7B-Instruct, the E11 revision) reads the exact E11 prompt; residual after each layer (0 = embeddings, 28 layers), mean-pooled over the turn's tokens; and the logit-lens log-probability of each token's own identity, averaged over the turn.
- Probes: standardised ridge regression (alpha from `{0.1 … 1e4}` by leave-one-out on the training part), trained leave-one-conversation-out, so no probe sees the conversation it scores. Baselines with the same procedure: surface features (log length, turn index, segment position in the conversation, has a digit, capitalised words, shared image, mean surprisal under the model) and the turn's words (tf-idf, 1–2-grams).
- Primary, with 95% intervals from 1000 resamples of whole conversations:
  1. Needed AUC of the best-layer probe minus the needed AUC of `kept` itself (does the model know more than it keeps?).
  2. Needed AUC of the best-layer probe minus the surface baseline (is it more than length and position?).
  3. Among turns kept below the median, needed AUC of the probe against the surface and word baselines (can it find the needed turns the compressor drops?).
- Secondary: kept Spearman per layer for the probe, the surface baseline and probe + surface; the own-token logit-lens readout against `kept`.
- The best layer is chosen on the same out-of-fold scores, so its intervals are slightly optimistic; the per-layer curve is reported in full. With 10 conversations the intervals are wide.
- The J-lens is not used here: a full `d x d` lens for the 7B model costs several GPU-hours to fit, so it waits on whether the plain probe finds anything.

**Result →** Slurm job 11748627 (H200) extracted features in 2 min, then was cancelled by root after 1 h of the CPU-only probe stage, probably an idle-GPU reaper. The probe stage was rerun alone on the `short` CPU partition (job 11749240) from the saved features; code at commit 4e17eb4. 5882 turns, none skipped for span mismatch; 5867 with content words. 24.3% are needed; mean kept share 0.53. Exploratory, single seed, 10 conversations.
- What the compressor keeps does not track what is needed: needed AUC of `kept` is 0.470 [0.443, 0.490], slightly below chance.
- The probe reads it anyway. Best needed layer is 15: AUC 0.871 [0.853, 0.890]. Layer 0 (embeddings, mean-pooled) already gives 0.835; layers 11–19 are flat at about 0.87, and layer 28 is lower.
  1. Probe minus `kept`: +0.40 [+0.37, +0.44].
  2. Probe minus surface (0.748 [0.735, 0.764]): +0.12 [+0.11, +0.14]. The tf-idf words baseline is 0.756 [0.738, 0.774]. Adding surface features to the probe adds nothing (0.872).
  3. Among the 2928 turns kept below the median (761 needed), the probe has AUC 0.870, against 0.757 for surface and 0.747 for words.
- The probe's needed score is uncorrelated with `kept` (Spearman 0.008 among needed turns, −0.10 among the rest).
- Kept is readable, but less well: best layer 19, Spearman 0.49 [0.46, 0.51]; surface 0.28 [0.26, 0.30]; words 0.27.
- The own-token logit-lens readout does not track `kept`: Spearman between −0.14 and +0.04 at every layer.

Local copy: `~/jlens-local/compressor-probe-s0/` (report.json, oof.npz).

**Takeaways →**
- The compressor's residual stream carries a linear, cross-conversation signal of which turns a later question needs. That signal is clearly above length, position and bag-of-words, and its keep decisions ignore it entirely. This is the signal a trained compressor could use. A cheap next step is to keep turns by probe score at the same budget and measure QA F1 against E11.
- Most of the signal is already present in mean-pooled input embeddings (0.835), so it is largely lexical-semantic ("what kind of content is this turn"): concrete events, plans, dates and names. Middle layers add about +0.035. Do not describe it as deep reasoning about future questions.
- The label is LoCoMo's annotated evidence, and the questions were written from salient events. The probe may be learning "salient-event-ness" as judged by annotators, not need under an unknown future question. A held-out dataset with different question writers would test this.
- Caveats: best layer chosen on the same folds (small optimism; the curve is flat, so it hardly matters); one model, one seed.

## Result-entry template for future runs

**Hypothesis →**

**Setup and experiment →** Dataset/revision; split and source groups; compressor/prompt/budget; encoder/revision; score or verifier policy; selection criterion; seeds; exact commands and artifact hashes.

**Result →** Sample/group counts, point estimates and paired intervals, QA and evidence outcomes, calls/tokens/latency, failure breakdown, and missing data. State whether exploratory or locked test.

**Takeaways →** What the result supports, what it cannot support, decision to proceed/stop, and next hypothesis.
