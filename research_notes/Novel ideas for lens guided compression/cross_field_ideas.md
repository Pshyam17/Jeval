# Cross-field mechanisms for iterative memory compression in long-running LLM agents: novelty check (as of Dec 2026)

Verification level: arXiv abstract pages were fetched directly for 2609.29875, 2609.27286, 2607.08032, 2607.17621, 2609.16053, 2605.12978, and the DEV.to J-lens blog post. All other entries come from search-result snippets. Their titles and IDs are reliable, but the method details may be incomplete. Many 2026 items are unreviewed preprints.

## Q1: Which cross-field mechanisms have already been applied to LLM context/memory compression?

### Takeaway
The neuroscience framings have all been tried in LLM agent memory: sleep/offline consolidation, reconsolidation, surprise-driven encoding, and schemas. So have value-of-information memory management, the rate-distortion framing, telephone-game degradation, attractor dynamics of repeated rewriting, and delta updates with raw-log retention. Most of this appeared in 2025–2026. A claim of novelty therefore cannot rest on the mechanism alone. It has to rest on (a) the iterated text-compaction setting and (b) using compressor-internal signals (probe, J-lens) to drive the mechanism.

### Cited Findings

**Mechanism 1: Sleep / offline consolidation / replay. Verdict: DONE.**
- Sleep-time compute: models "think" offline about a context before queries arrive. Reports about 5x less test-time compute at equal accuracy. Efficacy correlates with how predictable the query is. — [Lin et al., "Sleep-time Compute: Beyond Inference Scaling at Test-time", arXiv 2504.13171, 2025](https://arxiv.org/html/2504.13171v1)
- Auto-Dreamer learns offline consolidation over a multi-session memory bank and raw trajectories. It notes that LightMem pairs an online writer with fixed-prompt periodic offline consolidation. — [Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents, arXiv 2605.20616, 2026](https://arxiv.org/pdf/2605.20616)
- SCM uses NREM/REM-style consolidation stages plus algorithmic forgetting for conversational agents. — [SCM: Sleep-Consolidated Memory with Algorithmic Forgetting for LLMs, arXiv 2604.20943, 2026](https://arxiv.org/pdf/2604.20943)
- Weight-level sleep: offline recurrence turns evicted context into fast weights. — ["Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference", arXiv 2605.26099, 2026](https://arxiv.org/pdf/2605.26099); see also the [Google Research sleep framework blog](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/)
- A Microsoft "Human-Inspired Memory Architecture for LLM Agents" includes sleep-phase consolidation, reconsolidation-on-retrieval and forgetting, with ablations on LongMemEval (snippet only). — [arXiv 2605.08538](https://arxiv.org/pdf/2605.08538)
- Remaining twist, not found: prioritized replay, where offline consolidation is ordered by a probe-estimated "future-need minus currently-kept" gap. This was not searched exhaustively. See Q2.

**Mechanism 2: Reconsolidation (retrieved memories become labile and are rewritten). Verdict: PARTIALLY DONE.**
- REALM reconsolidates memories in a heterogeneous cognitive graph "based on retrieval feedback". It reports 75.97% on LoCoMo (+7.17 over the best baseline) and 65.11% on LongMemEval. The abstract mentions no model-internal or prediction-error signal. — [Song et al., "Retrieval-Driven Memory Reconsolidation for Long-Term LLM Agents", arXiv 2609.16053, Sep 2026](https://arxiv.org/abs/2609.16053)
- Neuro-inspired memory repair for poisoned agents uses reconsolidation to restore weakened benign memories (snippet). — [arXiv 2610.13267, 2026](https://arxiv.org/pdf/2610.13267)
- How this differs from the project: these works do graph or store-level reorganization triggered by retrieval events. None found makes a memory "labile" on the basis of a compressor-internal mismatch signal. Example: the probe says a turn will be needed, but the J-lens shows the compressor's current summary state does not represent it. None found applies reconsolidation inside a single rolling text summary.

**Mechanism 3: Prediction-error / surprise-driven encoding. Verdict: PARTIALLY DONE.**
- EM-LLM segments the token stream into episodes at points of high model surprise, then refines the boundaries graph-theoretically. Surprise-based segmentation beats fixed intervals. This operates on the KV cache and retrieval, not on text summaries. — [Fountas et al., "Human-like Episodic Memory for Infinite Context LLMs", ICLR 2025, arXiv 2407.09450](https://arxiv.org/abs/2407.09450)
- Caution against naive surprise or salience: in MemSIF, about 42–44% of high-utility evidence was low-salience at write time. — [MemSIF, arXiv 2608.01742, 2026](https://arxiv.org/pdf/2608.01742)
- Titans (surprise-gated neural memory) did not appear in my searches. It is not verified here.

**Mechanism 4: Telephone-game / iterated-learning degradation; fixed points of repeated rewriting. Verdict: DONE (as diagnosis).**
- Iterative generation distorts information. Distortion accumulates with chain length. Restrictive prompts and low temperature mitigate it. — [Mohamed et al., "LLM as a Broken Telephone: Iterative Generation Distorts Information", ACL 2025, arXiv 2502.20258](https://aclanthology.org/2025.acl-long.371)
- In AI-AI summarization chains, text converges to a moderate, analytical default. Hedges, quotes and attributions get dropped, narrative anchors survive, and weaker arguments vanish. — [Ghafouri & Ferrara, "Lost Before Translation", arXiv 2602.17674, 2026](https://arxiv.org/html/2602.17674v1). This is directly relevant to the project's E13 finding that hedging does not change survival.
- Successive paraphrasing converges to 2-period attractor cycles that resist changes to hyperparameters, prompts and models. 2-periodicity is 0.65–0.87 for polishing, clarification, style transfer and back-translation. — [Wang et al., "Unveiling Attractor Cycles in LLMs: A Dynamical Systems View of Successive Paraphrasing", ACL 2025, arXiv 2502.15208](https://aclanthology.org/2025.acl-long.624)
- Agentic loops are classified as contractive, oscillatory or exploratory. Iterative paraphrasing is contractive, with measurable attractors. — ["Geometric Dynamics of Agentic Loops in LLMs", arXiv 2512.10350](https://arxiv.org/pdf/2512.10350)
- Repeated LLM consolidation makes memory utility rise and then fall, sometimes below no-memory. GPT-5.4 consolidating ground-truth ARC-AGI solutions fails on 54% of problems it had solved without memory. Keeping raw episodes ("episodic-only") stays competitive, and default-retain agents double the accuracy of forced-consolidation agents. — [Zhang et al. (Hao Peng group), "Useful Memories Become Faulty When Continuously Updated by LLMs", arXiv 2605.12978, 2026](https://arxiv.org/abs/2605.12978)
- "Context collapse" happens when an LLM fully rewrites accumulated context each step, along with "brevity bias". The fix is incremental, structured delta updates (grow-and-refine), giving +10.6% on agents and +8.6% on finance. — [Zhang et al., "Agentic Context Engineering (ACE)", ICLR 2026, arXiv 2510.04618](https://arxiv.org/abs/2510.04618)
- Iterated-learning theory: LLM self-evolution is Bayesian iterated learning with monotonic bias amplification (Ren et al. 2024, cited in snippet). LLMs restructure color-naming systems toward IB-efficiency under iterated in-context learning. — [arXiv 2509.08093](https://arxiv.org/html/2509.08093v3); [arXiv 2605.23054](https://arxiv.org/html/2605.23054v1)

**Mechanism 5: Rate–distortion / information bottleneck. Verdict: DONE (framing); successive refinement NOT FOUND.**
- Distortion-rate function for hard-prompt compression is computed as an LP via its dual. Existing methods sit far from the optimum. Query-aware compression is critical (Adaptive QuerySelect). — [Nagle, Girish, Bondaschi, Gastpar, Makkuva, Kim, "Fundamental Limits of Prompt Compression: A Rate-Distortion Framework for Black-Box Language Models", NeurIPS 2024, arXiv 2407.15504](https://arxiv.org/abs/2407.15504)
- One rate–distortion objective covers KV, prompt, recurrent state and agent memory compaction. It argues that error under repeated irreversible summarization grows super-linearly in the number of compaction events. It says the attention/recency keep signal "fails everywhere" by discarding what later queries need, that repeated compaction is rarely measured, and it proposes a benchmark. — [Colaco & Lahjouji, "What to Keep, What to Forget: A Rate–Distortion View of Memory Compaction in LLMs and Agents", arXiv 2607.08032, Jul 2026](https://arxiv.org/abs/2607.08032)
- QUITO-X frames context compression with the information bottleneck, using token-wise mutual information with cross-attention as a proxy. — [arXiv 2408.10497](https://arxiv.org/html/2408.10497v3)
- Chained-summarization drift dataset (TransTrace, 700 chains): mutual information with the source can only decrease. — [IJCNLP-AACL 2025 long.146](https://preview.aclanthology.org/ingest-ijcnlp-aacl/2025.ijcnlp-long.146.pdf)

**Mechanism 6: Value of information / decision-theoretic retention. Verdict: DONE (behavioral level).**
- DAM: memory management as sequential decision-making with value functions and uncertainty per write or delete. — ["Beyond Heuristics: A Decision-Theoretic Framework for Agent Memory Management", arXiv 2512.21567](https://arxiv.org/html/2512.21567v1)
- Incremental value of memory is defined as the drop in decision risk, separating "potential" from "retained" value. — ["The Value of Memory in Language Agents", arXiv 2610.31303](https://arxiv.org/pdf/2610.31303)
- Counterfactual utility: in 86.9% of ALFWorld cases, removing a memory produces no behavioral change, so utility is sparse. — [MemCredit, arXiv 2611.15600](https://arxiv.org/pdf/2611.15600)
- Also: [A-MAC admission control, arXiv 2603.04549](https://huggingface.co/papers/2603.04549.md); [MemLens, Shapley valuation, arXiv 2607.25992](https://arxiv.org/pdf/2607.25992).

**Mechanism 7: WAL / deltas / provenance (database ideas). Verdict: PARTIALLY DONE.**
- ACE delta updates (above) are the "checkpoint + deltas" pattern. "Useful Memories Become Faulty" argues for raw episodes as first-class evidence and for gated consolidation. That paper does not propose provenance pointers or an append-only log as such (per the abstract).
- PaMER restores historical evidence through retrieval alongside compression (below).
- Not found: per-fact provenance pointers in the summary (fact → source-turn ID), with rehydration triggered from the raw log when a probe says a needed fact is missing from the compressor's representation.

**Mechanism 8: Continual-learning regularizers (EWC/Fisher) applied to context. Verdict: NO PRIOR WORK FOUND.**
- Searches run: "Fisher information token importance context compression elastic weight consolidation context"; "Fisher information token pruning LLM prompt Fisher saliency context selection"; "gradient attribution guided summarization memory compaction 'which tokens' downstream answer sensitivity agent" (extended).
- Nearest work: FrugalPrompt does one-shot token pruning with attribution (GlobEnc/DecompX) — [arXiv 2510.16439](https://arxiv.org/pdf/2510.16439). SDTP prunes tokens using gradient saliency — [arXiv 2504.04514](https://arxiv.org/html/2504.04514v2). RECAP trains agents with compaction, using token-level policy-gradient weights on summary tokens — [arXiv 2611.31258](https://arxiv.org/html/2611.31258). Fisher is used for head/FFN pruning (Kwon et al. 2022, via [BOSCH arXiv 2604.05942](https://arxiv.org/pdf/2604.05942)), not for context.

**Model-internal signals for memory decisions (the project's core). Verdict: PARTIALLY DONE, and close to the project. Flag this.**
- Wang et al.: a linear probe on the frozen agent's pre-action hidden state predicts when to compress (AUROC 0.831) and when to recall removed evidence (0.765). It beats context length (0.751) and turn count (0.552). PaMER then uses these signals for "state-guided compression" plus evidence retrieval, on WorkBuddyBench. — ["Memory Control Signals Emerge Before Action in Long Horizon Agents", arXiv 2609.27286, Sep 2026](https://arxiv.org/abs/2609.27286)
- The same group's ICLR method ranks reasoning blocks for deletion using "frozen proxy entropy". Probing and activation patching appear only as analysis. — ["When Can Agents Forget Their Reasoning? ICLR for Long-Horizon Agent Context Compression", arXiv 2609.29875, Sep 2026](https://arxiv.org/abs/2609.29875). Note: a search snippet attributed a 0.844 AUROC "future necessity" probe to this paper. The abstract page did not confirm it, so treat that number as unverified.
- AGMR: retrieval-head attention over memory segments forms a "context utilization matrix" that drives segment-level memory edits (correct, enhance or simplify), each verified by re-execution. — [Hong, Qiu, Wang, Yao, "Mechanistic Attention Guidance for Agent Memory Refinement", arXiv 2607.17621, Jul 2026](https://arxiv.org/abs/2607.17621)
- Jacobian-lens KV eviction (blog, not peer-reviewed): J-space "workspace" scoring of KV blocks on Qwen2.5-7B, Qwen3-8B and Qwen3-4B. Fact-AUC is 0.89/0.87/0.94 vs. SnapKV 0.62/0.56/0.54. A planted fact survives a 25% budget in 35–36/36 cases vs. 13–25/36. No iterated compaction. — [Shrestha, "J-space in practice: using Anthropic's Jacobian lens to decide what an LLM can forget", DEV Community, 2026](https://dev.to/anyesh/j-space-in-practice-using-anthropics-jacobian-lens-to-decide-what-an-llm-can-forget-14h1)
- J-lens source paper: ["Verbalizable Representations Form a Global Workspace in Language Models", arXiv 2607.15495](https://arxiv.org/pdf/2607.15495)
- "Plans Fade Fast": a linear model on layer-32 hidden states predicts later behavior on ALFWorld (R² 0.847 vs. 0.575 baseline), per snippet. — [arXiv 2606.22953](https://arxiv.org/html/2606.22953)

### Inferences
- The project's E14 result (probe AUC 0.87 for "needed later" while the compressor's own keeping is at chance) has close neighbors. The defensible differences: (i) the probe reads the compressor or summarizer's residual stream over individual source turns, not the acting agent's pre-action state (2609.27286); (ii) the target is per-turn future need for a later question in iterated text compaction (LoCoMo), not "when to compress"; (iii) J-lens use for rolling text summaries, as opposed to KV eviction (the blog). Cite 2609.27286, 2607.17621 and the J-lens blog explicitly as nearest prior work.
- E13 (rule-like wording raises survival) fits the attractor and "Lost Before Translation" literatures, where attributions and hedges are dropped and anchors survive. Neither frames wording as a deliberate channel code for survival across compactions.

### Gaps
- Full texts of 2609.27286, 2609.16053, 2605.08538 and 2607.08032 were not read. They may include internal-signal reconsolidation or repeated-compaction experiments that the abstracts do not mention.
- Titans, MemGPT/Letta, Generative Agents reflection, RAPTOR-style hierarchical summaries and A-MEM were not re-verified in this pass. They are well-known prior work on consolidation and hierarchy, but I cite none of them as a source here.
- The claim about Anthropic's Managed Agents "Dreams" feature appeared only in a secondary survey ([arXiv 2606.24937](https://arxiv.org/pdf/2606.24937)). Unverified.

## Q2: Which remain unexplored, especially combined with model-internal signals? (concrete ideas plus novelty verdicts)

### Takeaway
Five concrete ideas had no direct prior work in these searches: (A) channel coding for facts against an iterated lossy compressor; (B) "attractor-basin encoding"; (C) Fisher/EWC-anchored compaction; (D) successive-refinement summaries; (E) internal-mismatch-triggered reconsolidation. The searches were limited, so "no prior work found" here means "not found in the listed queries", not "proven absent".

### Cited Findings
Each idea lists its closest prior work. Citations are as in Q1.

**A. Channel-coded memory (from coding theory and telephone-game studies).**
- The idea: treat each compaction as a noisy channel. Encode needed facts with deliberate redundancy across different surface forms (rule form, episodic form, entity-keyed index line), so that losing one copy is recoverable. Add "parity" lines, i.e. invariants or checksums the next round must re-derive and verify. Use the probe or J-lens to measure per-copy "erasure" rates and allocate redundancy where the channel is lossiest.
- Closest prior: Broken Telephone (2502.20258) and Lost Before Translation (2602.17674) measure degradation. Their mitigation is restrictive prompts or low temperature, not coding. 2607.08032 calls for reversible schemes (raw archives). Redundancy-and-memorization work ([arXiv 2506.12321](https://arxiv.org/html/2506.12321v2)) concerns training-data memorization, not context.
- Verdict: NO PRIOR WORK FOUND. Searches: "error-correcting redundant encoding LLM memory repeated summarization robustness successive refinement"; "LLM iterative summarization telephone game degradation transmission chain".

**B. Attractor-basin encoding (from dynamical systems; ties to E13).**
- The idea: identify the compressor's fixed points or attractors (2502.15208 shows repeated rewriting converges to 2-cycles). Rewrite needed facts into forms that already lie in the attractor, i.e. forms that compress(compress(x)) leaves intact. Rule-like wording may be one such basin. Test idempotence per fact, and use J-lens stability of the fact's representation across rounds as a Lyapunov-like retention score.
- Closest prior: attractor cycles (2502.15208) and agentic-loop geometry (2512.10350) characterize the dynamics and propose disrupting cycles for diversity. They do not exploit attractors for retention. Schema/JSON-structured incremental summarization improves results by 40% and 14% on two benchmarks ([arXiv 2407.15021](https://arxiv.org/html/2407.15021v1)), which is related but not framed as fixed-point design.
- Verdict: PARTIALLY DONE. The dynamics are known; using them as an encoding design criterion was not found. Searches: "attractor cycles iterative paraphrasing LLM fixed point".

**C. EWC on context (from continual learning).**
- The idea: compute per-span sensitivity of probe-predicted future answers, e.g. empirical Fisher with respect to span embeddings, or J-lens/attribution mass. Constrain the compressor with a penalty or decoding constraint that forbids altering high-Fisher spans (verbatim carry-over) while freely compressing low-Fisher spans. Accumulate the importances across rounds, as online EWC does.
- Closest prior: FrugalPrompt (2510.16439) and SDTP (2504.04514) do one-shot saliency pruning. RECAP (2611.31258) uses token-level weights for training compaction. ACE (2510.04618) preserves context through deltas, not importance weighting.
- Verdict: NO PRIOR WORK FOUND (searches listed under Mechanism 8).

**D. Successive-refinement summaries (from multi-resolution coding).**
- The idea: write memory as an ordered base layer plus enhancement layers. The base alone is rate–distortion optimal for the probe-predicted question distribution, and each further layer refines it. Truncation at the next compaction then drops the least valuable layer instead of degrading everything. The layer order comes from probe "needed" scores.
- Closest prior: the rate–distortion framings (2407.15504, 2607.08032) do not mention successive refinement (2607.08032 abstract checked). Hierarchical summarization exists in the field but was not checked in this pass.
- Verdict: NO PRIOR WORK FOUND for "successive refinement" in LLM memory. Searches: "rate-distortion prompt compression fundamental limits black-box language models"; "error-correcting redundant encoding ... successive refinement". This is a weak verdict, because hierarchical or RAPTOR-like work was not searched.

**E. Internal-mismatch reconsolidation (from neuroscience reconsolidation and prediction error).**
- The idea: at each compaction, mark a stored fact "labile" when the external probe says it will be needed (high P(needed)) but the compressor's J-lens or residual readout of the current summary shows weak representation. This is a prediction-error-like mismatch. Only labile facts are rewritten or re-expanded from the raw log; everything else is frozen. This combines reconsolidation, prediction-error encoding, and WAL provenance.
- Closest prior: REALM (2609.16053) does reconsolidation driven by retrieval feedback, with no internal signal in the abstract. PaMER (2609.27286) does probe-driven compress/recall timing. AGMR (2607.17621) does attention-utilization-driven memory edits verified by re-execution. "Useful Memories Become Faulty" (2605.12978) argues for gated consolidation with raw episodes.
- Verdict: PARTIALLY DONE. Each ingredient exists separately; the combination of a compressor-internal mismatch trigger with selective rewrite in iterated text compaction was not found. Searches: "memory reconsolidation LLM agent arXiv"; "linear probe hidden states predict future relevance context compression memory agent" (extended); "logit lens OR Jacobian lens OR tuned lens summarization memory compression agent keep".

**F. Probe-prioritized replay during sleep-time consolidation.**
- The idea: during idle time, replay raw turns in order of the probe's "needed but not kept" gap, by analogy to prioritized hippocampal replay.
- Closest prior: sleep-time compute (2504.13171), Auto-Dreamer (2605.20616), SCM (2604.20943).
- Verdict: PARTIALLY DONE. Offline consolidation is done; prioritizing replay by an internal probe was not found in the searches listed.

### Inferences
- Ideas A and C are the strongest novelty candidates and are cheap to test on the existing LoCoMo pipeline. A: duplicate needed facts in rule and episodic forms, then measure survival over k rounds. C: freeze the top-Fisher spans.
- Idea B gives a mechanistic explanation for E13 (rule wording sits in an attractor basin). This would strengthen the paper even if B is only partially novel.
- Any write-up must cite 2609.27286 (probe-driven compression), 2607.17621 (internal-attention memory refinement) and the J-lens KV blog. Otherwise "internal signals for memory" will read as overclaimed.

### Gaps
- No exhaustive search of OpenReview or ACL Anthology venues. Semantic Scholar was not queried directly. Preprints from Oct–Dec 2026 may be under-indexed.
- Whether 2609.27286's PaMER probes per-turn content (as opposed to per-step state) needs a full-text check. If it does per-turn probing, overlap with E14 rises.
- Hierarchical or RAPTOR-style summaries were not checked against idea D. Titans was not checked against surprise-gated encoding.
