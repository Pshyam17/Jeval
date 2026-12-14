# References: novelty check for lens guided compression

This list collects every work consulted in two rounds of December 2026 literature checks.

1. **Round 1: interpretability-guided iterative memory compression.** That covers a per-turn probe on the compressor's residual stream, Jacobian-lens (J-lens) reading of compacted memory, attribution-labelled keep decisions, and related ideas. It was compiled from the six notes files in `research_notes/Novel ideas for lens guided compression/` and from the final report `reports/Novel ideas for lens guided compression.md`.
2. **Round 2: thought/word swaps, overseer training through activations, and modified Jacobian-lens mathematics (Dec 2026).** That covers text word swaps vs matched J-space concept swaps, activation-level teaching and steering distillation, adversarial and safety uses of swaps (latent adversarial training, compaction poisoning, monitors), and mathematical variants of the J-lens. It was compiled from the four notes files in `research_notes/Thought swap training experiments/`.

No new web research was done for this list. Each entry carries the IDs, authors and venues exactly as the notes give them. Where the notes give no authors or venue, none are added here. Works cited in both rounds have one entry, with a **Round 2** note added; groups (i)–(l) hold works first cited in round 2.

Source-file abbreviations. Round 1: **CP** = closest_priors_fulltext.md, **TC** = text_compaction.md, **KV** = kv_latent_memory.md, **AI** = attribution_influence.md, **LI** = lenses_interpretability.md, **CF** = cross_field_ideas.md, **R** = the final report. Round 2: **OT** = overseer_training.md, **SW** = swaps_text_vs_latent.md, **AR** = adversarial_and_risks.md, **LM** = lens_math_variants.md.

**Read-level legend.** Each entry gets the deepest level that any file reports for it.

| Tag | Meaning |
|---|---|
| [full text] | The whole work was read (for arXiv HTML, through a summarizing fetch tool, so quotes were not checked character by character). |
| [partial full text] | Part of the body was read, beyond the abstract (the extent is given in the note). |
| [abstract] | The abstract page, conference listing or method summary was fetched in this check. |
| [abstract or snippet] | A note says "abstract or snippet level" without saying which. Treat it as snippet for safety. |
| [snippet] | Only a search-engine result or aggregator summary was seen. Method details may be incomplete. |
| [from memory, not re-fetched] | A well-known work cited from background knowledge with its standard ID. It was not fetched in this session. |
| [blocked/unreachable] | A fetch was attempted but failed (captcha or paywall), or the work could not be located. |
| [named only] | A work mentioned only through another source, with no ID and no read of its own. It is listed so it can be traced. |

Round 2 notes use their own tags, mapped as follows: [FT], "full" and "full/HTML, partial" → [partial full text] (each round 2 full read covered only some sections or characters); [ABS] and "abstract" → [abstract]; "abstract + snippet" → [abstract]; "abstract/snippet" or "snippet/abstract" → [abstract or snippet]; [SNIP], "snippet" and "snippet + memory" → [snippet]; "title only" → [snippet] with "(title only)"; [MEM], "memory" and "recalled" → [from memory, not re-fetched].

Conflicts between files are marked **⚠ CONFLICT**.

---

## 2. Checked

### (a) Closest priors to the project's claims

- **Mingxuan Wang, Guorun Yao, Fei Luo, Yinglong Guo, Chao Ning, Bo Wang, Hongyue Chen, Yanbiao Ma, Jungong Han. "Memory Control Signals Emerge Before Action in Long Horizon Agents" (PaMER).** arXiv:2609.27286, submitted 23 Sep 2026. [abs](https://arxiv.org/abs/2609.27286) · [HTML v1](https://arxiv.org/html/2609.27286v1) · [alphaXiv](https://www.alphaxiv.org/abs/2609.27286). **[full text]** (CP; appendix included). A linear probe on a frozen Qwen3.5-9B reads one vector per agent step (compression AUROC 0.831, recall 0.765). It is used to decide *when* to compress, never per turn, never as a reward, and never compared with what is kept. Verdict: makes "hidden states predict memory need" **done as a finding**. It is the closest prior to E14 and must be cited. (TC, KV, CF, CP, R)
- **Mingxuan Wang, Fei Luo, Bo Wang, Guorun Yao, Yinglong Guo, Chao Ning, Hongyue Chen, Yanbiao Ma, Jungong Han. "When Can Agents Forget Their Reasoning? ICLR for Long-Horizon Agent Context Compression."** arXiv:2609.29875, submitted 24 Sep 2026. [abs](https://arxiv.org/abs/2609.29875) · [HTML v1](https://arxiv.org/html/2609.29875v1). **[partial full text]** (CP; 0–100k of 108k characters, last ~8k of the appendix unread). Training-free ranking of reasoning blocks by frozen-proxy entropy. The probe (AUROC 0.844) and the activation patching are analysis only. Verdict: same as PaMER, "done as a finding". Note: CF flagged the 0.844 as unverified from the abstract. CP confirmed it in the full text. (TC, KV, CF, CP, R)
- **Anish Shrestha (GitHub: Anyesh). EVOKE: reversible KV-cache eviction with a J-lens-distilled ridge probe.** Code: [github.com/Anyesh/EVOKE](https://github.com/Anyesh/EVOKE) ([releases](https://github.com/Anyesh/EVOKE/releases)). Companion repo: [github.com/Anyesh/j-space](https://github.com/Anyesh/j-space). Blog: "J-space in practice: using Anthropic's Jacobian lens to decide what an LLM can forget", DEV Community, 2026 (no exact date), [dev.to](https://dev.to/anyesh/j-space-in-practice-using-anthropics-jacobian-lens-to-decide-what-an-llm-can-forget-14h1). **[partial full text]** (CP: both READMEs and the DEV post read in full; source code not read). Fact-AUC 0.891 vs 0.622 for SnapKV (Qwen2.5-7B). Self-reported, not peer-reviewed. Verdict: makes "J-lens decides what to forget" (KV eviction) **done, informally**. (KV, CF, CP, R)
- **Fangyuan Xu, Weijia Shi, Eunsol Choi. "RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation."** arXiv:2310.04408. CP gives the year as 2023; TC and AI give the venue as ICLR 2024. [abs](https://arxiv.org/abs/2310.04408) · [PDF](https://arxiv.org/pdf/2310.04408). **[partial full text]** (CP: §2–4 and Appendix Figs 6–7 read from the PDF, quotes checked). Extractive keep labels are the end-LM log-likelihood (or exact match) with each sentence prepended. Compression is one-shot RAG with no internal states. Verdict: **prior art for "causal labels as a distillation target"**. It is the black-box baseline an internal signal must beat. (TC, AI, CP, R)
- **Kwak, Joo, Hwang, Byun, Moon. "KVgrad: Query-Agnostic KV Cache Eviction via Gradient-based Global Importance Scoring."** ICML 2026, AdaptFM workshop poster. [ICML listing](https://icml.cc/virtual/2026/75195) · [OpenReview cg1wTCJjjk](https://openreview.net/forum?id=cg1wTCJjjk). **[abstract]** from the ICML listing. The OpenReview page was **[blocked/unreachable]** (captcha). Uses Taylor plus chain-rule downstream-gradient sensitivity per KV entry. Verdict: with EVOKE, makes Jacobian-weighted KV eviction **largely done**. (KV, R)
- **Cohen-Wang, Chuang, Madry. "AT2: Learning to Attribute with Attention."** arXiv:2504.13752, Apr 2025. [abs](https://arxiv.org/abs/2504.13752) · [PDF](https://arxiv.org/pdf/2504.13752). **[abstract]**. Learns to combine attention heads using ablation targets, then prunes QA context. Verdict: the closest prior for "ablation labels supervise a cheap internal predictor that prunes". Idea 1 is **partially done**. (AI, R)
- **Dixit, Bastos, Zhang, Bansal, Rajmohan. FOCUS: decision-preserving compression for agent histories.** arXiv:2609.37590, Sep 2026. [abs](https://arxiv.org/abs/2609.37590) · [HTML](https://arxiv.org/html/2609.37590). **[abstract]** (method details taken from the HTML summary; R asks for a full read). It defines counterfactual utility as the ideal keep score but does not compute it, approximating it with draft-plan citation counts. Verdict: the closest agent-side prior for attribution-labelled keeping and for attribution through the chain. (AI, R)
- **Zerhoudi, Mitrovic, Granitzer. "The Compaction Cliff."** CIKM 2026. arXiv:2608.22752. [abs](https://arxiv.org/abs/2608.22752) · [PDF](https://arxiv.org/pdf/2608.22752). **[abstract or snippet]** (the regex constraint-recall numbers came from a snippet of the PDF). With Claude Code `/compact`, safety-rule retention falls from 53% after 1 round to 10% after 5; TypeCompact keeps 96%. Verdict: behavioral decay over rounds is **done at the text level**; the latent half-life idea is still open. **Round 2** (AR, snippet via secondary blogs only, primary not fetched: [danielvaughan blog](https://codex.danielvaughan.com/2026/08/31/compaction-cliff-context-compaction-safety-rules-agents-md-knowledge-triage/) · [mem0 blog](https://mem0.ai/blog/testing-memory-placement-against-compaction-cliff)): Sonnet 4.6 across 20 agent configurations; proposes a text-level "SafetyMargin" classifier (recall 0.93), the baseline a workspace rule monitor must beat. Its rule decay contrasts with flat injected-claim survival in Compaction Laundering (see (k)), in an uncontrolled comparison. (TC, AR, R)
- **Jumle. "What Survives When Activation Steering Is Used as Memory."** arXiv:2610.14958, Oct 2026. [abs](https://arxiv.org/abs/2610.14958). **[abstract]** (KV: V). Facts stored as late-layer shifts reach at most 15% clean use. Verdict: steering-vector fact memory is **done, with a negative result**. Mid-layer rule memory is untested. (TC, KV, R)
- **Mehta & Datta. "Plans Don't Persist" / "Plans Fade Fast: Why Context Management Is Load-Bearing for LLM Agents."** arXiv:2606.22953, Jun 2026. [abs](https://arxiv.org/abs/2606.22953) · [HTML](https://arxiv.org/html/2606.22953) · [HF](https://huggingface.co/papers/2606.22953). **[abstract or snippet]**. A layer-32 probe gives R² 0.847, but probe-gated reminders recover almost nothing (24.7% vs 22.0%). Verdict: a risk for probe-driven control, and it partially anticipates the latent invariant check. **⚠ CONFLICT (title):** TC gives both titles in one entry; CF and R use "Plans Fade Fast" and "Plans Don't Persist" respectively. Confirm the canonical title. (TC, CF, R)
- **Yao et al. "Evaluating Context Compaction on the Questions That Come Later."** arXiv:2610.27301, Oct 2026. [abs](https://arxiv.org/abs/2610.27301). **[abstract]**. On later questions, no question-conditioned selection method reliably beats random deletion. Verdict: motivation for future-question-aware targets; E14's 0.47 is the same failure seen from inside. (AI, R)
- **Hong, Qiu, Wang, Yao. "Mechanistic Attention Guidance for Agent Memory Refinement" (AGMR).** arXiv:2607.17621, Jul 2026. [abs](https://arxiv.org/abs/2607.17621). **[abstract]**. A retrieval-head "context utilization matrix" drives segment-level memory edits, each verified by re-execution. Verdict: internal signals for memory are **partially done**. Must be cited. (CF, R)

### (b) Prompt/context compression and agent memory/compaction

*Classic prompt compression and soft compression*
- **Jiang et al. LLMLingua.** EMNLP 2023. [arXiv 2310.05736](https://arxiv.org/abs/2310.05736). **[from memory, not re-fetched]**. Small-LM perplexity pruning. A non-interpretability baseline. (TC, LI)
- **Jiang et al. LongLLMLingua.** ACL 2024. [arXiv 2310.06839](https://arxiv.org/abs/2310.06839). **[from memory, not re-fetched]**. Question-aware perplexity. Baseline. (TC, LI)
- **Pan et al. LLMLingua-2.** ACL Findings 2024. [arXiv 2403.12968](https://arxiv.org/abs/2403.12968). **[from memory, not re-fetched]**. A token classifier distilled from GPT-4 labels. Baseline. (TC, LI)
- **Li et al. Selective Context.** EMNLP 2023. [arXiv 2310.06201](https://arxiv.org/abs/2310.06201). **[from memory, not re-fetched]**. Self-information pruning. Baseline for lens keep/drop (idea 2 in LI). (TC, LI)
- **Mu et al. Gist tokens.** NeurIPS 2023. [arXiv 2304.08467](https://arxiv.org/abs/2304.08467). **[from memory, not re-fetched]**. Soft compression, not text memory. **Round 2** (LM): cited as a continuous bottleneck, not text, in contrast to a lens through a generated-text compaction channel. (TC, KV, LM)
- **Ge et al. ICAE.** ICLR 2024. [arXiv 2307.06945](https://arxiv.org/abs/2307.06945). **[from memory, not re-fetched]**. Soft compression. LI did not check whether it uses intermediate-layer losses. **Round 2** (LM): same use as gist tokens. (TC, KV, LI, LM)
- **Chevalier et al. AutoCompressors.** EMNLP 2023. [arXiv 2305.14788](https://arxiv.org/abs/2305.14788). **[from memory, not re-fetched]**. Soft compression. **Round 2** (LM): same use as gist tokens; LM's phrase is "Hofmann/Chevalier-type soft-context compressors". (TC, LM)
- **Li et al. 500xCompressor.** 2024. [arXiv 2408.03094](https://arxiv.org/abs/2408.03094). **[from memory, not re-fetched]**. Soft compression trained on reconstruction and LM loss. (TC, LI)
- **Cheng et al. xRAG.** NeurIPS 2024. [arXiv 2405.13792](https://arxiv.org/abs/2405.13792). **[from memory, not re-fetched]**. Soft compression. (TC)
- **PCC (pretraining context compressor).** ACL 2025. No ID. **[blocked/unreachable]** (TC could not locate it). (TC)

*Agent memory systems (text level)*
- **Packer et al. MemGPT.** 2023. [arXiv 2310.08560](https://arxiv.org/abs/2310.08560). **[from memory, not re-fetched]**. Keep decisions come from LLM prompting. CF lists MemGPT/Letta as not re-verified. (TC, CF)
- **Zhong et al. MemoryBank.** AAAI 2024. [arXiv 2305.10250](https://arxiv.org/abs/2305.10250). **[from memory, not re-fetched]**. (TC)
- **Lee et al. ReadAgent.** ICML 2024. [arXiv 2402.09727](https://arxiv.org/abs/2402.09727). **[from memory, not re-fetched]**. (TC)
- **Wang et al. Recursive summarization for long dialogue.** 2023. [arXiv 2308.15022](https://arxiv.org/abs/2308.15022). **[from memory, not re-fetched]**. Text-level recursive summarization. (TC)
- **Xu et al. A-MEM.** 2025. [arXiv 2502.12110](https://arxiv.org/abs/2502.12110). **[from memory, not re-fetched]**. (TC, CF)
- **Chhikara et al. Mem0.** 2025. [arXiv 2504.19413](https://arxiv.org/abs/2504.19413). **[from memory, not re-fetched]**. (TC)
- **Mem0 practitioner guide: proactive memory ("gap" questions).** [mem0.ai](https://mem0.ai/library/agent-memory/proactive-memory). **[abstract or snippet]**. Not peer-reviewed. A neighbor for self-generated future questions (idea 3 in AI). (AI)
- **Anthropic. "Components of agent memory" (memory as "a bet about the future"; "dreaming").** [anthropic.com](https://www.anthropic.com/research/components-of-agent-memory). **[abstract or snippet]**. (AI)
- **Lu, Wu, Jia, Luo, Zhang. MemDream.** arXiv:2609.34545, Sep 2026. [abs](https://arxiv.org/abs/2609.34545). **[abstract]**. Offline dream cycles probe and repair a memory graph, with GRPO. No causal scoring. Verdict: idea 3 (expected effect over generated questions) is **partial**. (AI, R)
- **SelfMem.** arXiv:2607.03726. [HTML](https://arxiv.org/html/2607.03726v1). **[snippet]**. The agent creates memory probes for plausible future questions. (AI)
- **"An Information Theoretic Perspective on Agentic System Design."** arXiv:2512.21720. [PDF](https://arxiv.org/pdf/2512.21720). **[abstract or snippet]**. A summarization prompt to keep details needed for likely questions. (AI)
- **"Prospective Memory for Proactive LLM Agents."** arXiv:2611.05731. [PDF](https://arxiv.org/pdf/2611.05731). **[snippet]**. (AI)
- **"Caching for the Future: Scrub Jay Episodic Memory."** arXiv:2608.04746. [PDF](https://arxiv.org/pdf/2608.04746). **[snippet]**. Annotates experiences with anticipated use at storage time. (AI)
- **SSGM governed-memory framework.** arXiv:2603.11768. [PDF](https://arxiv.org/pdf/2603.11768). **[abstract or snippet]**. Drift in evolving memory. (TC)
- **"When Stale Constraints Go Unchecked: Budgeted Verification Failures in Inherited Agent Memory."** arXiv:2608.25553. [PDF](https://arxiv.org/pdf/2608.25553). **[abstract or snippet]**. Text-level constraint preservation. (TC)
- **Knowledge Objects paper** (title not given). arXiv:2603.17781. [PDF](https://arxiv.org/pdf/2603.17781). **[snippet]** (not fetched). Over half of project constraints are gone after 3 rounds of compaction. Verdict: concept half-life is **partially done** at the text level. (TC)

*Agent compaction and internal-signal compression (2025–26)*
- **EHPC: evaluator-head prompt compression.** arXiv:2501.12959. [PDF](https://arxiv.org/pdf/2501.12959). **[abstract or snippet]**. Training-free attention-head token selection. No need-probe. (TC)
- **PIS.** arXiv:2504.16574. [PDF](https://arxiv.org/pdf/2504.16574). **[abstract or snippet]**. Attention saliency plus an RL network. An RL-trained compressor, but the signal is attention. (TC)
- **PromptDistill.** arXiv:2503.23274. [PDF](https://arxiv.org/pdf/2503.23274). **[abstract or snippet]**. Mid-layer query-to-key attention selects hidden states to keep. (TC)
- **Ardoin et al. "Prompt Compression via Activation Aggregation."** 2026. arXiv:2607.08399. [PDF](https://arxiv.org/pdf/2607.08399). **[abstract or snippet]**. (TC)
- **"Fix the Structural Bottleneck" (2026) / ComprExIT.** arXiv:2602.03784. [HTML](https://arxiv.org/html/2602.03784) · [PDF](https://arxiv.org/pdf/2602.03784). TC: **[abstract or snippet]**; LI: **[snippet]**. **⚠ CONFLICT (title/description):** TC titles it "Fix the Structural Bottleneck" and describes a one-layer hidden-state readout (mean pooling plus MLP) trained with supervised decoder F1. LI titles it "ComprExIT" and describes context compression that transmits information through layerwise frozen hidden states ("architectural"). LI also uses the same link as the source for its summary of Wingate et al. 2022. Confirm the title and that both descriptions refer to one paper. (TC, LI)
- **SeDeM.** arXiv:2608.00311. [PDF](https://arxiv.org/pdf/2608.00311). **[abstract or snippet]**. Hidden-state memory slots per chunk. A neighbor for lens-decoded memory. (TC)
- **Min et al. PAIR, "Adapting Context Compression … with Counterfactual Continuations."** arXiv:2609.36526. [abs](https://arxiv.org/abs/2609.36526). **[abstract or snippet]** (full text not read). Revises the compression prompt from behavioral counterfactuals. No hidden states. (TC)
- **REMORY: soft "residual memory" tokens after compaction for a frozen agent.** TC: arXiv:2610.11287 ([PDF](https://arxiv.org/pdf/2610.11287)), **[abstract or snippet]**. KV: only a paywalled Substack post (Oct 2026), [learnagentic.substack.com](https://learnagentic.substack.com/p/your-agents-compaction-summary-keeps), **[snippet]**, and KV says "I did not find the paper ID". **⚠ CONFLICT (ID):** TC gives an arXiv ID that KV could not find. Verify that 2610.11287 is REMORY. A neighbor for hybrid memory and lens-decoded memory. (TC, KV)
- **VISTA, "LLM Agents Are Latent Context Managers … State Proprioception."** arXiv:2606.30005. [HTML](https://arxiv.org/html/2606.30005). **[abstract or snippet]**. (TC)
- **Nguyen, Cho, Chen, Dettmers. CliffCompaction.** arXiv:2609.26779. [abs](https://arxiv.org/abs/2609.26779). **[abstract or snippet]**. Truncate/drop only and never compact a compaction. API-proxy level. (TC)
- **SWE-Pruner Pro.** arXiv:2607.18213. [alphaXiv](https://www.alphaxiv.org/abs/2607.18213). **[snippet]**. A coding agent prunes its own context using its last-layer states. A neighbor for gap repair (idea A in KV). (KV)
- **Graph-aware PPO prompt compression with a task-correctness reward.** Research Square rs-10458568. [PDF](https://assets-eu.researchsquare.com/files/rs-10458568/v1_covered_3710438d-6ac0-4c59-9f1a-715f180d39a2.pdf?c=1785827175). **[abstract or snippet]**. An RL compressor without internals. (TC)
- **SONIC.** arXiv:2601.21927. [PDF](https://arxiv.org/pdf/2601.21927). **[snippet]**. A KV compressor matching compressed-vs-full hidden states by cosine loss, typically at the final layer. Verdict: makes the workspace-preserving objective **partial**. (LI, R)
- **SDTP: Saliency-driven Dynamic Token Pruning.** arXiv:2504.04514 (2025). [abs](https://arxiv.org/abs/2504.04514) · [HTML v2](https://arxiv.org/html/2504.04514v2). **[snippet]**. A hidden-state saliency module, the closest interpretability-inspired keep/drop method. Nearest prior for EWC on context. (LI, CF)
- **Singh & Hakkani-Tür. "Do LLMs Encode Functional Importance of Reasoning Tokens?"** arXiv:2601.03066, Jan 2026. [abs](https://arxiv.org/abs/2601.03066). **[abstract]**. Greedy CoT pruning predicted by attention. No lens or probe. (LI)
- **FrugalPrompt.** arXiv:2510.16439. [PDF](https://arxiv.org/pdf/2510.16439). **[snippet]**. One-shot attribution token pruning (GlobEnc/DecompX). Nearest prior for EWC on context. (CF)
- **RECAP.** arXiv:2611.31258. [HTML](https://arxiv.org/html/2611.31258). **[snippet]**. Trains agents with compaction using token-level policy-gradient weights. (CF)
- **LatentPress.** arXiv:2609.01507. [PDF](https://arxiv.org/pdf/2609.01507). **[snippet]**. Hybrid text and latent memory. (KV)
- **Latent compression of tool observations for agents.** arXiv:2611.06500. [HTML](https://arxiv.org/html/2611.06500v1). **[snippet]**. (KV)
- **"End-to-End Context Compression at Scale."** arXiv:2606.09659. [PDF](https://arxiv.org/pdf/2606.09659). **[snippet]**. Latent segments that can be expanded back to text. (KV)

### (c) KV-cache compression and latent/steering memory

*Attention-score eviction baselines*
- **Zhang et al. H2O.** NeurIPS 2023. [arXiv 2306.14048](https://arxiv.org/abs/2306.14048). **[from memory, not re-fetched]**. (KV)
- **Xiao et al. StreamingLLM.** ICLR 2024. [arXiv 2309.17453](https://arxiv.org/abs/2309.17453). **[from memory, not re-fetched]**. (KV)
- **Liu et al. Scissorhands.** NeurIPS 2023. [arXiv 2305.17118](https://arxiv.org/abs/2305.17118). **[from memory, not re-fetched]**. (KV)
- **Ge et al. FastGen.** ICLR 2024. [arXiv 2310.01801](https://arxiv.org/abs/2310.01801). **[from memory, not re-fetched]**. (KV)
- **Li et al. SnapKV.** NeurIPS 2024. [arXiv 2404.14469](https://arxiv.org/abs/2404.14469). **[from memory, not re-fetched]**. EVOKE's comparison baseline. (KV)
- **Cai et al. PyramidKV.** 2024. [arXiv 2406.02069](https://arxiv.org/abs/2406.02069). **[from memory, not re-fetched]**. The per-layer-budget idea risks reducing to this. (KV, R)
- **Feng et al. Ada-KV.** 2024. [arXiv 2407.11550](https://arxiv.org/abs/2407.11550). **[from memory, not re-fetched]**. (KV)
- **Tang et al. Quest.** ICML 2024. [arXiv 2406.10774](https://arxiv.org/abs/2406.10774). **[from memory, not re-fetched]**. (KV)
- **Liu et al. KIVI.** ICML 2024. [arXiv 2402.02750](https://arxiv.org/abs/2402.02750). **[from memory, not re-fetched]**. (KV)
- **ChunkKV.** 2025. [arXiv 2502.00299](https://arxiv.org/abs/2502.00299). **[from memory, not re-fetched]**. (KV)
- **KV-cache compression survey.** arXiv:2412.19442. [PDF](https://arxiv.org/pdf/2412.19442). **[snippet]**. (KV)

*Value-aware, output-perturbation, gradient and learned scores*
- **CriticalKV.** arXiv:2502.03805. [PDF](https://arxiv.org/pdf/2502.03805). **[snippet]**. Value states through W_O matter. (KV)
- **CAOTE.** arXiv:2504.14051. [PDF v5](https://arxiv.org/pdf/2504.14051v5). **[snippet]**. (KV)
- **"Taming the fragility of KV cache eviction."** arXiv:2510.13334. [PDF](https://arxiv.org/pdf/2510.13334). **[snippet]**. Importance A×‖vW_O‖. (KV)
- **ReST-KV.** arXiv:2605.08840. [PDF](https://arxiv.org/pdf/2605.08840). **[snippet]**. Importance as removal-induced reconstruction error. (KV)
- **LAVa.** arXiv:2509.09754. [HTML](https://arxiv.org/html/2509.09754) · [PDF](https://arxiv.org/pdf/2509.09754). **[snippet]**. Layer attention-output loss with dynamic layer budgets. The baseline a J-lens budget must beat. (KV, R)
- **Gu et al. "The Gating Mechanism of KV Cache Eviction."** arXiv:2611.07605, Nov 2026. [abs](https://arxiv.org/abs/2611.07605). **[abstract]** (the distillation detail is from a snippet). (KV)
- **LKV.** arXiv:2605.06676. [PDF](https://arxiv.org/pdf/2605.06676). **[snippet]**. (KV)
- **KVmix.** arXiv:2506.08018. [HTML](https://arxiv.org/html/2506.08018). **[snippet]**. Gradient-norm importance, used for quantization. (KV)
- **KVzip.** arXiv:2505.23416. [PDF](https://arxiv.org/pdf/2505.23416) · [PDF v1](https://arxiv.org/pdf/2505.23416v1.pdf). **[abstract or snippet]** (KV: S; AI: abstract or method-summary level). Query-agnostic reconstruction scoring. (KV, AI, R)
- **Compactor.** arXiv:2507.08143. [HTML v1](https://arxiv.org/html/2507.08143v1) · [PDF](https://arxiv.org/pdf/2507.08143). **[abstract or snippet]**. Leverage scores. (KV, AI)
- **Kim and Park. PRKV.** arXiv:2611.24969, Nov 2026. [abs](https://arxiv.org/abs/2611.24969). **[abstract]**. Personalized PageRank over attention graphs. (KV)
- **KVpop.** arXiv:2607.05061. [PDF](https://arxiv.org/pdf/2607.05061). **[snippet]**. A learned future-utility predictor supervised by attention mass. A neighbor for gap repair. (LI)
- **TaskPress.** arXiv:2608.03276. [PDF](https://arxiv.org/pdf/2608.03276). **[abstract or snippet]**. Uses a meta-query for the expected downstream query distribution. (AI, R)
- **ContrastKV.** ACL 2026 long paper 417. [ACL Anthology](https://aclanthology.org/2026.acl-long.417.pdf). **[abstract or snippet]** (not read in full). Designs about 10 related questions. The closest to expected importance over several questions. (AI, R)
- **"Predicting Future Utility: Global Combinatorial Optimization for Task-Agnostic KV Cache Eviction."** arXiv:2602.08585. [PDF](https://arxiv.org/pdf/2602.08585). **[snippet]**. (AI)
- **Devoto et al. Expected Attention.** 2025. No ID. **[named only]** (cited through TaskPress). (AI)

*Low-rank, Fisher-weighted and layer-budget methods*
- **Palu.** ICLR 2025. arXiv:2407.21118. [PDF](https://arxiv.org/pdf/2407.21118). **[snippet]**. Fisher-proportional rank. (KV)
- **ReCalKV.** arXiv:2505.24357. [PDF](https://arxiv.org/pdf/2505.24357). **[snippet]**. (KV)
- **Eigen Attention.** arXiv:2408.05646. [abs](https://arxiv.org/abs/2408.05646). **[from memory, not re-fetched]**. (KV)
- **Hsu et al. FWSVD.** ICLR 2022. [arXiv 2207.00112](https://arxiv.org/abs/2207.00112). **[from memory, not re-fetched]** (also cited through 2604.11501). Fisher-weighted SVD. Part of why idea 3 in KV (subspace guarantee) is partial. (KV)
- **TraceKV.** arXiv:2611.15569. [bytez](https://bytez.com/docs/arxiv/2611.15569/paper). **[snippet]**. Fisher-of-policy-KL-weighted SVD for reasoning VLMs. (KV)
- **STAR-KV.** arXiv:2606.08382. [PDF](https://arxiv.org/pdf/2606.08382). **[snippet]**. (KV)
- **"Compressible Representations: Functional Spines."** arXiv:2611.31817. [PDF](https://arxiv.org/pdf/2611.31817). **[snippet]**. A Jacobian task-sensitivity subspace, tested on ViT only. The nearest prior for J-weighted subspace checks. (KV)
- **SliceGPT.** No ID. **[named only]**. PCA on hidden states. (KV)
- **FLAT-LLM.** EACL Findings 2026. [ACL Anthology](https://aclanthology.org/2026.findings-eacl.156.pdf). **[snippet]**. (KV)
- **Markov-categorical framework for predictive-sensitivity directions.** arXiv:2507.19247. [PDF](https://arxiv.org/pdf/2507.19247). **[snippet]**. Theory. (KV)
- **"Quantization Dominates Rank Reduction for KV-Cache Compression."** arXiv:2604.11501. [alphaXiv](https://www.alphaxiv.org/abs/2604.11501v1). **[snippet]**. A counterpoint to low-rank approaches. (KV)
- **EvolKV.** EMNLP Findings 2025. [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.88.pdf). **[snippet]**. (KV)
- **PolyKV.** arXiv:2606.15157. [HTML](https://arxiv.org/html/2606.15157v1). **[snippet]**. Uniform budgets are more reliable at the smallest budgets. (KV, R)
- **AirCache.** arXiv:2503.23956. [PDF](https://arxiv.org/pdf/2503.23956). **[snippet]**. (KV)
- **InfiniteVGGT.** arXiv:2601.02281. [PDF](https://arxiv.org/pdf/2601.02281). **[snippet]**. (KV)

*Steering, latent and parametric memory*
- **Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs.** arXiv:2605.06225. [PDF](https://arxiv.org/pdf/2605.06225). **[snippet]**. (KV, R)
- **PersonaSteer.** [Tsinghua PDF](https://fi.ee.tsinghua.edu.cn/public/publications/6593df80-a2ac-11f1-972f-766dfb7d03f3.pdf). **[snippet]**. Steering vectors built from conversation history. (KV, R)
- **Turner et al. ActAdd.** arXiv:2308.10248. [PDF](https://arxiv.org/pdf/2308.10248). **[snippet]**. (KV)
- **Rimsky et al. CAA.** ACL 2024. [arXiv 2312.06681](https://arxiv.org/abs/2312.06681). **[from memory, not re-fetched]**. **Round 2** (SW, memory; SW dates it 2023): steering effects add on top of system prompts. (KV, SW)
- **Liu et al. In-Context Vectors.** ICML 2024. [arXiv 2311.06668](https://arxiv.org/abs/2311.06668). **[from memory, not re-fetched]**. (KV)
- **Todd et al. Function Vectors.** ICLR 2024. [arXiv 2310.15213](https://arxiv.org/abs/2310.15213). **[from memory, not re-fetched]**. **Round 2** (SW, memory): earlier text→latent equivalence result; patched-in vectors reproduce the prompt's behaviour. (KV, SW)
- **Hendel et al. Task vectors.** EMNLP Findings 2023. [arXiv 2310.15916](https://arxiv.org/abs/2310.15916). **[from memory, not re-fetched]**. **Round 2** (SW, memory): same use as Function Vectors. (KV, SW)
- **STAVE.** arXiv:2610.07572. [HTML](https://arxiv.org/html/2610.07572v1). **[snippet]**. (KV)
- **Zhang et al. PASTA.** 2023. arXiv:2311.02262. **[from memory, not re-fetched]**. Attention steering toward user-specified spans. The template for training-free gap repair. (TC, R)
- **MemoryLLM.** [arXiv 2402.04624](https://arxiv.org/abs/2402.04624). **[from memory, not re-fetched]**. (KV)
- **M+.** [arXiv 2502.00592](https://arxiv.org/abs/2502.00592). **[from memory, not re-fetched]**. (KV)
- **Titans.** [arXiv 2501.00663](https://arxiv.org/abs/2501.00663). **[from memory, not re-fetched]**. CF says Titans did not appear in its searches and was not checked against surprise-gated encoding. (KV, CF)
- **LM2.** [arXiv 2502.06049](https://arxiv.org/abs/2502.06049). **[from memory, not re-fetched]**. (KV)
- **Memory Layers at Scale.** [arXiv 2412.09764](https://arxiv.org/abs/2412.09764). **[from memory, not re-fetched]**. (KV)
- **Activation Beacon.** [arXiv 2401.03462](https://arxiv.org/abs/2401.03462). **[from memory, not re-fetched]**. LI did not check its intermediate-layer losses. (KV, LI)

### (d) Attribution and influence functions

- **Cohen-Wang, Shah, Georgiev, Madry. ContextCite.** NeurIPS 2024. arXiv:2409.00729. [abs](https://arxiv.org/abs/2409.00729) · [NeurIPS PDF](https://proceedings.neurips.cc/paper_files/paper/2024/file/adbea136219b64db96a9941e4249a857-Paper-Conference.pdf). **[abstract]**. A LASSO surrogate over ablations, with top-k pruning and detection of injected sources. Prior for signed and negative-source labels. (AI)
- **AttriBoT.** arXiv:2411.15102. [PDF](https://arxiv.org/pdf/2411.15102). **[abstract]**. Efficient leave-one-out context attribution. (AI)
- **Chuang et al. SelfCite.** Meta FAIR / MIT, ICML 2025. arXiv:2502.09604. [abs v3](https://arxiv.org/abs/2502.09604v3). **[abstract]**. Ablation probability drop as a training reward, for citation. (AI, R)
- **LooComp.** arXiv:2603.09222. [HTML](https://arxiv.org/html/2603.09222v1). **[snippet]** (full text not read). A leave-one-out "clue richness" compressor. (AI)
- **Chen, Hou, Rui, Cao, Liu. Shapley Context Pruning.** arXiv:2607.16209 (2026). [abs](https://arxiv.org/abs/2607.16209) · [HTML](https://arxiv.org/html/2607.16209). **[abstract]**. A learned Deep Sets value function plus Monte Carlo Shapley. Redundancy prior. (AI, R)
- **"Evolving Prompts In-Context."** arXiv:2506.17930. [PDF](https://arxiv.org/pdf/2506.17930). **[snippet]**. (AI)
- **TokenShapley.** arXiv:2507.05261. [PDF](https://arxiv.org/pdf/2507.05261). **[snippet]**. (AI)
- **"How Context Attribution Handles What the Model Already Knows."** arXiv:2607.23804. [PDF](https://arxiv.org/pdf/2607.23804). **[snippet]**. (AI)
- **"Long-Horizon Agent Trajectory Attribution" benchmark.** arXiv:2608.06909. [PDF](https://arxiv.org/pdf/2608.06909). **[snippet]**. (AI)
- **Kramár, Lieberum, Shah, Nanda (Google DeepMind). AtP\*.** arXiv:2403.00745, Mar 2024. [abs](https://arxiv.org/abs/2403.00745). **[abstract]**. Makes per-layer J-lens attribution **thin** and the first-order activation-space influence of a turn **done**. **Round 2** (LM, recalled): the per-example first-order endpoint of the global-vs-per-input lens family (conditional / mixture-of-Jacobians lens). (AI, LM, R)
- **Nanda. Original attribution patching write-up (Alignment Forum).** [alignmentforum.org](https://www.alignmentforum.org/posts/gtLLBhzQTG6nKTeCZ) · blog copy cited by LM, "Attribution Patching", 2023: [neelnanda.io](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching). **[abstract or snippet]**. Attribution patching is poor for large activations such as the residual stream. **Round 2** (LM, recalled): same use as AtP\*. (AI, LM, R)
- **Duc Anh Nguyen. IG-Lens.** arXiv:2606.29693, Jun 2026. [abs](https://arxiv.org/abs/2606.29693). **[abstract]**. Telescoping integrated gradients give exact per-layer attributions. (AI, R)
- **Context attribution in RAG with JS divergence and logit lens (2025).** arXiv:2505.16415. [PDF](https://arxiv.org/pdf/2505.16415). **[snippet]**. (AI)
- **"The Attribution Blind Spot."** arXiv:2605.26778 / 2610.09493. [PDF](https://arxiv.org/pdf/2605.26778). **[snippet]**. **⚠ Two IDs** given within AI for one title. Confirm which is correct, or whether they are versions or different papers. (AI)
- **Nguyen & Wong. "In-context Example Selection with Influences."** 2023. arXiv:2302.11042. [PDF](https://arxiv.org/pdf/2302.11042). **[abstract]**. (AI)
- **Vinay M.S., Van, Wu. InfICL.** 2024. arXiv:2402.11750. [abs v2](https://arxiv.org/abs/2402.11750v2). **[abstract]**. (AI)
- **Askari et al. "Unraveling Indirect In-Context Learning Using Influence Functions."** 2025. arXiv:2501.01473. [abs](https://arxiv.org/abs/2501.01473). **[abstract]**. (AI)
- **"Correcting Influence: Unboxing LLM Outputs with Orthogonal Latent Spaces."** arXiv:2605.12809, May 2026. [HTML](https://arxiv.org/html/2605.12809v1). **[abstract]**. (AI)
- **Jacobian Scopes.** No ID captured; seen through [arXiv 2601.16407 v2](https://arxiv.org/pdf/2601.16407v2). **[snippet]**. Token influence through autodiff Jacobians. Part of why first-order influence is **done**. (AI, R)
- **"Elucidating the Design Space of LM Data Attribution."** arXiv:2610.40655. [HTML](https://arxiv.org/html/2610.40655v1). **[abstract]**. (AI)
- **RISE, "Context Dependence and Reliability in Autoregressive Language Models."** arXiv:2602.01378. [HTML](https://arxiv.org/html/2602.01378). **[abstract]**. Scores only unrecoverable credit. Nearest prior for redundancy-aware conditional keep (**partial**). (AI, R)
- **ReSHAP.** OpenReview. [PDF](https://openreview.net/pdf/3e5fbb96702e94fd4ea9491bf345ba7fc3eb5d6f.pdf). **[abstract]**. Redundancy-invariant Shapley values. (AI)
- **Multi-agent attribution (LOO scores a duplicated agent at zero).** arXiv:2607.18255. [PDF](https://arxiv.org/pdf/2607.18255). **[abstract]**. (AI)
- **IMPACT-VLA.** arXiv:2609.15005. [PDF](https://arxiv.org/pdf/2609.15005). **[abstract]**. (AI)
- **Koh & Liang 2017. Influence functions.** [arXiv 1703.04730](https://arxiv.org/abs/1703.04730). **[from memory, not re-fetched]**. (AI)
- **Grosse et al. 2023. EK-FAC influence for LLMs.** [arXiv 2308.03296](https://arxiv.org/abs/2308.03296). **[from memory, not re-fetched]**. (AI)
- **TRAK.** [arXiv 2303.14186](https://arxiv.org/abs/2303.14186). **[from memory, not re-fetched]**. (AI)
- **DataInf.** [arXiv 2310.00902](https://arxiv.org/abs/2310.00902). **[from memory, not re-fetched]**. (AI)
- **LoGra.** [arXiv 2405.13954](https://arxiv.org/abs/2405.13954). **[from memory, not re-fetched]**. (AI)

### (e) Lenses, hidden-state decoding, interpretability as an objective

*J-lens and its follow-ups*
- **Gurnee, Sofroniew (core), with Pearce, Piotrowski, Kauvar, Chen, Soligo, Bogdan, Ong, Wang, Thompson, Abrahams, Kantamneni, Ameisen, Batson, Lindsey (correspondence). "Verbalizable Representations Form a Global Workspace in Language Models."** Anthropic, 6 July 2026. arXiv:2607.15495. [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html) · [arXiv abs](https://arxiv.org/abs/2607.15495) · [arXiv PDF](https://arxiv.org/pdf/2607.15495) · [HF papers](https://huggingface.co/papers/2607.15495) · [Anthropic research page](https://www.anthropic.com/research/global-workspace). **[partial full text]** (LI: the first ~100k of ~336k characters). It introduces the J-lens and J-space and uses them for analysis and interventions only, not compression or a training objective. J-space is not involved in simple fact recall. Verdict: the base of all lens ideas; the lens is not yet used for compression. **⚠ Soft conflict:** CP says the arXiv ID 2607.15495 "was not verified here", while TC, KV, AI, LI and CF all cite it. **Round 2** (OT, SW, AR, LM; OT and SW cite the same arXiv ID and the [HTML v1](https://arxiv.org/html/2607.15495v1)):
  - OT read §7 and the swap experiments. §7 "counterfactual reflection training" fine-tunes on reflection turns written by Claude Haiku 4.5 from ~10k truncated RL contexts; it does not intervene on J-space, and the J-space change is observed. Fabrication 0.25 → 0.07 (ablating 176 ethics lens vectors → 0.22); deception 0.38 → 0.05 (ablating 63 vectors → 0.23). Swaps: Soccer→Rugby; a 14-category version; the lens is "an imperfect tool" and covers single-token concepts (multi-token in App. A.9). None of the swaps is training.
  - SW fetched the first ~30% of the transformer-circuits page: category swap brings the target into the top 5 on 88% of trials (pure J-lens vectors), 59% (J-space component of concept vectors) and 5% (non-J-space component); workspace ~L38–L92 on a 0–100 scale. The paper does not compare text edits with J-space edits, does not optimise inputs against J-lens targets, and does not test persistence across generated tokens or re-reading.
  - AR did not fetch the paper (59% vs 5% taken from a secondary write-up). LM cites the lens definition as an average over present and future outputs, with no distance weighting (snippet).
  - §3.2 "directed modulation", §6 and §9 are still unread (OT).
  (TC, KV, AI, LI, CF, CP, OT, SW, AR, LM, R)
- **anthropics/jacobian-lens (code).** [github.com/anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens). AI cites it. LI says secondary sources mention it but LI did not verify it. **[named only]**. (AI, LI)
- **neuronpedia/jacobian-lens lens matrices on Hugging Face** (`qwen3.5-4b`, `qwen2.5-7b-it`, `qwen3-8b`). **[named only]** (through the EVOKE j-space README). (CP)
- **LessWrong: "Anthropic's J-lens: a research engineer's analysis."** [lesswrong.com](https://www.lesswrong.com/posts/vHxGD5HKsFuBStirq/anthropic-s-j-lens-a-research-engineer-s-analysis). **[snippet]**. The averaged Jacobian is nearly full-rank, a risk for J-weighted subspaces. (KV)
- **LessWrong post by Wes Gurnee.** [user page](https://www.lesswrong.com/users/wes-gurnee). **[snippet]**. (LI)
- **dlouapre. "J-Space: Yet Another LLM Mind Reader?"** Hugging Face blog. [HF](https://huggingface.co/blog/dlouapre/j-space). **[snippet]**. An informal critique. **Round 2** (LM, snippet): states that the J-lens is deliberately context-independent and that the true local Jacobian differs for any single prompt. (LI, LM)
- **Wang & Reid. "Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence?"** arXiv:2609.01924, 1 Sep 2026 (revised 7 Dec). [abs](https://arxiv.org/abs/2609.01924) · [PDF](https://arxiv.org/pdf/2609.01924). **[abstract]**. Edits survive loops on 18.7% of questions in Ouro. An internal analogue of latent half-life. **Round 2** (SW, abstract): 18.7% vs 56.1% and 74.4% for two standard transformers; through the lens, each later loop cancels most of the incoming state and rewrites it. The nearest prior for latent-edit half-life across compaction. SW's fetch did not show the title or authors. (KV, LI, SW, R)
- **"Residual Streams Read, Recurrent States Remember: Jacobian Lens on Mamba Models."** arXiv:2609.32102. [abs](https://arxiv.org/abs/2609.32102) · [PDF](https://arxiv.org/pdf/2609.32102). **[snippet]**. (AI, LI)
- **Ostrow, Qian, Liu, Fiete. "A Mathematical Theory of the Jacobian Lens."** arXiv:2610.31955 (v3), 2026. [HTML](https://arxiv.org/html/2610.31955). **[partial full text]** (LM: first ~100k characters; the last ~38k unread; LI had a snippet). J-space captures at most ~10% of activation variance (LI). **Round 2** (LM, AR): writes the lens as J_H(ℓ) = E_c[(1/H) Σ_{τ=1..H} K(c,ℓ,τ)]; uniform lag weighting is a Fourier zero-frequency projection, generalised to ω-J-lenses with weights e^{−iωτ}. Frames the J-lens as finite-time Lyapunov (FTLE) analysis over depth, with σ₁ = max_v ρ_c·ρ_τ·a. The closest prior for horizon-weighted and iterated (Lyapunov) lenses; ρ_c is the diagnostic for a conditional lens. AR cites the ~10% figure from its brief without fetching; LM's notes do not mention it. Authors' names, absent in round 1, come from LM. (LI, AR, LM)
- **"Verbalizable Representations Emerge Before Workspace Functions in Language Models."** arXiv:2612.06539. [abs](https://arxiv.org/abs/2612.06539). **[snippet]**. (LI)
- **Mosafer. "From Latent Space to Jacobian Space: Measuring, Evading, and Training Against Safety-Content Accessibility."** arXiv:2610.04316, 3 Oct 2026. [abs](https://arxiv.org/abs/2610.04316). **[abstract]**. Mentions a training-time penalty; whether it is computed in J-space is unknown. (LI)
- **"JLD: Perceptual Distance Through A Jacobian Lens."** arXiv:2610.05967. [abs](https://arxiv.org/abs/2610.05967). **[snippet]**. (LI)
- **"Sparse Readout Prism: Explaining Logit-Lens Scores in Features Instead of Tokens."** arXiv:2609.01936. [PDF v1](https://arxiv.org/pdf/2609.01936v1). **[snippet]**. (LI)

*Lens-space losses and early exit*
- **Dhakal, Jinadu, Budathoki, Sunderraman, Ding. DistillLens.** arXiv:2602.13567, Feb 2026. [abs](https://arxiv.org/abs/2602.13567) · [HTML](https://arxiv.org/html/2602.13567). **[abstract]**. Logit-lens-space distillation for *model* compression. Makes the workspace-preserving objective **partial**. (LI, R)
- **Belrose et al. Tuned Lens.** 2023. arXiv:2303.08112. [abs](https://arxiv.org/abs/2303.08112) · [HTML](https://arxiv.org/html/2303.08112). **[snippet]**. **Round 2** (LM, recalled; full title "Eliciting Latent Predictions from Transformers with the Tuned Lens"): learns input-independent per-layer affine translators; the global endpoint for a conditional lens. (LI, LM)
- **SimLens.** arXiv:2507.17618. [PDF](https://arxiv.org/pdf/2507.17618). **[snippet]**. (LI)
- **Elhoushi et al. LayerSkip.** ACL 2024. [arXiv 2404.16710](https://arxiv.org/abs/2404.16710). **[from memory, not re-fetched]**. Its early-exit loss is effectively a logit-lens loss. (LI)
- **Schuster et al. CALM.** NeurIPS 2022. arXiv:2207.07061. **[named only]** (cited through the Tuned Lens paper). (LI)

*Hidden-state decoders and verbalizers*
- **Ghandeharioun et al. Patchscopes.** ICML 2024. [arXiv 2401.06102](https://arxiv.org/abs/2401.06102) · [OpenReview 5uwBzcn885](https://openreview.net/pdf?id=5uwBzcn885). **[from memory, not re-fetched]** (LI), cited with an OpenReview link in TC. The two files give different but compatible identifiers (arXiv and OpenReview). (TC, LI)
- **Chen et al. SelfIE.** 2024. [arXiv 2403.10949](https://arxiv.org/abs/2403.10949). **[from memory, not re-fetched]**. (LI)
- **Pan et al. LatentQA.** arXiv:2412.08686; ICLR 2026 per LI. [arXiv](https://arxiv.org/abs/2412.08686) · [ICLR 2026 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/7f19b99e63762d20e9df91144056f1ee-Paper-Conference.pdf). **[snippet]**. Backpropagates a decoder loss to steer. A neighbor for lens-decoded memory and lens steering. **Round 2** (OT, snippet; the steering claim from memory): trains a decoder to read another model's activations; OT did not find whether the control experiments were distilled into weights. (TC, LI, OT, R)
- **Karvonen et al. Activation Oracles.** arXiv:2512.15674. [alphaXiv](https://www.alphaxiv.org/abs/2512.15674) · [PDF](https://arxiv.org/pdf/2512.15674). **[abstract or snippet]**. **Round 2** (OT, snippet): injects the subject's activations into the oracle's own residual stream as norm-matched steering vectors at placeholder positions; it steers the oracle's input and neither trains nor steers the subject. A baseline (AUROC 0.796) in Introspective Oversight, see (i). (TC, LI, OT, R)
- **"Faithful Activation Verbalization."** arXiv:2609.34033. [PDF](https://arxiv.org/pdf/2609.34033) · [HTML](https://arxiv.org/html/2609.34033). **[abstract or snippet]**. (TC, LI)
- **"Do Activation Verbalization Methods Convey Privileged Information?"** arXiv:2509.13316. [PDF](https://arxiv.org/pdf/2509.13316). **[abstract or snippet]**. Verbalizers may add little beyond the input. A baseline risk for lens-decoded memory. (TC, R)
- **Natural-language autoencoders and monitorability.** arXiv:2610.18727. [PDF](https://arxiv.org/pdf/2610.18727). **[abstract or snippet]**. (TC)

*Interpretability signals as rewards or regularizers*
- **Prasad, Watts, Merullo, Gala, Lewis, McGrath, Lubana. RLFR, "Features as Rewards: Scalable Supervision for Open-Ended Tasks via Interpretability."** arXiv:2602.10067, Feb 2026. [abs](https://arxiv.org/abs/2602.10067). **[abstract]** (AR; TC had abstract or snippet). Feature rewards for RL exist (for hallucination). **Round 2** (AR): Gemma-3-12B-IT is 58% less likely to hallucinate when run with the probing harness, with benchmarks preserved. The abstract does not discuss gaming; a snippet says the probes still work as a test-time monitor after training. (TC, AR, R)
- **PROPEL.** arXiv:2606.18284. [HTML](https://arxiv.org/html/2606.18284). **[abstract or snippet]**. A frozen-model probe used as the reward for a task generator. (TC)
- **Wehner & Fritz. Probe-based fine-tuning for toxicity ("Probe-based Fine-tuning for Reducing Toxicity", Oct 2025).** arXiv:2510.21531. [HTML v1](https://arxiv.org/html/2510.21531v1) · [abs](https://arxiv.org/abs/2510.21531). **[abstract]** (AR; TC had abstract or snippet). Probe evasion under RL. A risk for probe-as-reward gap repair. **Round 2** (AR): trains against toxicity probes with SFT and DPO; probe-based DPO keeps probes accurate better than classifier-based methods; ensembles and held-out probes "offered little practical benefit"; retraining probes after optimization restores detection. (TC, AR, R)
- **Abraham Yeung, Anagha Ramaswamy. Stanford CS224R project report (2026, student, not peer-reviewed).** [PDF](https://cs224r.stanford.edu/projects/pdfs/Abraham%20Yeung%20Anagha%20Ramaswamy%20submission_416276999/report.pdf). **[abstract or snippet]**. A correctness-probe reward collapsed through stylistic confounds. (The authors' names are as they appear in the URL.) (TC)

*SAEs, steering of summarizers, internal faithfulness*
- **STA-Attention / "Unlocking the Address Book".** arXiv:2512.10547. [abs](https://arxiv.org/abs/2512.10547). **[snippet]**. Top-K SAEs on the KV cache, analysis only. (LI)
- **"Sparse Latents Steer Retrieval-Augmented Generation."** ACL 2025. [ACL Anthology](https://aclanthology.org/2025.acl-long.228.pdf). **[snippet]**. (LI)
- **"Toward Faithful RAG with Sparse Autoencoders."** arXiv:2512.08892. [PDF](https://arxiv.org/pdf/2512.08892). **[snippet]**. SAE hallucination probes. Nearest prior for a lens audit of what compression lost. (LI)
- **Braun, Eickhoff, Bahrainian. "Beyond Multiple Choice: Evaluating Steering Vectors for Summarization."** arXiv:2505.24859; Findings of EACL 2026. [ACL Anthology](https://aclanthology.org/2026.findings-eacl.200/) · [arXiv](https://arxiv.org/abs/2505.24859) · [HTML v2](https://arxiv.org/html/2505.24859v2). **[abstract]** (AR; LI and SW had snippets). Makes lens steering of summarizers **partial**; high strength causes hallucination. **Round 2** (SW, AR): "high steering strengths consistently induce degenerate repetition and factual hallucinations"; steering plus prompting gives the best trade-off at moderate strength; single round, with no persistence across rounds. A risk for full-strength J-space swaps in a compressor. **⚠ CONFLICT (venue):** SW gives "ICML 2025 / EACL 2026 Findings"; LI and AR give Findings of EACL 2026 only. Authors' names come from AR. (LI, SW, AR, R)
- **SteerEval.** arXiv:2601.15809. [HTML](https://arxiv.org/html/2601.15809). **[snippet]**. (LI)
- **"Semantic Faithfulness and Entropy Production Measures..."** arXiv:2512.05156. [PDF](https://arxiv.org/pdf/2512.05156). **[snippet]**. A KL-based internal faithfulness measure. (LI)
- **learnmechinterp: logit lens and tuned lens guide.** [learnmechinterp.com](https://learnmechinterp.com/topics/logit-lens-and-tuned-lens/). **[snippet]**. (LI)

### (f) Iterated/recursive summarization, drift, rate–distortion

- **Perez et al. "When LLMs Play the Telephone Game."** ICLR 2025. arXiv:2407.04503. [abs](https://arxiv.org/abs/2407.04503). **[abstract or snippet]**. Attractors in iterated rewriting. (TC, R)
- **"Do Language Models Converge to Themselves? Recursive Self-Refinement as Textual Relaxation."** 2026. arXiv:2607.22653. [HTML v1](https://arxiv.org/html/2607.22653v1). **[abstract or snippet]**. (TC)
- **"Directional Attractors in LLM Reasoning … Iterative Summarization."** arXiv:2601.08846. [HTML v1](https://arxiv.org/html/2601.08846v1). **[abstract or snippet]**. (TC)
- **"Context Compaction Theory."** arXiv:2608.01326. [abs](https://arxiv.org/abs/2608.01326). **[abstract]**. One-shot minimum budget, not iterated. (TC)
- **Colaco & Lahjouji. "What to Keep, What to Forget: A Rate–Distortion View of Memory Compaction in LLMs and Agents."** arXiv:2607.08032, Jul 2026. [abs](https://arxiv.org/abs/2607.08032). **[abstract]** (CF fetched; TC had a snippet). Predicts super-linear error growth; says repeated compaction is "almost never measured". **Round 2** (LM, snippet): cited as empirical compaction-as-iteration work without Jacobians, beside a proposed round-to-round Lyapunov lens. (TC, CF, LM, R)
- **Nagle, Girish, Bondaschi, Gastpar, Makkuva, Kim. "Fundamental Limits of Prompt Compression: A Rate-Distortion Framework for Black-Box Language Models."** NeurIPS 2024. arXiv:2407.15504. [abs](https://arxiv.org/abs/2407.15504). **[snippet]**. (CF, R)
- **QUITO-X.** arXiv:2408.10497. [HTML v3](https://arxiv.org/html/2408.10497v3). **[snippet]**. Information-bottleneck framing. (CF)
- **TransTrace chained-summarization drift dataset (700 chains).** IJCNLP-AACL 2025 long.146. [ACL preview](https://preview.aclanthology.org/ingest-ijcnlp-aacl/2025.ijcnlp-long.146.pdf). **[snippet]**. (CF)
- **Mohamed et al. "LLM as a Broken Telephone: Iterative Generation Distorts Information."** ACL 2025. arXiv:2502.20258. [ACL Anthology](https://aclanthology.org/2025.acl-long.371). **[snippet]**. Nearest prior for channel-coded memory. (CF, R)
- **Ghafouri & Ferrara. "Lost Before Translation."** 2026. arXiv:2602.17674. [HTML v1](https://arxiv.org/html/2602.17674v1). **[snippet]**. AI-to-AI summary chains drop hedges and keep anchors, which matches E13. (CF, R)
- **Wang et al. "Unveiling Attractor Cycles in LLMs: A Dynamical Systems View of Successive Paraphrasing."** ACL 2025. arXiv:2502.15208. [ACL Anthology](https://aclanthology.org/2025.acl-long.624). **[snippet]**. The basis for attractor-basin encoding (**partial**). (CF, R)
- **"Geometric Dynamics of Agentic Loops in LLMs."** arXiv:2512.10350. [PDF](https://arxiv.org/pdf/2512.10350). **[snippet]**. (CF)
- **Zhang et al. (Hao Peng group). "Useful Memories Become Faulty When Continuously Updated by LLMs."** arXiv:2605.12978, 2026. [abs](https://arxiv.org/abs/2605.12978). **[abstract]**. (CF, R)
- **Zhang et al. "Agentic Context Engineering (ACE)."** ICLR 2026. arXiv:2510.04618. [abs](https://arxiv.org/abs/2510.04618). **[snippet]**. Context collapse; delta updates. (CF)
- **Iterated in-context learning and IB-efficiency in color naming.** arXiv:2509.08093 [HTML v3](https://arxiv.org/html/2509.08093v3) and arXiv:2605.23054 [HTML v1](https://arxiv.org/html/2605.23054v1). **[snippet]**. Two works cited together in CF. (CF)
- **Ren et al. 2024. LLM self-evolution as Bayesian iterated learning.** No ID. **[named only]** (cited in a snippet). (CF)
- **Schema/JSON-structured incremental summarization.** arXiv:2407.15021. [HTML v1](https://arxiv.org/html/2407.15021v1). **[snippet]**. (CF)

### (g) Cross-field: consolidation, sleep, reconsolidation, value of information, continual learning

- **Lin et al. "Sleep-time Compute: Beyond Inference Scaling at Test-time."** 2025. arXiv:2504.13171. [HTML v1](https://arxiv.org/html/2504.13171v1). **[snippet]**. Sleep consolidation is **done**. (CF, R)
- **"Auto-Dreamer: Learning Offline Memory Consolidation for Language Agents."** 2026. arXiv:2605.20616. [PDF](https://arxiv.org/pdf/2605.20616). **[snippet]**. (CF, R)
- **LightMem.** No ID. **[named only]** (through Auto-Dreamer). (CF)
- **"SCM: Sleep-Consolidated Memory with Algorithmic Forgetting for LLMs."** 2026. arXiv:2604.20943. [PDF](https://arxiv.org/pdf/2604.20943). **[snippet]**. (CF)
- **"Do Language Models Need Sleep? Offline Recurrence for Improved Online Inference."** 2026. arXiv:2605.26099. [PDF](https://arxiv.org/pdf/2605.26099). **[snippet]**. (CF)
- **Google Research. "The SLEEP framework" blog.** [research.google](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/). **[snippet]**. (CF)
- **Microsoft. "Human-Inspired Memory Architecture for LLM Agents."** arXiv:2605.08538. [PDF](https://arxiv.org/pdf/2605.08538). **[snippet]** (full text not read). (CF)
- **Song et al. REALM, "Retrieval-Driven Memory Reconsolidation for Long-Term LLM Agents."** arXiv:2609.16053, Sep 2026. [abs](https://arxiv.org/abs/2609.16053). **[abstract]**. Reconsolidation is **partially done**, with no internal signal. (CF, R)
- **Neuro-inspired memory repair for poisoned agents.** 2026. arXiv:2610.13267. [PDF](https://arxiv.org/pdf/2610.13267). **[snippet]**. (CF)
- **Fountas et al. EM-LLM, "Human-like Episodic Memory for Infinite Context LLMs."** ICLR 2025. arXiv:2407.09450. [abs](https://arxiv.org/abs/2407.09450). **[snippet]**. Surprise-driven encoding is **partially done**. (CF)
- **MemSIF.** 2026. arXiv:2608.01742. [PDF](https://arxiv.org/pdf/2608.01742). **[snippet]**. 42–44% of high-utility evidence was low-salience at write time. (CF)
- **DAM, "Beyond Heuristics: A Decision-Theoretic Framework for Agent Memory Management."** arXiv:2512.21567. [HTML v1](https://arxiv.org/html/2512.21567v1). **[snippet]**. Value-of-information retention is **done**. (CF, R)
- **"The Value of Memory in Language Agents."** arXiv:2610.31303. [PDF](https://arxiv.org/pdf/2610.31303). **[snippet]**. (CF)
- **MemCredit.** arXiv:2611.15600. [PDF](https://arxiv.org/pdf/2611.15600). **[snippet]**. Counterfactual memory utility is sparse. (CF, R)
- **A-MAC admission control.** arXiv:2603.04549. [HF](https://huggingface.co/papers/2603.04549.md). **[snippet]**. (CF)
- **MemLens (Shapley valuation of memory).** arXiv:2607.25992. [PDF](https://arxiv.org/pdf/2607.25992). **[snippet]**. (CF)
- **Survey mentioning Anthropic Managed Agents "Dreams".** arXiv:2606.24937. [PDF](https://arxiv.org/pdf/2606.24937). **[snippet]**. The claim is unverified. (CF)
- **BOSCH.** arXiv:2604.05942. [PDF](https://arxiv.org/pdf/2604.05942). **[snippet]**. Cited as the source for Kwon et al. 2022 (Fisher for head/FFN pruning, **[named only]**). Fisher for context is "no prior work found". (CF)
- **Redundancy and memorization (training data).** arXiv:2506.12321. [HTML v2](https://arxiv.org/html/2506.12321v2). **[snippet]**. Not about context. Mentioned as the nearest coding-theory neighbor. (CF)

### (h) Other

- **Chen et al. AgentPoison.** NeurIPS 2024 (per AR). arXiv:2407.12784. **[snippet]** (AR, snippet plus memory, cited through MINJA's [HTML v5](https://arxiv.org/html/2503.03704v5); TC was from memory). A memory-poisoning neighbor for "compaction survival as an attack". **Round 2** (AR): trigger-optimized poisoning of RAG/memory; assumes direct write access; no compaction. (TC, AR, R)
- **Dong et al. MINJA.** arXiv:2503.03704. [abs](https://arxiv.org/abs/2503.03704). **[snippet]** (AR; TC was from memory). Same use. **Round 2** (AR): query-only memory injection, 98.2% injection success and 76.8% ASR across 3 agents; "progressive shortening" removes the indication prompt over time; survival through summarization is not studied. (TC, AR, R)
- **"Obfuscation as the Next Stage of Prompt Injections."** arXiv:2612.11588. **[abstract or snippet]**. (TC)
- **Adams et al. Clinical summarization metric meta-evaluation.** PMLR 219. [PDF](https://proceedings.mlr.press/v219/adams23a/adams23a.pdf). **[snippet]**. (LI)
- **TianPan.co blog, "summarization validity problem in AI pipelines" (2026-05-04).** [tianpan.co](https://tianpan.co/blog/2026-05-04-summarization-validity-problem-ai-pipelines). **[snippet]**. Informal. (LI)
- **Wingate et al. 2022. Context distillation with soft prompts.** No ID. **[named only]** (LI's summary was taken from arXiv 2602.03784). (LI)

### (i) Overseer / activation-level teaching, steering distillation, interchange intervention training (round 2)

*Steered or privileged teachers distilled into the student*
- **Chen, Liu, Chen, Wei. ST-OPSD (Steered-Teacher On-Policy Self-Distillation).** arXiv:2610.34005, Oct 2026. [abs](https://arxiv.org/abs/2610.34005). **[abstract]**. A reference-conditioned teacher copy of the same model is steered along two directions extracted from model trajectories; the student learns from it while seeing the question only. With ACSD, makes "steer a privileged teacher, distill to the student" **established** (Exp 1 partial). (OT)
- **Lu et al. ACSD (Activation-Conditioned Self-Distillation).** arXiv:2609.38342, Sep 2026. [abs](https://arxiv.org/abs/2609.38342). **[abstract]**. Replaces reference conditioning with a steering vector contrasting verified-correct trajectories with the rest; the student runs without intervention at inference. Suggests a "needed-turn" direction from the E14 probe as a cheap intermediate step. (OT)
- **Blank, Bhatia, Rajamanoharan, Conmy, Nanda. "Subliminal Learning Is Steering Vector Distillation."** arXiv:2606.00995. [abs](https://arxiv.org/abs/2606.00995). **[abstract]**. A system prompt is well approximated by a steering vector, and a student trained on a steered teacher learns an aligned vector; adaptive optimizers needed; within-family transfer only. Design constraints for LoRA distillation. (OT)
- **π-Distill: privileged-information distillation for LLMs.** arXiv:2602.04942. [PDF](https://arxiv.org/pdf/2602.04942). **[snippet]**. The privileged teacher acts at the output and trace level, not on activations. (OT)
- **Vapnik & Vashist 2009. Learning using privileged information (LUPI).** No ID. **[from memory, not re-fetched]**. The classical framework. (OT)
- **Shi et al. OPMD (On-Policy Mechanism Distillation).** arXiv:2610.14022. [abs](https://arxiv.org/abs/2610.14022). **[abstract]**. A student-compatible teacher supplies intermediate states the student internalizes on-policy; no privileged task information and no concept swap. (OT)
- **P-LAM.** Mathematics 14(24):4605. [MDPI](https://mdpi.com/2227-7390/14/24/4605). **[snippet]**. Internal-feature distillation with a training-only annotation as teacher input; loosely related. (OT)
- **"Grounding Memory Summarization in Utility Intent."** arXiv:2609.33417. **[snippet]** (title only in search results; not read). The closest hit for activation-level privileged teachers in memory compression. (OT)
- **Askell et al. 2021. Context distillation.** arXiv:2112.00861. **[from memory, not re-fetched]**. Distills a prompted model into an unprompted one; the text-level analogue of steering distillation. (OT)
- **Snell, Klein, Zhong 2022. Context distillation.** arXiv:2209.15189. **[from memory, not re-fetched]**. With Askell et al., the most direct baseline: context-distill the E13 rule sentence into the compressor before adding any overseer. (OT)

*RL or learned policies over activation interventions*
- **Cho, Wu, Koshiyama. Control Reinforcement Learning (CRL).** arXiv:2602.10437 (v4 Nov 2026). [abs](https://arxiv.org/abs/2602.10437). **[abstract]**. A PPO policy picks SAE features to amplify at each token, producing interpretable intervention logs (Gemma 2 2B; MMLU, BBQ, GSM8K, HarmBench, XSTest). The paper to beat for Exp 2; no distillation step. (OT)
- **Poupart, Beynier, Maudet. Policy Gradient Steering (PGS).** arXiv:2607.27574. [abs](https://arxiv.org/abs/2607.27574). **[abstract]**. Builds removable, composable task vectors from policy gradients (gridworld, chess, football); nothing distilled into weights. (OT)
- **Shen et al. "Learning to Steer LLM Agents and Multi-Agent Systems."** arXiv:2610.22316. [abs](https://arxiv.org/abs/2610.22316). **[abstract]**. A GRPO-trained steering agent intervenes against goal drift; interventions appear to be context-level (the abstract does not say). (OT)
- **Sun et al. HyperSteer.** arXiv:2506.03292. [abs v1](https://arxiv.org/abs/2506.03292v1). **[snippet]**. Hypernetworks generate steering vectors from a steering prompt and the steered LM's internals; supervised, the steered model is unchanged. (OT)
- **Wu et al. 2024. ReFT / LoReFT.** arXiv:2404.03592. **[from memory, not re-fetched]**. Learned low-rank interventions on a frozen model's hidden states; no overseer, no RL. SW lists it in the intervention-based training lineage. (OT, SW)
- **Activation Reward Models.** arXiv:2507.01368. [PDF](https://arxiv.org/pdf/2507.01368). **[snippet]**. Steering vectors used to build reward models; the reverse direction of Exp 2. (OT)
- **Shaham et al. 2024. MAIA.** arXiv:2404.14394. **[from memory, not re-fetched]**. An interpretability agent that edits a frozen vision model to explain it; no known agent trains its target through edits (unverified). (OT)
- **Wang, Tang, Choi, Chowdhury. "Training LMs for Introspective Oversight."** arXiv:2611.23365. [abs](https://arxiv.org/abs/2611.23365). **[abstract]**. A trained observer role reaches mean AUROC 0.907 (honesty training 0.864, transcript monitoring 0.828, activation oracles 0.796) and makes the assistant easier to monitor; no activation intervention. (OT)

*Interchange intervention training and causal abstraction*
- **Geiger et al. 2022. IIT, "Inducing Causal Structure for Interpretable Neural Networks."** arXiv:2112.00826. [PDF](https://arxiv.org/pdf/2112.00826). **[snippet]** (OT; SW from memory). Trains swaps of aligned activations to produce the causal model's counterfactual output. Makes swap-consistency training (Exp 3) and swap-based augmentation (SW Exp 4) **done in principle**. (OT, SW)
- **Wu, Geiger et al. Causal distillation.** arXiv:2112.02505. [abs v1](https://arxiv.org/abs/2112.02505v1). **[snippet]**. IIT used to distill a teacher's causal structure into a student. (OT)
- **Type-level IIT for character structure in subword LMs.** arXiv:2212.09897. [PDF](https://arxiv.org/pdf/2212.09897). **[snippet]**. (OT)
- **Geiger et al. DAS.** arXiv:2303.02536. [HTML v4](https://arxiv.org/html/2303.02536v4). **[snippet]**. Learns rotated subspaces for swaps. (OT)
- **Wu et al. Boundless DAS.** arXiv:2305.08809. [HTML v3](https://arxiv.org/html/2305.08809v3). **[snippet]**. Alpaca implements a two-boolean causal model. (OT)
- **Wu, D'Oosterlinck, Geiger, Zur, Potts. Causal Proxy Models (CPM).** arXiv:2209.14279. [abs](https://arxiv.org/abs/2209.14279) · [code](https://github.com/frankaging/Causal-Proxy-Model). **[snippet]**. CPM_HI trains IIT hidden-state swaps to mimic a black box's factual and counterfactual behaviour on CEBaB. **⚠ CONFLICT (venue):** a search summary gives ICML 2022; SW recalls ICML 2023. (SW)
- **Abraham et al. CEBaB.** NeurIPS 2022. arXiv:2205.14140. **[from memory, not re-fetched]**. (SW)
- **Representation-space counterfactuals for data augmentation (2024).** arXiv:2402.00711. [HTML](https://arxiv.org/html/2402.00711). **[snippet]**. (SW)
- **"Programmable Semantic Interventions: Learning Causal Carriers from Behavioral Programs."** Nov 2026. arXiv:2611.21307. [PDF](https://arxiv.org/pdf/2611.21307). **[snippet]** (title only; not read). May overlap with swap-based training. (SW)
- **Steering awareness.** arXiv:2511.21399. [alphaXiv](https://www.alphaxiv.org/abs/2511.21399) · [LessWrong](https://www.lesswrong.com/posts/D7zQkrDjAKaa293EA/steering-awareness-models-can-be-trained-to-detect). **[snippet]**. Fine-tuned models detect injected concept vectors (95.5% detection, 71.2% identification); trains reporting, not causal effect. (OT)

*Steering distillation into weights*
- **Representation Tuning.** arXiv:2409.06927. [PDF](https://arxiv.org/pdf/2409.06927) · [GitHub cma1114/representation_tuning](https://github.com/cma1114/representation_tuning). **[snippet]**. Token loss plus residual-stream cosine to the steering vector. Exp 4 **done**. (OT)
- **Chen, Arditi, Sleight, Evans, Lindsey. Persona Vectors (preventative steering).** arXiv:2507.21509. [abs](https://arxiv.org/abs/2507.21509) · [Anthropic post](https://www.anthropic.com/research/persona-vectors). **[snippet]**. Steering toward a trait during fine-tuning prevents the data instilling it, with little MMLU loss; tested on Qwen2.5-7B-Instruct (the compressor's base model) and Llama-3.1-8B-Instruct. (OT)
- **"Does Fine-Tuning Undo Activation Steering?"** arXiv:2608.24988. [abs](https://arxiv.org/abs/2608.24988). **[snippet]**. Embedded steering persists under SFT/RLHF but behaviour can revert as fine-tuning routes around it. (OT)
- **"Steering LMs with Weight Arithmetic."** arXiv:2511.05408. [PDF](https://arxiv.org/pdf/2511.05408). **[snippet]**. Contrastive weight steering often beats activation steering. (OT)
- **First-Order Steering.** arXiv:2610.04283. [PDF](https://arxiv.org/pdf/2610.04283). **[snippet]**. Approximates weight updates as activation steering vectors. (OT)

### (j) Prompting vs steering, text-vs-latent mediation, activation-targeted prompt search, persistence of edits (round 2)

*Prompting vs steering*
- **Wu et al. AxBench.** ICML 2025. arXiv:2501.17148. [abs v2](https://arxiv.org/abs/2501.17148v2) · [PMLR](https://proceedings.mlr.press/v267/wu25a.html). **[snippet]**. Prompting beats all representation steering methods; outcomes only, not mechanisms. (SW)
- **Jørgensen & Hansen 2026. AxBench rebuttal.** arXiv:2605.31183. [HTML](https://arxiv.org/html/2605.31183). **[snippet]**. Supervised SAE feature selection comes close to LoRA but is "still not fully competitive with prompting". (SW)
- **Heyman & Vandeputte. "Steer Like the LLM" / Prompt Steering Replacement (PSR).** ICML 2026. arXiv:2605.03907. [PDF](https://arxiv.org/pdf/2605.03907) · [PMLR v306](https://proceedings.mlr.press/v306/heyman26a.html). **[snippet]**. Distils a prompt into position-specific steering coefficients that match or beat prompting. Closest prior for text-vs-J-space mediation (Exp 1 partial). (SW)
- **Cheng & Kriegeskorte. "Decomposing how prompting steers behavior."** Jun 2026. arXiv:2606.03093. [abs](https://arxiv.org/abs/2606.03093). **[abstract]**. Nested maps between prompt-induced representations, tested causally by swapping hidden states; affine is the first tier to nearly recover target geometry. The closest analogue to a mediation test. (SW)
- **Mishra, Khashabi, Liu. "Steered LLM Activations are Non-Surjective."** ICLR 2026 workshops. arXiv:2604.09839. [abs](https://arxiv.org/abs/2604.09839). **[abstract]**. No prompt can reproduce steered internal states (almost surely); frame mediation around outcomes, not identical states. (SW)
- **Steering Target Atoms (2025).** arXiv:2505.20322. [HTML v2](https://arxiv.org/html/2505.20322v2). **[snippet]**. Steering more robust than prompting under a matched comparison. (SW)
- **Capability–behaviour trade-off (2026).** arXiv:2602.04903. [HTML](https://arxiv.org/html/2602.04903). **[snippet]**. Simple prompting gave the best balance. (SW)
- **Multi-behaviour steering study.** arXiv:2511.18284. [PDF](https://arxiv.org/pdf/2511.18284). **[snippet]**. Steering works for dispositions, poorly for injecting knowledge. (SW)

*Optimising text toward activation targets*
- **Akar. ActGCG, "Creating Steering Vectors via Input Optimisation"** (ETH bachelor's thesis), arXiv Nov 2026. arXiv:2611.17481. [PDF](https://arxiv.org/pdf/2611.17481). **[abstract]** (loss details from a snippet). Modified GCG optimises a suffix to match steered activations; near-perfect for German, weaker for anti-refusal. The direct baseline for an inverse-lens text edit (Exp 2 partial). (SW)
- **RESGA / SAEGA (Jan 2026).** arXiv:2601.02896. [HTML](https://arxiv.org/html/2601.02896). **[snippet]**. Gradient ascent on prompts toward a persona direction or SAE feature. (SW)
- **Cardoso et al. ADAPT.** NeurIPS 2026. arXiv:2602.17867. [HTML v1](https://arxiv.org/html/2602.17867v1). **[snippet]**. Prompt optimisation maximising a target SAE latent (Gemma 2 2B). (SW)
- **Thompson et al. 2024. Evolutionary Prompt Optimisation (EPO).** No arXiv ID given. [Alignment Forum post](https://www.alignmentforum.org/posts/hMBTaFvAzdMNnj29c/evolutionary-prompt-optimization-for-sae-feature). **[snippet]**. Adds a fluency penalty. (SW)
- **EPO follow-up / fluent-elicitation benchmark (2025).** arXiv:2506.15735. [HTML](https://arxiv.org/html/2506.15735). **[snippet]**. LLM-assisted and diffusion-inpainting variants; a 205-latent SAE benchmark. (SW)
- **Avitan, Cotterell, Goldberg, Ravfogel. "A Practical Method for Generating String Counterfactuals"** (2024, rev. Feb 2025; earlier title "Intervention Lens: from Representation Surgery to String Counterfactuals"). arXiv:2402.11355. [abs](https://arxiv.org/abs/2402.11355). **[abstract]**. Converts representation counterfactuals into strings for debiasing augmentation. (SW)
- **One-shot optimised steering vectors (2025).** arXiv:2502.18862. [PDF](https://arxiv.org/pdf/2502.18862). **[snippet]**. Optimises the vector for an output; the inverse direction. (SW)

*Persistence of activation edits*
- **McKenzie et al. Endogenous Steering Resistance (ESR).** ICML 2026. arXiv:2602.06941. [HTML v1](https://arxiv.org/html/2602.06941v1) · [ICML poster](https://icml.cc/virtual/2026/poster/62558). **[snippet]**. Models recover mid-generation from active off-topic steering, often triggered by reading their own text; ablating 26 latents cuts multi-attempt rate by 25%. (SW)
- **Multi-turn steering (StTP/StMP, 2026).** arXiv:2604.08169. [HTML](https://arxiv.org/html/2604.08169). **[snippet]**. Projection-threshold steering keeps traits across turns. (SW)
- **Lindsey 2025. Introspection.** transformer-circuits.pub/2025/introspection. **[from memory, not re-fetched]**. Retroactive concept injection and prefilled-text ownership; not a multi-round persistence measure. (SW)

### (k) Latent adversarial training, memory poisoning, probe gaming, activation monitors (round 2)

*Latent adversarial training and interpretable-basis perturbations*
- **Casper et al. 2024. "Defending Against Unforeseen Failure Modes with Latent Adversarial Training."** arXiv:2403.05030. [PDF](https://arxiv.org/pdf/2403.05030). **[snippet]** (AR snippet plus memory; OT from memory). Untargeted, norm-bounded, gradient-optimized hidden-state perturbations. (OT, AR)
- **Sheshadri et al. 2024. Targeted LAT.** arXiv:2407.15549. [abs](https://arxiv.org/abs/2407.15549). **[snippet]** (AR snippet plus memory; OT from memory). Dense, L2-bounded residual-stream perturbations steering toward a target behaviour; the second baseline for semantic LAT. (OT, AR)
- **"Latent Adversarial Training Improves the Representation of Refusal."** arXiv:2504.18872. [PDF](https://arxiv.org/pdf/2504.18872). **[snippet]**. Layer-4 L2 perturbations, Llama-2-7B. (AR)
- **Yu et al. ReFAT.** ICLR 2025. arXiv:2409.20089. [HTML v2](https://arxiv.org/html/2409.20089v2). **[snippet]**. The adversary ablates one hand-chosen refusal direction; the closest precedent and baseline for semantic LAT. (AR)
- **LATPC (2025).** arXiv:2501.10639. [HTML v2](https://arxiv.org/html/2501.10639v2). **[snippet]**. Safety-critical dimensions chosen by variance analysis. (AR)
- **SAE-feature perturbations as an attack.** arXiv:2508.10404. [HTML](https://arxiv.org/html/2508.10404). **[snippet]**. Interpretable-basis perturbation mapped back to adversarial text; no training loop. (AR)
- **CC-Delta.** arXiv:2602.12418. [abs](https://arxiv.org/abs/2602.12418). **[snippet]**. Inference-time SAE-feature mean-shift jailbreak defense. (AR)
- **SAE insertion as a defense.** ACL Findings 2026. arXiv:2604.18756. [HTML v1](https://arxiv.org/html/2604.18756v1) · [ACL](https://aclanthology.org/2026.findings-acl.1298/). **[snippet]**. (AR)
- **SAE concept representations are fragile.** EACL/ACL 2026. arXiv:2505.16004. [abs v2](https://arxiv.org/abs/2505.16004v2). **[snippet]**. Small input perturbations change SAE readouts without much change to activations. (AR)
- **Le. Steering-vector robustness.** arXiv:2606.07696. [PDF](https://arxiv.org/pdf/2606.07696). **[snippet]**. Only partial recovery under adversarial training. (AR)
- **"Steering Vectors are an Adversarial Attack Surface."** EMNLP Findings 2026. arXiv:2606.05958. [ACL](https://aclanthology.org/2026.findings-emnlp.2040/). **[snippet]**. Poisoning the contrastive dataset gives 20–55% ASR. (AR)
- **Lacuna. "Steering Beyond the Support."** Web write-up, not a verified paper. [lacuna.tiptreesystems.com](https://lacuna.tiptreesystems.com/work/steering-beyond-the-support-adversarial-training-on-unsupervised-jailbroken/wrk_2a8af71c0facffdb53f8f1454baff95f). **[snippet]**. Bi-level loop searching for hard latent directions. (AR)

*Memory poisoning and compaction survival*
- **Dabirsiaghi (Pixee). Compaction Laundering.** arXiv:2610.29869, 21 Oct 2026. [abs](https://arxiv.org/abs/2610.29869) · [PDF](https://arxiv.org/pdf/2610.29869). **[partial full text]** (abstract and sections E3–E6, E13). Role-flattening harnesses launder forged user turns 87–100%; over 5 compaction rounds injected-claim survival stays flat; framing to hit preserve triggers raises salience (4.5/5) but not clearly execution at n=5; code-level provenance check catches 77% with 2% false demotion; no activations used. Makes the text half of the persistence attack **partially done**. (AR)
- **Dash et al. MPBench.** Jun 2026. arXiv:2606.04329. [abs](https://arxiv.org/abs/2606.04329) · [secondary summary](https://theweatherreport.ai/posts/agent-poison-systematic-study/). **[abstract]** (class details and 85.17% / 50.46% ASR from snippets and a secondary blog). Defines "Salience-Driven Compaction Poisoning". **⚠ CONFLICT (finding):** MPBench's repetition-based salience attack reportedly succeeds, while Compaction Laundering finds that repeating a line 4× lowers salience and execution to 0/5 (different settings: paraphrases vs identical lines, different agents). (AR)
- **MemPoison.** arXiv:2607.14651. [HTML v1](https://arxiv.org/html/2607.14651v1). **[snippet]**. Hierarchical-notes memory partly weakens injections; flat-chunk memory most vulnerable. (AR)
- **State Contamination / "memory laundering".** arXiv:2605.16746. [PDF](https://arxiv.org/pdf/2605.16746). **[snippet]**. Summarization strips toxicity markers but keeps harmful framing. (AR)
- **Memory-security survey.** arXiv:2604.16548. [HTML v1](https://arxiv.org/html/2604.16548v1). **[snippet]**. Argues (without measuring) that poisoned entries may rise under compression. (AR)
- **"Governance Decay."** No ID. **[named only]** (paper not located; seen through [Unite.ai](https://unite.ai/ai-agents-can-remember-rules-and-still-break-them-after-compression)). Compaction silently removes standing rules; restoring them does not guarantee compliance. (AR)

*Training against interpretability signals*
- **Bailey et al. Obfuscated Activations.** ICLR 2026. arXiv:2412.09565. [abs](https://arxiv.org/abs/2412.09565) · [ICLR](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ed687a5f52b651b19e7c18f702907b8b-Abstract-Conference.html). **[snippet]** (plus memory). Probe recall 100% → 0% at 90% jailbreak rate; evasions still found after 70 attack–defense rounds. (AR)
- **"Alignment via Training Against Probes Without Losing Monitorability."** arXiv:2609.38645. [HTML v1](https://arxiv.org/html/2609.38645v1). **[snippet]**. Continuously refit probes preserve monitorability; with frozen probes the loss can reach zero without behavioural change. (AR)
- **Mechanistic shaping.** arXiv:2611.07071. [bytez](https://bytez.com/docs/arxiv/2611.07071/paper). **[snippet]**. A frozen-initial-policy difference-of-means reward beats refit probes. (AR)
- **Monitor-based reward-hacking interventions.** arXiv:2611.09828. [PDF](https://arxiv.org/pdf/2611.09828). **[snippet]**. Mean-pooled or last-token probes are evaded as outputs grow longer. (AR)
- **Gupta & Jenner. RL-Obfuscation.** No ID. [LessWrong](https://www.lesswrong.com/posts/tEFD2bgNWZ6XcurKA/the-most-forbidden-technique-is-not-always-forbidden-1). **[snippet]**. About 30% of evasion persists under token-forcing. (AR)

*Activation monitors for agents and summarizers*
- **"Beyond the Black Box: Interpretability of Agentic AI Tool Use."** arXiv:2605.06890. [PDF](https://arxiv.org/pdf/2605.06890). **[snippet]**. SAE Tool-Need / Tool-Risk probes before each action (GPT-OSS 20B); a raw residual probe is a strong baseline. (AR)
- **Molinari & Bettineschi. "Multi-Agent Collusion and the J-Space" (J-PACT).** Nov 2026. arXiv:2611.02153. [abs](https://arxiv.org/abs/2611.02153). **[abstract]**. 86% of colluding agents represent concealment in J-space; unsupervised J-PACT keeps 85% of supervised AUROC above chance. (AR)
- **ProbGuard.** arXiv:2508.00500. [HTML v3](https://arxiv.org/html/2508.00500v3). **[snippet]**. Markov-chain runtime monitor on behavioural traces. (AR)
- **Zhou et al. "What Matters to an LLM? … Summarization."** arXiv:2602.00459. [HTML v1](https://arxiv.org/html/2602.00459v1). **[snippet]**. Linear probes predict tokens treated as important while summarizing; the closest precedent for reading a compressor's internals. (AR)

### (l) Jacobian-lens follow-ups and lens mathematics (round 2)

Also relevant, with entries in (e): Ostrow et al. (2610.31955), Wang & Reid looped transformers (2609.01924), dlouapre, Tuned Lens; in (d): AtP\*, Nanda attribution patching.

*J-lens variants and theory*
- **Yan, Ding, Tan, Chen, Wang, Li, Ling. "Short Horizons and Sparse Concepts: a Mathematical View of the Readout in the J-lens."** Aug 2026. arXiv:2608.25347. [abs](https://arxiv.org/abs/2608.25347) · [HTML](https://arxiv.org/html/2608.25347). **[partial full text]**. Jacobian energy is sparse and short-horizon; top-j energy pairs raise ICR 18.71 → ~22 on Qwen3-8B; removing the diagonal hurts. Selection by energy, not distance. With Ostrow et al., makes the horizon-weighted lens **partial**. (LM)
- **Mackey, Rinderspacher, Franaszczuk, Boothe. "How to track your tangent space: the geometry of the linear representation hypothesis."** Oct/Nov 2026. arXiv:2611.34986. [abs](https://arxiv.org/abs/2611.34986). **[abstract]**. On/off-manifold decomposition and an analytic tangent-native J-lens. (LM)
- **Raphael Khalid. "H-space: searching for the second-order workspace of LLMs."** GitHub, Oct 2026, not peer reviewed. [github.com/RaphaelKhalid/hspace](https://github.com/RaphaelKhalid/hspace). **[partial full text]** (README read in full). Mean H-lens (context-averaged Hessian) on Qwen3.5-0.8B and Qwen3.6-27B; preregistered Run 1 failed; "no J-like H-space was found"; no binding tests. (LM)
- **Andrew Kiruluta. "Probing the Formation and Dynamics of J-Space in Language Models."** ResearchGate preprint, 2026. [ResearchGate](https://www.researchgate.net/publication/410399813_Probing_the_Formation_and_Dynamics_of_J-Space_in_Language_Models). **[snippet]** (fetch blocked, 403). Reportedly a subspace-restricted Hessian, a path-conditioned sequence lens and binding diagnostics; may overlap the binding-lens idea. (LM)
- **Golden. "Large Language Models are Locally Linear Mappings."** 2025. arXiv:2505.24293. [abs](https://arxiv.org/abs/2505.24293). **[from memory, not re-fetched]**. Exact per-input detached Jacobian. (LM)
- **Pal, Sun, Yuan, Wallace, Bau. "Future Lens: Anticipating Subsequent Tokens from a Single Hidden State."** CoNLL 2023. arXiv:2311.04897. [abs](https://arxiv.org/abs/2311.04897). **[abstract or snippet]**. Learned fixed-offset future readout, non-Jacobian. (LM)
- **"Large Language Models as Nonlinear Dynamical Systems: The Three Clocks of Depth, Training, and Generation."** arXiv:2611.21983. [PDF](https://arxiv.org/pdf/2611.21983). **[snippet]**. Per-layer Jacobian top singular values by power iteration. (LM)
- **"Transformer Alignment in Large Language Models."** arXiv:2407.07810. [HTML v1](https://arxiv.org/html/2407.07810v1). **[snippet]**. Residual-Jacobian spectra across 38 LLMs. (LM)
- **"Geometric Dynamics of Signal Propagation Predict Trainability of Transformers."** arXiv:2403.02579. [HTML v1](https://arxiv.org/html/2403.02579v1). **[snippet]**. Lyapunov exponents at initialization. (LM)
- **Janizek, Sturmfels, Lee. Integrated Hessians, "Explaining Explanations: Axiomatic Feature Interactions for Deep Networks."** JMLR 2021. arXiv:2002.04138. **[from memory, not re-fetched]**. (LM)
- **Tsai, Yeh, Ravikumar. "Faith-Shap: The Faithful Shapley Interaction Index."** JMLR 2023. arXiv:2203.00870. **[from memory, not re-fetched]**. (LM)

*Lenses through bottlenecks and across models*
- **Wang et al. "J-Comm: Jacobian-Guided Latent Communication between LLM Agents."** Oct 2026. arXiv:2610.32871. [HTML](https://arxiv.org/html/2610.32871). **[partial full text]**. Sends top-32 J-lens token IDs and values; the receiver writes through its own lens anchors with a ridge solve D = (BBᵀ + λI)⁻¹B (λ = 1e-3), no whitening; works across tokenizers. Makes the cross-model lens interface **largely done**. (LM)
- **Murphy and Brostow. "The Platonic Representation Hypothesis in Jacobian-Space: Language and Vision Models Agree Approximately Up to a Rotation."** Nov 2026. arXiv:2611.33304. [abs](https://arxiv.org/abs/2611.33304). **[abstract]**. A single rotation maps J-spaces across models and transfers steering vectors. (LM)
- **Li, Wang et al. "Large Language Model as Token Compressor and Decompressor."** 2026. arXiv:2603.25340. [abs](https://arxiv.org/abs/2603.25340). **[snippet]**. Gumbel-Softmax straight-through discrete Z-tokens; the relaxation precedent for a lens through a text channel. (LM)
- **arXiv 2609.27248** (title not given). [PDF](https://arxiv.org/pdf/2609.27248). **[snippet]**. Mentions ICAE / AutoCompressor / gist-type soft-context compressors. (LM)
- **"Says Left, Reaches Right": J-lens VLA follow-up.** arXiv:2611.41640. [PDF](https://arxiv.org/pdf/2611.41640). **[snippet]**. Lens swaps flip what a hybrid VLA reports but not its actions; motivates swap-consistency training. (OT)
- **Lindsey et al. "Sparse Crosscoders."** transformer-circuits 2024. No ID. **[from memory, not re-fetched]**. (LM)
- **Oozeer et al. "Activation Space Interventions Can Be Transferred Between LLMs."** 2025. arXiv:2503.04429. **[from memory, not re-fetched]**. (LM)
- **Chen et al. "Transferring Features Across Language Models With Model Stitching."** 2025. arXiv:2506.06609. **[from memory, not re-fetched]**. (LM)

*Covariance-aware and transport-based editing*
- **Belrose et al. LEACE, "Perfect linear concept erasure in closed form."** NeurIPS 2023. arXiv:2306.03819. **[from memory, not re-fetched]**. (LM)
- **Singh et al. MiMiC, "Representation Surgery: Theory and Practice of Affine Steering."** ICML 2024. arXiv:2402.09631. **[from memory, not re-fetched]**. (LM)
- **Rodriguez et al. AcT, "Controlling Language and Diffusion Models by Transporting Activations."** 2024. arXiv:2410.23054. **[from memory, not re-fetched]**. (LM)
- **Rodriguez et al. LinEAS, "End-to-end Learning of Activation Steering with a Distributional Loss."** 2025. arXiv:2503.10679. **[from memory, not re-fetched]**. (LM)

*Dictionary learning near J-space*
- **Farnik, Lawson, Houghton, Aitchison. "Jacobian Sparse Autoencoders: Sparsify Computations, Not Just Activations."** ICML 2025 (PMLR 267). arXiv:2502.18147. [abs](https://arxiv.org/abs/2502.18147) · [PMLR](https://proceedings.mlr.press/v267/farnik25a.html). **[abstract or snippet]**. A different object from an SAE on J_l h; the name "JSAE" is taken. (LM)
- **Braun, Taylor, Goldowsky-Dill, Sharkey. End-to-end SAEs, "Identifying Functionally Important Features with End-to-End Sparse Dictionary Learning."** 2024. arXiv:2405.12241. **[from memory, not re-fetched]**. (LM)
- **"Beyond SAEs: Consistent Concept Discovery with Sparse Coding."** arXiv:2610.23801. **[snippet]** (title only; not read). (LM)

*Implementations, commentary and secondary write-ups*
- **idhantgulati/j-lens.** Minimal J-lens on Qwen3.5-4B. [GitHub](https://github.com/idhantgulati/j-lens/blob/main/README.md). **[snippet]**. (OT)
- **ndrew1337/j-lens-steering.** Steering along J-lens vectors, the simple baseline. [GitHub](https://github.com/ndrew1337/j-lens-steering). **[snippet]**. (LM)
- **NullLabTests/jlens-workspace.** Lists SAE training as future work. [GitHub](https://github.com/NullLabTests/jlens-workspace). **[snippet]**. (LM)
- **TransformerLens `jacobian_lens_decomposition` docs.** Decomposes SAE directions into J-lens vectors. [docs](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.tools.analysis.jacobian_lens_decomposition.html). **[snippet]**. (LM)
- **Dehaene and Naccache. Workspace commentary on Gurnee & Lindsey.** [unicog.org PDF](https://unicog.org/wp_2025/wp-content/uploads/2026/07/Dehaene-and-Naccache-Workspace-commentary-on-Gurnee-Lindsey-June-2026.pdf). **[snippet]**. (OT)
- **LessWrong critique: GPT-2-small replication of the workspace tests.** [LessWrong](https://www.lesswrong.com/posts/GeKveaNdruATcj2Fj). **[snippet]**. Passes 4 of 5 tests; argues they may follow from how the J-lens is built. A different post from the LessWrong analysis in (e). (SW)
- **AlphaSignal. "How Anthropic's Jacobian lens reads…"** Substack. [alphasignalai.substack.com](https://alphasignalai.substack.com/p/how-anthropics-jacobian-lens-reads). **[snippet]**. Secondary source for 59% vs 5% and the fixed-circuit caveat. (AR)
- **jspace.com. "Emergent workspace in LLMs 2026."** [jspace.com](https://jspace.com/emergent-workspace-in-llms-2026-j-space-jacobian-lens-and-the-future-of-internal-reasoning/). **[snippet]**. Lists Goodharting on J-lens metrics as a risk. (AR)
- **learnmechinterp: Jacobian lens guide.** [learnmechinterp.com](https://learnmechinterp.com/topics/jacobian-lens/). **[snippet]**. The first-order lens misses gated or nonlinear concepts and is context-independent. A different page from the logit-lens guide in (e). (LM)

---

## 3. To check

### (i) Specific works: what to verify

*Conflicts to resolve*
- [ ] **REMORY**: confirm whether arXiv 2610.11287 (TC) is the REMORY paper. KV found only a paywalled Substack post and no ID.
- [ ] **arXiv 2602.03784**: confirm the title ("Fix the Structural Bottleneck" in TC, "ComprExIT" in LI) and that both method descriptions refer to the same paper. Also check that it is really the source of the Wingate et al. 2022 summary.
- [ ] **arXiv 2606.22953**: confirm the canonical title ("Plans Don't Persist" vs "Plans Fade Fast: Why Context Management Is Load-Bearing for LLM Agents").
- [ ] **"The Attribution Blind Spot"**: resolve 2605.26778 vs 2610.09493 (versions, or two papers).
- [ ] **J-lens paper ID 2607.15495**: CP flagged it as unverified. Confirm it on arXiv. It is used throughout and in R.

*Closest priors, read partially or through a summarizing tool*
- [ ] **PaMER (2609.27286)**: find the label/teacher definition of the "Recent2 decision-distillation" heads (CP: unverified). Check the quotes character by character, since the summarizing fetch tool was used. Look for a code release. Do the "full read of PaMER's companion probes" that R lists.
- [ ] **ICLR (2609.29875)**: read the last ~8k characters of the appendix. Reconcile the Table 2 18.5% processed-token reduction with the 25.5/14.4/33.3% figures. Look for a code release.
- [ ] **EVOKE**: read the j-space source code for the exact J-lens readout formula and ridge targets. Find the definition of "fact-AUC". Find the date of the DEV post. Check whether the probe is evaluated over repeated eviction rounds.
- [ ] **J-lens paper (2607.15495)**: read the remaining ~70% (from ~100k of 336k characters), including the appendices, for any mention of compression, summarization or a lens-based loss.
- [ ] **anthropics/jacobian-lens repo**: confirm it exists (LI did not).
- [ ] **KVgrad (OpenReview cg1wTCJjjk)**: get past the captcha. Read the exact score formula. Does it use per-sample backprop or any averaged Jacobian?
- [ ] **FOCUS (2609.37590)**: a full read (R).
- [ ] **AT2, Compaction Cliff, Jumle, Plans Don't Persist, Yao et al.**: R says their "does not do X" claims are abstract-level. Read the full texts before relying on those negative claims.
- [ ] **Plans Don't Persist (2606.22953)**: full text (TC).
- [ ] **PAIR (2609.36526)**: full text (TC).
- [ ] **Knowledge Objects (2603.17781)**: fetch it, since it is snippet only. Get the title and verify the "over half of constraints gone after 3 rounds" claim.
- [ ] **Rate–distortion (2607.08032)**: full text, including the "reference experiment" and whether there is any repeated-compaction measurement.
- [ ] **REALM (2609.16053), Human-Inspired Memory (2605.08538)**: full texts, for any internal-signal reconsolidation or repeated-compaction experiments.

*Method details not confirmed*
- [ ] **Memory Inception (2605.06225)**: did it test multi-session agent facts?
- [ ] **LooComp (2603.09222)**: do the LOO labels train the encoder?
- [ ] **Shapley Context Pruning (2607.16209)**: what is the value-function training target?
- [ ] **ContrastKV (ACL 2026 long 417)**: are the ~10 questions model-generated, and how do they enter the score?
- [ ] **IG-Lens (2606.29693)**: does it support a counterfactual (turn-removed) baseline?
- [ ] **Mosafer (2610.04316)**: is the training-time penalty computed in J-space?
- [ ] **Jacobian Scopes**: find its own arXiv ID (only seen through 2601.16407).
- [ ] **LessWrong J-lens analysis**: check the "averaged Jacobian nearly full-rank" claim, a risk for J-weighted subspaces.
- [ ] **MemDream (2609.34545)**: how are the probing queries generated?

*Named or unlocated works never checked*
- [ ] **PCC (ACL 2025)**: locate and verify it.
- [ ] **Claude/Codex compaction documentation**: not verified (TC).
- [ ] **Anthropic Managed Agents "Dreams"**: verify from a primary source (only seen in the survey 2606.24937).
- [ ] **TracLLM and AttnTrace** (2025 long-context attribution): check whether either reports a pruning or compression application.
- [ ] **Titans**: check against surprise-gated encoding (CF).
- [ ] **RAPTOR-style hierarchical summarization**: check against successive-refinement summaries (idea D in CF).
- [ ] **MemGPT/Letta, Generative Agents reflection, A-MEM**: re-verify as consolidation and hierarchy priors (CF).
- [ ] **KV-Distill, Activation Beacon, ICAE family**: check for intermediate-layer losses (LI).
- [ ] **INSIDE, SAPLMA**: check probe-based hallucination detectors for summarization (LI).
- [ ] **Expected Attention (Devoto et al., 2025), LightMem, Ren et al. 2024, Wingate et al. 2022, Kwon et al. 2022, CALM, SliceGPT**: get IDs and verify, since each was seen only through another source.

*Classic or background citations to spot-check before citing*
- [ ] Every **[from memory, not re-fetched]** entry above. That covers the LLMLingua family, Selective Context, gist/ICAE/AutoCompressors/500x/xRAG, MemGPT, MemoryBank, ReadAgent, recursive summarization (2308.15022), A-MEM, Mem0, H2O, StreamingLLM, Scissorhands, FastGen, SnapKV, PyramidKV, Ada-KV, Quest, KIVI, ChunkKV, Eigen Attention, FWSVD, CAA, ICV, Function Vectors, task vectors, MemoryLLM, M+, Titans, LM2, Memory Layers, Activation Beacon, Koh & Liang, Grosse et al., TRAK, DataInf, LoGra, LayerSkip, Patchscopes, SelfIE, PASTA, AgentPoison and MINJA. Check IDs, authors and venues.
- [ ] Every **[snippet]** entry in KV (marked "S" there). KV says to check them before citing in a paper.

*Resolved within the notes (no action needed; listed so they are not redone)*
- RECOMP's extractive labels (AI gap): CP confirmed them as end-LM log-likelihood, or exact match for QA.
- Whether PaMER's "state-guided compression" gates turn-level keeps (TC, CF gaps): CP found it is per step and used only to trigger compression. What is kept is a fixed Recent2 rule.
- The ICLR 0.844 AUROC (CF said unverified): CP confirmed it in the full text.

*Round 2: conflicts to resolve*
- [ ] **Causal Proxy Models (2209.14279)** (round 2): venue ICML 2022 (search summary) vs ICML 2023 (SW's memory).
- [ ] **Steering vectors for summarization (2505.24859)** (round 2): SW gives "ICML 2025 / EACL 2026 Findings"; LI and AR give Findings of EACL 2026 only.
- [ ] **MPBench (2606.04329) vs Compaction Laundering (2610.29869)** (round 2): repetition-based salience attacks reportedly succeed in MPBench but lower salience and execution in Laundering E13. Read both protocols (paraphrase vs identical repeats, agents).
- [ ] **Compaction Cliff vs Compaction Laundering** (round 2): genuine rules decay (53% → 10%) while injected claims stay flat over 5 rounds; the setups differ, so the asymmetry is not controlled.
- [ ] **Looped transformers (2609.01924)** (round 2): SW's fetch showed no title or authors; confirm Wang & Reid.
- [ ] **J-space ~10% of variance (2610.31955)** (round 2): LI (snippet) and AR (from its brief) cite it; LM read ~100k characters of Ostrow et al. and does not mention it. Confirm in the full text.

*Round 2: partial reads and unverified details*
- [ ] **J-lens paper (2607.15495)** (round 2): read §3.2 "directed modulation", §6 post-training and §9 limitations (OT); check whether later sections compare text edits with J-space edits (SW); verify "J-space not involved in simple fact recall" and the fixed-circuit caveat from the primary source, not AlphaSignal (AR).
- [ ] **ST-OPSD (2610.34005), ACSD (2609.38342)** (round 2): full texts; is the steering per-input or adaptive?
- [ ] **LatentQA (2412.08686)** (round 2): verify the steer-through-decoder claim; were control experiments distilled into weights?
- [ ] **"Grounding Memory Summarization in Utility Intent" (2609.33417)** (round 2): title only; read it.
- [ ] **CRL (2602.10437), PGS (2607.27574)** (round 2): full texts and follow-ups; does any distill learned policies into weights?
- [ ] **Learning to Steer LLM Agents (2610.22316)** (round 2): are interventions on activations or on context?
- [ ] **MAIA, LAT (Casper 2403.05030, Sheshadri 2407.15549), ReFT** (round 2): re-verify; check for any interpretability agent that trains its target through edits.
- [ ] **PSR (2605.03907), Cheng & Kriegeskorte (2606.03093)** (round 2): full texts; effect sizes and any formal indirect/direct-effect decomposition.
- [ ] **ActGCG (2611.17481)** (round 2): exact layers, positions, loss and success rates.
- [ ] **GCAD multi-turn KV-cache contamination paper** (round 2): seen only in a search summary (turn-10 trait expression 78.0 → 93.1); locate the URL.
- [ ] **Programmable Semantic Interventions (2611.21307)** (round 2): title only; check overlap with swap-based training.
- [ ] **Casper 2403.05030 and LAT follow-ups beyond LATPC** (round 2): fetch.
- [ ] **MPBench (2606.04329)** (round 2): full text; the compaction-poisoning protocol, number of rounds, 85.17% (snippet) and 50.46% (secondary blog).
- [ ] **Compaction Cliff (2608.22752)** (round 2): fetch the primary paper to verify SafetyMargin (0.93 recall), Sonnet 4.6 and the 20 configurations (AR used secondary blogs).
- [ ] **"Governance Decay"** (round 2): locate the paper (seen only via Unite.ai).
- [ ] **Bailey et al. (2412.09565), RL-Obfuscation** (round 2): full reads. **2609.38645, 2611.07071**: beyond snippets.
- [ ] **Ostrow et al. (2610.31955)** (round 2): read the last ~38k characters (possible ω-lens experiments).
- [ ] **Yan et al. (2608.25347)** (round 2): Figure 2 (energy vs horizon).
- [ ] **Kiruluta preprint** (round 2): get the PDF (403 on ResearchGate); its binding diagnostics may overlap the binding-lens idea.
- [ ] **J-Comm (2610.32871)** (round 2): does it evaluate reading the other model's workspace, beyond message injection?
- [ ] **Three Clocks (2611.21983)** (round 2): does it build iterated-generation Jacobians?
- [ ] **arXiv 2609.27248** (round 2): get the title.
- [ ] **Mackey et al. (2611.34986), Murphy & Brostow (2611.33304), J-PACT (2611.02153)** (round 2): abstract only; full texts before relying on them.
- [ ] **"Beyond SAEs" (2610.23801)** (round 2): title only; read it.
- [ ] **Round 2 [from memory, not re-fetched] entries** (round 2): LUPI, Askell et al., Snell et al., ReFT, MAIA, CEBaB, Lindsey 2025 introspection, Golden (2505.24293), Integrated Hessians, Faith-Shap, LEACE, MiMiC, AcT, LinEAS, end-to-end SAEs, Sparse Crosscoders, Oozeer et al., Chen et al. model stitching. Check IDs, authors and venues.

### (ii) Searches not yet run, and recommended follow-ups

- [ ] Google Scholar "cited by" sweep on **PaMER, arXiv 2609.27286** (R).
- [ ] Google Scholar "cited by" sweep on the **J-lens paper, arXiv 2607.15495** (LI, R).
- [ ] Google Scholar "cited by" sweep on **DistillLens, arXiv 2602.13567** (LI).
- [ ] Direct **OpenReview** search, including lens-based losses in summarization and submissions (TC, LI, CF, R).
- [ ] Direct **ACL Anthology** search, including lens-based losses in summarization (TC, LI, CF, R).
- [ ] Direct **Semantic Scholar** search (TC, CF, R).
- [ ] Direct **Google Scholar** search (TC).
- [ ] **Alignment Forum** search; LessWrong was reached only through the Gurnee post (LI).
- [ ] Re-sweep **Oct–Dec 2026 preprints**, which may be under-indexed (CF, R).
- [ ] "compression chain attribution" (AI, R).
- [ ] "summary of summary information loss attribution" (AI).
- [ ] "steering compressor keep decisions probe" (AI, R). AI idea B was never searched specifically.
- [ ] "incremental conditional leave-one-out streaming context" (AI).
- [ ] RL / reward-shaping queries for summarizers trained on probe signals (KV, R).
- [ ] "knows but doesn't say": latent-knowledge vs output gap in summarization (KV).
- [ ] "implicit gradient descent" plus influence functions: a second-order or Hessian activation-space in-context influence (AI).
- [ ] "tuned lens KV budget" (KV).
- [ ] "probe-based layer budget" (KV).
- [ ] A dedicated search on **compaction survival as an injection or attack objective**, and probe-based defenses for it (TC, R).
- [ ] A dedicated search for **J-lens used for attribution or compression**, beyond the single "Jacobian lens global workspace" query (AI).
- [ ] **Attribution graphs / circuit tracing** used to guide compression (LI).
- [ ] **Hierarchical / RAPTOR-like** summarization vs successive-refinement memory (CF).
- [ ] **Probe-based hallucination detectors for summarization** (INSIDE, SAPLMA) in depth (LI).
- [ ] TracLLM and AttnTrace, individually (AI).
- [ ] Direct **OpenReview, ACL Anthology and Alignment Forum** searches for overseer-style activation training (round 2, OT).
- [ ] IIT / DAS-style training on a **logit-lens, tuned-lens or J-lens basis**: one query found nothing; a wider search is needed before claiming absence (round 2, OT).
- [ ] "logit lens / tuned lens target prompt optimization" (round 2, SW).
- [ ] "minimal edit adversarial representation target"; a J-lens-targeted text optimisation after July 2026 may exist (round 2, SW).
- [ ] LAT papers on **Alignment Forum / LessWrong**, and more than one **J-lens-specific adversarial-training** search (round 2, AR).
- [ ] **USENIX / CCS / S&P 2025–2026** proceedings for memory poisoning and compaction survival (round 2, AR).
- [ ] **Latent or activation signatures** for compaction survival (no hit in the broad searches) (round 2, AR).
- [ ] **Alignment Forum / LessWrong** posts on monitoring agent memory, and Anthropic's own J-lens monitoring results (round 2, AR).
- [ ] Gradient attribution through chain-of-thought or generated text: "attribution through sampled tokens", "gradient of answer w.r.t. CoT" (round 2, LM).
- [ ] "mixture of linear maps lens" and "piecewise-linear logit lens" (round 2, LM).
- [ ] "whitened steering vector Mahalanobis minimum norm activation edit" (round 2, LM).

---

## 4. Searches already run

Exact queries as recorded in each notes file. Some files also refer to further searches without giving their text. R reports more than 70 searches and fetches in total.

**text_compaction.md** (about 20 search/fetch calls on 2026-12-13; general web search)
- "recursive summarization information loss multiple rounds drift agent memory compaction"
- "iterated summarization fixed point convergence concept retention per round probe representation decay LLM"
- "LLM telephone game iterated transmission attractors fixed point repeated rewriting"
- "probe hidden states reward train context compressor reinforcement learning"
- "model knows which context is important probe but fails to use it compression 'knows' gap hidden states memory agent"
- "interpretability-guided reward probe-based reward RL language model training 2025 2026"
- "Patchscopes SelfIE decode hidden states as memory summary context compression"
- "self-interpretation decoded latent memory text agent 'verbalize' hidden states replace summary compaction"
- "activation verbalizer LatentQA decode activations natural language summary context memory 2026"
- "activation steering verify constraint preserved after summarization agent memory probe instruction representation"
- "prompt compression using LLM internal attention hidden states to select tokens 2025"
- "Zerhoudi compaction cliff" (failed to surface the paper; another query found it)

**kv_latent_memory.md** (about 17 search/fetch calls)
- "Fisher-weighted PCA KV cache low-rank compression"
- "Jacobian-weighted PCA hidden states compression language model sensitivity subspace"
- "hybrid text summary latent memory vectors agent context compression"
- "layer-wise KV cache budget allocation interpretability logit lens"
- "global workspace layers KV cache compression Jacobian lens"
- "linear probe hidden states predict which context needed later, guide summarization or context pruning agent"
- "steering vectors as memory long conversation facts activation injection"
- "in-context vectors task vectors persistent instructions multi-turn conversation memory replace prompt"

**attribution_influence.md** (21 searches and fetches)
- "query-agnostic context compression synthetic questions memory agent"
- "memory agent generate anticipated future questions to decide what to remember"
- "KV cache eviction or context pruning using synthetic generated questions expected importance query-agnostic"
- "in-context influence functions activation space context tokens attribution LLM"
- "redundancy-aware context attribution Shapley interactions duplicated facts leave-one-out fails"
- "influence of in-context demonstrations influence functions ICL example selection"
- "Jacobian lens global workspace" (named in the text; the exact string may differ)

**lenses_interpretability.md** (14 searches; full log)
1. `"Verbalizable Representations Form a Global Workspace in Language Models"`
2. `Jacobian lens global workspace transformer-circuits 2026`
3. `logit lens loss training objective intermediate layers distillation`
4. `sparse autoencoder features guide prompt compression OR summarization faithfulness`
5. `interpretability-guided context compression hidden states keep tokens probe attention LLM 2025 2026`
6. `context compression hidden state alignment loss compressed vs full context intermediate layers distillation`
7. `logit lens OR tuned lens token importance prompt compression summarization`
8. `activation steering summarization coverage OR focus steering vectors summarizer`
9. `Jacobian lens J-space compression OR summarization OR memory follow-up arXiv 2026`
10. `LatentQA OR Patchscopes OR SelfIE used as training signal reward loss steering`
11. `summarization faithfulness metric hidden representations internal states information loss compression evaluation`
12. `sparse autoencoder RAG context pruning OR KV cache eviction features interpretability-guided`
13. `activation-matching context distillation compressed prompt teacher full context student hidden states gist ICAE 500xCompressor`
14. `"logit lens" loss term fine-tuning early exit OR "tuned lens" regularizer training`
- Fetched: the transformer-circuits workspace paper (first ~100k of ~336k characters), and the abstracts of 2609.01924, 2610.04316, 2601.03066 and 2602.13567.

**cross_field_ideas.md**
- "Fisher information token importance context compression elastic weight consolidation context"
- "Fisher information token pruning LLM prompt Fisher saliency context selection"
- "gradient attribution guided summarization memory compaction 'which tokens' downstream answer sensitivity agent" (extended)
- "error-correcting redundant encoding LLM memory repeated summarization robustness successive refinement"
- "LLM iterative summarization telephone game degradation transmission chain"
- "attractor cycles iterative paraphrasing LLM fixed point"
- "rate-distortion prompt compression fundamental limits black-box language models"
- "memory reconsolidation LLM agent arXiv"
- "linear probe hidden states predict future relevance context compression memory agent" (extended)
- "logit lens OR Jacobian lens OR tuned lens summarization memory compression agent keep"
- Abstracts fetched: 2609.29875, 2609.27286, 2607.08032, 2607.17621, 2609.16053, 2605.12978, and the DEV.to J-lens post.

**closest_priors_fulltext.md** (fetches only, no searches)
- arXiv HTML v1 of 2609.27286 (characters 0–100k and 100k–130k).
- arXiv HTML v1 of 2609.29875 (characters 0–100k of 108k).
- The EVOKE GitHub README (rendered and raw), the j-space README, and the DEV post.
- The RECOMP PDF (arxiv.org/pdf/2310.04408), converted to text locally.

*Round 2* (`research_notes/Thought swap training experiments/`)

**overseer_training.md** (web search, Dec 2026)
- "steering vector distillation into weights fine-tuning internalize activation steering"
- "reinforcement learning policy activation steering interventions reward downstream task LLM"
- "Gurnee Verbalizable Representations Form a Global Workspace Jacobian lens follow-up training"
- "privileged information teacher intervenes on student hidden activations distillation LLM"
- "interchange intervention training IIT DAS causal abstraction training language models steerable"
- "Activation Oracles LatentQA steering decoder train model activations 2025"
- "HyperSteer hypernetwork steering vectors; persona vectors preventative steering fine-tuning"
- "overseer model edits another model's activations to train it, latent teacher distillation 2026"
- "fine-tuning LLM to be faithful to concept interventions in activations, training steerability causal faithfulness concept swap"
- "persona vectors preventative steering during fine-tuning Chen Anthropic 2025"
- "answer-conditioned steering vector teacher distilled into student, hindsight activation steering self-distillation reasoning"

**swaps_text_vs_latent.md** (10 web searches and 6 fetches, one a 404)
- "AxBench steering vs prompting sparse autoencoders"
- "steering vs prompting same mechanism internal representations comparison 2025"
- "does steering reproduce prompting effect mediation analysis instruction vs activation steering mechanism"
- ""Steer Like the LLM" activation steering mimics prompting arXiv"
- "optimize prompt to match steering vector activation target"
- "prompt optimization maximize SAE feature activation discrete text elicitation"
- "steering effect persistence re-reading own generated text activation intervention decay"
- "activation steering summary persistence iterative summarization concept survives reread latent intervention"
- "multi-turn steering persistence conversation trait decay StTP StMP"
- "counterfactual data augmentation via representation interventions training causal proxy model"
- "Causal Proxy Models CEBaB counterfactual approximation interchange intervention training"

**adversarial_and_risks.md** (about 20 tool calls, through 2026-12-13)
- "latent adversarial training interpretable feature basis SAE perturbations"
- "targeted latent adversarial training Sheshadri SAE feature space semantic perturbation adversary concept-level"
- "ReFAT refusal feature adversarial training follow-up 2025 2026 concept ablation adversary"
- "adversary model generates steering vectors latent attack learned attacker network LLM adversarial training"
- "\"feature-space\" adversarial training sparse autoencoder LLM robustness SAE latent perturbation defense 2026"
- "Jacobian lens J-space swap concept monitor adversarial 2026"
- "memory poisoning LLM agent survives summarization compaction persistence"
- "\"Salience-Driven Compaction Poisoning\""
- "MINJA AgentPoison memory injection attack agent instruction persists after summarization consolidation"
- "\"Compaction Cliff\" agent safety rules compaction"
- "activation monitor LLM agent long-horizon tasks probe runtime monitoring"
- "summarization information loss detection hidden states probe monitor which facts dropped LLM"

**lens_math_variants.md** (about 18 searches and fetches)
- "Jacobian lens global workspace follow-up long-range horizon future tokens arXiv 2026"
- "differentiable text bottleneck summary Gumbel-softmax gradient through compressor reader LLM context compression attribution"
- "Lyapunov exponents transformer residual stream Jacobian singular values layers"
- "repeated summarization iterated compression information decay dynamical system LLM memory fixed point Jacobian"
- "Jacobian lens Hessian second-order interaction binding J-space"
- "Jacobian lens input-dependent conditional local Jacobian steering optimal transport J-space" (OT hits unrelated: 2303.11793, an adversarial defense, and a diffusion paper)
- "Jacobian sparse autoencoders sparsify computation Farnik 2025"
- "sparse autoencoder trained on Jacobian lens projection J-space dictionary learning output-causal features"
- Fetched (partial HTML): 2610.31955, 2608.25347, 2610.32871; the H-space README; the Kiruluta ResearchGate page failed (403).
