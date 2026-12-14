# Closest prior works, read at full-text level: PaMER / ICLR (Wang et al.), EVOKE (Shrestha), RECOMP (Xu, Shi, Choi)

Our ideas, for reference:
- (1) Train or steer the compressor with a per-source-turn probe on its own residual stream, or with signed causal-attribution labels, used as a reward or distillation target, so it keeps what it already "knows" matters.
- (2) Use the Jacobian lens to read and check what the compressed memory keeps across repeated rounds of compaction.

How each source was read:
- 2609.27286: arXiv HTML v1, all of it (two fetches, characters 0-100k and 100k-130k, which includes the appendix).
- 2609.29875: arXiv HTML v1, characters 0-100k of 108k. The last ~8k (the end of the appendix) was not read.
- EVOKE: GitHub README (rendered page and raw), the j-space companion README, and the DEV post. I did not read the source code.
- RECOMP: the PDF from arxiv.org/pdf/2310.04408, converted to text locally. I read §2, §3, §4 and Appendix Figures 6-7 directly.

Caveat on method: the arXiv HTML pages, the READMEs and the DEV post were read through a summarizing fetch tool. Quotes from those sources are what that tool returned, and I did not check them character by character. The RECOMP quotes were checked against the extracted PDF text.

## Q1. Wang et al., "Memory Control Signals Emerge Before Action in Long Horizon Agents" (PaMER), and the companion ICLR paper

### Takeaway
The PaMER probe reads one vector per agent step: the last input token of a separate frozen Qwen3.5-9B, just before each action. It does not read per source turn or per span. It is used to decide when to compress, not which spans to keep. It is never used as a reward, and it is never compared with what the summarizer keeps. Compaction does repeat over many rounds. The companion ICLR paper ranks reasoning blocks by frozen-proxy entropy. Its probe and its activation patching are analysis only.

### Cited Findings
**Citation (paper 1):** Mingxuan Wang, Guorun Yao, Fei Luo, Yinglong Guo, Chao Ning, Bo Wang, Hongyue Chen, Yanbiao Ma, Jungong Han. "Memory Control Signals Emerge Before Action in Long Horizon Agents." arXiv:2609.27286, submitted 23 Sep 2026 — [abs](https://arxiv.org/abs/2609.27286), [HTML](https://arxiv.org/html/2609.27286v1)

- **What is probed (per step, not per span).** The probe reads the hidden state at the final input position, just before each agent action. Quotes: "For each decision point, we extract the model state immediately before the next action." and "The final input position is consistently more informative than mean pooling." It probes blocks 4 to 32 and the final normalized state. The main readout is a linear probe, with a one-hidden-layer MLP as a check — [HTML](https://arxiv.org/html/2609.27286v1)
- **Labels.** Labels come from an LLM annotator: "An LLM annotator identifies states where compression or recall is needed." Recall is labeled only "when valid external memory exists." Also: "Neither the annotation nor the future action is included when extracting" the representation — [HTML](https://arxiv.org/html/2609.27286v1)
- **Granularity, from the appendix.** The probe reads the final state of the serialized working input (task prefix ⊕ recent context). That is one request-level vector. Step granularity enters only through the summary index and the raw blocks, not through probing individual history spans — [HTML appendix](https://arxiv.org/html/2609.27286v1)
- **Which model is probed.** A separate frozen model, not the acting agent: "In online use, this feature extractor is separate from the task-executing model; the controller does not require hidden-state access to an API-backed acting model." The extractor is Qwen3.5-9B. The acting agent in the main experiments is DeepSeek-V4-Flash — [HTML](https://arxiv.org/html/2609.27286v1)
- **How PaMER uses the probe: when to compress, not what to keep.** "Compression is triggered when at least three heads exceed their validation-selected thresholds." The appendix calls these heads "Recent2 decision-distillation MLPs" with validation-F1 thresholds. A Full Context teacher is used only in training: "The Full Context teacher is used during training, not during online decisions." The recall probe is not used online: "The current implementation does not use the learned recall probe as a gate." — [HTML](https://arxiv.org/html/2609.27286v1)
- **What gets kept: a fixed rule, not chosen by the probe.** Older complete blocks are summarized by Qwen3.5-9B (Table 14: "Qwen3.5-9B (default), temperature 0, thinking disabled", max output 1,024 tokens). The summary is embedded with Qwen3-Embedding-8B and stored with links back to the raw history. "The raw blocks are removed only after storage succeeds." The active context keeps the task prefix plus the two most recent complete blocks ("Recent2") — [HTML](https://arxiv.org/html/2609.27286v1)
- **How PaMER+ selects evidence: an LLM router, not a probe.** The router "is shown the current Recent2 context and the structured summary index, including step_details" and "selects summary identifiers and the smallest requested raw_steps_needed set." The offline "Selective Raw" analysis instead uses lexical token-frequency cosine similarity, which the paper calls "not a learned oracle." — [HTML](https://arxiv.org/html/2609.27286v1)
- **Repeated rounds: yes.** "Compression repeatedly reduces the active history, after which context grows as new interaction occurs." — [HTML](https://arxiv.org/html/2609.27286v1)
- **Probe compared with what is kept: no.** No measurement compares the probe signal with what the summary keeps. Teacher agreement is measured between compact-context and full-context predictions. The appendix only adds a caveat that structural validity and provenance "do not guarantee that a summary retains all facts." The paper also says: "Accordingly, our claims are predictive rather than causal." — [HTML](https://arxiv.org/html/2609.27286v1)
- **Numbers.**
  - Linear probe on the Qwen3.5-9B final state: compression AUROC 0.831, recall AUROC 0.765. Recent2, at 26.0% of the full-context tokens, keeps 0.776 and 0.761.
  - WorkBuddyBench (260 tasks), DeepSeek-V4-Flash:
    - Base: 69.9 at 2.69M tokens.
    - PaMER: 69.4 at 0.72M (−73.2%).
    - PaMER+: 71.6 at 0.76M (−71.7%).
  - Results across other models are mixed; GPT-5.6-Luna "loses performance under both variants."
  - [HTML](https://arxiv.org/html/2609.27286v1)

**Citation (paper 2):** Mingxuan Wang, Fei Luo, Bo Wang, Guorun Yao, Yinglong Guo, Chao Ning, Hongyue Chen, Yanbiao Ma, Jungong Han. "When Can Agents Forget Their Reasoning? ICLR for Long-Horizon Agent Context Compression." arXiv:2609.29875, submitted 24 Sep 2026 — [abs](https://arxiv.org/abs/2609.29875), [HTML](https://arxiv.org/html/2609.29875v1)

- **Method.** ICLR is training-free and online. Reasoning blocks are split on double newlines and scored by mean token entropy under a frozen Qwen3.5-9B proxy: "Lower entropy indicates greater predictive certainty under the frozen proxy model." The lowest 80% are replaced with "[SKIP]". Actions, tool calls and observations are always kept — [HTML](https://arxiv.org/html/2609.29875v1)
- **Repeated rounds: yes.** Compression runs before each new request, on the step just completed. "The compressed reasoning is written back into persistent history and is not restored." — [HTML](https://arxiv.org/html/2609.29875v1)
- **Probe: analysis only, one vector per compression boundary.**
  - Data: 265 samples from 31 tasks.
  - Label: whether the later trajectory shows rederivation, extra reasoning or replanning.
  - Result: linear probe AUROC 0.844 (AP 0.811).
  - Use: "The probe characterizes this signal from the current representation." It is not used as a gate or as a training signal.
  - [HTML](https://arxiv.org/html/2609.29875v1)
- **Activation patching.**
  - What is patched: the residual at the prompt boundary, from full history into deleted history.
  - KL repair by layer: 0.047 at layer 4, 0.459 at layer 20, 0.724 at layer 28, 0.978 at layer 31.
  - Scope: run only on the frozen sensor, never in the online policy.
  - [HTML](https://arxiv.org/html/2609.29875v1)
- **Results.** WorkBuddyBench, 260 tasks, DeepSeek V4 Flash. Reward goes from 0.699 to 0.718. Input, output and cache-read tokens fall by 25.5%, 14.4% and 33.3%. Table 2 reports an 18.5% reduction in processed tokens, which may not match those figures — [HTML](https://arxiv.org/html/2609.29875v1)

### Inferences
- **Overlap and difference with (1):**
  - Overlap: both papers show that a frozen model's residual stream predicts future memory need (AUROC about 0.83-0.84). That weakens "hidden states know what will be needed" as a headline claim.
  - Difference: their signal is one vector per decision step, read from a separate sensor model, and it is used only to trigger compression (PaMER) or for analysis (ICLR). Neither paper probes per source turn or span. Neither probes the compressor that writes the summary. Neither uses the probe as a reward or distillation target for what to keep. Neither measures the gap between probe and compressor (our 0.87 vs 0.47).
- **Overlap and difference with (2):**
  - Overlap: PaMER and ICLR both compact over many rounds.
  - Difference: neither uses the Jacobian lens. Neither reads the compressed memory to check what survives from round to round. ICLR's patching measures how much the deleted history matters to the next-token distribution, not what content is kept.

### Gaps
- The last ~8k characters of the 2609.29875 appendix were not read.
- The exact label/teacher definition for PaMER's "decision-distillation" heads was not found in the parts I fetched. My best reading is that they distil Full Context teacher decisions, but this is unverified.
- No code release for either paper was found.

## Q2. EVOKE (Anish Shrestha, 2026)

### Takeaway
EVOKE is reversible KV-cache eviction, not text compression. Its optional Jacobian-lens signal is a per-layer ridge probe distilled from the J-lens "workspace" readout. It scores KV blocks by content at prefill time to decide which blocks to evict. Eviction and recovery repeat across a session. The probe itself is evaluated offline on planted-fact recall, with single-budget masked-eviction episodes.

### Cited Findings
**Citation:**
- Code: Anish Shrestha (GitHub: Anyesh), EVOKE — [github.com/Anyesh/EVOKE](https://github.com/Anyesh/EVOKE); [releases](https://github.com/Anyesh/EVOKE/releases).
- Companion repo: [github.com/Anyesh/j-space](https://github.com/Anyesh/j-space).
- Blog post: "J-space in practice: using Anthropic's Jacobian lens to decide what an LLM can forget" (DEV Community, 2026) — [dev.to](https://dev.to/anyesh/j-space-in-practice-using-anthropics-jacobian-lens-to-decide-what-an-llm-can-forget-14h1)

- **What it is.** "Reversible KV-cache eviction as agent working memory." Under watermark pressure, the lowest-scoring blocks have their K/V saved to host RAM. On later user turns, a top-K selector scores the saved blocks against the new message and splices the chosen ones back in without re-prefill, re-anchoring them with a single RoPE rotation. "Per-block score in [0, 1]; lowest scores get evicted under watermark pressure." — [README](https://github.com/Anyesh/EVOKE)
- **What the J-lens part computes.**
  - "A ridge probe distilled from the Jacobian-lens workspace readout (Gurnee et al., 2026) scores blocks by content at prefill time, one dot product per position."
  - "A per-layer ridge probe distilled from the Jacobian-lens workspace readout runs over residuals the fork captures at prefill: covering the cold-start window where attention signals are empty."
  - It is optional and turned on with `EVOKE_W_JLENS` and `EVOKE_JLENS_PROBE`.
  - [README](https://github.com/Anyesh/EVOKE)
- **Distillation target.**
  - The probe is trained to reproduce the ranking produced by the J-lens workspace readout: "a ridge probe distilled from the workspace readout has to reproduce the ranking at Spearman 0.8 or better."
  - The statistics are workspace statistics over block means, computed across layers: kurtosis of block means, transport ratios, energy concentration.
  - The winning layer and statistic differ by model: layer 23 for Qwen2.5-7B, layer 30 for Qwen3-8B, and layer 12/36 for Qwen3-4B (transport ratio).
  - The lens "isolates directions in a model's residual stream that encode a token the model could verbalize next."
  - The exact readout formula is not given in the README or the post.
  - [DEV](https://dev.to/anyesh/j-space-in-practice-using-anthropics-jacobian-lens-to-decide-what-an-llm-can-forget-14h1)
- **Lens matrices.** "Lens matrices come from `neuronpedia/jacobian-lens` on Hugging Face (`qwen3.5-4b`, `qwen2.5-7b-it`, `qwen3-8b`)." The j-space README describes the work as "J-lens scored KV cache eviction" with "eviction simulation." — [j-space](https://github.com/Anyesh/j-space)
- **Single round or repeated.** Eviction in the EVOKE system repeats: it fires whenever the high watermark is crossed, and recovery runs on every user turn — [README](https://github.com/Anyesh/EVOKE). The probe's offline evaluation uses single-budget episodes. The DEV post does not describe any check, round by round, of what survives repeated eviction — [DEV](https://dev.to/anyesh/j-space-in-practice-using-anthropics-jacobian-lens-to-decide-what-an-llm-can-forget-14h1)
- **Evaluation.**
  - Task: long-horizon planted-fact recall, for example a fact planted at turn 1 and probed at turn 14.
  - Fact-AUC, workspace probe vs SnapKV:

    | Model | Workspace probe | SnapKV |
    |---|---|---|
    | Qwen2.5-7B | 0.891 | 0.622 |
    | Qwen3-8B | 0.865 | 0.563 |
    | Qwen3-4B | 0.939 | 0.541 |

  - Masked eviction at a 25% budget, episodes where the fact stays answerable (out of 36):

    | Model | Workspace probe | SnapKV |
    |---|---|---|
    | Qwen2.5-7B | 35 | 25 |
    | Qwen3-8B | 35 | 14 |
    | Qwen3-4B | 36 | 13 |

  - Agent-bench with recovery disabled: `jlens` passes at budgets 512, 1024 and 2048. H2O fails all three. SnapKV passes only at 2048.
  - Decode overhead: −0.6%, within noise.
  - [README](https://github.com/Anyesh/EVOKE); [DEV](https://dev.to/anyesh/j-space-in-practice-using-anthropics-jacobian-lens-to-decide-what-an-llm-can-forget-14h1)
- **Novelty claim and limitations, by the author.**
  - "As far as I can tell this is the first interpretability-derived KV eviction signal."
  - Only Qwen models were tested.
  - The probes were fit on the benchmark's own episode family.
  - The winning statistic depends on the model.
  - LongBench-style suites are untested.
  - [DEV](https://dev.to/anyesh/j-space-in-practice-using-anthropics-jacobian-lens-to-decide-what-an-llm-can-forget-14h1)

### Inferences
- **Overlap and difference with (1):**
  - Overlap: EVOKE does use a probe distilled from the model's own residual stream to decide what to keep. It is the closest prior work to "keep what the model knows matters."
  - Difference: EVOKE works on KV blocks, not text. It is not a trained text compressor. It gates eviction directly and is not a reward or distillation target for a generator. Its target is a J-lens workspace statistic, not labels for whether a later question needs the content.
- **Overlap and difference with (2):**
  - Overlap: EVOKE uses the J-lens as a scoring signal before eviction, on Qwen2.5-7B, the same model family as ours.
  - Difference: it does not use the lens to read or check the content of a compressed text memory across repeated compaction rounds.

### Gaps
- The exact J-lens readout formula and the exact ridge targets are not documented in the READMEs or the DEV post. They would have to be read from the j-space source code, which I did not do.
- "Fact-AUC" is not formally defined.
- The DEV post gives no exact date.
- The arXiv ID 2607.15495 for the Jacobian lens paper was not verified here. EVOKE cites "Gurnee et al., 2026," and the DEV post calls it Anthropic's July 6 paper.

## Q3. RECOMP (Xu, Shi, Choi)

### Takeaway
Yes. The extractive compressor's labels are the end LM's log-likelihood of the target output with each candidate sentence prepended. For QA, the score is exact match of the decoded answer. The top-scoring sentence is the positive, and lower-scoring sentences are negatives for a contrastive dual encoder. RECOMP compresses once per query over retrieved documents. It does not compact repeatedly, and it uses no internal-state signals.

### Cited Findings
**Citation:** Fangyuan Xu, Weijia Shi, Eunsol Choi. "RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation." arXiv:2310.04408 (2023) — [abs](https://arxiv.org/abs/2310.04408), [PDF](https://arxiv.org/pdf/2310.04408)

- **Model.** A dual encoder (110M parameters, initialized from Contriever). It embeds the input x and each sentence s_i separately. "Their inner product represents how helpful it would be for the LM M to prepend s_i to the input x to generate y." The summary is the top-N sentences, concatenated (§2) — [PDF](https://arxiv.org/pdf/2310.04408)
- **Labels, language modeling (§3.1, Fig. 2).**
  - Scoring: "Score(M, y_i, [s_j; x_i]) = log p_M(y | [s_j; x_i]), log likelihood assigned to target output according to LM M when candidate sentence is prepended to the input."
  - Positive: "We consider the sentence with the highest log likelihood as a positive example p_i."
  - Negatives: "we choose up to five sentences with top contriever score that has the log likelihood lower than the positive sentence for a threshold". In Fig. 2, a sentence is a candidate negative if Score(s_j) + ε < Score(p_i).
  - Candidates: top 20 sentences from the top 5 BM25 documents (Wikitext-103).
  - [PDF](https://arxiv.org/pdf/2310.04408)
- **Labels, QA (Appendix Fig. 6).** "The Score here is the exact match between the decoded answer and the gold answers." The rule is the same, without ε. The base LM is Flan-UL2 (20B). Candidates are the top 20 sentences from the top 5 contriever-msmarco documents — [PDF](https://arxiv.org/pdf/2310.04408)
- **Loss.** It is contrastive (Karpukhin et al.): minimize −log e^{sim(x_i,p_i)} / (e^{sim(x_i,p_i)} + Σ_{n_j∈N_i} e^{sim(x_i,n_j)}) — [PDF](https://arxiv.org/pdf/2310.04408)
- **Abstractive compressor (§3.2, Fig. 3 and 7).**
  - Training data: a T5-large (775M) model is distilled from gpt-3.5-turbo summaries.
  - Choosing the target: "we select the summary which results in the highest end task performance for each example."
  - Empty target: if the end-task score with the summary is below the no-retrieval score, the target becomes the empty string. The paper calls this selective augmentation.
  - [PDF](https://arxiv.org/pdf/2310.04408)
- **Setting.**
  - Compression is one shot, per query, over retrieved documents.
  - LM evaluation uses GPT2, GPT2-XL and GPT-J, with compressors trained on GPT2.
  - QA uses NQ, TriviaQA and HotpotQA with Flan-UL2, plus transfer to LLaMA-13B.
  - The extractive oracle reaches a compression rate as low as 6%.
  - [PDF](https://arxiv.org/pdf/2310.04408)

### Inferences
- **Overlap and difference with (1):**
  - Overlap: RECOMP already trains a compressor to keep the sentences whose presence raises the end model's answer likelihood. That is a behavioral, causal-ish attribution label per unit. So "signed causal-attribution labels as a distillation target" is close to RECOMP-style prior art and needs an explicit contrast.
  - Difference: RECOMP's labels are black-box output likelihoods. It uses no residual-stream probe of the compressor. It works on RAG documents, one shot per query, not on dialogue turns compacted over many rounds.
- **Overlap and difference with (2):** None. RECOMP uses no interpretability tools and has no repeated compaction.

### Gaps
- None material. The method sections and the appendix pseudocode were read from the full PDF text.
