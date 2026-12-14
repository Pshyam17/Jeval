# KV-cache compression/eviction and latent memory: novelty check for lens-guided compression ideas

Search date: 2026-12-13. About 17 search and fetch calls. Note on sourcing: (V) means I fetched or read the abstract or listing this session. (S) means search snippet or aggregator only. (K) means a classic paper cited from prior knowledge with its well-known arXiv ID, not re-fetched this session. Check the (S) and (K) items before citing them in a paper.

## Q1. KV methods, and which use gradients, Jacobians or output sensitivity (Idea 1: Jacobian-weighted KV eviction)

### Takeaway
**Verdict for Idea 1: largely done.** KVgrad (ICML 2026 workshop) scores each cached entry by its global effect on the final representation. It splits that effect, via a Taylor expansion and the chain rule, into a local value term and a downstream gradient-sensitivity term. That is essentially "Jacobian times value contribution". A practitioner project (EVOKE, blog plus code, 2026) also uses Anthropic's Jacobian-lens / J-space readout directly as an eviction signal and reports it beats SnapKV and H2O on planted-fact recall.

What is still open: using the **dataset-averaged** J-lens Jacobian (a fixed matrix per layer, no backprop at inference) instead of per-sample gradients, at **turn granularity** inside a **text compactor**, not at token granularity in a KV cache. That is a variant, not a new idea.

### Cited Findings
**Attention-score heuristics (the baselines)**
- H2O keeps heavy hitters by accumulated attention (Zhang et al., NeurIPS 2023) (K) — [arXiv 2306.14048](https://arxiv.org/abs/2306.14048)
- StreamingLLM keeps attention sinks plus a recent window (Xiao et al., ICLR 2024) (K) — [arXiv 2309.17453](https://arxiv.org/abs/2309.17453)
- Scissorhands uses persistence of importance (Liu et al., NeurIPS 2023) (K) — [arXiv 2305.17118](https://arxiv.org/abs/2305.17118)
- FastGen profiles heads adaptively (Ge et al., ICLR 2024) (K) — [arXiv 2310.01801](https://arxiv.org/abs/2310.01801)
- SnapKV votes with an observation window (Li et al., NeurIPS 2024) (K) — [arXiv 2404.14469](https://arxiv.org/abs/2404.14469)
- PyramidKV uses a pyramidal per-layer budget (Cai et al., 2024) (K) — [arXiv 2406.02069](https://arxiv.org/abs/2406.02069)
- Ada-KV allocates budget per head (Feng et al., 2024) (K) — [arXiv 2407.11550](https://arxiv.org/abs/2407.11550)
- Quest does query-aware page selection (Tang et al., ICML 2024) (K) — [arXiv 2406.10774](https://arxiv.org/abs/2406.10774)
- KIVI uses 2-bit asymmetric quantization (Liu et al., ICML 2024) (K) — [arXiv 2402.02750](https://arxiv.org/abs/2402.02750)
- ChunkKV evicts at chunk level (2025) (K) — [arXiv 2502.00299](https://arxiv.org/abs/2502.00299)
- Survey covering this family — [arXiv 2412.19442](https://arxiv.org/pdf/2412.19442) (S)

**Scores that include value vectors or output perturbation (closer to Idea 1)**
- CriticalKV argues attention weights alone are not enough. It says the value states projected through W_O also matter, and adds a selection step that bolts onto existing eviction methods. — [arXiv 2502.03805](https://arxiv.org/pdf/2502.03805) (S)
- CAOTE scores tokens by their contribution to attention output, combining attention scores with value vectors — [arXiv 2504.14051](https://arxiv.org/pdf/2504.14051v5) (S)
- "Taming the fragility of KV cache eviction" uses importance I = A × ||v W_O||. It argues that single-observation importance is unstable. — [arXiv 2510.13334](https://arxiv.org/pdf/2510.13334) (S)
- ReST-KV defines importance as the increase in layer-output reconstruction error when an entry is removed (local linearity assumption) — [arXiv 2605.08840](https://arxiv.org/pdf/2605.08840) (S)
- LAVa scores with a layer attention-output loss and allocates budget dynamically across layers and heads — [arXiv 2509.09754](https://arxiv.org/html/2509.09754) (S)

**Gradient, global-sensitivity and learned scores (closest to Idea 1)**
- **KVgrad: Query-Agnostic KV Cache Eviction via Gradient-based Global Importance Scoring.** Kwak, Joo, Hwang, Byun, Moon. ICML 2026, AdaptFM workshop poster.
  - Scores each entry by its global impact on the final representation. A Taylor expansion plus the chain rule splits this into "a linear local component and a gradient-based downstream sensitivity term", stabilised by magnitude-aware scoring.
  - Reports 6.42x average maximum compression with under 2% loss on RULER and LongBench.
  - Trains a light MLP to predict the score from local hidden-state features.
  - (V) — [ICML listing](https://icml.cc/virtual/2026/75195); [OpenReview cg1wTCJjjk](https://openreview.net/forum?id=cg1wTCJjjk) (the page was blocked by a captcha, so I could not read the exact formula)
- The Gating Mechanism of KV Cache Eviction (Gu et al., arXiv 2611.07605, Nov 2026) learns a gate on each cached entry's attention weight inside the softmax, trained on the model's own objective (V). A search snippet says plain LM-loss gradients mix eviction error with the backbone's own errors, so the authors use distillation (S). — [arXiv 2611.07605](https://arxiv.org/abs/2611.07605)
- LKV learns head-wise budgets and token selection end to end — [arXiv 2605.06676](https://arxiv.org/pdf/2605.06676) (S)
- KVmix uses gradient norms of the K and V projection weights, but for mixed-precision quantization, not eviction — [arXiv 2506.08018](https://arxiv.org/html/2506.08018) (S)
- Query-agnostic alternatives:
  - KVzip scores by how well the context can be reconstructed — [arXiv 2505.23416](https://arxiv.org/pdf/2505.23416v1.pdf) (S)
  - Compactor uses leverage scores — [arXiv 2507.08143](https://arxiv.org/html/2507.08143v1) (S)
  - PRKV runs Personalized PageRank over attention graphs (Kim and Park, Nov 2026) — [arXiv 2611.24969](https://arxiv.org/abs/2611.24969) (V)
- **EVOKE (J-lens used for eviction).** Anish Shrestha, DEV Community post (2026) with code at github.com/Anyesh/EVOKE.
  - Uses J-space "workspace" statistics from the residual stream, distilled into a ridge probe ("one dot product per position").
  - Reported fact-AUC against SnapKV: 0.891 vs 0.622 (Qwen2.5-7B), 0.865 vs 0.563 (Qwen3-8B), 0.939 vs 0.541 (Qwen3-4B).
  - At 25% budget, fact survival was 35/36 vs 25/36, 35/36 vs 14/36, and 36/36 vs 13/36.
  - It does not use value vectors and does not set per-layer budgets.
  - Self-reported and not peer-reviewed. (V) — [DEV post](https://dev.to/anyesh/j-space-in-practice-using-anthropics-jacobian-lens-to-decide-what-an-llm-can-forget-14h1)
- J-lens background: Anthropic, "Verbalizable Representations Form a Global Workspace in Language Models" — [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html); [arXiv 2607.15495](https://arxiv.org/pdf/2607.15495). A LessWrong engineering analysis reports the averaged Jacobian is nearly full-rank — [LessWrong](https://www.lesswrong.com/posts/vHxGD5HKsFuBStirq/anthropic-s-j-lens-a-research-engineer-s-analysis) (S)

**Low-rank and Fisher-weighted KV**
- Palu caches low-rank latents and sets the rank of each matrix in proportion to its Fisher information (ICLR 2025) — [arXiv 2407.21118](https://arxiv.org/pdf/2407.21118) (S)
- ReCalKV uses Fisher information to give V more budget than K — [arXiv 2505.24357](https://arxiv.org/pdf/2505.24357) (S)
- Eigen Attention does PCA on K, Q and V — [arXiv 2408.05646](https://arxiv.org/abs/2408.05646) (K)

### Inferences
- **What is taken:** "gradient/Jacobian × value" scoring for KV eviction is claimed by KVgrad. "J-lens as an eviction signal" is claimed, informally, by EVOKE.
- **Remaining differentiators for the project:**
  1. It works at turn level in a text compactor, not a KV cache.
  2. It uses a fixed, averaged J_l, so it is backprop-free and precomputable.
  3. It is the project's result that the compressor's own keeping is at chance (AUC 0.47) while a probe on the same states reaches 0.87.
- The E14 result looks most like EVOKE's fact-AUC comparison. Cite EVOKE and KVgrad as the nearest prior art.

### Gaps
- I could not read KVgrad's exact formula (OpenReview captcha). I don't know whether it uses per-sample backprop or any averaged Jacobian.
- EVOKE's year and benchmarks are unverified beyond the blog post.

## Q2. Latent memory, and whether anyone has stored conversation facts as steering vectors (Idea 2: steering-vector memory)

### Takeaway
**Verdict for Idea 2: done, with a negative result for facts.**
- "What Survives When Activation Steering Is Used as Memory" (Jumle, arXiv 2610.14958, Oct 2026) stores conversation facts and preferences as late-layer activation shifts, keyed by conversation gist and re-injected in later sessions. Facts are almost never used: at most 15% clean use, vs 96–98% when the fact is in context. Preferences transfer only within a narrow steering-strength window. The paper says steering-as-memory for *skills* was already prior work.
- Memory Inception (arXiv 2605.06225) puts reminder text into latent KV banks for steering.
- PersonaSteer injects steering vectors built from conversation history for personalisation.

What is left is **constraints and rules** (question-independent content, which that paper predicts should survive) and **mid-layer / workspace-layer injection**. There the project's E13 finding (a rule sentence raises survival) is relevant.

### Cited Findings
- **Jumle, "What Survives When Activation Steering Is Used as Memory".** arXiv 2610.14958 (Oct 2026), Qwen3.5-2B and 9B, pre-registered.
  - Uses a training-free activation memory with whitened gist keys.
  - Reports about 98% selectivity.
  - Facts are stored only in the last layers, as "the word to say", and reach at most 15% clean use vs 96–98% in context.
  - The subtraction reference decides whether a stored dislike is recalled as a like.
  - Its argument: a stored shift is a fixed average of something attention recomputes for each question, so only question-independent content survives.
  - (V) — [arXiv 2610.14958](https://arxiv.org/abs/2610.14958)
- Memory Inception: Latent-Space KV Cache Manipulation for Steering LLMs. Training-free. Encodes reminder text into latent KV banks at chosen attention sites and claims a stable steering signal after 24k tokens of prefill. (S) — [arXiv 2605.06225](https://arxiv.org/pdf/2605.06225)
- PersonaSteer builds steering vectors from user queries plus interaction history and injects them into the residual stream over multiple turns (S) — [PDF](https://fi.ee.tsinghua.edu.cn/public/publications/6593df80-a2ac-11f1-972f-766dfb7d03f3.pdf)
- Steering and vector foundations:
  - ActAdd (Turner et al.) — [arXiv 2308.10248](https://arxiv.org/pdf/2308.10248) (S)
  - CAA (Rimsky et al., ACL 2024) — [arXiv 2312.06681](https://arxiv.org/abs/2312.06681) (K)
  - In-Context Vectors (Liu et al., ICML 2024) — [arXiv 2311.06668](https://arxiv.org/abs/2311.06668) (K)
  - Function Vectors (Todd et al., ICLR 2024) — [arXiv 2310.15213](https://arxiv.org/abs/2310.15213) (K)
  - Task vectors (Hendel et al., EMNLP Findings 2023) — [arXiv 2310.15916](https://arxiv.org/abs/2310.15916) (K)
  - STAVE replaces demonstrations with two vectors — [arXiv 2610.07572](https://arxiv.org/html/2610.07572v1) (S)
  - All of these are single-task. None covers conversation constraints held across turns.
- Learned and parametric memory:
  - MemoryLLM — [arXiv 2402.04624](https://arxiv.org/abs/2402.04624) (K)
  - M+ — [arXiv 2502.00592](https://arxiv.org/abs/2502.00592) (K)
  - Titans — [arXiv 2501.00663](https://arxiv.org/abs/2501.00663) (K)
  - LM2 — [arXiv 2502.06049](https://arxiv.org/abs/2502.06049) (K)
  - Memory Layers at Scale — [arXiv 2412.09764](https://arxiv.org/abs/2412.09764) (K)
  - Activation Beacon — [arXiv 2401.03462](https://arxiv.org/abs/2401.03462) (K)
  - Gist tokens — [arXiv 2304.08467](https://arxiv.org/abs/2304.08467) (K)
  - ICAE — [arXiv 2307.06945](https://arxiv.org/abs/2307.06945) (K)
- **Hybrid text plus latent memory for agents (relevant to Idea 3):**
  - REMORY adds up to 4,096 trained soft tokens after a text compaction summary. They are trained so the frozen model reproduces the full-history response, and reportedly match full context at 5.2% of input. It uses no sensitivity-based selection and gives no subspace guarantee. Source is a paywalled Substack post (Oct 2026); I did not find the paper ID. (S) — [Substack](https://learnagentic.substack.com/p/your-agents-compaction-summary-keeps)
  - LatentPress — [arXiv 2609.01507](https://arxiv.org/pdf/2609.01507) (S)
  - Latent compression of tool observations for agents — [arXiv 2611.06500](https://arxiv.org/html/2611.06500v1) (S)
  - End-to-End Context Compression at Scale (latent segments that can be expanded back to text) — [arXiv 2606.09659](https://arxiv.org/pdf/2606.09659) (S)

### Inferences
- Steering-vector storage of facts has been tested and largely fails in frozen models. A proposal should be reframed as storing **constraints and rules** (question-independent), possibly at **workspace (mid) layers**, which Jumle did not test (he stored late-layer shifts only).
- Hybrid summary-plus-latent memory exists as **trained** soft tokens (REMORY and others), not as **selected** raw activations.

### Gaps
- I did not find the REMORY paper itself.
- I did not verify whether Memory Inception tested multi-session agent facts.

## Q3. Fisher- or Jacobian-weighted dimensionality reduction on hidden states or KV (Idea 3: hybrid memory with a subspace guarantee)

### Takeaway
**Verdict for Idea 3: partially done.**
- Fisher-weighted low-rank compression of **weights and KV projections** is established: FWSVD, then Palu, ReCalKV and TraceKV.
- A Jacobian/Fisher "task-sensitivity" PCA of **hidden representations** exists for vision ("Functional Spines", ViT).
- Hybrid text-plus-latent agent memory exists (REMORY, LatentPress).
- I found no work that (a) selects a few latent vectors by output sensitivity to go alongside a text summary, *and* (b) guarantees that compaction preserves a chosen J- or Fisher-weighted subspace of the session's hidden states.

### Cited Findings
- FWSVD, Fisher-weighted SVD for weight compression (Hsu et al., ICLR 2022) (K) — [arXiv 2207.00112](https://arxiv.org/abs/2207.00112); cited as showing Fisher-weighted beats plain PCA in [arXiv 2604.11501](https://www.alphaxiv.org/abs/2604.11501v1) (S)
- Palu sets rank in proportion to Fisher information and caches low-rank latents — [arXiv 2407.21118](https://arxiv.org/pdf/2407.21118) (S)
- ReCalKV — [arXiv 2505.24357](https://arxiv.org/pdf/2505.24357) (S)
- TraceKV estimates KV-state sensitivity from the local Fisher information of the policy KL and solves an SVD weighted by that sensitivity, for reasoning VLMs (S) — [arXiv 2611.15569](https://bytez.com/docs/arxiv/2611.15569/paper)
- STAR-KV does sensitivity-dependent adaptive rank — [arXiv 2606.08382](https://arxiv.org/pdf/2606.08382) (S)
- "Compressible Representations: Functional Spines" builds a task-sensitivity matrix from the downstream Jacobian (analogous to Fisher) and keeps its top eigenvectors. Tested on ViT-B/16 and ImageNet only. (S) — [arXiv 2611.31817](https://arxiv.org/pdf/2611.31817)
- SliceGPT and FLAT-LLM use PCA on hidden states or value activations without Jacobian weighting — [FLAT-LLM, EACL Findings 2026](https://aclanthology.org/2026.findings-eacl.156.pdf) (S)
- A Markov-categorical framework describes the principal directions of predictive sensitivity in LM hidden states (theory) — [arXiv 2507.19247](https://arxiv.org/pdf/2507.19247) (S)
- Counterpoint: "Quantization Dominates Rank Reduction for KV-Cache Compression" finds INT4 K+V quantization gives 75% reduction at +0.18 PPL (Mistral-7B) — [alphaXiv 2604.11501](https://www.alphaxiv.org/abs/2604.11501v1) (S)

### Inferences
- The J-lens Jacobian already defines a per-layer sensitivity metric J_lᵀJ_l, a natural pull-back metric. Using it as a PCA weighting on a session's hidden states is a short step from Functional Spines and FWSVD, but I did not find it applied to LLM conversation memory.
- The LessWrong claim that J is nearly full-rank is a risk: the J-weighted spectrum may not be compressible.

### Gaps
- No guarantee-style ("preserves subspace S") compaction result turned up for agent memory.
- Searches run:
  - "Fisher-weighted PCA KV cache low-rank compression"
  - "Jacobian-weighted PCA hidden states compression language model sensitivity subspace"
  - "hybrid text summary latent memory vectors agent context compression"

## Q4. Layer-wise compression budget set by J-lens "verbalizable" / workspace layers (Idea 4)

### Takeaway
**Verdict for Idea 4: no prior work found on the exact idea.**
- Layer-wise KV budgets are common, set by attention-entropy or pyramid heuristics, output loss, evolutionary search, or diversity: PyramidKV, LAVa, EvolKV, PolyKV, AIRCache, InfiniteVGGT.
- None uses a logit lens or J-lens criterion.
- EVOKE picks one J-space statistic and one layer per model, but does not allocate per-layer budgets.
- Caveat: PolyKV finds reallocating across layers helps only sometimes, and uniform allocation is more reliable at the smallest budgets.

### Cited Findings
- LAVa allocates budget dynamically across layers and heads using a layer attention-output loss — [arXiv 2509.09754](https://arxiv.org/pdf/2509.09754) (S)
- EvolKV searches per-layer budgets evolutionarily (EMNLP Findings 2025) — [ACL Anthology](https://aclanthology.org/2025.findings-emnlp.88.pdf) (S)
- PolyKV: non-uniform budgets win on most LongBench tasks, but uniform is more reliable at the smallest budgets — [arXiv 2606.15157](https://arxiv.org/html/2606.15157v1) (S)
- AirCache sets budgets by the strength and skew of cross-modal importance — [arXiv 2503.23956](https://arxiv.org/pdf/2503.23956) (S)
- InfiniteVGGT uses a softmax over per-layer diversity — [arXiv 2601.02281](https://arxiv.org/pdf/2601.02281) (S)
- PyramidKV — [arXiv 2406.02069](https://arxiv.org/abs/2406.02069) (K)
- KVmix uses per-layer gradient importance, for quantization precision — [arXiv 2506.08018](https://arxiv.org/html/2506.08018) (S)
- Looped Transformers under the Jacobian Lens reports that workspace-like readouts form a mid-depth band of layers — [arXiv 2609.01924](https://arxiv.org/pdf/2609.01924) (S)

### Inferences
- It is plausible this is a gap. The risk is that it reduces to "give more budget to middle layers", which a reviewer could see as PyramidKV-like unless J-lens budgets beat attention-based and loss-based allocation (LAVa) on equal budgets.

### Gaps
- Searches run:
  - "layer-wise KV cache budget allocation interpretability logit lens"
  - "global workspace layers KV cache compression Jacobian lens"
- Not searched: "tuned lens KV budget" or "probe-based layer budget". A residual risk remains.

## Q5. Adjacent prior work on the project's core probe finding, and additional candidate ideas

### Takeaway
Probing agent hidden states to predict future memory needs **is already published** (Wang et al., Sep 2026, two papers). So E14 alone ("residual stream predicts needed turns") is not novel as a finding. Its distinctive part is the **gap** between what the probe predicts (0.87) and what the compressor actually keeps (0.47).

Three ideas I could not find in the literature (searches listed under Gaps):
- **A. Probe-to-policy distillation / "self-consistency gap" training.** Use the compressor's own residual-stream probe as a reward or auxiliary target, so the text it keeps aligns with what its activations already know will be needed. PaMER uses state-guided compression, and SWE-Pruner Pro prunes with the agent's own last-layer states. Neither targets the gap between latent knowledge and textual keeping in a summariser that writes free text.
- **B. Gap-weighted J-subspace check for compaction.** Before and after each compaction, compute the J-lens readout of the agent's state on held-out probe questions. Accept the summary only if the J-space projection of the "need" direction is preserved, giving a verifiable compaction check. Nearest are Functional Spines (vision) and REMORY (trained output-matching); neither checks lens-space preservation at summary time.
- **C. Workspace-layer injection of rules (not facts) as latent memory.** Jumle's negative result is for late-layer, fact-type content. Test mid-layer (J-workspace) injection of question-independent constraints, combined with the project's rule-sentence swap (E13). I found no study of mid-layer storage of constraints.

### Cited Findings
- Memory Control Signals Emerge Before Action in Long Horizon Agents. Wang, Yao, Luo et al. arXiv 2609.27286 (Sep 2026).
  - Finds that compression need and recall need are encoded in the pre-action hidden state, and are not explained by context length or progress.
  - Proposes PaMER, which combines state-guided compression with retrieval, on WorkBuddyBench.
  - (V) — [arXiv 2609.27286](https://arxiv.org/abs/2609.27286)
- When Can Agents Forget Their Reasoning? ICLR for Long-Horizon Agent Context Compression (same group, arXiv 2609.29875). Training-free.
  - Ranks reasoning blocks by frozen proxy entropy.
  - Reward rises from 0.699 to 0.718; input tokens fall 25.5%.
  - Probing and patching show reasoning becomes replaceable once its state is externalised. A snippet reports AUROC 0.844 for predicting later re-derivation (S).
  - (V) — [arXiv 2609.29875](https://arxiv.org/html/2609.29875)
- SWE-Pruner Pro: the coding agent prunes its own context using its last-layer hidden states — [alphaXiv 2607.18213](https://www.alphaxiv.org/abs/2607.18213) (S)
- Functional Spines (Jacobian task-sensitivity subspace) — [arXiv 2611.31817](https://arxiv.org/pdf/2611.31817) (S)
- Jumle (steering as memory; late layers only) — [arXiv 2610.14958](https://arxiv.org/abs/2610.14958) (V)

### Inferences
- The project's framing should cite Wang et al. (2609.27286) and EVOKE as prior evidence that internal states predict memory needs. The defensible novelty is that **the compressor ignores its own signal** (probe 0.87 vs keeping 0.47), plus J-lens localisation of where that signal forms.

### Gaps
- Searches run for ideas A–C:
  - "linear probe hidden states predict which context needed later, guide summarization or context pruning agent"
  - "hybrid text summary latent memory vectors agent context compression"
  - "steering vectors as memory long conversation facts activation injection"
  - "in-context vectors task vectors persistent instructions multi-turn conversation memory replace prompt"
  - "Jacobian-weighted PCA hidden states compression language model sensitivity subspace"
- Not run: RL/reward-shaping queries for summarisers trained on probe signals, and "knows but doesn't say" (latent-knowledge vs output gap) in summarisation. Run those before claiming idea A.
