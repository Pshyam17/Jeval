# Lenses, hidden-state decoding, and interpretability signals as objectives: novelty check for lens-guided context compression

Search log (all web searches run, Dec 13 2026, used in the novelty verdicts below):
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

Pages fetched: the transformer-circuits workspace paper (first ~100k of ~336k characters), and the arXiv abstracts for 2609.01924, 2610.04316, 2601.03066, and 2602.13567.

Caveat: this was about 14 searches. The search engine returns summaries, which can miss papers, so treat "no prior work found" as "not found in these searches", not as proof that none exists. Items marked [from background knowledge] are well-known papers I did not re-fetch this session. Their URLs are standard arXiv IDs, but the details should be spot-checked.

## Q0. The Anthropic 2026 Jacobian-lens / global-workspace paper and follow-ups

### Takeaway
"Verbalizable Representations Form a Global Workspace in Language Models" (Gurnee, Sofroniew, ..., Lindsey; Anthropic; July 6 2026; arXiv 2607.15495) introduces the J-lens and the "J-space". The paper does show interventions through the workspace: coordinate swaps, concept injection, and ablation. It uses the lens only as an analysis tool, never as a training objective, and it does not study compression. Follow-ups so far (Sep–Dec 2026) extend the lens to other architectures, develop its theory, and apply it to safety and perception. None of them apply it to context compression or summarization.

### Cited Findings
- Title, authors, and date: Wes Gurnee and Nicholas Sofroniew (core contributors), with Pearce, Piotrowski, Kauvar, Chen, Soligo, Bogdan, Ong, Wang, Thompson, Abrahams, Kantamneni, Ameisen, Batson, and Jack Lindsey (correspondence). Published by Anthropic on July 6 2026. — [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html); [arXiv 2607.15495](https://arxiv.org/abs/2607.15495); [Anthropic research page](https://www.anthropic.com/research/global-workspace)
- Definition: J_ℓ = E[∂h_final,t' / ∂h_ℓ,t], averaged over source positions t, later positions t' ≥ t, and about 1,000 pretraining-like prompts. The readout is softmax(W_U · norm(J_ℓ h_ℓ)). The logit lens is the special case J_ℓ = I. The "J-space" is the set of sparse nonnegative combinations of J-lens vectors (k ≤ ~25), found by gradient pursuit. — [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html)
- Claims: the J-space is workspace-like only in a middle band of layers (roughly one-third depth to near the output). It has limited capacity of about tens of concepts and is broadcast more widely through downstream weights than other directions. The paper tests five global-workspace properties: verbal report, directed modulation, internal reasoning, flexible generalization, and selectivity. — [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html); [HF papers](https://huggingface.co/papers/2607.15495)
- Interventions shown:
  - "Think about X" instructions load X into the readout. "Ignore X" still loads it, at a lower rate (a "white bear" effect).
  - Swapping the J-lens coordinates of two concepts (e.g. Soccer↔Rugby) changes the model's verbal report.
  - A concept injected on the user turn is reported during introspection.
  - Projecting out the top-10 J-lens directions across layer bands degrades multi-hop reasoning, summarization, and translation, while classification, extractive QA, and fluent next-token prediction stay largely intact.
  
  — [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html)
- The question asked changes what is loaded into the J-space. Writing out chain-of-thought reduces reliance on the internal workspace (GSM8K holds up under ablation when solved step by step). — [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html)
- Training appears only as something studied, not as a lens objective. Post-training shifts the J-space toward the Assistant's perspective. "Counterfactual reflection training" implants principles, and ablating those representations reverts the effect. The paper does not present the J-lens as a training objective. — [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html)
- Stated limitations: only single-token concepts (multi-token extensions are in an appendix), noisy early layers, and layer boundaries that may be partly an artifact of the method. — [Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html)
- Follow-ups and citing work:
  - Wang & Reid, "Looped Transformers under the Jacobian Lens: Does the Global Workspace Survive Recurrence?" (arXiv 2609.01924, Sep 1 2026, revised Dec 7). It needs one lens per loop iteration. In Ouro, an edited answer injected into loop 2 survives on only 18.7% of questions, versus 56.1% and 74.4% for two standard transformers. — [arXiv](https://arxiv.org/abs/2609.01924)
  - "Residual Streams Read, Recurrent States Remember: Jacobian Lens on Mamba Models" (arXiv 2609.32102). — [arXiv](https://arxiv.org/abs/2609.32102)
  - "A Mathematical Theory of the Jacobian Lens" (arXiv 2610.31955). It states that J-space captures never more than about 10% of activation variance. — [arXiv](https://arxiv.org/html/2610.31955)
  - "Verbalizable Representations Emerge Before Workspace Functions in Language Models" (arXiv 2612.06539), on pretraining dynamics. — [arXiv](https://arxiv.org/abs/2612.06539)
  - Mosafer, "From Latent Space to Jacobian Space: Measuring, Evading, and Training Against Safety-Content Accessibility" (arXiv 2610.04316, Oct 3 2026). It uses per-layer Jacobian transport to monitor safety content. It mentions a "training-time defense" with a penalty weight that fails under re-attack, but the abstract does not say whether the penalty is computed in J-space, and steering suggests the profile is "descriptive rather than causal". — [arXiv](https://arxiv.org/abs/2610.04316)
  - "JLD: Perceptual Distance Through A Jacobian Lens" (arXiv 2610.05967), an image-domain analogue. — [arXiv](https://arxiv.org/abs/2610.05967)
  - "Sparse Readout Prism: Explaining Logit-Lens Scores in Features Instead of Tokens" (arXiv 2609.01936). — [arXiv](https://arxiv.org/pdf/2609.01936v1)
  - Hugging Face blog "J-Space: Yet Another LLM Mind Reader?" (dlouapre), an informal critique. — [HF blog](https://huggingface.co/blog/dlouapre/j-space)
  - A LessWrong blog post by Wes Gurnee. — [LessWrong](https://www.lesswrong.com/users/wes-gurnee)

### Inferences
- The paper's ablation result (removing J-directions hurts summarization but not extractive QA) is direct motivation for the project. It suggests that what a summarizer "carries forward" passes through the J-space, so a compression that preserves the J-space readout could be a meaningful target.
- The paper's "think about X" result and the project's word-swap findings (rule words land early, risk words late) are the same kind of phenomenon: prompt wording modulates workspace contents.

### Gaps
- I read only the first ~30% of the paper text, so a later appendix could mention compression or a lens-based loss. This should be checked.
- Secondary sources mention an open-source repo (`anthropics/jacobian-lens`), which I did not verify.
- I did not check whether 2610.04316's training-time penalty is computed in J-space.

## Q1. Which works use logit/tuned/Jacobian lens or Patchscopes-style decoders as a loss or reward?

### Takeaway
Lens-space losses exist for model-compression distillation (DistillLens) and early-exit training (LayerSkip-style shared-head losses are effectively a logit-lens loss). LatentQA backpropagates through an activation decoder to steer. I found none that use a lens readout as the objective for compressing context or prompts.

### Cited Findings
- **DistillLens** (Dhakal, Jinadu, Budathoki, Sunderraman, Ding; arXiv 2602.13567, Feb 2026, preprint). It projects student and teacher intermediate hidden states through the logit lens and aligns them with a symmetric JS divergence, averaged over K layers and added to the final-logit KD loss. Performance peaks around 5 layers, and the cost is O(K·V·d). This compresses model weights, not context. — [arXiv](https://arxiv.org/abs/2602.13567); [HTML](https://arxiv.org/html/2602.13567)
- **Tuned Lens** (Belrose et al., arXiv 2303.08112, 2023). Per-layer affine translators are trained with a KL loss against the final-layer distribution. The loss trains the probe, not the model. — [arXiv](https://arxiv.org/abs/2303.08112)
- **SimLens** (arXiv 2507.17618) trains a lightweight linear decoder for early-exit confidence. It is a post-hoc decoder. — [arXiv](https://arxiv.org/pdf/2507.17618)
- **LayerSkip** (Elhoushi et al., arXiv 2404.16710, ACL 2024) trains with an early-exit loss that applies the shared LM head to intermediate layers, which is effectively a logit-lens loss on the model itself. [from background knowledge] — [arXiv](https://arxiv.org/abs/2404.16710)
- **CALM** (Schuster et al., arXiv 2207.07061, NeurIPS 2022) is an early-exit approach that modifies training. The tuned-lens paper cites it as the class of methods that "require modifying the training process". — [Tuned Lens](https://arxiv.org/html/2303.08112)
- **LatentQA** (Pan et al., arXiv 2412.08686; ICLR 2026). It trains a decoder to answer questions about patched activations. For control, it backpropagates the decoder's QA loss (e.g. "Is [Act] biased? A: No") into the target model's weights, so a hidden-state decoder becomes the training objective. — [arXiv](https://arxiv.org/pdf/2412.08686); [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/7f19b99e63762d20e9df91144056f1ee-Paper-Conference.pdf)
- **Activation Oracles** (arXiv 2512.15674) train LLMs as general activation explainers. "Faithful Activation Verbalization" (arXiv 2609.34033) reduces hallucination in activation verbalizers. Both use Patchscopes and SelfIE as training-free baselines. — [AO](https://arxiv.org/pdf/2512.15674); [FAV](https://arxiv.org/html/2609.34033)
- **Patchscopes** (Ghandeharioun et al., arXiv 2401.06102, ICML 2024) and **SelfIE** (Chen et al., arXiv 2403.10949, 2024) are training-free decoders of hidden states. In these searches I found neither used as a reward or loss. [base papers from background knowledge] — [Patchscopes](https://arxiv.org/abs/2401.06102); [SelfIE](https://arxiv.org/abs/2403.10949)
- **SONIC** (arXiv 2601.21927) trains a KV-cache compressor whose student sees the compressed context and whose teacher sees the full context. It uses a cosine hidden-state loss, typically at the final layer only, on aligned positions. This is the closest "compressed-vs-full internal-state matching" I found, but it is in raw hidden-state space, not lens space. — [arXiv](https://arxiv.org/pdf/2601.21927)

### Inferences
- Lens-space distillation is established for model compression (DistillLens), and full-vs-compressed hidden-state matching is established for context compression (SONIC, final layer). Combining them, i.e. lens-space matching of compressed vs full context at middle layers, is the open intersection.

### Gaps
- I did not search OpenReview or the ACL Anthology directly for lens-based losses in summarization.
- I did not check KV-Distill, Activation Beacon, or ICAE-family papers for intermediate-layer losses beyond what the search summaries said (ICAE and 500xCompressor train on reconstruction and LM loss, not lens-space losses).

## Q2. Has any interpretability method (probes, SAEs, lenses, attribution) guided summarization or prompt compression?

### Takeaway
Adjacent work exists: saliency or attribution-driven token pruning, self-information and perplexity pruning, SAE analysis of KV caches, SAE hallucination probes for RAG and summarization, and steering vectors for summary focus. I found no work that uses logit, tuned, or Jacobian lens readouts as the keep/drop signal, and no SAE-guided prompt compression.

### Cited Findings
- **SDTP: Saliency-driven Dynamic Token Pruning** (arXiv 2504.04514, 2025). A lightweight module on hidden states, inspired by feature attribution, prunes about 65% of tokens with comparable performance. This is the closest "interpretability-inspired keep/drop" method. — [arXiv](https://arxiv.org/abs/2504.04514)
- **Selective Context** (Li et al., arXiv 2310.06201, EMNLP 2023) prunes by self-information. **LLMLingua** (2310.05736) and **LongLLMLingua** (2310.06839) prune by (contrastive) perplexity. **LLMLingua-2** (2403.12968) trains a token classifier. These are non-interpretability baselines. [from background knowledge] — [Selective Context](https://arxiv.org/abs/2310.06201); [LLMLingua-2](https://arxiv.org/abs/2403.12968)
- **"Do LLMs Encode Functional Importance of Reasoning Tokens?"** (Singh & Hakkani-Tür, arXiv 2601.03066, Jan 2026). Greedy likelihood-preserving pruning of chain-of-thought tokens. Attention scores predict pruning ranks. From the abstract, it uses no lens or probe. — [arXiv](https://arxiv.org/abs/2601.03066)
- **STA-Attention / "Unlocking the Address Book"** (arXiv 2512.10547) applies Top-K SAEs to KV caches and hypothesises that a few units carry most of the information. It analyses but does not evict. — [arXiv](https://arxiv.org/abs/2512.10547)
- **KVpop** (arXiv 2607.05061) is a learned predictor of future token utility for eviction, supervised by attention mass, not by interpretability features. — [arXiv](https://arxiv.org/pdf/2607.05061)
- **"Sparse Latents Steer Retrieval-Augmented Generation"** (ACL 2025) uses SAE latents to control context-vs-memory reliance in RAG. It does not prune context. — [ACL Anthology](https://aclanthology.org/2025.acl-long.228.pdf)
- **"Toward Faithful RAG with Sparse Autoencoders"** (arXiv 2512.08892) uses SAE features as hallucination probes on RAGTruth. The summarization-trained probe generalized best. — [arXiv](https://arxiv.org/pdf/2512.08892)
- **Steering summarizers:** "Beyond Multiple Choice: Evaluating Steering Vectors for Summarization" (arXiv 2505.24859, Findings of EACL 2026). It steers topical focus, sentiment, toxicity, and readability. Topical focus rises with λ until degradation, and high strength causes repetition and hallucination. Prompting plus steering gives the strongest control. — [ACL Anthology](https://aclanthology.org/2026.findings-eacl.200/); [arXiv](https://arxiv.org/abs/2505.24859)
- **SteerEval** (arXiv 2601.15809) steers summarization metrics, not summarizers. — [arXiv](https://arxiv.org/html/2601.15809)
- **ComprExIT** (arXiv 2602.03784) compresses context by transmitting information through layerwise frozen hidden states. It is architectural, not interpretability-guided. — [arXiv](https://arxiv.org/pdf/2602.03784)
- A practitioner guide says the logit lens gives "limited insight" for document-level tasks like summarization. This is secondary and not a benchmark. — [learnmechinterp](https://learnmechinterp.com/topics/logit-lens-and-tuned-lens/)

### Inferences
- The project's own E14 result (a residual-stream probe predicts needed turns at AUC 0.87 while the compressor's keeping scores 0.47) is closest in spirit to SDTP and KVpop: learned keep signals from hidden states. Framing it as "the compressor knows but doesn't act" (a knowing–doing gap) seems new for compression.

### Gaps
- I found no paper using attribution graphs (circuit tracing) to guide compression. I did not search this specifically.

## Q3. What do representation-level summarization faithfulness metrics look like?

### Takeaway
Almost all faithfulness metrics operate on output text (NLI, QA, ROUGE-gain). Representation-level work is mostly hallucination detection from internal states (SAE probes) or information-theoretic proposals. I found no metric that compares concept readouts of the model under the source vs. under the summary.

### Cited Findings
- "Semantic Faithfulness and Entropy Production Measures..." (arXiv 2512.05156, preprint) defines faithfulness through KL divergence, treating hidden layers as transforming context C into answer A. This is the closest internal or information-theoretic metric. Its results are unverified. — [arXiv](https://arxiv.org/pdf/2512.05156)
- SAE features as probes for hallucination in RAG summarization (RAGTruth). — [arXiv 2512.08892](https://arxiv.org/pdf/2512.08892)
- A clinical meta-evaluation found ROUGE-Gain had the highest average Pearson correlation (.46) with clinicians among the metrics compared. — [Adams et al., PMLR 219](https://proceedings.mlr.press/v219/adams23a/adams23a.pdf)
- A blog post argues that standard metrics "don't directly measure whether the summary preserves information required by a specific downstream task". It is informal. — [TianPan.co](https://tianpan.co/blog/2026-05-04-summarization-validity-problem-ai-pipelines)

### Gaps
- I did not search probe-based hallucination detectors for summarization (e.g. INSIDE, SAPLMA) in depth.

## Novelty verdicts for candidate ideas

### Idea 1: Workspace-preserving compression objective (lens-space distillation: compressed-memory readout ≈ full-memory readout)
**Verdict: partially done.**
- DistillLens ([2602.13567](https://arxiv.org/abs/2602.13567)) does logit-lens-space distillation, but between teacher and student models on the same input. That is model compression, not context compression.
- SONIC ([2601.21927](https://arxiv.org/pdf/2601.21927)) matches hidden states under compressed vs full context, but with cosine similarity in raw space, typically at the final layer only.
- Context distillation with soft prompts (Wingate et al. 2022) matches output KL under the compressed vs original prompt. — [summary via search](https://arxiv.org/pdf/2602.03784)

What differs, and is not found: (a) using the Jacobian/tuned lens readout as the matching space, (b) at middle-layer workspace bands, (c) at the question or final position, (d) for an agent-memory or summary compressor. Searches: 3, 6, 9, 13, 14.

### Idea 2: Lens readouts of the source as a keep/drop signal
**Verdict: no prior work found for lens readouts specifically. Partially done in the broader sense of hidden-state saliency keep/drop.**
Hidden-state or attribution-based pruning exists: SDTP ([2504.04514](https://arxiv.org/abs/2504.04514)), KVpop ([2607.05061](https://arxiv.org/pdf/2607.05061)), and self-information ([Selective Context](https://arxiv.org/abs/2310.06201)). None uses a logit, tuned, or J-lens readout as the score. Searches: 5, 7, 9, 12.

### Idea 3: Lens audit of what a compression lost (concept-disappearance metric)
**Verdict: no prior work found.** The nearest work is SAE and internal-state hallucination probes ([2512.08892](https://arxiv.org/pdf/2512.08892)), an information-theoretic faithfulness KL ([2512.05156](https://arxiv.org/pdf/2512.05156)), and the J-lens paper's own observation that ablating J-directions harms summarization. None diff verbalizable-concept readouts between full and compressed contexts. Searches: 4, 7, 9, 11.

### Idea 4: Lens-space steering of a summarizer toward "keep this" concepts
**Verdict: partially done.** Activation steering of summarizers for topical focus exists ([Findings of EACL 2026, 2505.24859](https://aclanthology.org/2026.findings-eacl.200/)). It uses contrastive steering vectors, not J-lens directions, and it found strong steering causes hallucination. The J-lens paper itself shows that coordinate swaps and injection change reports, but not in summarization. LatentQA steers by backpropagating a decoder loss ([2412.08686](https://arxiv.org/pdf/2412.08686)). What is not found: steering with J-lens vectors for concepts from the source that a downstream question needs. Searches: 8, 9, 10.

## Additional candidate ideas (not found in these searches; same caveats)

A. **Knowing–doing gap repair: probe-to-policy distillation for compressors.** Train the compressor's keep decisions (or reward its summaries via RL) to agree with a frozen probe or lens readout on its own residual stream, which already predicts needed turns (E14, AUC 0.87 vs 0.47). Closest work: KVpop (a learned utility predictor, supervised by attention) and SDTP (a saliency module). Neither uses the model's own latent "needed later" signal as a teacher for a text-level summarizer. Searches: 5, 12.

B. **Workspace capacity-aware compression budget.** The J-space holds about tens of concepts in middle layers ([workspace paper](https://transformer-circuits.pub/2026/workspace/index.html)). Use the number of distinct J-space concepts active at the question position as an adaptive compression-budget or "memory saturation" signal: compress more when the readout is stable, and keep more when concepts would drop below the readout threshold. No prior work found. Searches: 9, 5.

C. **Drift-over-iterations audit for iterative compressors.** Track lens-readout divergence across repeated compressions (summary of a summary) as an early-warning metric for "concept erosion". It would predict which facts get lost before any downstream question fails. The looped-transformer follow-up shows that edits get overwritten across loops ([2609.01924](https://arxiv.org/abs/2609.01924)), which is the analogous phenomenon inside the model. I found nothing that measures it across repeated text compressions. Searches: 9, 11.

### Gaps
- I did not search the Alignment Forum or OpenReview submissions directly. LessWrong appeared only via the Gurnee post.
- The no-prior-work verdicts rest on 14 web-search queries with LLM-summarized results. Before claiming novelty in a paper, do a Google Scholar "cited by" sweep on arXiv 2607.15495 and on DistillLens.
