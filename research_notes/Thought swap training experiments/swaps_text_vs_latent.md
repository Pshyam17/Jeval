# Concept swaps in activation space vs. word swaps in text, and how activation edits persist: a novelty check for four proposed experiments

Scope: literature up to Dec 2026. Read levels: **[full]** = full text read; **[abstract]** = abstract or landing page read via fetch; **[snippet]** = search-engine summary only; **[memory]** = from model memory, not re-verified this session (verify before citing). No paper was read in full this session. Treat every [snippet] and [memory] item as provisional.

Search budget: 10 web searches and 6 fetches (one returned 404). Queries tried are listed per experiment so "no prior work found" verdicts can be audited.

---

## Q1. Experiment 1: text-vs-thought mediation. Does a text word swap work by the same route as the matched J-space/SAE concept swap? Also, steering vs. prompting equivalence studies.

### Takeaway
**Partially done.** Several 2025–2026 papers compare prompting and steering, either on outcomes or on internal geometry. One fits prompt-induced activation changes with simple maps and swaps them in to test whether behaviour is recovered, which is close to a mediation test. None found pairs a *memory/compression* text edit (e.g. "This must never be ignored.") with a matched *J-space* concept swap, and none tests whether the latent swap accounts for the text edit's effect on downstream survival or answers. The Gurnee et al. workspace paper itself does not compare text edits with J-space edits.

### Cited Findings
- **AxBench (Wu et al., ICML 2025):** prompting beats all representation steering methods; finetuning comes second; SAEs are not competitive; difference-in-means is best for concept *detection*; the paper proposes ReFT-r1. This compares outcomes only, not mechanisms. — [arXiv 2501.17148](https://arxiv.org/abs/2501.17148v2); [PMLR](https://proceedings.mlr.press/v267/wu25a.html) [snippet]
- **AxBench rebuttal (Jørgensen & Hansen, 2026):** with supervised feature selection and labelling, SAEs come close to the LoRA reference on AxBench but are "still not fully competitive with prompting." — [arXiv 2605.31183](https://arxiv.org/html/2605.31183) [snippet]
- **"Steer Like the LLM" / Prompt Steering Replacement (Heyman & Vandeputte, ICML 2026):** treats prompting as a complex form of activation steering. It distils a prompt's effect into position-specific steering coefficients, and the result matches or exceeds prompting across three benchmarks, whereas standard constant-vector steering underperforms prompting. Single instructions only, not full system prompts. — [arXiv 2605.03907](https://arxiv.org/pdf/2605.03907); [PMLR v306](https://proceedings.mlr.press/v306/heyman26a.html) [snippet]
- **"Decomposing how prompting steers behavior" (Cheng & Kriegeskorte, Jun 2026):** aligns representations of the same stimuli under two prompts using nested maps (translation → rigid+scale → axis scaling → affine → nonlinear). It then tests each map *causally* by swapping a layer's hidden state for held-out stimuli and checking whether prompt-B geometry and behaviour are recovered. Translation/rigid maps capture much of the change; affine is the first tier to nearly recover the target task geometry. Three LLMs, three VLMs, six datasets. This is the closest analogue to a mediation test of "does a latent edit reproduce the prompt's effect." — [arXiv 2606.03093](https://arxiv.org/abs/2606.03093) [abstract]
- **"Steered LLM Activations are Non-Surjective" (Mishra, Khashabi, Liu, ICLR 2026 workshops):** argues, with a proof under "practical assumptions" plus experiments on three LLMs, that steering pushes the residual stream off the manifold of prompt-reachable states, so "no prompt can reproduce the same internal behavior induced by steering" (almost surely). No quantitative mediation comparison in the abstract. — [arXiv 2604.09839](https://arxiv.org/abs/2604.09839) [abstract]
- **Steering Target Atoms (2025):** translates prompts into steering interventions for a fair comparison and reports steering as more robust than prompting. — [arXiv 2505.20322](https://arxiv.org/html/2505.20322v2) [snippet]
- **Capability–behaviour trade-off (2026):** simple prompting gave the best balance of capability and control compared with feature steering. — [arXiv 2602.04903](https://arxiv.org/html/2602.04903) [snippet]
- **Multi-behaviour steering study:** steering works for dispositions (e.g. personality) and poorly for *injecting knowledge*. This bears directly on fact-survival edits. — [arXiv 2511.18284](https://arxiv.org/pdf/2511.18284) [snippet]
- **Gurnee et al., "Verbalizable Representations Form a Global Workspace" (Jul 2026):** Soccer→Rugby swap at all positions makes the model report Rugby. In the category-swap test, pure J-lens vectors drove the target into the top 5 on 88% of trials, the J-space component of concept vectors on 59%, and the non-J-space component on 5%. Workspace runs from ~L38 to ~L92 on a 0–100 reindexed scale. **The paper does not directly compare text edits with J-space edits.** The nearest thing is a paired-question protocol, in which the question changes whether a property label enters J-space. — [transformer-circuits.pub/2026/workspace](https://transformer-circuits.pub/2026/workspace/index.html) [abstract-level; first ~30% of page fetched]; [arXiv 2607.15495](https://arxiv.org/pdf/2607.15495) [snippet]
- A LessWrong critique reports that a GPT-2-small replication passes 4 of 5 workspace tests and argues these may follow from how the J-lens is built. This is a caveat for using J-space as the mediator variable. — [LessWrong](https://www.lesswrong.com/posts/GeKveaNdruATcj2Fj) [snippet]
- Earlier text→latent equivalence results: in-context demonstrations compress into "task vectors" / "function vectors" that, when patched in, reproduce the prompt's behaviour (Hendel et al. 2023, arXiv 2310.15916; Todd et al. 2024, arXiv 2310.15213). CAA (Rimsky et al. 2023, arXiv 2312.06681) found steering effects add on top of system prompts. — [memory]

### Inferences
- The question "is prompting a form of steering, and can a latent edit reproduce a prompt?" is well studied as of 2026. PSR (reproduction via position-specific steering), Cheng & Kriegeskorte (causal swap-in of fitted maps) and Mishra et al. (non-surjectivity: the reverse direction fails) together cover most of the generic version. A generic "text vs. steering" comparison would not be novel.
- What stays open is the specific combination: (a) the text edit is a *salience/priority* rule sentence attached to a fact in agent memory; (b) the latent counterpart is a *J-space* concept direction, not a CAA/SAE vector; (c) the outcome is *survival through an iterative compressor* and correctness of later follow-ups; (d) a formal mediation decomposition (indirect effect via J-space vs. direct effect). The E13 dissociation (hedging flips a classifier but not survival) suggests the text edit acts on more than one pathway, which is what a mediation design would test.
- Mishra et al. predicts that a J-space swap and a text swap *will not* produce identical states. The study should therefore be framed around matching *outcomes* and *partial mediation*, not identical states.

### Gaps
- PSR and Cheng & Kriegeskorte were not read in full, so effect sizes and whether either reports a formal indirect/direct-effect decomposition are unknown.
- The remaining ~70% of the workspace paper was not read. A text-vs-J-space comparison could exist in later sections; the fetched portion and the summariser said none was found.
- Queries tried: "AxBench steering vs prompting sparse autoencoders"; "steering vs prompting same mechanism internal representations comparison 2025"; "does steering reproduce prompting effect mediation analysis instruction vs activation steering mechanism"; ""Steer Like the LLM" activation steering mimics prompting arXiv". No paper found that does mediation between a text edit and a J-lens/workspace edit.

---

## Q2. Experiment 2: inverse lens / thought-to-text. Optimise a minimal text edit to produce a target workspace state, rather than optimising for an output.

### Takeaway
**Partially done; the generic method exists.** Optimising discrete text to match *activation targets* (ActGCG, Nov 2026), to maximally activate *SAE latents* (EPO, ADAPT), or to align with a persona direction (RESGA/SAEGA) is all published. Converting representation counterfactuals into string counterfactuals was also done earlier (Avitan et al.). Not found: a **J-lens-targeted** objective (concept present in the layer-16–24 workspace readout), a **minimal edit to existing text** (word-swap budget) rather than an appended suffix, and use of the result as **storable memory text** that reinstates a latent intervention after compression.

### Cited Findings
- **ActGCG, "Creating Steering Vectors via Input Optimisation" (Akar, ETH bachelor's thesis, arXiv Nov 2026):** modified GCG optimises a text suffix so activations match those produced by adding a steering vector. It also introduces universal suffixes, a mid-optimisation rewrite into readable text, and a soft-suffix variant. For German-language steering, a discrete suffix reproduces the behaviour "almost perfectly" and transfers across prompts and models. For anti-refusal the match is weaker (it succeeds under a phrase-avoidance metric, partially under HarmBench). The search summary says the loss is squared error against steered activations over chat-template filler positions and four layers. — [arXiv 2611.17481](https://arxiv.org/pdf/2611.17481) [abstract; loss details from snippet]
- **RESGA / SAEGA (Jan 2026):** gradient ascent optimises prompts to align representations with a persona direction or SAE feature, producing natural-language prompts. — [arXiv 2601.02896](https://arxiv.org/html/2601.02896) [snippet]
- **ADAPT (Cardoso et al., NeurIPS 2026):** hybrid prompt optimisation that finds inputs maximally activating a target SAE latent (Gemma 2 2B). — [arXiv 2602.17867](https://arxiv.org/html/2602.17867v1) [snippet]
- **EPO and fluent-elicitation benchmark:** Evolutionary Prompt Optimisation (Thompson et al. 2024) adds a fluency penalty. A 2025 follow-up adds LLM-assisted and diffusion-inpainting variants and a 205-latent SAE activation benchmark. — [arXiv 2506.15735](https://arxiv.org/html/2506.15735); [AF post](https://www.alignmentforum.org/posts/hMBTaFvAzdMNnj29c/evolutionary-prompt-optimization-for-sae-feature) [snippet]
- **Avitan, Cotterell, Goldberg, Ravfogel, "A Practical Method for Generating String Counterfactuals" (2024, rev. Feb 2025; earlier title "Intervention Lens: from Representation Surgery to String Counterfactuals"):** converts representation-space counterfactuals (e.g. gender interventions) into string counterfactuals, and uses them for bias-mitigation data augmentation. — [arXiv 2402.11355](https://arxiv.org/abs/2402.11355) [abstract]
- The Gurnee et al. workspace paper does *not* optimise inputs against J-lens targets. Its counterfactual reflection training fine-tunes weights so that J-space contains target concepts, and uses the J-lens only to measure. — [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html) [abstract-level]
- One-shot optimised steering vectors (2025) optimise the *vector* for a target output; this is the inverse direction. — [arXiv 2502.18862](https://arxiv.org/pdf/2502.18862) [snippet]

### Inferences
- ActGCG and Avitan et al. cover the core "latent intervention → text" idea. Claim novelty only for: (i) the J-lens readout as target (verbalizable workspace content, not raw activations or one SAE latent); (ii) a constrained word-swap or insertion edit on existing memory text with an edit-distance budget; (iii) the downstream use, storing the edit in agent memory and checking it survives compression. ActGCG's chat-template-filler matching and its weaker anti-refusal results suggest lens targets on factual or salience concepts may be harder than language-switch targets.
- ActGCG should be the direct baseline: activation-matching loss versus a J-lens-matching loss.

### Gaps
- ActGCG's exact layers, positions and success rates were not read in full.
- Queries tried: "optimize prompt to match steering vector activation target"; "prompt optimization maximize SAE feature activation discrete text elicitation". Not tried: "logit lens / tuned lens target prompt optimization", "minimal edit adversarial representation target". A J-lens-targeted text optimisation could exist after July 2026 and was not surfaced.

---

## Q3. Experiment 3: persistence of thought swaps through the model's own generations and re-reading (latent edit half-life across compaction rounds).

### Takeaway
**No prior work found for the exact design.** Related findings exist on within-generation recovery from steering, multi-turn steering accumulation and decay, and loop-to-loop overwriting in looped transformers. None found measures whether a concept swapped *while writing a summary* is still present in the *hidden states of a later pass that re-reads that summary*, or a half-life over repeated compaction rounds.

### Cited Findings
- **Endogenous Steering Resistance (McKenzie et al., ICML 2026):** models recover mid-generation from off-topic steering (one SAE latent boosted on every generated token) even while the steering stays active. The visible restart is often triggered by the model *reading its own off-topic text*, but staying on topic afterwards "cannot be fully explained by ordinary text continuation alone." Ablating 26 latents cuts the multi-attempt rate by 25%. — [arXiv 2602.06941](https://arxiv.org/html/2602.06941v1); [ICML poster](https://icml.cc/virtual/2026/poster/62558) [snippet]
- **Multi-turn steering (StTP/StMP, 2026):** projection-threshold steering keeps trait expression with less repetition than fixed-coefficient steering across turns. The authors say no prior work evaluated steering in multi-turn settings where effects compound. — [arXiv 2604.08169](https://arxiv.org/html/2604.08169) [snippet]
- **Looped transformers (arXiv 2609.01924):** an edit injected into Ouro's second loop survives in the answer on only 18.7% of questions, versus 56.1% and 74.4% for two standard transformers. Through the lens, each later loop cancels most of the incoming state and rewrites it. — [arXiv 2609.01924](https://arxiv.org/abs/2609.01924) [abstract]
- **Workspace paper:** does not test persistence across generated tokens or re-reading. A user-turn injection did not appear at earlier Assistant positions and showed up only when the report was elicited. Broadcast is "within a single feedforward pass"; chain-of-thought as recurrence is discussed but not tested. — [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html) [abstract-level]
- **Steering summarisation (ICML 2025 / EACL 2026 Findings):** steering controls summary properties, but high strength causes repetition and hallucination. Steering plus prompting gives the best trade-off. Single round, no persistence across rounds. — [arXiv 2505.24859](https://arxiv.org/html/2505.24859v2) [snippet]
- Anthropic's introspection work (Lindsey, 2025, transformer-circuits.pub/2025/introspection) injected concepts retroactively and tested whether the model "owns" prefilled text. It is related to injection-then-reread but is not a multi-round persistence measure. — [memory]

### Inferences
- The closest results point both ways. ESR suggests re-reading one's own text drives recovery *away* from an injected concept. The looped-transformer result shows later passes overwrite injected state. Together they predict a short latent half-life unless the concept was *verbalised* into the summary text. A useful decomposition: persistence via tokens (concept written into the summary) versus persistence via the latent alone (concept detectable on re-read without being written). This connects directly to Experiment 2.
- Measuring a half-life over repeated compaction rounds, with the J-lens as probe, appears new.

### Gaps
- A multi-turn KV-cache contamination paper (a "GCAD" method, turn-10 trait expression 78.0 → 93.1) appeared in a search summary, but the URL could not be pinned down, so it is not cited.
- The title and authors of arXiv 2609.01924 were not shown on the fetched page.
- Queries tried: "steering effect persistence re-reading own generated text activation intervention decay"; "activation steering summary persistence iterative summarization concept survives reread latent intervention"; "multi-turn steering persistence conversation trait decay StTP StMP".

---

## Q4. Experiment 4: concept swaps as counterfactual data augmentation for training.

### Takeaway
**Done in general form, so a claim of novelty would be wrong.** Interchange Intervention Training (IIT) trains on hidden-state swaps. Causal Proxy Models train on counterfactuals with hidden-state swaps on CEBaB. Representation-space counterfactuals converted to text have been used for augmentation (Avitan et al.). The Gurnee et al. paper already fine-tunes so that J-space contains target concepts. A possible novel angle is narrow: J-space swaps generating training pairs for memory/compression behaviour (e.g. teaching a compressor which facts to keep).

### Cited Findings
- **Causal Proxy Models (Wu, D'Oosterlinck, Geiger, Zur, Potts):** CPM_IN uses an auxiliary token for the intervention. CPM_HI uses IIT to swap hidden states, trained to mimic factual and counterfactual behaviour of a black-box model on CEBaB, with human-written and metadata-sampled approximate counterfactuals. State of the art on CEBaB. — [arXiv 2209.14279](https://arxiv.org/abs/2209.14279); [code](https://github.com/frankaging/Causal-Proxy-Model) [snippet]. The venue is given as ICML 2022 in a summary; from memory it is ICML 2023. Verify.
- **Representation-space counterfactuals for augmentation (2024):** intervening in representation space yields counterfactuals consistent with Pearl's definition, which can be added to training sets for robustness and fairness. — [arXiv 2402.00711](https://arxiv.org/html/2402.00711) [snippet]
- **String counterfactuals from representation interventions** used for debiasing augmentation. — [arXiv 2402.11355](https://arxiv.org/abs/2402.11355) [abstract]
- **Workspace paper:** "counterfactual reflection training" fine-tunes the model so J-space comes to contain ethical concepts, with the J-lens as the measurement. This is J-space-targeted training, though not swap-generated data. — [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html) [abstract-level]
- IIT (Geiger et al., 2022, arXiv 2112.00826), CEBaB (Abraham et al., NeurIPS 2022, arXiv 2205.14140) and ReFT (Wu et al., 2024, arXiv 2404.03592) are the canonical intervention-based training lineage. — [memory]
- "Programmable Semantic Interventions: Learning Causal Carriers from Behavioral Programs" (Nov 2026) appeared in results and may be related; not read. — [arXiv 2611.21307](https://arxiv.org/pdf/2611.21307) [title only]

### Inferences
- Pitch Experiment 4 as an *application*: J-space swap → (decoded text, model behaviour) pairs used to train a compressor or keep-policy. Do not pitch it as a new augmentation method. It also needs Experiment 2 (decoding swaps to text) or IIT-style hidden-state training to be well defined.

### Gaps
- arXiv 2611.21307 was not checked; it could overlap.
- Queries tried: "counterfactual data augmentation via representation interventions training causal proxy model"; "Causal Proxy Models CEBaB counterfactual approximation interchange intervention training".

---

## Summary verdicts

| # | Experiment | Verdict | Closest prior work | What would be new |
|---|---|---|---|---|
| 1 | Text-vs-J-space mediation | Partially done | PSR (2605.03907), Cheng & Kriegeskorte (2606.03093), non-surjectivity (2604.09839), AxBench | J-space mediator; memory-salience text edits; survival-under-compression outcome; formal indirect/direct effects |
| 2 | Inverse lens → minimal text | Partially done | ActGCG (2611.17481), Avitan et al. (2402.11355), EPO/ADAPT, RESGA/SAEGA | J-lens readout as target; edit-budgeted word swaps in existing memory text; survival of the stored edit |
| 3 | Latent edit half-life across compaction | No prior work found for exact design | ESR (2602.06941), looped-transformer 18.7% (2609.01924), multi-turn steering (2604.08169) | Hidden-state persistence across summary → re-read → re-summary rounds; token vs. latent persistence split |
| 4 | Swaps as training augmentation | Done in general | IIT, CPM (2209.14279), 2402.00711, 2402.11355, workspace reflection training | Only the application (training compressors with J-space swap pairs) |
