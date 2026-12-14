# Overseer-in-the-activations training: prior work and novelty check for four proposed experiments

Scope: prior work in which one model or procedure intervenes on another model's internal activations in order to train it. Searched up to Dec 2026.

Read-level legend. **[FT]** means full text, read through a fetch-and-summarize tool, so this is section-level, not line-by-line. **[ABS]** means the arXiv abstract page was read. **[SNIP]** means only search-result snippets were read. **[MEM]** means from memory and not re-verified in this session. Many 2026 arXiv entries were checked only at abstract level; method details below that go past the abstract are marked as gaps.

Queries tried (all via web search, Dec 2026):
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

---

## Experiment 1: Privileged latent teacher (overseer with lens readout plus privileged information swaps or injects concepts, then the result is distilled to LoRA)

### Takeaway
**Partially done.** The core loop has 2026 precedents: steer a privileged or outcome-informed teacher copy of the same model in activation space, then distill its outputs into the unsteered student's weights. These are Steered-Teacher OPSD and Activation-Conditioned Self-Distillation. The J-lens paper also implants workspace concepts by training. What I found no precedent for is a per-instance *overseer* that reads the student's own lens or J-space readout and conditions on privileged task information (the future question or the answer) to choose *which concept* to swap or inject. In the precedents, the steering is a fixed contrastive direction extracted from trajectories. A second unprecedented piece is applying this to memory compression, where the target is which turns to keep.

### Cited Findings
- **ST-OPSD (Steered-Teacher On-Policy Self-Distillation)** [ABS]. The teacher is "initialized from the same model" and is "reference-conditioned", so it sees privileged reference material. ST-OPSD "extracts two directions from model-generated reasoning trajectories" and applies activation steering to the teacher's hidden states. The goal is to fix "reference hallucinations" and "reconsideration suppression". The student learns from the steered teacher's token distributions while generating from the question alone. — [Chen, Liu, Chen, Wei, arXiv 2610.34005, Oct 2026](https://arxiv.org/abs/2610.34005)
- **ACSD (Activation-Conditioned Self-Distillation)** [ABS]. ACSD replaces reference-solution conditioning with a steering vector. The vector comes from contrasting activations of self-generated trajectories that reach verified-correct answers within a budget against the remaining trajectories. A frozen base model plus the vector acts as the teacher. The student learns from the teacher's next-token distributions on student prefixes and runs alone at inference, with no activation intervention. — [Lu et al., arXiv 2609.38342, Sep 2026](https://arxiv.org/abs/2609.38342)
- **Subliminal Learning Is Steering Vector Distillation** [ABS]. A system prompt is "well approximated" by a steering vector, and "a student trained on the outputs of a steered teacher learns to imitate that steering". The student learns an aligned vector over fine-tuning. Adaptive optimizers are needed, and transfer works within a model family but not across families. — [Blank, Bhatia, Rajamanoharan, Conmy, Nanda, arXiv 2606.00995](https://arxiv.org/abs/2606.00995)
- **J-lens paper §7, counterfactual reflection training** [FT].
  - Setup: about 10k production RL contexts are truncated at random turns, and a reflection question is appended. Claude Haiku 4.5 writes reflections grounded in constitution principles, and the model is fine-tuned on the reflection turn only.
  - Training does **not** intervene on the J-space directly. The J-space change is an observed outcome.
  - J-lens readouts: ethics and reflection tokens rise in the top readouts during the original, uninterrupted tasks.
  - Fabrication dishonesty: 0.25 → 0.07. Ablating 176 ethics lens vectors reverts it to 0.22.
  - Deception: 0.38 → 0.05. Ablating 63 vectors brings it back to 0.23, a partial reversal.
  — [Gurnee et al., arXiv 2607.15495](https://arxiv.org/html/2607.15495v1)
- **Privileged-information distillation for LLMs** (π-Distill) [SNIP]. The teacher sees privileged information and acts at the output and trace level, not on activations. — [arXiv 2602.04942](https://arxiv.org/pdf/2602.04942)
- **Learning using privileged information** (Vapnik & Vashist 2009) [MEM]. This is the classical framework. The teacher supplies extra information only at training time. It does not act on the student's internal states.
- **OPMD (On-Policy Mechanism Distillation)** [ABS]. A "student-compatible teacher" converts teacher representations into intermediate states the student's later layers can use. The student internalizes these states on its own on-policy trajectories. This is activation-level supervision from a teacher, but there is no privileged task information and no concept-level swap. — [Shi et al., arXiv 2610.14022](https://arxiv.org/abs/2610.14022)
- **P-LAM** [SNIP]. Internal-feature distillation in which a training-only annotation is teacher input, and an intervention head reads a frozen backbone's hidden states. It is only loosely related. — [Mathematics 14(24):4605](https://mdpi.com/2227-7390/14/24/4605)
- **Activation Oracles** and **LatentQA** [SNIP]. Both train a decoder LLM to read another model's activations. Activation Oracles inject the subject's activations into the oracle's own residual stream as norm-matched steering vectors at placeholder positions. That steers the *oracle's* input; it does not train or steer the subject. LatentQA (Pan et al.) also claims the decoder can be used to control the subject [MEM: LatentQA describes steering the target by differentiating through the decoder; not re-verified]. — [Karvonen et al., arXiv 2512.15674](https://arxiv.org/abs/2512.15674); [Pan et al., arXiv 2412.08686](https://arxiv.org/html/2412.08686)

### Inferences
- "Steer a privileged teacher in activation space, distill to the student" is now an established pattern (ST-OPSD, ACSD). A paper proposing Exp 1 must cite both and should not claim the distillation step as novel.
- Two components look novel against what I found:
  - (a) An overseer that *chooses* interventions per instance, using the lens readout plus privileged information. The precedents use a few global contrastive directions.
  - (b) Interventions expressed as swaps between verbalizable J-space concepts, which make the teaching signal interpretable.
- The J-lens §7 result is a strong motivating precedent, and also a natural baseline: text-level reflection training already moves J-space contents and behavior, and is ablation-reversible. Exp 1 should be compared against plain context distillation from a privileged prompt (future question in context). If injecting through the lens does not beat that, the overseer adds little.
- ACSD found that conditioning on a reference can be replaced by a vector. Exp 1 could replicate this cheaply as an intermediate step: build a "needed-turn" direction from the AUC-0.87 probe and steer the compressor with it, then distill.

### Gaps
- Whether ST-OPSD or ACSD steering is per-input or adaptive. The abstracts are ambiguous, and the full text was not read.
- I did not find whether LatentQA's control experiments were distilled into weights.
- I found no work on memory or summary compression that uses activation-level privileged teachers. The closest hit, "Grounding Memory Summarization in Utility Intent" (arXiv 2609.33417), appeared only as a title in search results and was not read.

---

## Experiment 2: Overseer as an RL policy whose actions are concept swaps or injections, rewarded by downstream success, then distilled

### Takeaway
**Partially done, for the RL-steering half.** Control Reinforcement Learning trains a PPO policy that picks SAE features to amplify at each token, using task reward. It reports the resulting per-token intervention logs as an interpretability tool, which is close to the "interpretable map of which thoughts help". Policy Gradient Steering learns steering vectors from behavioral objectives. What I found no precedent for:
- the action space being J-lens concept swaps;
- the policy being a separate LLM overseer that conditions on lens readouts;
- the learned policy then being distilled into the main model's weights. CRL and PGS keep interventions at inference time, though the abstracts do not explicitly rule out distillation.

### Cited Findings
- **Control Reinforcement Learning (CRL)** [ABS].
  - CRL "trains a policy to select SAE features for steering at each token, producing interpretable intervention logs", with Adaptive Feature Masking.
  - Analysis tools: branch-point tracking finds tokens where the choice of feature decides whether the answer is correct. Critic-trajectory analysis and layer-wise comparison show syntactic features early and semantic features late.
  - Evaluated on Gemma 2 2B across MMLU, BBQ, GSM8K, HarmBench and XSTest. The snippet says it uses PPO with task-specific rewards.
  — [Cho, Wu, Koshiyama, arXiv 2602.10437 (v4 Nov 2026)](https://arxiv.org/abs/2602.10437)
- **Policy Gradient Steering (PGS)** [ABS]. PGS accumulates gradients of a "temporary behavioral objective" over rollouts or demonstrations to build a "removable task vector". It is tested on a gridworld, chess puzzles and football. The vectors compose and are reversible, and nothing is distilled into weights. — [Poupart, Beynier, Maudet, arXiv 2607.27574](https://arxiv.org/abs/2607.27574)
- **Learning to Steer LLM Agents and Multi-Agent Systems** [ABS]. A GRPO-trained steering agent watches execution, decides when and how to intervene against "goal drift", and transfers to unseen executors. Its interventions appear to be at the context level, not on activations; the abstract does not specify. — [Shen et al., arXiv 2610.22316](https://arxiv.org/abs/2610.22316)
- **HyperSteer** [SNIP]. Hypernetworks are trained end-to-end to generate steering vectors conditioned on a natural-language steering prompt *and the steered LM's internals*. Training is supervised rather than RL, and the steered model is not changed. — [Sun et al., arXiv 2506.03292](https://arxiv.org/abs/2506.03292v1)
- **ReFT / LoReFT** [MEM]. ReFT learns low-rank interventions on hidden representations of a frozen model, trained by gradient on task loss. The intervention is the trained object, applied at inference. There is no separate overseer and no RL. — Wu et al. 2024, arXiv 2404.03592
- **Activation Reward Models** [SNIP]. Steering vectors are used to *build* reward models; the direction is reversed relative to Exp 2. — [arXiv 2507.01368](https://arxiv.org/pdf/2507.01368)

### Inferences
- CRL is the paper to beat or extend. Its main differences from Exp 2:
  - SAE basis vs J-lens verbalizable basis;
  - amplification vs swap;
  - small policy network vs LLM overseer;
  - no distillation step;
  - single-turn benchmarks vs long-session memory.
- Adding distillation after RL steering amounts to combining CRL or PGS with ACSD-style steered-teacher distillation. The combination appears unpublished in what I found, but each half exists.
- The "interpretable map of which thoughts help" framing was already claimed by CRL for SAE features. Novelty would rest on verbalizable concepts and on the memory and compression setting.

### Gaps
- I did not confirm whether CRL or PGS follow-up work distills learned policies into weights. Full texts were not read.
- I did not check MAIA or other automated interpretability agents in this session. From memory, MAIA (Shaham et al. 2024, arXiv 2404.14394) [MEM] runs experiments on and edits a frozen vision model to explain it and remove spurious features. I know of no MAIA-style agent that *trains* the target via its edits, but this is unverified.

---

## Experiment 3: Swap-consistency training (train the model so that swapping concept coordinates in its workspace produces the matching output change; overseer proposes swaps)

### Takeaway
**Done in principle.** Interchange Intervention Training (IIT, Geiger et al. 2022) trains a network so that interchange interventions (swapping activations at aligned locations between two inputs) produce the counterfactual output predicted by a high-level causal model. That is swap-consistency training. DAS and Boundless DAS learn the subspace in which swaps are done. What differs in Exp 3:
- the subspace is fixed by the J-lens and is verbalizable and open-vocabulary, rather than aligned to a hand-specified causal model;
- the swap is concept A→B within one input, the way J-lens does it, not a cross-input interchange;
- an overseer proposes the swaps;
- the goal is to strengthen steerability or faithfulness of an existing workspace in an LLM, rather than to induce structure in a model trained from scratch.

Treat Exp 3 as "IIT on J-space", not as a new training paradigm.

### Cited Findings
- **IIT** [SNIP]. "The neural model is pushed to conform to the causal model while still allowing it to learn from data." After an IIT update, interchange-intervention accuracy can go to 1, making the causal model an abstraction of the network. IIT has also been used to distill a teacher's causal structure into a student. — [Geiger et al., "Inducing Causal Structure for Interpretable Neural Networks", arXiv 2112.00826](https://arxiv.org/pdf/2112.00826); [Wu, Geiger et al., causal distillation, arXiv 2112.02505](https://arxiv.org/abs/2112.02505v1)
- **Type-level IIT** for character structure in subword LMs [SNIP]. This is an IIT application to language models. — [arXiv 2212.09897](https://arxiv.org/pdf/2212.09897)
- **DAS** finds alignments by gradient descent over rotated subspaces. One example reached 100% interchange-intervention accuracy for an entailment variable [SNIP]. — [Geiger et al., arXiv 2303.02536](https://arxiv.org/html/2303.02536v4)
- **Boundless DAS** found that Alpaca implements a causal model with two boolean variables [SNIP]. — [Wu et al., arXiv 2305.08809](https://arxiv.org/html/2305.08809v3)
- **Steering awareness** [SNIP]. Models fine-tuned to detect injected concept vectors reach 95.5% detection, 71.2% concept identification and zero false positives on held-out concepts across seven models. This trains a model to *report* interventions. It does not train their causal effect on task outputs. — [arXiv 2511.21399](https://www.alphaxiv.org/abs/2511.21399); [LessWrong post](https://www.lesswrong.com/posts/D7zQkrDjAKaa293EA/steering-awareness-models-can-be-trained-to-detect)
- **J-lens swap experiments** [FT].
  - In the Soccer→Rugby swap, the Soccer projection is subtracted and an equal-magnitude Rugby projection added, and the model then reports "Rugby".
  - A 14-category version reliably moves the implanted item to the top of the output distribution.
  - The authors call the lens "an imperfect tool" that captures the workspace only approximately, and it covers only single-token concepts (multi-token extension in App. A.9).
  - None of this is training. — [arXiv 2607.15495](https://arxiv.org/html/2607.15495v1)
- **VLA follow-up** [SNIP]. Swapping lens coordinates flips what a hybrid VLA model *reports* but not its actions ("says left, reaches right"). This suggests swap-consistency can fail between report and behavior, which motivates Exp 3. — [arXiv 2611.41640](https://arxiv.org/pdf/2611.41640)
- **Latent adversarial training (LAT)** [MEM].
  - Casper et al. 2024 (arXiv 2403.05030) and Sheshadri et al. 2024 targeted LAT (arXiv 2407.15549) perturb hidden activations adversarially during training so the model becomes *robust* (invariant) to them.
  - This is the opposite objective to swap-consistency, which wants *sensitivity* to specific concept edits. It is still the nearest precedent for "an adversary or overseer proposes activation edits during training".

### Inferences
- A defensible novelty claim is narrow: IIT-style training applied to an *unsupervised, verbalizable* workspace basis (the J-lens), with counterfactual targets defined by the swapped concept's word rather than a causal model, and evaluated on whether it makes behavior (not just report) follow the workspace. The VLA report/action dissociation suggests this is a real gap.
- Risk: the J-lens is recomputed from the model's own Jacobians. Training to make swaps effective changes the Jacobians, so the lens drifts and the objective is non-stationary. IIT and DAS avoid this because the alignment is fixed or learned jointly.
- LAT plus IIT together bracket the design space: train invariance to irrelevant edits and sensitivity to concept edits.

### Gaps
- I found no paper that applies IIT or DAS-style training to a logit-lens, tuned-lens or J-lens basis. Query: "fine-tuning LLM to be faithful to concept interventions … concept swap". This is a negative result from limited searching, not proof of absence.
- I did not check whether Lindsey's "directed modulation" experiments (J-lens §3.2) involved training. Those sections were not read.

---

## Experiment 4: Steering distillation in general (turning an inference-time activation intervention into weight changes)

### Takeaway
**Done, several times.** Prior work includes:
- Representation Tuning (2024), which fine-tunes with a loss on residual-stream similarity to a steering direction;
- steering-vector distillation from a steered teacher (2026), which shows subliminal learning is an instance of it;
- ACSD and ST-OPSD (2026), as in Exp 1;
- preventative steering in Persona Vectors (2025), the converse: steering is applied *during* fine-tuning so the weights do *not* absorb a trait;
- context distillation (2021–22), the prompt-level analogue;
- weight-arithmetic steering.

Exp 4 alone is not novel; it should be used as a component and baseline.

### Cited Findings
- **Representation Tuning** [SNIP]. It "extends steering by permanently changing the weights of the model via fine-tuning, obviating the need for active steering". The code uses a dual loss: token loss plus residual-stream cosine to the steering vector at chosen layers. — [arXiv 2409.06927](https://arxiv.org/pdf/2409.06927); [GitHub cma1114/representation_tuning](https://github.com/cma1114/representation_tuning)
- **Steering vector distillation** [ABS]. See Exp 1. — [arXiv 2606.00995](https://arxiv.org/abs/2606.00995)
- **Persona Vectors, preventative steering** [SNIP].
  - Steering *toward* an undesirable persona vector during fine-tuning prevents the data from instilling that trait.
  - It causes "little-to-no degradation" on MMLU, whereas post-hoc subtraction degrades capabilities.
  - Tested on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct; the same paper flags harmful training samples.
  - Note: Qwen2.5-7B-Instruct is the same base model as the user's compressor.
  — [Chen, Arditi, Sleight, Evans, Lindsey, arXiv 2507.21509](https://arxiv.org/abs/2507.21509); [Anthropic post](https://www.anthropic.com/research/persona-vectors)
- **Does Fine-Tuning Undo Activation Steering?** [SNIP]. Steering embedded in weights persists under SFT and RLHF (vector recovery ρ = 0.004). Behavior can revert because fine-tuning "routes around" the edit. — [arXiv 2608.24988](https://arxiv.org/abs/2608.24988)
- **Steering LMs with Weight Arithmetic** [SNIP]. Contrastive weight steering often beats activation steering. — [arXiv 2511.05408](https://arxiv.org/pdf/2511.05408)
- **First-Order Steering** [SNIP]. This goes the opposite way, approximating weight updates as activation steering vectors. — [arXiv 2610.04283](https://arxiv.org/pdf/2610.04283)
- **Context distillation** [MEM]. Askell et al. 2021 (arXiv 2112.00861) and Snell, Klein, Zhong 2022 (arXiv 2209.15189) distill a prompted model into an unprompted one. This is the text-level analogue, and the most direct baseline for "rule sentence appended" in the user's E13 result.

### Inferences
- For the user's project, the cheapest strong baseline for Exps 1, 2 and 4 is to context-distill the E13 rule sentence into the compressor. That should be run before any overseer is added.
- The subliminal-learning paper's findings (adaptive optimizers needed; within-family transfer only) are useful design constraints for LoRA distillation of steered behavior.

### Gaps
- Most 2026 entries are preprints read only at abstract or snippet level, and their claims are unreplicated.

---

## Other key questions (cross-cutting)

### Takeaway
- **Interpretability agents.** No agent I found *trains* its target through activation edits. MAIA [MEM] and the activation-oracle and introspective-oversight lines read or explain the model; they do not train it.
- **J-lens follow-ups.** I found no 2026 follow-up that trains through J-space. The J-lens paper's own §7 trains at the text level and observes J-space changes; §3.2 "directed modulation" is unread.

### Cited Findings
- **Training LMs for Introspective Oversight** [ABS].
  - A separate observer role is trained to answer questions about the assistant, rewarded for matching actual behavior.
  - Mean AUROC 0.907, vs honesty training 0.864, transcript monitoring 0.828, and activation oracles 0.796.
  - Training an observer makes the assistant easier to monitor for every baseline method.
  - It does not intervene on activations.
  — [Wang, Tang, Choi, Chowdhury, arXiv 2611.23365](https://arxiv.org/abs/2611.23365)
- **J-lens implementations and follow-ups** [SNIP].
  - A minimal J-lens implementation on Qwen3.5-4B. — [GitHub idhantgulati/j-lens](https://github.com/idhantgulati/j-lens/blob/main/README.md)
  - A commentary by Dehaene and Naccache. — [unicog.org PDF](https://unicog.org/wp_2025/wp-content/uploads/2026/07/Dehaene-and-Naccache-Workspace-commentary-on-Gurnee-Lindsey-June-2026.pdf)
  - The VLA "Says Left, Reaches Right" paper. — [arXiv 2611.41640](https://arxiv.org/pdf/2611.41640)
  - None of these train through J-space, judging by snippets.

### Inferences
- The overseer-trains-via-activations framing is, as far as these searches show, unclaimed as a *general* paradigm. Its pieces are claimed separately:
  - privileged teacher (LUPI, π-Distill, OPSD);
  - activation steering of a teacher plus distillation (ACSD, ST-OPSD, steering vector distillation);
  - RL over interventions (CRL, PGS);
  - swap-consistency training (IIT);
  - adversarial activation edits during training (LAT).
- The honest novelty claim is the *combination*, with a verbalizable J-space action space and the long-session memory-compression application.

### Gaps
- MAIA and other automated interpretability agents, LAT and ReFT were not re-verified this session; they are cited from memory.
- The rest of the J-lens paper (§3.2 directed modulation, §6 post-training, §9 limitations) was not read in full.
- Not searched: OpenReview, ACL Anthology or Alignment Forum directly. The search engine covered arXiv and LessWrong only incidentally.
