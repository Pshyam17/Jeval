# Novelty check: mathematical modifications of the Jacobian lens (J-lens)

Read levels used below:
- **full/HTML**: read the paper's HTML body (in part) this session.
- **abstract**: read only the arXiv abstract page this session.
- **snippet**: seen only as a search-result summary this session.
- **recalled**: known from training data (cutoff mid-2026), NOT fetched this session; check the details before citing.

Search budget: about 18 tool calls (searches plus fetches). Several 2026 J-lens follow-ups turned up that the brief did not list. The most important are 2608.25347 (horizon/energy decomposition), J-Comm 2610.32871 (cross-model J-lens interface), 2611.33304 (cross-model J-space rotation), 2611.34986 (tangent-native J-lens), and two second-order efforts (the H-space repo and a Kiruluta preprint).

## 1. Horizon-weighted / long-range lens

### Takeaway
**Partially done.** Two papers already weight or decompose the lens over the lag τ = t'−t. Ostrow et al. write the lens as an explicit uniform average over lags 1..H and generalise it to frequency-weighted "ω-J-lenses". Yan et al. decompose the Jacobian by (source, target) position pairs, filter it by energy, and mask the diagonal. No paper we found uses a long-range-only window (t'−t ≥ Δ) or weights that cross a segment or compaction boundary to isolate distant-future contributions.

### Cited Findings
- Ostrow, Qian, Liu, Fiete, "A Mathematical Theory of the Jacobian Lens", arXiv 2610.31955 (v3), 2026 (read level: full/HTML, first ~100k chars). They define J_H(ℓ) = E_c[(1/H) Σ_{τ=1..H} K(c,ℓ,τ)], where K maps the state at (ℓ,t) to (L,t+τ). They note that uniform lag weighting is a Fourier zero-frequency projection and generalise it to ω-J-lenses with weights e^{−iωτ}, ω∈[−π,π]. They also note that lag-decaying modes are attenuated by the averaging. — [arXiv HTML](https://arxiv.org/html/2610.31955)
- Yan, Ding, Tan, Chen, Wang, Li, Ling, "Short Horizons and Sparse Concepts: a Mathematical View of the Readout in the J-lens", arXiv 2608.25347, Aug 2026 (read level: full/HTML, partial). Findings:
  - Jacobian energy is sparse, decays with depth, and concentrates in a few source-target position pairs. They read this as "short-horizon and sparse-concept predictions".
  - Improvement method: build the lens from only the top-j fraction of position pairs by energy. Top-j = 0.1–0.2 raised ICR from 18.71 to about 22 on Qwen3-8B.
  - Decoupling method: diagonal-only (t'=t) versus "w/o Diag". Removing the diagonal hurt both metrics (SHL 0.63, ICR 15.02).
  - Selection is by energy, not by distance. No long-range-only window is used. — [arXiv abs](https://arxiv.org/abs/2608.25347), [HTML](https://arxiv.org/html/2608.25347)
- Gurnee et al. 2026 define the lens as an average over present and future outputs. The baseline already includes t'>t, but with no distance weighting. — [arXiv 2607.15495](https://arxiv.org/html/2607.15495v1) (read level: snippet)
- Pal, Sun, Yuan, Wallace, Bau, "Future Lens: Anticipating Subsequent Tokens from a Single Hidden State", CoNLL 2023, arXiv 2311.04897. They decode tokens N steps ahead from one hidden state using learned linear maps and soft prompts. This is a fixed-offset future readout, but learned and non-Jacobian. — [arXiv](https://arxiv.org/abs/2311.04897) (read level: abstract/snippet)

### Inferences
- A general weight w(τ) is close to the ω-J-lens family, which is a special case with complex exponential weights. A reviewer would likely see a plain "weighted J-lens" as incremental.
- The novel part would be:
  - (a) a hard long-range cut (τ ≥ Δ), or targets defined by crossing a segment or compaction boundary rather than by raw distance;
  - (b) showing that long-range readouts differ from short-range ones.
- Yan et al.'s finding that energy is short-horizon and diagonal-heavy suggests a long-range lens could be low-energy and noisy. That supports doing it and is also a risk.

### Gaps
- Not read: the last ~38k characters of Ostrow et al. (they may include ω-lens experiments), and Yan et al.'s Figure 2, which shows energy versus horizon.
- Queries tried for long-range or boundary versions, none of which found one: "Jacobian lens global workspace follow-up long-range horizon future tokens arXiv 2026"; plus inspection of the two papers above.

## 2. Lens through a compaction channel (compressor Jacobian composed with reader Jacobian via soft tokens / Gumbel)

### Takeaway
**No prior work found** for a J-lens-style averaged Jacobian composed through a generated-text bottleneck. Two neighbouring lines of work exist:
- Gumbel or straight-through relaxations of discrete compressors, used for training rather than interpretation.
- J-Comm, which passes vocabulary-indexed J-lens readouts (token IDs plus scalars) between two models. This is a discrete vocabulary channel, but not one built by differentiating through generated summary text.

### Cited Findings
- Li, Wang et al., "Large Language Model as Token Compressor and Decompressor", arXiv 2603.25340, 2026 (read level: snippet). The compressor emits discrete Z-tokens, uses Gumbel-Softmax with a straight-through estimator, and adds a soft/hard consistency loss. It is used to train end to end, not as a lens. — [arXiv](https://arxiv.org/abs/2603.25340)
- Wang et al., "J-Comm: Jacobian-Guided Latent Communication between LLM Agents", arXiv 2610.32871, Oct 2026 (read level: full/HTML, partial). The Sender sends its top P=32 token IDs by signed J-lens readout, plus the readout values. The Receiver rebuilds them with its own lens anchors and injects them during prefill. — [arXiv HTML](https://arxiv.org/html/2610.32871)
- Hofmann/Chevalier-type soft-context compressors (ICAE, AutoCompressor, gist tokens) are continuous bottlenecks, not text. (read level: recalled; also mentioned in snippet for [2609.27248](https://arxiv.org/pdf/2609.27248))

### Inferences
- Composing d(summary-token distribution)/d(source state) with d(answer)/d(summary embeddings), via expected embeddings Σ p_v e_v, is mathematically ordinary (chain rule plus a softmax relaxation). We found no instance of it as an interpretability lens or as a predictor of what survives compaction.
- A fair framing: "J-lens analogue of attribution through a discrete bottleneck". Cite J-Comm as a hand-designed vocabulary channel and Gumbel compressors as the relaxation precedent.

### Gaps
- Not searched: gradient attribution through chain-of-thought or generated text (e.g., "attribution through sampled tokens", "gradient of answer w.r.t. CoT"). A targeted search should be run before claiming novelty.
- Queries tried: "differentiable text bottleneck summary Gumbel-softmax gradient through compressor reader LLM context compression attribution".

## 3. Lyapunov / iterated lens across compaction rounds

### Takeaway
**Partially done in spirit, not in setting.** Ostrow et al. explicitly frame the J-lens as a finite-time Lyapunov (FTLE) analysis. Their evolution variable is depth (layer ℓ→L) with token lag as the "spatial" coordinate, and they classify directions by growth or decay. We found no work that computes the round-to-round Jacobian of repeated compaction (summary_k → summary_{k+1}) or its Lyapunov spectrum.

### Cited Findings
- Ostrow et al. 2610.31955:
  - The J-lens "identifies coherent features, directions that act like leading, spatially coherent finite-time Lyapunov modes".
  - Effective exponent: (1/T) log a(v), with T = L−ℓ.
  - Leading singular value σ₁ = max_v ρ_c·ρ_τ·a, the product of context coherence, lag coherence and magnitude.
  - They note that transformers have finitely many layers, so only finite-time quantities exist. — [arXiv HTML](https://arxiv.org/html/2610.31955) (read level: full/HTML, partial)
- "Large Language Models as Nonlinear Dynamical Systems: The Three Clocks of Depth, Training, and Generation", arXiv 2611.21983. Estimates per-layer Jacobian top singular values by power iteration (JVP/VJP). It has a "generation" clock, but we did not confirm whether it builds iterated-generation Jacobians. — [arXiv](https://arxiv.org/pdf/2611.21983) (read level: snippet)
- Residual-Jacobian spectra across 38 LLMs, "Transformer Alignment in Large Language Models", arXiv 2407.07810. — [arXiv](https://arxiv.org/html/2407.07810v1) (read level: snippet)
- Angle and gradient Lyapunov exponents at initialization, arXiv 2403.02579 ("Geometric Dynamics of Signal Propagation Predict Trainability of Transformers"). — [arXiv](https://arxiv.org/html/2403.02579v1) (read level: snippet)
- Compaction-as-iteration has been studied empirically, without Jacobians. "What to Keep, What to Forget: A Rate–Distortion View of Memory Compaction" (arXiv 2607.08032) predicts super-linear error growth with the number of compactions. — [arXiv](https://arxiv.org/pdf/2607.08032) (read level: snippet)

### Inferences
- Treating compaction rounds as the time axis is a different dynamical system from the depth axis used by Ostrow et al. Their FTLE vocabulary can be borrowed directly. Cite them as the closest precedent and do not claim the "J-lens = Lyapunov" link as new.
- A practical issue: each round passes through a discrete text bottleneck. Any round-to-round Jacobian therefore depends on idea 2's relaxation, so ideas 2 and 3 are coupled.

### Gaps
- Queries tried: "Lyapunov exponents transformer residual stream Jacobian singular values layers"; "repeated summarization iterated compression information decay dynamical system LLM memory fixed point Jacobian". Neither found a round-to-round compaction Jacobian.

## 4. Second-order "binding lens" (averaged mixed Hessians)

### Takeaway
**Partially done, with negative or unverified results.** A public, preregistered "H-space / mean H-lens" project computed context-averaged Hessians as the second-order J-lens analogue and did not find J-like structure. A ResearchGate preprint (Kiruluta) reportedly includes a subspace-restricted Hessian, a path-conditioned sequence lens and binding diagnostics, but we could not access it. Classical Hessian interaction attribution (Integrated Hessians, Faith-Shap) predates both. Cross-position mixed derivatives aimed at subject–relation–object binding have not, as far as we found, been shown to work.

### Cited Findings
- Raphael Khalid, "H-space: searching for the second-order workspace of LLMs" (GitHub, statuses dated Oct 8 and Oct 26–28, 2026; read level: full repo README).
  - Mean H-lens = "context-averaged Hessian … the true second-order analog of the J-lens". A lemma states that a finite 2×2 interaction equals the Hessian averaged over the rectangle.
  - Models: Qwen3.5-0.8B and Qwen3.6-27B.
  - Preregistered Run 1 FAILED (not reproducible; heavy tails). A punctuation-conditional structure did replicate.
  - Pairwise interaction was 5.8× twins at L16 and 2.5× at L40.
  - The author concludes "no J-like H-space was found at the tested resolution". No binding tests were run.
  - Not peer reviewed. — [GitHub](https://github.com/RaphaelKhalid/hspace)
- Andrew Kiruluta, "Probing the Formation and Dynamics of J-Space in Language Models" (ResearchGate preprint, 2026; read level: snippet only, 403 on fetch). The search summary says it introduces a "subspace-restricted Hessian", a "path-conditioned sequence lens" and "binding diagnostics for ordered multi-token content". — [ResearchGate](https://www.researchgate.net/publication/410399813_Probing_the_Formation_and_Dynamics_of_J-Space_in_Language_Models)
- An explainer notes the first-order lens misses concepts that act only through gated or nonlinear interactions. — [learnmechinterp.com](https://learnmechinterp.com/topics/jacobian-lens/) (read level: snippet)
- Classical interaction attribution (read level: recalled):
  - Janizek, Sturmfels, Lee, "Explaining Explanations: Axiomatic Feature Interactions for Deep Networks" (Integrated Hessians), JMLR 2021, arXiv 2002.04138. — [arXiv](https://arxiv.org/abs/2002.04138)
  - Tsai, Yeh, Ravikumar, "Faith-Shap: The Faithful Shapley Interaction Index", JMLR 2023, arXiv 2203.00870. — [arXiv](https://arxiv.org/abs/2203.00870)

### Inferences
- Do not claim "second-order J-lens" as new. Possible differentiators: cross-position mixed blocks d²/(dh_{l,t} dh_{l,s}) targeted at binding (subject at s, relation at t), evaluated on fact-recall or binding tasks. H-space mostly measured same-position interactions and ran no binding tests.
- The H-space failures (heavy tails, poor reproducibility) are a concrete warning about estimator variance.

### Gaps
- Kiruluta preprint full text not accessed (403). Its binding diagnostic may overlap heavily with idea 4. Get the PDF before claiming novelty.
- Queries tried: "Jacobian lens Hessian second-order interaction binding J-space".

## 5. Conditional / mixture-of-Jacobians lens

### Takeaway
**Partially done at the endpoints, not in between.**
- The global average is the J-lens.
- The per-input Jacobian is gradient or attribution patching, or "locally linear" detached-Jacobian analyses.
- A tangent-native, on-manifold J-lens has been described analytically.

We found no clustered, mixture, low-rank-plus-input-dependent, or amortised-network J-lens.

### Cited Findings
- Mackey, Rinderspacher, Franaszczuk, Boothe, "How to track your tangent space: the geometry of the linear representation hypothesis", arXiv 2611.34986, Oct/Nov 2026 (read level: abstract). It decomposes the J-lens into on-manifold and off-manifold parts and gives an analytic "tangent-native J-lens". It argues the off-manifold extension can change the workspace readout arbitrarily. — [arXiv](https://arxiv.org/abs/2611.34986)
- Explainers state that the J-lens is deliberately context-independent and that the true local Jacobian differs for any single prompt. — [learnmechinterp.com](https://learnmechinterp.com/topics/jacobian-lens/); [HF blog](https://huggingface.co/blog/dlouapre/j-space) (read level: snippet)
- Belrose et al., "Eliciting Latent Predictions from Transformers with the Tuned Lens", arXiv 2303.08112, 2023. It learns per-layer affine translators that are input-independent. — [arXiv](https://arxiv.org/abs/2303.08112) (read level: recalled)
- Per-example first-order approximations (read level: recalled):
  - Nanda, "Attribution Patching", 2023 blog. — [neelnanda.io](https://www.neelnanda.io/mechanistic-interpretability/attribution-patching)
  - Kramár et al., "AtP*", arXiv 2403.00745, 2024. — [arXiv](https://arxiv.org/abs/2403.00745)
- Golden, "Large Language Models are Locally Linear Mappings", arXiv 2505.24293, 2025. It computes an exact per-input detached Jacobian. — [arXiv](https://arxiv.org/abs/2505.24293) (read level: recalled; verify)

### Inferences
- The "between global and per-example" family looks open. The most defensible novel piece is an amortised or clustered J_l(h) that is validated against per-example Jacobians and the global lens. Context coherence ρ_c in Ostrow et al. is the natural diagnostic for when conditioning should help.

### Gaps
- Queries tried: "Jacobian lens input-dependent conditional local Jacobian steering optimal transport J-space". We did not search "mixture of linear maps lens" or "piecewise-linear logit lens" separately.

## 6. Covariance-whitened minimum-norm write operator; OT concept swaps in J-space

### Takeaway
**Partially done.**
- J-Comm already writes into a model through a regularised dual-dictionary (ridge, min-norm-like) solve over J-lens anchors, without covariance whitening.
- LEACE, MiMiC and activation transport (AcT, LinEAS) are the established on-manifold, covariance-aware and OT-based editing methods, but none is restricted to J-space.

We found no Σ-whitened J-space write operator and no OT swap in J-space coordinates.

### Cited Findings
- J-Comm (2610.32871; read level: full/HTML, partial):
  - With B the Receiver's anchor rows, D = (BBᵀ + λI)⁻¹B and d = Dᵀc, with λ = 1e-3. This minimises ‖Bd − c‖² + λ‖d‖² and accounts for overlap among non-orthogonal anchors.
  - The norm is calibrated to a reference layer.
  - No covariance whitening. — [arXiv HTML](https://arxiv.org/html/2610.32871)
- Steering along J-lens vectors h ← h + α v_t is the simple baseline. — [GitHub j-lens-steering](https://github.com/ndrew1337/j-lens-steering) (read level: snippet)
- Recalled references, not fetched:
  - Belrose et al., "LEACE: Perfect linear concept erasure in closed form", NeurIPS 2023, arXiv 2306.03819. Covariance-whitened, least-squares-optimal erasure. — [arXiv](https://arxiv.org/abs/2306.03819)
  - Singh et al., "Representation Surgery: Theory and Practice of Affine Steering" (MiMiC), ICML 2024, arXiv 2402.09631. Mean and covariance matching, an OT-optimal affine map under Gaussian assumptions. — [arXiv](https://arxiv.org/abs/2402.09631)
  - Rodriguez et al., "Controlling Language and Diffusion Models by Transporting Activations" (AcT), arXiv 2410.23054, 2024. — [arXiv](https://arxiv.org/abs/2410.23054)
  - Rodriguez et al., "LinEAS: End-to-end Learning of Activation Steering with a Distributional Loss", arXiv 2503.10679, 2025. — [arXiv](https://arxiv.org/abs/2503.10679)

### Inferences
- The formula δh = ΣJᵀWᵀ(WJΣJᵀWᵀ)⁻¹Δ is the minimum Σ⁻¹-norm solution of WJδh = Δ. It is a standard generalised least-norm (Mahalanobis) solution. The novelty, if any, is in applying it to the J-lens readout. Present it as "J-Comm's ridge write plus LEACE-style whitening", not as a new operator.
- OT swaps restricted to J-space coordinates are a direct composition of AcT/MiMiC with a J-space projection. We found no instance, but it is incremental.

### Gaps
- Queries tried: "Jacobian lens input-dependent conditional local Jacobian steering optimal transport J-space" (OT hits were unrelated: 2303.11793 adversarial defense, a diffusion paper). Not searched: "whitened steering vector Mahalanobis minimum norm activation edit".

## 7. J-SAE: dictionary learning on J_l h

### Takeaway
**No prior work found** for an SAE trained on the J-lens projection J_l h, or on J-space coordinates. Neighbours:
- Jacobian SAEs (Farnik et al. 2025) sparsify the Jacobian between two SAEs, which is a different object.
- End-to-end SAEs (Braun et al. 2024) make features output-relevant through a KL loss, not by projecting first.
- The original J-space is already a fixed, non-learned, token-indexed sparse nonnegative dictionary.

### Cited Findings
- Farnik, Lawson, Houghton, Aitchison, "Jacobian Sparse Autoencoders: Sparsify Computations, Not Just Activations", ICML 2025 (PMLR 267), arXiv 2502.18147. Two SAEs on MLP input and output, with a penalty on the Jacobian between their latents. — [arXiv](https://arxiv.org/abs/2502.18147); [PMLR](https://proceedings.mlr.press/v267/farnik25a.html) (read level: snippet/abstract)
  - **Naming collision:** "JSAE" is taken, so pick another name (e.g., "J-projected SAE").
- Braun, Taylor, Goldowsky-Dill, Sharkey, "Identifying Functionally Important Features with End-to-End Sparse Dictionary Learning", arXiv 2405.12241, 2024. — [arXiv](https://arxiv.org/abs/2405.12241) (read level: recalled)
- J-lens vectors are token-indexed and built from model weights, with no learned decoder. The workspace paper uses SAEs to examine what lies inside and outside J-space. TransformerLens decomposes SAE directions into J-lens vectors. — [transformer-circuits.pub](https://transformer-circuits.pub/2026/workspace/index.html); [TransformerLens docs](https://transformerlensorg.github.io/TransformerLens/generated/code/transformer_lens.tools.analysis.jacobian_lens_decomposition.html) (read level: snippet)
- A community repo lists SAE training as future work, not on J-space. — [GitHub jlens-workspace](https://github.com/NullLabTests/jlens-workspace) (read level: snippet)

### Inferences
- The idea looks unclaimed. A reviewer will ask how it differs from e2e SAEs with a linearised downstream. Ostrow et al. also flag that SVD and J-space sparse coding differ, which a learned dictionary on J h could connect.
- Caveat: "Beyond SAEs: Consistent Concept Discovery with Sparse Coding" (arXiv 2610.23801) appeared in results but was not read.

### Gaps
- Queries tried: "Jacobian sparse autoencoders sparsify computation Farnik 2025"; "sparse autoencoder trained on Jacobian lens projection J-space dictionary learning output-causal features".

## 8. Cross-model lens interface via shared vocabulary readout

### Takeaway
**Done (largely).**
- J-Comm uses vocabulary-indexed J-lens coordinates as the interchange format between different models. The Sender reads; the Receiver writes into intermediate layers. It covers Qwen3-8B→Qwen3-4B with a shared vocabulary, and Qwen3-8B→Llama-3.2-3B across tokenizers.
- Murphy and Brostow show that J-spaces of different models, including vision models, align up to a single rotation, and transfer steering vectors across them.

### Cited Findings
- J-Comm, arXiv 2610.32871 (read level: full/HTML, partial).
  - "Its correspondence is defined by shared token identities and does not require matching activation coordinates."
  - The Receiver writes through its own calibrated lens anchors during prefill. It needs no shared KV cache and no matching widths.
  - Cross-vocabulary handling: string matching plus mean subtoken embeddings. — [arXiv HTML](https://arxiv.org/html/2610.32871)
- Murphy and Brostow, "The Platonic Representation Hypothesis in Jacobian-Space: Language and Vision Models Agree Approximately Up to a Rotation", arXiv 2611.33304, Nov 2026 (read level: abstract). A single rotation fitted on a subset of words maps one model's J-space onto another's and generalises to held-out words. Rotated LM word vectors steer a VLM, an image generator and an ImageNet classifier. — [arXiv](https://arxiv.org/abs/2611.33304)
- Earlier non-J-lens cross-model transfer (read level: recalled; verify):
  - Lindsey et al., "Sparse Crosscoders" (transformer-circuits 2024).
  - Oozeer et al., "Activation Space Interventions Can Be Transferred Between LLMs", arXiv 2503.04429, 2025.
  - Chen et al., "Transferring Features Across Language Models With Model Stitching", arXiv 2506.06609, 2025.

### Inferences
- Do not claim idea 8 as novel. Remaining differentiators are narrow, for example using it specifically as a compactor→reader interface for memory, or evaluating loss across compaction. J-Comm is the baseline to beat or cite.

### Gaps
- Not checked: whether J-Comm evaluates reading as well as writing the other model's workspace, beyond message injection.
- Kiruluta's "path-conditioned sequence lens" may also bear on cross-model or multi-token reading.
