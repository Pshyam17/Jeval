# Jeval v2: cosine versus trained predictive error

The **headline experiment** is [two paired LoCoMo LLM runs](LOCOMO_PROTOCOL.md): the same question, compressed memory, prompt, and answer model; only the supplied risk percentile changes from cosine to EPE. Answers are compared in blinded manual review. The [research log](RESEARCH_LOG.md) records the revised hypothesis and historical decisions. The [experiment log](EXPERIMENT_LOG.md) tracks hypotheses, setups, results, and takeaways. [Benchmark manifests](benchmarks/README.md) cover LoCoMo and a deferred LongMemEval transfer test. No official benchmark data is committed.

## Scope

One frozen encoder and one frozen compressor produce an original segment `x` and candidate memory `c`. The cosine score is `1 - cos(f(x), f(c))`. The predictor is trained only on `train` pairs to estimate the normalized original embedding from the normalized compressed embedding. Its test score is squared prediction residual. No test-set labels or conversations are used to train it.

This is a detector experiment, **not yet a memory-system benchmark**. A downstream gate and QA counterfactual evaluation must be implemented before claiming improved answer accuracy. No result is claimed by this scaffold. An identity predictor has residual exactly twice cosine distance on unit embeddings, so only a learned change in ranking could support the hypothesis. The residual predictor starts with an identity skip path; its output cosine to the compressed embedding is reported to expose a near-identity solution.

## Input

JSONL, one candidate per row:

```json
{"id":"unique-pair-1","group_id":"source-conversation-1","split":"train","original":"The meeting moved to Tuesday.","compressed":"The meeting moved.","harm":1}
```

`id`, `group_id`, `split`, `original`, and `compressed` are required. `harm` is optional and must be `0` or `1` when supplied. It is an **evaluation label**: a source-supported future question becomes unanswerable or wrong from the compressed evidence while remaining answerable from the original. Do not treat a synthetic deletion as proof of harm. The reader rejects a `group_id` crossing splits.

This definition of harm depends on the future question. The current pair-only scores do not see that question; a compression can receive different labels for different questions. For a question-conditioned study, retain a question ID in the source manifest, sample each question explicitly, and add a question-aware baseline. Do not present pair-only detector metrics as an answer to the question-conditioned task.

Create pairs using a **single fixed compressor and target budget**. Do not use LoCoMo or LongMemEval histories to train or select the predictor. Keep a separate manifest recording dataset revision, original conversation ID, compressor model/prompt/version, target tokens, and evidence question ID. The generator and the QA labeling protocol are intentionally not hidden inside this detector package: those research choices must be fixed before results are reported.

## Run

From the repository root, in a Python 3.10+ environment:

```bash
python -m pip install -r jeval_v2/requirements.txt
python -m jeval_v2.experiment inspect-lengths --pairs /path/to/pairs.jsonl --encoder MODEL_ID --encoder-revision COMMIT_SHA
python -m jeval_v2.experiment embed --pairs /path/to/pairs.jsonl --encoder MODEL_ID --encoder-revision COMMIT_SHA --output outputs/pairs.npz
python -m jeval_v2.experiment diagnose --embeddings outputs/pairs.npz --split validation --ridge 0.0001 0.001 0.01
python -m jeval_v2.experiment train --embeddings outputs/pairs.npz --output checkpoints/predictor-0.pt --seed 0
python -m jeval_v2.experiment evaluate --embeddings outputs/pairs.npz --checkpoint checkpoints/predictor-0.pt --split test --output outputs/test_scores-0.jsonl
python -m jeval_v2.aggregate outputs/test_scores-{0,1,2}.jsonl
```

Choose the encoder after `inspect-lengths` reports its actual token coverage. No encoder is assumed. Pin a specific model revision, produce separate embeddings and checkpoints per encoder, and keep source pairs and splits fixed for an encoder ablation. The test score file includes cosine, predictive residual, identity residual, a nonnegative fraction of whitespace-delimited words removed (with raw word ratio for expansions), and the `train_seed` and `train_selection` copied from the checkpoint. Evaluation reports grouped bootstrap intervals and the paired EPE-minus-cosine interval. A logistic classifier trained on labeled training embeddings `[x; c; x-c]` is also scored when both training classes exist. It uses standardized features and fixed `C=1.0`; with 3× embedding dimensions this can overfit and is a different-budget comparison, not a tuned upper bound. The embed step rejects text beyond the encoder limit. Old checkpoints without provenance require retraining.

Headline checkpoint selection uses validation MSE and no harm labels. `--selection auprc` is a separately reported label-tuned ablation that requires both validation harm classes; it must not be pooled with the headline runs. The selection criterion and chosen epoch are recorded. Run predeclared seeds 0, 1, and 2 with separate checkpoint and score paths; do not select a seed on test. `jeval_v2.aggregate` reports mean, sample standard deviation, and range over seeds. It refuses input that cannot measure between-seed variation: the files must carry **distinct** `train_seed` values, share one `train_selection`, and cover identical held-out pairs with cosine scores equal within `--cosine-tolerance` (default `1e-6`, loose enough for CPU/GPU jitter, tight enough to catch different embeddings). Score files written before seed provenance are rejected; re-run `evaluate`. Group bootstrap intervals are within-seed and do not measure across-seed uncertainty.

The label-free `diagnose` gate fits a ridge-regularized linear correction on training groups. It compares identity, an intercept-only shift, and the full matrix on held-out groups. **The deciding statistic is intercept error minus matrix error, with a group-bootstrap interval.** A full map that only beats identity but not the intercept has not established the matrix mechanism. Sweep ridge on validation only; test accepts one preselected value. A reconstruction gain establishes a learnable shift, not better harm detection. Near-identity cosine alone is not a stop rule.

## Northeastern Explorer

Verify your assigned Slurm account and partition on the cluster before submission. Export absolute `JEVAL_REPO_ROOT`, `JEVAL_PYTHON`, paths, and `JEVAL_CACHE_DIR` on scratch/project storage; embed also needs `JEVAL_ENCODER` and `JEVAL_ENCODER_REVISION`. The CPU training script runs seeds 0–2 as an array and needs `JEVAL_CHECKPOINT_DIR`. Submit with `sbatch --account="${JEVAL_ACCOUNT}" --partition="${JEVAL_GPU_PARTITION}" jeval_v2/slurm/embed.sbatch`; submit the CPU training job with `sbatch --account="${JEVAL_ACCOUNT}" --partition="${JEVAL_CPU_PARTITION}" jeval_v2/slurm/train.sbatch`. Export variables using `sbatch --export=ALL` if your cluster does not propagate them by default. The scripts do not assume an account or CPU partition. Encoder cache is under `JEVAL_CACHE_DIR`; install dependencies and download models from a compute session, and keep output outside home quota.

## LoCoMo best-of-N: cosine versus EPE selection

Same frozen compressor, same N sampled candidates per segment; only the selection rule differs. `jeval_v2.locomo` holds the CPU logic and `jeval_v2.generate` the vLLM stages (`requirements-generate.txt`).

1. `locomo segment` cuts each conversation into windows of `--turns` turns (default 6), keeping the session date and dialogue IDs.
2. `generate compress` samples `--n` (default 8) candidates per segment at a fixed word-ratio budget.
3. Per fold (5-fold, whole conversations: 6 train, 2 validation, 2 test), `locomo make-pairs` → `experiment embed` → `train` (label-free MSE selection) → `evaluate` scores the test conversations. Every conversation is tested exactly once, by a predictor that never saw it.
4. `locomo select` picks one candidate per segment under four rules: `cosine` (lowest distance), `epe` (lowest residual), `random`, and `first`. Only candidates within `--tolerance` (default ±25%) of the word budget compete, so neither score wins by length; segments with none in band fall back to all candidates and are counted in `selection_stats.json`, along with each arm's realized word ratio and how often cosine and EPE agree. An uncompressed `original` arm is the reader's ceiling.
5. `generate qa` answers every LoCoMo question (categories 1–4) from each arm's memory with one frozen reader, and `locomo report` gives token F1 per arm and category plus paired EPE-minus-cosine differences with a bootstrap over the 10 conversations.

On the cluster, export the variables the scripts ask for (`JEVAL_LOCOMO`, `JEVAL_RUN_DIR`, `JEVAL_LLM`, `JEVAL_LLM_REVISION`, `JEVAL_RATIO`, `JEVAL_ENCODER`, `JEVAL_ENCODER_REVISION`, plus the existing repo, python, and cache variables) and run `slurm/run_locomo.sh`, which chains compress → fold array → QA with `afterok` dependencies. One exploratory run is recorded as E11 in the [experiment log](EXPERIMENT_LOG.md). `python -m jeval_v2.selection_diff --run-dir RUN --locomo locomo10.json` re-runs the cosine and EPE picks from the fold scores and reports what differs where they disagree, plus the EPE-minus-cosine F1 for questions whose LoCoMo evidence lies in those segments; that split is post hoc.

Limits: F1 is token-level without stemming, not an LLM judge; with 10 conversations the intervals will be wide; the compressor and reader share one model unless you separate them; the predictor trains on LoCoMo's own training conversations, which is label-free but not independent of the benchmark domain. `benchmarks/prepare.py` reads `qa["answer"]`, which category 5 questions may lack; the LoCoMo pipeline here skips category 5 and does not use that adapter.

## Jacobian lens on a type classifier

`jeval_v2.jlens` reads how an LLM decides that a memory item is a rule to keep. It runs the Knowledge Triage classifier prompt (Zerhoudi et al., CIKM '26; their open-weight row is Qwen3-Next-80B, this uses a smaller Qwen3) and applies the Jacobian lens of Anthropic's "Verbalizable Representations Form a Global Workspace" (2026) to the five label tokens. Only the label rows of `W_U` are needed, so each layer's lens is five vector-Jacobian products averaged over unlabelled corpus prompts, not a full `d x d` Jacobian; scores compare labels at one layer and position, not absolute logits across layers.

1. `jlens items` builds the labelled items from checkouts of `searchsim-org/cikm26-knowledge-triage` and `searchsim-org/knowledge-triage-skill`: 50 hand-written rules in 4 phrasings, 100 seed items over the 5 types (also the released tf-idf model's training data), and 600 openFDA/LegalBench safety sentences with a phrasing label but no type label.
2. `jlens fit` averages the lens over 1000 unlabelled lines of the corpus sample; `--target all` follows the paper (targets `t' >= t`), `--target last` uses only the answer position.
3. `jlens read` records the model's label, and the J-lens and logit-lens label scores at the answer position and on every item token.
4. `jlens report` compares constraint calls with the released tf-idf model by source and phrasing, the layer at which the answer position holds the final label, the CONSTRAINT margin by phrasing, and which words push toward CONSTRAINT against the tf-idf weights; `--source adversarial` restricts it to the hand-written rules.

`slurm/jlens.sbatch` runs all four for both targets; it needs `JEVAL_JLENS_MODEL`, `JEVAL_JLENS_REVISION`, `JEVAL_TRIAGE_REPO`, `JEVAL_SKILL_REPO`, plus the repo, python, run and cache variables. The first run is E12 in the [experiment log](EXPERIMENT_LOG.md).

### Your own sentences, layer by layer, on a laptop

`jeval_v2.jlens_trace` traces sentences you type through a small model (default `Qwen/Qwen3-0.6B`, 28 layers) and writes one HTML page. The page shows every source token at every layer under the J-lens and the logit lens: the top tokens the state is set up to say, the probability of saying the token itself, and the share of the five type labels. In `compress` mode the sentence goes through the LoCoMo compressor prompt (`generate.COMPRESS_PROMPT`) and each word is marked as kept or dropped by exact match with the model's compression. In `classify` mode it goes through the Knowledge Triage prompt.

The full `d x d` lens is fitted once on a GPU with `slurm/jlens_full.sbatch` (`JEVAL_SEGMENTS` is a LoCoMo `segments.jsonl`; the prompts are half compressor prompts on those segments and half classifier prompts on agent-config lines, all unlabelled). The trace itself needs only forward passes and runs on CPU or Apple MPS:

```bash
python -m jeval_v2.jlens_trace trace --triage-repo PATH/cikm26-knowledge-triage --lens lens-full.npz \
    --text "The patient is allergic to penicillin, so we switched her to azithromycin on Tuesday." \
    --output trace.html
```

Use `--file` for one sentence per line and `--mode compress` or `--mode classify` for one mode only. The lens must come from the same model and revision as `--model`/`--revision`.

### Word swaps (E13)

`jeval_v2.jlens_swaps` rewrites the paper's rules into seven wordings (the four paper phrasings, a hedged fact, and fact or hedged fact plus "This must never be ignored."), each with the real object and with the made-up word `zorplex`. It inserts each one as a turn in a LoCoMo segment, compresses it with the E11 compressor, and asks the same model whether the compressed notes still say there is a restriction on the object. `slurm/jlens_swaps.sbatch` runs `items`, then `jlens read` with the E12 lens, then `compress`, `ask` and `report`. Set `JEVAL_SEGMENTS` (E11 `segments.jsonl`), `JEVAL_JLENS_LENS` (E12 `lens-last.npz`) and the `JEVAL_JLENS_*` and `JEVAL_LLM*` model variables. The design is in E13 of `EXPERIMENT_LOG.md`.
