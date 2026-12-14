#!/bin/bash
#SBATCH --job-name=jeval-jlens-swaps
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=jeval-jlens-swaps-%j.log
set -euo pipefail
# the venv python needs libpython from this module on compute nodes
module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
: "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
cd "${JEVAL_REPO_ROOT}"
: "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
: "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the output directory for this run}"
: "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
: "${JEVAL_TRIAGE_REPO:?Set JEVAL_TRIAGE_REPO to a checkout of searchsim-org/cikm26-knowledge-triage}"
: "${JEVAL_SEGMENTS:?Set JEVAL_SEGMENTS to the E11 LoCoMo segments.jsonl}"
: "${JEVAL_JLENS_MODEL:?Set JEVAL_JLENS_MODEL, e.g. Qwen/Qwen3-8B}"
: "${JEVAL_JLENS_REVISION:?Set JEVAL_JLENS_REVISION to the exact model commit}"
: "${JEVAL_JLENS_LENS:?Set JEVAL_JLENS_LENS to the E12 lens, e.g. .../jlens-qwen3-8b-s0-a100/lens-last.npz}"
: "${JEVAL_LLM:?Set JEVAL_LLM to the compressor/reader model (E11: Qwen2.5-7B-Instruct)}"
: "${JEVAL_LLM_REVISION:?Set JEVAL_LLM_REVISION to the exact model commit}"
export HF_HOME="${JEVAL_CACHE_DIR}/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
# compute nodes have no route to huggingface.co; models are pre-downloaded
export HF_HUB_OFFLINE=1
# vLLM's FlashInfer sampler JIT-compiles on GPUs without prebuilt kernels (H200) and needs ninja, which
# compute nodes lack; the PyTorch sampler draws from the same distribution
export VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p "${JEVAL_RUN_DIR}"
seed=(--seed "${JEVAL_SEED:-0}")
llm=(--model "${JEVAL_LLM}" --revision "${JEVAL_LLM_REVISION}")
# a rerun skips stages whose outputs exist
[ -s "${JEVAL_RUN_DIR}/items.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.jlens_swaps items --triage-repo "${JEVAL_TRIAGE_REPO}" --segments "${JEVAL_SEGMENTS}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
# classifier side: the E12 lens read on the swap items
[ -s "${JEVAL_RUN_DIR}/read/scores.npz" ] || "${JEVAL_PYTHON}" -m jeval_v2.jlens read --model "${JEVAL_JLENS_MODEL}" --revision "${JEVAL_JLENS_REVISION}" --triage-repo "${JEVAL_TRIAGE_REPO}" --lens "${JEVAL_JLENS_LENS}" --items "${JEVAL_RUN_DIR}/items.jsonl" --output-dir "${JEVAL_RUN_DIR}/read"
# compressor and reader: the E11 model, prompt and sampling settings
[ -s "${JEVAL_RUN_DIR}/compressions.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.jlens_swaps compress "${llm[@]}" --ratio "${JEVAL_RATIO:-0.5}" --n "${JEVAL_N:-8}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
[ -s "${JEVAL_RUN_DIR}/answers.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.jlens_swaps ask "${llm[@]}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
"${JEVAL_PYTHON}" -m jeval_v2.jlens_swaps report --read-dir "${JEVAL_RUN_DIR}/read" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
