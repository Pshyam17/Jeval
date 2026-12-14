#!/bin/bash
#SBATCH --job-name=jeval-e16-main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=jeval-e16-main-%j.log
# E16 main run at the pilot's (layer, alpha): edited compressions (transformers), then the reader's yes/no
# question on E13 items and LoCoMo QA on the facts (vLLM), then the report. A rerun skips or resumes stages.
set -euo pipefail
module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
: "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
cd "${JEVAL_REPO_ROOT}"
: "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
: "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the E16 output directory (the pilot's)}"
: "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
: "${JEVAL_SEGMENTS:?Set JEVAL_SEGMENTS to the E11 LoCoMo segments.jsonl}"
: "${JEVAL_LOCOMO:?Set JEVAL_LOCOMO to locomo10.json}"
: "${JEVAL_TRIAGE_REPO:?Set JEVAL_TRIAGE_REPO to a checkout of searchsim-org/cikm26-knowledge-triage}"
: "${JEVAL_LLM:?Set JEVAL_LLM to the E11 compressor (Qwen/Qwen2.5-7B-Instruct)}"
: "${JEVAL_LLM_REVISION:?Set JEVAL_LLM_REVISION to the exact model commit}"
export HF_HOME="${JEVAL_CACHE_DIR}/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_HUB_OFFLINE=1
# vLLM's FlashInfer sampler JIT-compiles on GPUs without prebuilt kernels (H200) and needs ninja (see E13)
export VLLM_USE_FLASHINFER_SAMPLER=0
seed=(--seed "${JEVAL_SEED:-0}")
llm=(--model "${JEVAL_LLM}" --revision "${JEVAL_LLM_REVISION}")
dirs="${JEVAL_RUN_DIR}/directions.npz"
main="${JEVAL_RUN_DIR}/main"
[ -s "${JEVAL_RUN_DIR}/pilot/selection.json" ] || { echo "run pilot.sbatch first"; exit 1; }
[ -s "${main}/runs.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.thought_swap runs --stage main \
  --triage-repo "${JEVAL_TRIAGE_REPO}" --segments "${JEVAL_SEGMENTS}" --locomo "${JEVAL_LOCOMO}" \
  --directions "${dirs}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
"${JEVAL_PYTHON}" -m jeval_v2.thought_swap compress --stage main "${llm[@]}" --directions "${dirs}" \
  --batch "${JEVAL_BATCH:-4}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
# the E13 reader question, on every rule run and its host control (reads main/items.jsonl and controls.jsonl)
[ -s "${main}/answers.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.jlens_swaps ask "${llm[@]}" --output-dir "${main}" "${seed[@]}"
[ -s "${main}/qa.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.thought_swap qa "${llm[@]}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
"${JEVAL_PYTHON}" -m jeval_v2.thought_swap report --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
