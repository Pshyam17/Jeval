#!/bin/bash
#SBATCH --job-name=jeval-e16-pilot
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=jeval-e16-pilot-%j.log
# E16 pilot: directions from the E15 lens, then the all-layer injection sweep, then the pre-registered
# choice of (layer, alpha). A rerun skips finished stages and resumes an interrupted compression.
set -euo pipefail
module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
: "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
cd "${JEVAL_REPO_ROOT}"
: "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
: "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the E16 output directory}"
: "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
: "${JEVAL_E15_DIR:?Set JEVAL_E15_DIR to the E15 run directory with lens-fold0.npz and lens-fold1.npz}"
: "${JEVAL_SEGMENTS:?Set JEVAL_SEGMENTS to the E11 LoCoMo segments.jsonl}"
: "${JEVAL_TRIAGE_REPO:?Set JEVAL_TRIAGE_REPO to a checkout of searchsim-org/cikm26-knowledge-triage}"
: "${JEVAL_LLM:?Set JEVAL_LLM to the E11 compressor (Qwen/Qwen2.5-7B-Instruct)}"
: "${JEVAL_LLM_REVISION:?Set JEVAL_LLM_REVISION to the exact model commit}"
export HF_HOME="${JEVAL_CACHE_DIR}/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_HUB_OFFLINE=1
mkdir -p "${JEVAL_RUN_DIR}"
seed=(--seed "${JEVAL_SEED:-0}")
llm=(--model "${JEVAL_LLM}" --revision "${JEVAL_LLM_REVISION}")
dirs="${JEVAL_RUN_DIR}/directions.npz"
[ -s "${dirs}" ] || "${JEVAL_PYTHON}" -m jeval_v2.thought_swap directions "${llm[@]}" \
  --lens "${JEVAL_E15_DIR}/lens-fold0.npz" "${JEVAL_E15_DIR}/lens-fold1.npz" --segments "${JEVAL_SEGMENTS}" \
  --output "${dirs}" "${seed[@]}"
[ -s "${JEVAL_RUN_DIR}/pilot/runs.jsonl" ] || "${JEVAL_PYTHON}" -m jeval_v2.thought_swap runs --stage pilot \
  --triage-repo "${JEVAL_TRIAGE_REPO}" --segments "${JEVAL_SEGMENTS}" --directions "${dirs}" \
  --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
# resumes: runs already in compressions.jsonl are skipped
"${JEVAL_PYTHON}" -m jeval_v2.thought_swap compress --stage pilot "${llm[@]}" --directions "${dirs}" \
  --batch "${JEVAL_BATCH:-4}" --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
"${JEVAL_PYTHON}" -m jeval_v2.thought_swap select --output-dir "${JEVAL_RUN_DIR}" "${seed[@]}"
