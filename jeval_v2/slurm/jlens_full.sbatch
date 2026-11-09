#!/bin/bash
#SBATCH --job-name=jeval-jlens-full
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=jeval-jlens-full-%j.log
set -euo pipefail
# the venv python needs libpython from this module on compute nodes
module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
: "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
cd "${JEVAL_REPO_ROOT}"
: "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
: "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the output directory for this run}"
: "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
: "${JEVAL_TRIAGE_REPO:?Set JEVAL_TRIAGE_REPO to a checkout of searchsim-org/cikm26-knowledge-triage}"
: "${JEVAL_SEGMENTS:?Set JEVAL_SEGMENTS to a LoCoMo segments.jsonl}"
export HF_HOME="${JEVAL_CACHE_DIR}/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
# compute nodes have no route to huggingface.co; models are pre-downloaded
export HF_HUB_OFFLINE=1
mkdir -p "${JEVAL_RUN_DIR}"
# the full d x d lens for a small model, for jlens_trace on a laptop; model and revision default to Qwen3-0.6B
"${JEVAL_PYTHON}" -m jeval_v2.jlens_trace fit-full --triage-repo "${JEVAL_TRIAGE_REPO}" --segments "${JEVAL_SEGMENTS}" --prompts "${JEVAL_JLENS_PROMPTS:-400}" --dtype "${JEVAL_JLENS_DTYPE:-bfloat16}" --batch "${JEVAL_JLENS_BATCH:-32}" --seed "${JEVAL_SEED:-0}" --output "${JEVAL_RUN_DIR}/lens-full.npz"
