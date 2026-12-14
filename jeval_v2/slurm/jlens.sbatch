#!/bin/bash
#SBATCH --job-name=jeval-jlens
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=jeval-jlens-%j.log
set -euo pipefail
# the venv python needs libpython from this module on compute nodes
module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
: "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
cd "${JEVAL_REPO_ROOT}"
: "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
: "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the output directory for this run}"
: "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
: "${JEVAL_JLENS_MODEL:?Set JEVAL_JLENS_MODEL, e.g. Qwen/Qwen3-8B}"
: "${JEVAL_JLENS_REVISION:?Set JEVAL_JLENS_REVISION to the exact model commit}"
: "${JEVAL_TRIAGE_REPO:?Set JEVAL_TRIAGE_REPO to a checkout of searchsim-org/cikm26-knowledge-triage}"
: "${JEVAL_SKILL_REPO:?Set JEVAL_SKILL_REPO to a checkout of searchsim-org/knowledge-triage-skill}"
export HF_HOME="${JEVAL_CACHE_DIR}/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
# compute nodes have no route to huggingface.co; models are pre-downloaded on the login node
export HF_HUB_OFFLINE=1
mkdir -p "${JEVAL_RUN_DIR}"
model=(--model "${JEVAL_JLENS_MODEL}" --revision "${JEVAL_JLENS_REVISION}" --triage-repo "${JEVAL_TRIAGE_REPO}")
"${JEVAL_PYTHON}" -m jeval_v2.jlens items --triage-repo "${JEVAL_TRIAGE_REPO}" --skill-repo "${JEVAL_SKILL_REPO}" --output "${JEVAL_RUN_DIR}/items.jsonl"
# all: targets t' >= t as in the paper; last: only the answer position, where the label is written
for target in all last; do
    "${JEVAL_PYTHON}" -m jeval_v2.jlens fit "${model[@]}" --target "${target}" --prompts "${JEVAL_JLENS_PROMPTS:-1000}" --seed "${JEVAL_SEED:-0}" --output "${JEVAL_RUN_DIR}/lens-${target}.npz"
    "${JEVAL_PYTHON}" -m jeval_v2.jlens read "${model[@]}" --lens "${JEVAL_RUN_DIR}/lens-${target}.npz" --items "${JEVAL_RUN_DIR}/items.jsonl" --output-dir "${JEVAL_RUN_DIR}/read-${target}"
    "${JEVAL_PYTHON}" -m jeval_v2.jlens report --read-dir "${JEVAL_RUN_DIR}/read-${target}" --skill-repo "${JEVAL_SKILL_REPO}" --output "${JEVAL_RUN_DIR}/report-${target}.json"
done
