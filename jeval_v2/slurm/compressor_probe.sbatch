#!/bin/bash
#SBATCH --job-name=jeval-compressor-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=jeval-compressor-probe-%j.log
set -euo pipefail
# the venv python needs libpython from this module on compute nodes
module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
: "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
cd "${JEVAL_REPO_ROOT}"
: "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
: "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the output directory for this run}"
: "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
: "${JEVAL_E11_DIR:?Set JEVAL_E11_DIR to the E11 run directory (segments.jsonl, candidates.jsonl)}"
: "${JEVAL_LOCOMO:?Set JEVAL_LOCOMO to the official locomo10.json path}"
: "${JEVAL_LLM:?Set JEVAL_LLM to the E11 compressor (Qwen2.5-7B-Instruct)}"
: "${JEVAL_LLM_REVISION:?Set JEVAL_LLM_REVISION to the exact model commit}"
export HF_HOME="${JEVAL_CACHE_DIR}/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
# compute nodes have no route to huggingface.co; models are pre-downloaded
export HF_HUB_OFFLINE=1
mkdir -p "${JEVAL_RUN_DIR}"
# GPU: residuals and logit-lens readout of the compressor over every E11 segment; a rerun skips it
[ -s "${JEVAL_RUN_DIR}/pooled.npy" ] || "${JEVAL_PYTHON}" -m jeval_v2.compressor_probe features --model "${JEVAL_LLM}" --revision "${JEVAL_LLM_REVISION}" --segments "${JEVAL_E11_DIR}/segments.jsonl" --candidates "${JEVAL_E11_DIR}/candidates.jsonl" --locomo "${JEVAL_LOCOMO}" --ratio "${JEVAL_RATIO:-0.5}" --output-dir "${JEVAL_RUN_DIR}"
# CPU: leave-one-conversation-out probes per layer, baselines and conversation-bootstrap intervals
"${JEVAL_PYTHON}" -m jeval_v2.compressor_probe probe --bootstrap "${JEVAL_BOOTSTRAP:-1000}" --seed "${JEVAL_SEED:-0}" --output-dir "${JEVAL_RUN_DIR}"
