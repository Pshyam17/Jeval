#!/bin/bash
#SBATCH --job-name=jeval-e15-horizon-lens
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=jeval-e15-horizon-lens-%j.log
# E15: fit the long-horizon lens on each fold, read it on the other fold, report. A rerun skips finished stages.
set -euo pipefail
# the venv python needs libpython from this module on compute nodes
module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
: "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
cd "${JEVAL_REPO_ROOT}"
: "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
: "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the output directory for this run}"
: "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
: "${JEVAL_LOCOMO:?Set JEVAL_LOCOMO to locomo10.json}"
: "${JEVAL_LENS_MODEL:?Set JEVAL_LENS_MODEL (primary: the E11 compressor, Qwen/Qwen2.5-7B-Instruct)}"
: "${JEVAL_LENS_REVISION:?Set JEVAL_LENS_REVISION to the exact model commit}"
export HF_HOME="${JEVAL_CACHE_DIR}/hf"
export HF_HUB_CACHE="${HF_HOME}/hub"
# compute nodes have no route to huggingface.co; models are pre-downloaded
export HF_HUB_OFFLINE=1
mkdir -p "${JEVAL_RUN_DIR}"
model=(--model "${JEVAL_LENS_MODEL}" --revision "${JEVAL_LENS_REVISION}" --locomo "${JEVAL_LOCOMO}"
       --context "${JEVAL_CONTEXT:-8192}")
for fold in 0 1; do
  [ -s "${JEVAL_RUN_DIR}/lens-fold${fold}.npz" ] || "${JEVAL_PYTHON}" -m jeval_v2.horizon_lens fit "${model[@]}" \
    --fold "${fold}" --contexts "${JEVAL_CONTEXTS:-32}" --window "${JEVAL_WINDOW:-128}" --cap "${JEVAL_CAP:-256}" \
    --batch "${JEVAL_VJP_BATCH:-8}" --seed "${JEVAL_SEED:-0}" --output "${JEVAL_RUN_DIR}/lens-fold${fold}.npz"
done
for fold in 0 1; do
  # the lens fitted on fold f is read on the other fold's conversations
  [ -s "${JEVAL_RUN_DIR}/read-fold${fold}/scores.npy" ] || "${JEVAL_PYTHON}" -m jeval_v2.horizon_lens read "${model[@]}" \
    --lens "${JEVAL_RUN_DIR}/lens-fold${fold}.npz" --output-dir "${JEVAL_RUN_DIR}/read-fold${fold}"
done
"${JEVAL_PYTHON}" -m jeval_v2.horizon_lens report --read-dir "${JEVAL_RUN_DIR}/read-fold0" "${JEVAL_RUN_DIR}/read-fold1" \
  --lens "${JEVAL_RUN_DIR}/lens-fold0.npz" "${JEVAL_RUN_DIR}/lens-fold1.npz" --seed "${JEVAL_SEED:-0}" \
  --output "${JEVAL_RUN_DIR}/report.json"
