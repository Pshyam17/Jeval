# Stages for grab.sh: E15 (long-horizon lens on the compressor), then the E16 pilot, then the E16 main run.
# Sourced by grab.sh. Set the run directories below, or export them before starting the watcher.
#
# name | sbatch script | minimum GPU memory (GB) | done-file | extra exports (KEY=VAL,KEY=VAL) | progress dir
# (the progress dir is optional; it defaults to the done-file's folder. The pilot writes directions.npz one level up.)
#
# Minimum GPU memory, estimated (see each experiment's setup.md):
#   E15 fits Qwen2.5-7B with gradients through 8192-token contexts: weights about 15 GB, saved activations
#   about 36 GB, plus batched gradients. That needs an 80 GB card at least; on one, tier_env narrows the
#   batched backward passes (same result, slower).
#   E16 generates with Qwen2.5-7B in bf16 (about 15 GB plus KV cache) and runs vLLM: 40 GB is enough.
#   A V100 (32 GB, no bf16) is below both minimums.
E15_DIR="${E15_DIR:-/scratch/$USER/runs/e15-horizon-qwen25-7b-s0}"
E16_DIR="${E16_DIR:-/scratch/$USER/runs/e16-thought-swap-s0}"
: "${JEVAL_LLM:?Set JEVAL_LLM to the E11 compressor (Qwen/Qwen2.5-7B-Instruct)}"
: "${JEVAL_LLM_REVISION:?Set JEVAL_LLM_REVISION to the E11 compressor commit}"
REPO="${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT}"

STAGES=(
    "e15|$REPO/experiments/exp01_horizon_lens/run.sbatch|80|$E15_DIR/report.json|JEVAL_RUN_DIR=$E15_DIR,JEVAL_LENS_MODEL=$JEVAL_LLM,JEVAL_LENS_REVISION=$JEVAL_LLM_REVISION"
    "e16-pilot|$REPO/experiments/exp02_text_vs_thought_swap/pilot.sbatch|40|$E16_DIR/pilot/selection.json|JEVAL_RUN_DIR=$E16_DIR,JEVAL_E15_DIR=$E15_DIR|$E16_DIR"
    "e16-main|$REPO/experiments/exp02_text_vs_thought_swap/main.sbatch|40|$E16_DIR/main/report.json|JEVAL_RUN_DIR=$E16_DIR"
)

# Per-GPU settings that change speed, never results.
tier_env() {  # NAME GPU_GB -> extra exports
    case "$1" in
        e15*) if [ "$2" -ge 120 ]; then echo "JEVAL_VJP_BATCH=8"; else echo "JEVAL_VJP_BATCH=2"; fi ;;
        e16*) if [ "$2" -ge 80 ]; then echo "JEVAL_BATCH=8"; else echo "JEVAL_BATCH=4"; fi ;;
    esac
}
