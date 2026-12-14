# E15 replication on Qwen3-8B, independent of E16: run it in a second watcher alongside stages_e15_e16.sh.
E15R_DIR="${E15R_DIR:-/scratch/$USER/runs/e15-horizon-qwen3-8b-s0}"
REPO="${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT}"
STAGES=(
    "e15-qwen3-8b|$REPO/experiments/exp01_horizon_lens/run.sbatch|80|$E15R_DIR/report.json|JEVAL_RUN_DIR=$E15R_DIR,JEVAL_LENS_MODEL=Qwen/Qwen3-8B,JEVAL_LENS_REVISION=b968826d9c46dd6066d109eabc6255188de91218"
)
tier_env() {
    if [ "$2" -ge 120 ]; then echo "JEVAL_VJP_BATCH=8"; else echo "JEVAL_VJP_BATCH=2"; fi
}
