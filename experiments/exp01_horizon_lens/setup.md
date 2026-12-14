# E15 setup

Code: [jeval_v2/horizon_lens.py](../../jeval_v2/horizon_lens.py) (`fit`, `read`, `report`). Tests: [jeval_v2/tests/test_horizon_lens.py](../../jeval_v2/tests/test_horizon_lens.py). These check the binned Jacobian against a brute-force one-target-at-a-time computation, and check that with the window spanning the whole context its bins add up to E12's all-target lens.

## Environment (cluster)
Export the variables that the other `jeval_v2/slurm` scripts use, plus:

| Variable | Value |
|---|---|
| `JEVAL_LOCOMO` | `locomo10.json` |
| `JEVAL_LENS_MODEL` | `Qwen/Qwen2.5-7B-Instruct` (primary) or `Qwen/Qwen3-8B` (replication) |
| `JEVAL_LENS_REVISION` | the E11 compressor commit for Qwen2.5-7B; `b968826d9c46dd6066d109eabc6255188de91218` for Qwen3-8B |
| `JEVAL_RUN_DIR` | e.g. `/scratch/$USER/runs/e15-horizon-qwen25-7b-s0` |

Optional: `JEVAL_CONTEXT` (8192), `JEVAL_CONTEXTS` (32 per fold), `JEVAL_WINDOW` (128), `JEVAL_CAP` (256), `JEVAL_VJP_BATCH` (8), `JEVAL_SEED` (0). The defaults are the registered design; change them only for a smoke test.

## Run
```bash
# 1. smoke test first: a tiny run that exercises every stage
JEVAL_LENS_MODEL=Qwen/Qwen3-0.6B JEVAL_LENS_REVISION=c1899de289a04d12100db370d81485cdf75e47ca \
JEVAL_RUN_DIR=/scratch/$USER/runs/e15-smoke JEVAL_CONTEXTS=1 JEVAL_CAP=8 \
sbatch --account="$JEVAL_ACCOUNT" --partition="$JEVAL_GPU_PARTITION" --time=01:00:00 experiments/exp01_horizon_lens/run.sbatch

# 2. primary
JEVAL_LENS_MODEL=Qwen/Qwen2.5-7B-Instruct JEVAL_LENS_REVISION=<E11 commit> \
JEVAL_RUN_DIR=/scratch/$USER/runs/e15-horizon-qwen25-7b-s0 \
sbatch --account="$JEVAL_ACCOUNT" --partition="$JEVAL_GPU_PARTITION" experiments/exp01_horizon_lens/run.sbatch

# 3. replication: the same with Qwen/Qwen3-8B and its own run directory
```
The script skips any stage whose output exists, so a rerun after a timeout continues where it stopped (per fold).

## Cost (estimates, H200; check against the smoke run's timing)
- **Fit.**
  - One forward pass with gradients per 8192-token context, then one backward pass per readout token: about 274 tokens (256 answer tokens plus the 18 fixed words).
  - A 7B backward pass at 8k tokens takes about 1 s, so one context takes about 5 min, and 32 contexts × 2 folds about 5 GPU-hours.
  - Activations kept for the backward passes need about 35–40 GB.
- **Read:** forward passes only, about 30 windows in total; minutes.
- **Report:** CPU, minutes.
- **Request:** 12 h and 96 GB of host memory. The two fold lenses are about 450 MB each.
- **If batched backward passes fail on the cluster's attention kernel,** the code falls back to one token per backward pass. That is the same cost in FLOPs, but slower.

## Outputs (in `JEVAL_RUN_DIR`)
| File | Contents |
|---|---|
| `lens-fold{0,1}.npz` | `a` (tokens × layers × 4 bins × d), `w`, `token_ids` |
| `lens-fold{0,1}.metadata.json` | Fit conversations, contexts, pair counts per bin, tokens, dropped words |
| `read-fold{0,1}/rows.jsonl`, `scores.npy` | Per (question, turn): labels, and turn scores per layer for the 4 bins and the logit lens |
| `report.json` | AUC curves for visibility (M1) and need (M2), `G` and its interval, the gate, fold agreement |

Copy `report.json` and the two `metadata.json` files to the laptop for `results.md`.
