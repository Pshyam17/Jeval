# E16 setup

Code: [jeval_v2/thought_swap.py](../../jeval_v2/thought_swap.py) (`directions`, `runs`, `compress`, `select`, `qa`, `report`). It reuses `jlens_swaps ask` for the E13 reader question. Tests are in [jeval_v2/tests/test_thought_swap.py](../../jeval_v2/tests/test_thought_swap.py). They check:
- the inject, ablate and swap maths;
- that the hooks edit only the chosen rows, positions and layers, and only on the prefill pass;
- that left padding and the expanded sample rows line up inside `generate`;
- run building, pilot selection and the gate.

## Depends on
E15's Qwen2.5-7B lens: `lens-fold0.npz` and `lens-fold1.npz` in `JEVAL_E15_DIR`.

## Environment (cluster)
The usual variables, plus:

| Variable | Value |
|---|---|
| `JEVAL_E15_DIR` | E15's Qwen2.5-7B run directory |
| `JEVAL_SEGMENTS` | E11 `segments.jsonl` |
| `JEVAL_LOCOMO` | `locomo10.json` |
| `JEVAL_TRIAGE_REPO` | checkout of `searchsim-org/cikm26-knowledge-triage` at `a6ceb01a…` |
| `JEVAL_LLM`, `JEVAL_LLM_REVISION` | the E11 compressor |
| `JEVAL_RUN_DIR` | e.g. `/scratch/$USER/runs/e16-thought-swap-s0` |

Optional: `JEVAL_BATCH` (4 runs per generate call, i.e. 32 sequences), `JEVAL_SEED` (0).

## Run
```bash
# smoke test first: the first few pilot runs only, then inspect pilot/compressions.jsonl by eye
python -m jeval_v2.thought_swap compress --stage pilot ... --limit 8

# 1. pilot: directions, the all-layer sweep, then the pre-registered choice -> pilot/selection.json
sbatch --account="$JEVAL_ACCOUNT" --partition="$JEVAL_GPU_PARTITION" experiments/exp02_text_vs_thought_swap/pilot.sbatch
# look at pilot/selection.json before going on; if it says "stop", revise design.md first

# 2. main run at the chosen (layer, alpha)
sbatch --account="$JEVAL_ACCOUNT" --partition="$JEVAL_GPU_PARTITION" experiments/exp02_text_vs_thought_swap/main.sbatch
```
Both scripts resume. `compress` skips runs already in `compressions.jsonl`, and the other stages skip when their output exists.

## Cost (estimates, H200; check against the smoke run)
| Stage | Runs | Estimate |
|---|---|---|
| Directions | 32 forward passes | Minutes |
| Pilot | 16 units × 163 runs = 2,608 runs × 8 samples | About 2.5–3 h |
| Main, E13 items | 200 units × 11 arms + 100 controls ≈ 2,300 runs | About 2.5 h |
| Main, LoCoMo facts | About 1,400 needed turns × 2 arms + one baseline per segment ≈ 3,400 runs | About 3.5 h |
| Reader and QA | vLLM | Under 30 min |

The time limits requested in the scripts are 8 h (pilot) and 16 h (main); resubmit to continue if either times out.

## Outputs (in `JEVAL_RUN_DIR`)
| File | Contents |
|---|---|
| `directions.npz` | `c`, `e`, `n`, `r`, `cfar` (layers × d) and `sigma` (layers) |
| `directions.metadata.json` | Words, bins, cosines between directions |
| `pilot/runs.jsonl`, `pilot/compressions.jsonl` | Pilot runs and their compressions |
| `pilot/selection.json` | The chosen (layer, alpha) and the full pilot table |
| `main/runs.jsonl`, `items.jsonl`, `controls.jsonl`, `compressions.jsonl` | Main runs, items and controls, compressions |
| `main/answers.jsonl` | Reader yes/no answers |
| `main/qa.jsonl` | LoCoMo fact QA |
| `main/report.json` | Arms, paired contrasts, mediation share, gate, fact-arm differences |
