# What is live, frozen, and stale in jeval_v2 (2026-12-14)

How this was decided: a call graph from the commands that E15/E16 actually run
(`experiments/exp0*/*.sbatch`, `experiments/smoke/smoke.sh`), then a second pass that adds the
E12–E14 commands and the step that made `segments.jsonl`. Anything reached by neither pass is stale.
Every stale file or function has a comment starting `# STALE` (`grep -rn "# STALE" jeval_v2`).
Nothing has been deleted or moved.

## Live: the current compressor work (E15, E16)
| Code | Role |
|---|---|
| `horizon_lens.py` | E15 lens: fit, read, report |
| `thought_swap.py` | E16: directions, runs, compress, select, qa, report |
| `jlens_swaps.py` `ask` | E16 main asks the E13 question of every run |
| `experiments/hpc/grab.sh` + `stages_*.sh` | GPU watcher |

## Frozen: finished experiments whose code E15/E16 also imports
Keep these; changing them changes E15/E16.

| Code | Finished experiment | What E15/E16 take from it |
|---|---|---|
| `jlens.py` | E12 | `run_layers`, `module_literal` |
| `jlens_trace.py` | E12 full lens | `load`, `compress_prompt` |
| `jlens_swaps.py` (rest) | E13 | nonce, rule sentence, hosts, `swap_object` |
| `compressor_probe.py` | E14 | `STOP`, `evidence_ids`, `kept_share`, `turn_spans` |
| `generate.py` | E11 compressions | `COMPRESS_PROMPT`, `QA_PROMPT`, `chat`, `load_llm` |
| `locomo.py` (unmarked part) | data | segmenting, rendering, scoring answers, jsonl helpers |
| `slurm/jlens*.sbatch`, `slurm/compressor_probe.sbatch`, `slurm/locomo_compress.sbatch` | E12–E14, the segments file | reproduce those runs |

## Stale: the EPE-vs-cosine side study (E00–E11)
E11 came out null for EPE over cosine, and nothing on the compressor path uses this code.
It stays only so that E00–E11 numbers can be reproduced.

| Code | What it did |
|---|---|
| `experiment.py`, `data.py`, `model.py`, `diagnose.py` | embed pairs, train the predictor, score EPE |
| `predictor_report.py`, `aggregate.py`, `inspect_run.py` | per-fold reports, seed aggregation, fold inspection |
| `selection_diff.py` | post-hoc cosine-vs-EPE pick differences |
| `locomo_prompt_pairs.py` | blinded risk-percentile prompts |
| `benchmarks/prepare.py` | benchmark pair preparation |
| `locomo.py`: `ARMS`, `COMPARISONS`, `pair_id`, `fold_splits`, `build_pairs`, `eligible`, `select`, `report`, `run_make_pairs`, `run_select`, `run_report` | the fold, selection and QA-report pipeline of E11 |
| `slurm/embed.sbatch`, `train.sbatch`, `locomo_folds.sbatch`, `locomo_qa.sbatch`, `run_locomo.sh` | E11 jobs |
| `slurm/watch_and_grab_locomo.sh` | replaced by `experiments/hpc/grab.sh` |
| tests: `test_core`, `test_diagnose`, `test_aggregate`, `test_locomo_prompt_pairs`, `test_selection_diff`, `test_benchmark_prepare` | tests for the above |

Known bugs in stale code, left unfixed on purpose (see `explained/03`): `aggregate.py` needs harm
labels; `selection_diff.body` drops the first line. (The missing `finish_reason` in compressions is in
`generate.py`, which is frozen, not stale: worth fixing before it is reused.)

## Already archived
`jeval_v1/` (archived 2026-09-28). Nothing in `jeval_v2` or `experiments` imports it.

## Not stale but worth knowing
- `jlens_trace trace` is run by hand only (README); no sbatch calls it.
- `experiment inspect-lengths` and `experiment diagnose` were never called by a script.
