# Experiments

One folder per experiment. Each folder holds:

| File | What it is |
|---|---|
| `README.md` | Status, one-paragraph summary, links |
| `hypothesis.md` | The question, the claim under test, and what each outcome would mean |
| `design.md` | Pre-registered design: models, data, arms, measures, statistics, decision gate. Fixed before the run; later changes are listed at its end with dates and reasons |
| `setup.md` | How to run it: environment variables, commands, expected cost, outputs |
| `results.md` | Filled in after the run: numbers, intervals, gate outcome, deviations |
| `*.sbatch` | Slurm scripts for the cluster |

Code lives in the `jeval_v2` package (so it shares helpers and tests with E11–E14); each experiment's `setup.md` names its module. Run IDs continue the numbering of [jeval_v2/EXPERIMENT_LOG.md](../jeval_v2/EXPERIMENT_LOG.md); a short entry goes there once results exist.

| Folder | Log ID | Question | Status |
|---|---|---|---|
| [exp01_horizon_lens](exp01_horizon_lens/) | E15 | Does a long-horizon Jacobian lens on the compressor read facts that the standard (near-future) lens misses? | Designed, not run |
| [exp02_text_vs_thought_swap](exp02_text_vs_thought_swap/) | E16 | Does swapping a "rule" concept into the compressor's hidden states at a fact's own tokens make the fact survive compression, like appending a rule sentence does? | Designed, not run; uses directions from exp01 |

Order: exp01's lens fit runs first, because exp02 takes its concept directions from that lens.
