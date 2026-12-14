# Watch and grab (grab.sh)

Runs a list of GPU stages one after another on Slurm without waiting in the queue.

```bash
# on a login node, in tmux or screen (or with nohup); export the JEVAL_* variables first
bash experiments/hpc/grab.sh discover                                  # 1. check GPU names, memory, partitions, limits
bash experiments/hpc/grab.sh run experiments/hpc/stages_e15_e16.sh    # 2. E15 -> E16 pilot -> E16 main
bash experiments/hpc/grab.sh run experiments/hpc/stages_e15_replication.sh   # optional, in a second session
```

## What it does differently from `jeval_v2/slurm/watch_and_grab_locomo.sh`
| Old watcher | grab.sh |
|---|---|
| Counts a node as free if its state is idle or mixed. A mixed node can have every GPU taken | Counts free GPUs: total minus used, per node, from `sinfo` |
| Submits and leaves | Asks `sbatch --test-only` whether the job would start now, submits, and cancels it if it is still pending after `GRACE_SEC` (someone else got the GPU first). Nothing sits in the queue |
| One fixed pipeline | Any list of stages, run in order. A stage is skipped once its done-file exists |
| Fixed GPU types | Tiers from H200 down, filtered by each stage's minimum GPU memory |
| Ignores time limits | Caps the requested time at the partition's limit. Every stage resumes, so a timeout just means "resubmit" |
| No recovery | Timeout or preemption: resubmit. No progress at all: only faster tiers. CUDA out of memory: only bigger tiers. Any other failure: stop, so a bug does not burn GPU hours |
| Same settings everywhere | `tier_env` tunes speed settings per GPU size (e.g. E15's batched backward passes) without changing results |

## Before the first real run
1. **Run `discover`.** Check that the `TIERS` list in `grab.sh` matches the cluster: GPU type names, partitions, memory. If not, override `TIERS` in the stages file.
   - The default lists the A100 at 40 GB because `sinfo` cannot tell the 40 GB and 80 GB versions apart. If there are 80 GB A100s, add a tier with the right `--constraint` from the features column, and E15 can use them.
2. **Check that long-running processes are allowed on login nodes.** If they are not, submit the watcher itself as a small CPU job on a long CPU partition; compute nodes can usually call `sbatch`.
3. **Stage minimums** (estimates; see each experiment's `setup.md`): E15 needs 80 GB, E16 needs 40 GB. A V100 is below both.

## Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `POLL_SEC` | 60 | How often to look for a free GPU |
| `GRACE_SEC` | 90 | How long a submitted job may stay pending before it is cancelled |
| `START_SLACK_SEC` | 120 | How close to now `--test-only`'s start time must be |
| `WAIT_SEC` | 300 | How often to check a running job |
| `MAX_ATTEMPTS` | 6 | Resubmissions per stage |
| `LOG_DIR` | `./grab-logs` | Watcher log, plus every job's own log |

## Tested
A dry run against fake `sinfo`, `sbatch`, `squeue`, `sacct` and `scancel` (laptop, 2026-12-13) covered these cases, and each behaved as described above:
- a mixed node with no free GPU;
- a tier too small for the stage;
- a drained node;
- `--test-only` saying "later";
- a lost race (the job was cancelled);
- a timeout with progress (the job was resubmitted);
- CUDA out of memory (it moved to a bigger tier);
- time capped at the partition limit;
- per-GPU settings;
- a real failure (it stopped).

It has not yet run against the real cluster.

### Second round of fixes (after a line-by-line review)
- A failed `squeue` call no longer ends the wait for a running job (it used to make the watcher quit mid-job).
- Restarting the watcher adopts a live job of the same stage name instead of submitting a duplicate.
- A stage whose minimum memory no tier can meet (from the start, or after an out-of-memory error on the
  largest tier) stops with a message instead of waiting silently forever.
- Optional sixth stage field: the folder whose files count as progress (the E16 pilot uses the run folder).
- `CONFIGURING` jobs are not cancelled; `D-HH` time limits parse correctly.
Dry-run on fake Slurm: adoption after restart, two failed `squeue` calls mid-run, an impossible minimum,
out of memory on the H200 tier. All behaved as above.

