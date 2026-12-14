# 07 — Grabbing GPUs, stage files, and the laptop smoke test

This chapter is about the plumbing: how E15 and E16 actually get onto a GPU, and how we
checked on a laptop that the code runs at all before spending cluster hours on it.

It covers four things:

1. [`experiments/hpc/grab.sh`](../experiments/hpc/grab.sh), the "watch and grab" script, line by
   line, plus the two stage files
   ([`stages_e15_e16.sh`](../experiments/hpc/stages_e15_e16.sh),
   [`stages_e15_replication.sh`](../experiments/hpc/stages_e15_replication.sh)), its
   [`README.md`](../experiments/hpc/README.md), and the older watcher it replaces,
   [`jeval_v2/slurm/watch_and_grab_locomo.sh`](../jeval_v2/slurm/watch_and_grab_locomo.sh).
2. The GPU memory arithmetic behind "E15 needs 80 GB, E16 needs 40 GB, no V100s".
3. The laptop smoke test, [`experiments/smoke/smoke.sh`](../experiments/smoke/smoke.sh) and
   [`experiments/smoke/make_data.py`](../experiments/smoke/make_data.py).
4. The header pattern shared by the experiment sbatch scripts, using
   [`experiments/exp01_horizon_lens/run.sbatch`](../experiments/exp01_horizon_lens/run.sbatch).

> **Status, said plainly.** `grab.sh` has been dry-run on the laptop against *fake*
> `sinfo`, `sbatch`, `squeue`, `sacct` and `scancel` commands (the README lists the ten cases
> it covered). It has **not** run against the real cluster. Everything below about how Slurm
> will answer is what the code expects, not what has been observed. The memory numbers in
> section 4 are **estimates** from arithmetic, not measurements.

A list of the bugs and risks found while writing this chapter is at the end
(section 7). Some of them matter before the first real run.

---

## 0. Slurm in five minutes (just what this chapter needs)

If you already know Slurm, skip this.

- A **cluster** has a few **login nodes** (where you SSH in) and many **compute nodes** (where
  the GPUs are). You never run heavy work on a login node; you ask Slurm to run it.
- A **partition** is a named group of compute nodes with its own rules, most importantly a
  **time limit** (e.g. "jobs here may run at most 2 days").
- **GRES** ("generic resources") is how Slurm counts GPUs. A node might advertise
  `gpu:h100:4`, meaning "4 GPUs of type h100". A job asks for `--gres=gpu:h100:1`.
- `sbatch script.sh` submits a job. The job goes into the **queue** as `PENDING` and becomes
  `RUNNING` when the scheduler finds room. Lines starting with `#SBATCH` at the top of the script
  are default options; options given on the `sbatch` command line override them.
- The commands we use:

| Command | What it does here |
|---|---|
| `sinfo` | Show partitions and nodes: state, GPUs configured, GPUs in use, time limits |
| `sbatch --test-only` | Ask "if I submitted this, when would it start?" without submitting anything |
| `sbatch --parsable` | Submit, and print only the job id (so a script can capture it) |
| `squeue -j ID` | Is this job pending or running right now? (Empty once it has ended) |
| `sacct -j ID` | After the job ended: how did it end? (`COMPLETED`, `TIMEOUT`, `FAILED`, ...) |
| `scancel ID` | Kill or withdraw a job |

- **Node states** (the short "compact" forms): `idle` = nothing allocated, `mix` = *some* of its
  CPUs are allocated, `alloc` = all CPUs allocated, `drain`/`down` = out of service. A suffix
  such as `*` (not responding) or `~` (powered off) can be glued on.

That last bullet is the heart of why the old watcher was wrong. Hold that thought.

---

## 1. Why "idle or mix" is not "a GPU is free"

`mix` is a statement about **CPUs**, not GPUs. Picture an 8-GPU node with 64 CPU cores:

```
 node gpu-017: 64 cores, 8 x H100
 ┌───────────────────────────────────────────────────────────────┐
 │ job A: 8 GPUs, 16 cores                                       │
 │ GPUs:  [A][A][A][A][A][A][A][A]   <- every GPU taken          │
 │ cores: AAAAAAAAAAAAAAAA................................       │
 │                       ^ 48 cores free                         │
 └───────────────────────────────────────────────────────────────┘
 sinfo state: "mix"   (some cores allocated, some not)
 free GPUs:   0
```

The node is `mix`, so the old watcher says "a GPU is here!", submits, and the job just sits in
the queue. The opposite mistake also happens: a `mix` node can have a free GPU but no free RAM
(our E15 job asks for `--mem=96G`), so it still cannot start. And even an `idle` node may be held
by a reservation, or already promised by the scheduler to a higher-priority pending job.

So the new watcher asks two independent questions, and only submits if both say yes:

```
 question 1 (sinfo):          on idle/mix nodes, GPUs configured minus GPUs in use > 0 ?
 question 2 (sbatch --test-only): would THIS exact request (GPU type, time, memory,
                                  account, partition) start within ~2 minutes?
```

Question 1 is cheap and filters out hopeless tiers. Question 2 is the scheduler's own answer,
which accounts for RAM, CPUs, reservations and priority. Neither is a guarantee (someone else
can grab the GPU in the seconds between asking and submitting), so there is a third safety net:
submit, and if the job is still pending after `GRACE_SEC` seconds, cancel it. Nothing is ever
left sitting in the queue.

---

## 2. The old watcher: `watch_and_grab_locomo.sh`

File: [`jeval_v2/slurm/watch_and_grab_locomo.sh`](../jeval_v2/slurm/watch_and_grab_locomo.sh).
It is short, so here it is in full, then explained.

```bash
 1  #!/bin/bash
 2  # Polls sinfo every POLL_SEC until an A100/H200 node is idle or mixed, then submits the
 3  # LoCoMo compress -> folds -> QA chain pinned to that GPU type and exits.
 4  # Export the JEVAL_* variables first, then:
 5  #   nohup bash jeval_v2/slurm/watch_and_grab_locomo.sh > watcher.log 2>&1 &
 6  set -euo pipefail
 7  : "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
 8  : "${JEVAL_ACCOUNT:?Set JEVAL_ACCOUNT}"
 9  POLL_SEC="${POLL_SEC:-60}"
```

- **Line 1**, `#!/bin/bash`: the "shebang". It tells the OS "run this file with bash".
- **Lines 2–5**: comments. Line 5 shows how it was meant to be launched: `nohup` keeps it alive
  after you log out, `> watcher.log 2>&1` sends both normal output (stream 1) and errors
  (stream 2) into `watcher.log`, and the final `&` puts it in the background.
- **Line 6**, `set -euo pipefail`: three safety switches.
  - `-e`: exit the script as soon as any command fails (returns non-zero).
  - `-u`: treat use of an unset variable as an error (catches typos like `$JEVAL_ACOUNT`).
  - `-o pipefail`: in a pipeline `a | b | c`, the pipeline fails if *any* part fails. Without it,
    only `c`'s result counts.
- **Lines 7–8**, `: "${VAR:?message}"`: a bash idiom for "this variable must be set".
  `:` is a command that does nothing. Its arguments are still expanded, and `${VAR:?message}`
  means "the value of VAR, but if VAR is unset or empty, print `message` and stop the script".
  So the line does nothing when VAR is set and aborts with a helpful message when it is not.
- **Line 9**, `${POLL_SEC:-60}`: "the value of POLL_SEC, or 60 if it is unset or empty". Note the
  difference: `:-` supplies a default, `:?` demands a value.

```bash
11  # partition|sinfo gres pattern|--gres value, in priority order
12  WATCH_TIERS=(
13      "gpu|h200|gpu:h200:1"
14      "gpu|a100|gpu:a100:1"
15  )
```

- A bash **array** of strings. Each string packs three fields separated by `|`: partition,
  a pattern to search for in `sinfo`'s output, and the value for `--gres`. H200 first, A100
  second. Only two GPU types.

```bash
17  log() { echo "[$(date '+%H:%M:%S')] $*"; }
```

- A tiny function. `$(...)` runs a command and pastes in its output (here the time),
  `$*` is all the function's arguments joined into one string.

```bash
19  find_idle_tier() {
20      for tier in "${WATCH_TIERS[@]}"; do
21          IFS='|' read -r part pattern gres <<< "$tier"
22          count=$(timeout 5 sinfo -p "$part" -o "%G %t" --noheader 2>/dev/null \
23              | grep -i "$pattern" | grep -cE '\b(idle|mix)\b' || true)
24          if [ "$count" -gt 0 ]; then
25              echo "$part|$gres"
26              return 0
27          fi
28      done
29      return 1
30  }
```

- **Line 20**, `"${WATCH_TIERS[@]}"`: every element of the array, each kept as one word even if
  it contains spaces (that is what the quotes plus `[@]` do).
- **Line 21**, `IFS='|' read -r part pattern gres <<< "$tier"`: split the string on `|`.
  - `IFS` ("internal field separator") is the set of characters `read` splits on. Writing
    `IFS='|'` right before the command sets it **only for that one command**.
  - `read -r a b c` reads one line and puts field 1 in `a`, field 2 in `b`, and *everything
    remaining* in `c`. `-r` means "don't treat backslashes specially".
  - `<<< "$tier"` is a **here-string**: feed the string as the command's input, as if it came
    from a file.
- **Line 22**: `sinfo -p gpu -o "%G %t" --noheader` prints, for groups of nodes, their
  configured GRES (`%G`, e.g. `gpu:h200:8`) and their compact state (`%t`, e.g. `mix`).
  `timeout 5` kills `sinfo` if it hangs more than 5 seconds; `2>/dev/null` throws away errors.
- **Line 23**: keep lines mentioning the GPU type (`grep -i`, case-insensitive), then count
  (`-c`) lines with the whole word `idle` or `mix` (`\b` is a word boundary, `-E` enables
  `|` alternation). `grep -c` prints `0` and *exits with status 1* when nothing matches, which
  under `set -e` + `pipefail` would kill the script, hence `|| true`.
- **Lines 24–29**: the first tier with a count above zero wins; print `partition|gres` and
  return success (0). If none, return failure (1).

The flaws, all visible in these lines:

| Flaw | Consequence |
|---|---|
| `%G` is GPUs **configured**, not GPUs **used**; `mix` is about CPUs | A node with every GPU busy counts as available |
| `\bidle\b` also matches `idle*` and `idle~` (`*` and `~` are not word characters) | A non-responding or powered-off node counts too |
| It never asks the scheduler | Memory, reservations, priority all ignored |

```bash
32  log "watching for an idle GPU every ${POLL_SEC}s"
33  while true; do
34      if tier=$(find_idle_tier); then
35          IFS='|' read -r part gres <<< "$tier"
36          log "idle node found: partition=${part} gres=${gres}; submitting"
37          export JEVAL_GPU_PARTITION="$part" SBATCH_GRES="$gres"
38          bash "${JEVAL_REPO_ROOT}/jeval_v2/slurm/run_locomo.sh"
39          log "submitted; watcher done"
40          exit 0
41      fi
42      log "no idle A100/H200; checking again in ${POLL_SEC}s"
43      sleep "$POLL_SEC"
44  done
```

- **Line 34**: `if tier=$(find_idle_tier)` runs the function, stores its output in `tier`, and
  the `if` tests the function's return status.
- **Line 37**: `export` makes the variables visible to child processes.
  `SBATCH_GRES` is special: `sbatch` reads environment variables named `SBATCH_*` as if they
  were command-line options, so this pins every job in the chain to that GPU type.
  (Precedence in Slurm: command line > `SBATCH_*` environment > `#SBATCH` lines in the script.)
- **Line 38**: [`run_locomo.sh`](../jeval_v2/slurm/run_locomo.sh) submits three jobs chained with
  `--dependency=afterok:` (each starts only after the previous one succeeds).
- **Line 40**: and then the watcher exits. Whatever happens next (job stuck pending, the second
  and third jobs of the chain waiting in the queue after the GPU has gone to someone else, a
  timeout) is not its problem anymore.

In short: the old watcher was a "submit when it *looks* quiet" script. The new one is a
"submit only when the scheduler says now, then babysit to the end" script.

---

## 3. The new watcher: `grab.sh`, line by line

File: [`experiments/hpc/grab.sh`](../experiments/hpc/grab.sh) (213 lines).

### 3.1 The big picture first

Two commands:

```
 bash experiments/hpc/grab.sh discover [STAGES_FILE]   # print what the cluster has; changes nothing
 bash experiments/hpc/grab.sh run STAGES_FILE          # run the stages, in order, until all done
```

A **stage** is one sbatch script plus a "done-file" that the script writes when it has
finished. E15, then the E16 pilot, then the E16 main run are three stages.

For each stage, the watcher runs this state machine:

```
                         ┌───────────────────────┐
                         │ done-file exists?     │──yes──▶ next stage
                         └──────────┬────────────┘
                                    │ no
                                    ▼
 ┌──────────────────────────────────────────────────────────────────────────┐
 │ LOOK: for each tier, most powerful first                                 │
 │   skip if rank >= min_rank        (after "no progress": only faster)     │
 │   skip if tier GPU GB < min_mem   (stage minimum, raised after an OOM)   │
 │   skip if free GPUs (sinfo: total - used on idle/mix nodes) == 0         │
 └──────────┬───────────────────────────────────────────────────────┬───────┘
            │ a tier passes                                         │ none passes
            ▼                                                       ▼
 ┌──────────────────────────────┐                        sleep POLL_SEC (60 s),
 │ TEST-ONLY: sbatch --test-only│── "later" ──▶ next tier       then LOOK again
 │ start within 120 s of now?   │
 └──────────┬───────────────────┘
            │ yes
            ▼
 ┌──────────────────────────────┐
 │ SUBMIT: sbatch --parsable    │── no job id ──▶ next tier
 └──────────┬───────────────────┘
            ▼
 ┌──────────────────────────────┐
 │ CLAIM: poll squeue every 10 s│── still PENDING after GRACE_SEC (90 s)
 │ RUNNING (or gone)?           │      ──▶ scancel, next tier
 └──────────┬───────────────────┘
            │ running
            ▼
 ┌──────────────────────────────┐
 │ WAIT: squeue every WAIT_SEC  │  (fingerprint the output dir first)
 │ (300 s) until the job is gone│
 │ then sacct -> final state    │
 └──────────┬───────────────────┘
            ▼
 ┌────────────────────────────────────────────────────────────────────────┐
 │ DECIDE                                                                 │
 │  done-file exists                          -> stage done               │
 │  attempts > MAX_ATTEMPTS (6)               -> give up, watcher stops   │
 │  "CUDA out of memory" in the job log       -> min_mem = this tier + 1, │
 │                                               LOOK again               │
 │  TIMEOUT/PREEMPTED/NODE_FAIL/BOOT_FAIL/                                │
 │  REQUEUED/DEADLINE/COMPLETED:                                          │
 │     output dir changed       -> LOOK again (resubmit, it resumes)      │
 │     output dir unchanged     -> min_rank = this tier (faster only);    │
 │                                 if already the fastest -> stop         │
 │  anything else (FAILED, CANCELLED, OUT_OF_MEMORY on host RAM, ...)     │
 │                                            -> stop: probably a bug     │
 └────────────────────────────────────────────────────────────────────────┘
```

And the tier ladder (the default `TIERS` list), with the stage minimums drawn in:

```
 rank  tier    GPU GB   E15 (needs 80)   E16 (needs 40)
 ────  ─────   ──────   ──────────────   ──────────────
  0    h200     141        yes              yes          ◀── tried first
  1    h100      80        yes              yes
  2    a100      40        no               yes          (an 80 GB A100 is listed as 40: see 3.3)
  3    l40s      48        no               yes
  4    a6000     48        no               yes
  5    v100      32        no               no           ◀── tried last (never, for our stages)
```

"Faster" in this script simply means "earlier in the list" (lower rank). The list is a
judgment call, not a benchmark: an L40S is placed below an A100 although it has more memory.

### 3.2 Header and settings (lines 1–32)

```bash
 1  #!/bin/bash
 2  # Watch and grab: run a list of GPU stages one after another without waiting in the Slurm queue.
 ...
22  #   bash experiments/hpc/grab.sh run STAGES_FILE     # e.g. experiments/hpc/stages_e15_e16.sh
23  set -uo pipefail  # not -e: a transient Slurm error must not kill a watcher that runs for days
```

- **Lines 2–22** are the comment block summarizing the state machine above; worth reading in the
  file itself, it matches the code.
- **Line 23**, `set -uo pipefail`: like the old watcher, *minus* `-e`. This is deliberate. With
  `-e`, a single `sinfo` hiccup ("Socket timed out on send/recv") would end a watcher that is
  supposed to babysit jobs for days. Instead, every failing command is handled where it happens.
  The price: a real mistake also doesn't stop the script automatically, so failures have to be
  checked by hand (and in two places they aren't; see section 7).

```bash
25  POLL_SEC="${POLL_SEC:-60}"            # how often to look for a free GPU
26  GRACE_SEC="${GRACE_SEC:-90}"          # how long a submitted job may stay pending before it is cancelled
27  START_SLACK_SEC="${START_SLACK_SEC:-120}"  # --test-only start time must be within this of now
28  WAIT_SEC="${WAIT_SEC:-300}"           # how often to check a running job
29  MAX_ATTEMPTS="${MAX_ATTEMPTS:-6}"     # resubmissions per stage before giving up
30  LOG_DIR="${LOG_DIR:-$PWD/grab-logs}"
31  mkdir -p "$LOG_DIR"
32  LOG="$LOG_DIR/grab.log"
```

- Each setting uses `${X:-default}`, so you can override any of them from the environment:
  `GRACE_SEC=180 bash experiments/hpc/grab.sh run ...`.
- **Line 30**: logs go in `grab-logs/` under the directory you launched from (`$PWD`).
- **Line 31**, `mkdir -p`: create the directory, and don't complain if it already exists.
- **Line 32**: the watcher's own log. Each job's own output also lands in `LOG_DIR` (see line 153).

### 3.3 The tier list (lines 34–45)

```bash
34  # label|partition|gres type pattern in sinfo|--gres request|GPU memory (GB)|extra sbatch arguments
...
38  TIERS=(
39      "h200|gpu|h200|gpu:h200:1|141|"
40      "h100|gpu|h100|gpu:h100:1|80|"
41      "a100|gpu|a100|gpu:a100:1|40|"
42      "l40s|gpu|l40s|gpu:l40s:1|48|"
43      "a6000|gpu|a6000|gpu:a6000:1|48|"
44      "v100|gpu|v100|gpu:v100-sxm2:1|32|"
45  )
```

Six fields per tier, `|`-separated:

| Field | Example | Used for |
|---|---|---|
| label | `h200` | log messages |
| partition | `gpu` | `sinfo -p` and `sbatch --partition` |
| gres pattern | `h200` | finding this GPU type in `sinfo`'s GRES strings |
| `--gres` request | `gpu:h200:1` | what we actually ask for: one GPU of that type |
| GPU memory (GB) | `141` | compared with the stage's minimum |
| extra sbatch args | (empty) | e.g. `--constraint=a100_80gb` to target 80 GB A100s |

Every line ends with `|` and nothing after it: the sixth field is empty for all default tiers.

The partition names and type names here are **guesses** until `discover` has been run on the
real cluster (the comment on lines 35–37 says so). The A100 is listed at 40 GB on purpose:
if the cluster has both 40 GB and 80 GB A100s under the same GRES name, `sinfo` can't tell them
apart, and claiming 80 would send E15 to a 40 GB card. Note also the V100 line asks for
`gpu:v100-sxm2:1` while matching pattern `v100`; the pattern matching allows a suffix (see the
awk below), so this is consistent if the cluster names that type `v100-sxm2`.

A stages file may replace this whole array (it is sourced after the array is defined).

### 3.4 `log` (line 47)

```bash
47  log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
```

- `date '+%F %T'` prints e.g. `2026-12-13 14:05:09`.
- `tee -a "$LOG"` copies its input to both the screen and the end (`-a` = append) of the log file.

### 3.5 `free_gpus`: counting genuinely free GPUs (lines 49–60)

This is the most cryptic function, so slowly.

```bash
50  free_gpus() {
51      local part="$1" pattern="$2"
52      timeout 20 sinfo -h -N -p "$part" -O "NodeList:60,StateCompact:20,Gres:200,GresUsed:200" 2>/dev/null | awk -v pat="$pattern" '
```

- **Line 51**, `local`: these variables exist only inside the function. `$1`, `$2` are the
  function's first and second arguments.
- **Line 52**, the `sinfo` part:
  - `-h`: no header line.
  - `-N`: one line **per node** (without it, sinfo groups similar nodes into one line).
  - `-p "$part"`: only this partition.
  - `-O "Field:width,..."`: the "long format" with named fields, each padded to a width.
    `NodeList:60` is the node name in a 60-character column, `StateCompact` the short state,
    `Gres` what the node *has* (e.g. `gpu:h100:4(S:0-1)`), `GresUsed` what is *allocated*
    (e.g. `gpu:h100:2(IDX:0-1)`). The widths are generous so the fields don't run into each other.
  - `timeout 20`: give up if `sinfo` takes over 20 seconds. Then awk sees no input and prints 0.
  - The output is piped into `awk`. `-v pat="$pattern"` creates an awk variable `pat`.

A typical input line to awk, then, looks like (spaces shortened):

```
gpu-017     mix     gpu:h100:4(S:0-1)     gpu:h100:2(IDX:0-1)
   $1        $2            $3                    $4
```

awk splits each line on runs of whitespace into `$1`, `$2`, `$3`, `$4`.

```awk
53          function count(s,   n, parts, i, m) {
54              n = 0; split(tolower(s), parts, ",")
55              for (i in parts) if (match(parts[i], "gpu:" pat "[^:,]*:[0-9]+")) {
56                  m = substr(parts[i], RSTART, RLENGTH); sub(/.*:/, "", m); n += m }
57              return n }
```

- **Line 53**: an awk function with one real parameter `s`. The extra names after the spaces
  (`n, parts, i, m`) are an awk idiom for **local variables**: awk has no `local` keyword, so you
  declare extra parameters you never pass. The wide gap is the conventional visual marker.
- **Line 54**: `tolower(s)` lowercases the string; `split(str, parts, ",")` cuts it at commas
  into the array `parts` (a node may have several GRES entries, e.g. `gpu:h100:4,shard:...`).
- **Line 55**:
  - `for (i in parts)` loops over the array's indices.
  - `"gpu:" pat "[^:,]*:[0-9]+"` builds a regular expression by **string concatenation** (in awk,
    putting strings next to each other joins them). With `pat = h100` it is
    `gpu:h100[^:,]*:[0-9]+`, meaning: literally `gpu:h100`, then any characters that are not
    `:` or `,` (allows suffixes like `h100_80gb` or `v100-sxm2`), then `:`, then one or more digits.
  - `match(string, regex)` returns where the match starts (0 if none) and sets two built-in
    variables: `RSTART` (start position) and `RLENGTH` (length of the match).
- **Line 56**:
  - `substr(parts[i], RSTART, RLENGTH)` cuts out exactly the matched text, e.g. `gpu:h100:4` from
    `gpu:h100:4(s:0-1)`. The `(S:0-1)` socket info is left behind because the regex stops at the digits.
  - `sub(/.*:/, "", m)` deletes everything up to and including the **last** colon (`.*` is
    greedy), leaving just `4`.
  - `n += m` adds it up (awk turns the string `"4"` into the number 4 automatically).
- **Line 57**: return the total.

So `count("gpu:h100:4(S:0-1)")` is 4 and `count("gpu:h100:2(IDX:0-1)")` is 2.

```awk
58          $2 ~ /^(idle|mix|mixed)$/ { f = count($3) - count($4); if (f > 0) total += f }
59          END { print total + 0 }'
60  }
```

- **Line 58**: an awk *pattern { action }* rule. For each line whose state (`$2`) is **exactly**
  `idle`, `mix` or `mixed` (`^...$` anchors the whole string, so `idle*`, `mix~`, `drain`,
  `alloc` are all excluded), compute free = configured minus used, and add it to `total` if positive.
- **Line 59**: `END { ... }` runs after the last line. `total + 0` forces a number, so if no line
  matched (or `sinfo` failed), it prints `0` rather than an empty string. This makes the
  function safe to compare numerically later.

Worked example, partition `gpu`, pattern `h100`:

| node | state | Gres | GresUsed | counted? | free |
|---|---|---|---|---|---|
| gpu-01 | mix | gpu:h100:4 | gpu:h100:4 | yes | 0 (the old watcher's false positive) |
| gpu-02 | mix | gpu:h100:4 | gpu:h100:3 | yes | 1 |
| gpu-03 | idle | gpu:h100:4 | gpu:h100:0 | yes | 4 |
| gpu-04 | drain | gpu:h100:4 | gpu:h100:0 | no | — |
| gpu-05 | idle* | gpu:h100:4 | gpu:h100:0 | no | — |

`free_gpus gpu h100` prints `5`.

Note: when `GresUsed` shows a list of GPU indices like `gpu:h100:2(IDX:0,2)`, the comma inside
`IDX:` splits it into `gpu:h100:2(idx:0` and `2)`; the first still matches and the second
doesn't, so the count stays correct.

### 3.6 `to_minutes`: Slurm time strings to minutes (lines 62–71)

Slurm writes times as `D-HH:MM:SS`, `HH:MM:SS`, `MM:SS`, `MM`, `D-HH`, `D-HH:MM`, or
`infinite`. We need minutes to compare and to pass `--time`.

```bash
62  to_minutes() {  # Slurm time (D-HH:MM:SS, HH:MM:SS, MM:SS, MM, infinite) -> minutes
63      local t="$1" d=0 h=0 m=0 s=0
64      [[ "$t" == infinite || "$t" == UNLIMITED || -z "$t" ]] && { echo 100000; return; }
65      [[ "$t" == *-* ]] && { d="${t%%-*}"; t="${t#*-}"; }
66      IFS=: read -r a b c <<< "$t"
67      if [ -n "${c:-}" ]; then h=$a; m=$b; s=$c; elif [ -n "${b:-}" ]; then
68          if [ "$d" != 0 ]; then h=$a; m=$b; else m=$a; s=$b; fi
69      else m=$a; fi
70      echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m + (10#$s > 0 ? 1 : 0) ))
71  }
```

- **Line 63**: one input, four counters starting at zero.
- **Line 64**: `[[ ... ]]` is bash's richer test. "No limit" or an empty string becomes 100,000
  minutes (about 69 days), i.e. "effectively unlimited". `cmd && { ...; }` runs the block only if
  the test is true; `return` leaves the function.
- **Line 65**: if the string contains a `-` (pattern `*-*`), it has a day part.
  - `${t%%-*}`: remove the **longest** suffix matching `-*`, i.e. keep what is before the first
    dash. For `2-12:00:00` that's `2`.
  - `${t#*-}`: remove the **shortest** prefix matching `*-`, i.e. drop through the first dash:
    `12:00:00`.
  - Memory aid: `#` is on the left of `$` on a US keyboard, so it trims from the left; `%` is on
    the right, so it trims from the right. Doubled (`##`, `%%`) means greedy.
- **Line 66**: split the rest on `:` into `a`, `b`, `c`.
- **Lines 67–69**: decide what the pieces mean by how many there are.
  - three pieces: hours, minutes, seconds.
  - two pieces: if there was a day part, `D-HH:MM` (hours, minutes); otherwise `MM:SS`.
  - one piece: minutes.
  - `${c:-}` means "c, or empty if unset", which keeps `set -u` from complaining.
- **Line 70**: `$(( ... ))` is bash arithmetic. `10#$d` forces base 10, which matters because
  bash treats numbers with a leading zero as **octal**: `$(( 08 ))` is an error ("value too great
  for base"), but `$(( 10#08 ))` is 8. `(10#$s > 0 ? 1 : 0)` rounds any leftover seconds **up**
  to a whole minute (C-style "condition ? if-true : if-false").

Examples: `12:00:00` → 720. `2-00:00:00` → 2880. `45` → 45. `infinite` → 100000.

One wrong case: **`D-HH` with a single piece after the dash** (e.g. `1-12`, which Slurm reads as
1 day 12 hours) falls into the "one piece" branch and is read as 1 day **12 minutes** = 1452
instead of 2160. Also `0-12:30` is read as 12 min 30 s rather than 12 h 30 min, because the
day check compares against the string `0`. `sinfo`'s `%l` normally prints the full
`D-HH:MM:SS`, and our sbatch scripts use `HH:MM:SS`, so this probably never triggers, but now you
know.

### 3.7 `job_minutes`: how much time to ask for (lines 73–79)

```bash
73  job_minutes() {  # the stage script's own --time, capped at the partition's limit
74      local script="$1" part="$2" want limit
75      want=$(grep -m1 -oE '^#SBATCH[[:space:]]+(--time=|-t[[:space:]]*)[^[:space:]]+' "$script" | sed -E 's/.*(--time=|-t[[:space:]]*)//')
76      want=$(to_minutes "${want:-08:00:00}")
77      limit=$(to_minutes "$(timeout 20 sinfo -h -p "$part" -o '%l' 2>/dev/null | head -1)")
78      echo $(( want < limit ? want : limit ))
79  }
```

- **Line 75**: find the script's own time request.
  - `grep -m1` stops at the first match, `-o` prints only the matched part, `-E` extended regex.
  - The regex: a line starting (`^`) with `#SBATCH`, then whitespace (`[[:space:]]+`), then either
    `--time=` or `-t` with optional spaces, then a run of non-space characters (the value).
  - `sed -E 's/.*(--time=|-t[[:space:]]*)//'` deletes everything up to and including the option
    name, leaving just the value, e.g. `12:00:00`.
- **Line 76**: no `--time` line → assume 8 hours.
- **Line 77**: `sinfo -o '%l'` prints the partition's time limit; `head -1` keeps the first line.
  If `sinfo` fails, the string is empty, `to_minutes` returns 100000, and the cap does nothing.
- **Line 78**: the smaller of the two.

Why cap at all: `sbatch` *rejects* a job whose `--time` exceeds the partition limit (or leaves it
pending forever, depending on configuration). Because every stage can resume, it's better to
take a shorter slot now and resubmit than to not run.

### 3.8 `starts_now`: asking the scheduler (lines 81–90)

```bash
81  starts_now() {  # does the scheduler say this exact request would start within START_SLACK_SEC?
82      local out when
83      out=$(timeout 30 sbatch --test-only "$@" 2>&1)
84      when=$(grep -oE 'to start at [0-9T:-]+' <<< "$out" | awk '{print $4}')
85      if [ -z "$when" ]; then
86          log "  --test-only gave no start time: $(tr '\n' ' ' <<< "$out" | cut -c1-200)"
87          return 1
88      fi
89      [ $(( $(date -d "$when" +%s) - $(date +%s) )) -le "$START_SLACK_SEC" ]
90  }
```

- **Line 83**: `"$@"` is all the function's arguments, each kept as a separate word. `2>&1`
  merges errors into the captured output because `sbatch --test-only` prints its answer **on
  stderr**, like
  `sbatch: Job 4242 to start at 2026-12-13T14:07:00 using 8 processors on nodes gpu-02 in partition gpu`.
- **Line 84**: grab `to start at 2026-12-13T14:07:00`; awk's `$4` is the fourth word, the timestamp.
- **Lines 85–88**: no timestamp (e.g. "Requested node configuration is not available") → log the
  first 200 characters, with newlines turned into spaces by `tr '\n' ' '`, and say no.
- **Line 89**: `date -d "$when" +%s` converts the timestamp to seconds since 1970 (GNU `date`);
  `date +%s` is now. The function's result is the result of this last test: true if the start is
  at most `START_SLACK_SEC` (120 s) away. A start time slightly in the past gives a negative
  number, which also counts as "now".

Caution: `date -d` is GNU-only. On a Mac, `date -d` fails, the subtraction becomes
`$(( - now ))`, which is negative, so the test says **yes** every time. On the Linux cluster
this is fine; it is just a reason the laptop dry run can't fully test this function unless GNU
`date` was used.

### 3.9 `progress_signature`: did the job write anything? (lines 92–94)

```bash
92  progress_signature() {  # changes whenever a stage writes anything under its output directory
93      find "$1" -type f -printf '%s %T@ %p\n' 2>/dev/null | sort | md5sum | cut -c1-32
94  }
```

- `find DIR -type f` lists every file below DIR. `-printf '%s %T@ %p\n'` prints size in bytes,
  modification time as seconds-since-1970 (with fractions), and path, one per line.
- `sort` puts them in a fixed order. `md5sum` hashes the whole listing; `cut -c1-32` keeps the
  32-character hash and drops the trailing ` -`.
- Any new file, any file that grew, or any file rewritten changes the hash. If the directory
  doesn't exist, `find` prints nothing (its error goes to `/dev/null`) and we get the hash of
  the empty string, consistently.

This is how the watcher tells "timed out after finishing fold 0" (hash changed: progress) from
"timed out while still loading the model" (hash same: no progress). It is only as good as the
**granularity** of the stage's checkpoints; more on that in section 7.

### 3.10 `claim`: from pending to running, or cancel (lines 96–106)

```bash
 97  claim() {
 98      local jid="$1" waited=0 state
 99      while [ "$waited" -lt "$GRACE_SEC" ]; do
100          state=$(squeue -h -j "$jid" -o %T 2>/dev/null)
101          [ "$state" = RUNNING ] || [ -z "$state" ] && return 0
102          sleep 10; waited=$((waited + 10))
103      done
104      scancel "$jid" 2>/dev/null
105      return 1
106  }
```

- **Line 100**: `squeue -o %T` prints the job's state in words (`PENDING`, `RUNNING`, ...).
  `-h` no header. Once a job has ended it disappears from `squeue`, so the output is empty.
- **Line 101**: `A || B && C` in bash groups as `(A || B) && C`. So: if running, or gone
  (already finished, maybe it failed in seconds), return 0 = success.
- **Lines 102–103**: otherwise check again every 10 s, up to `GRACE_SEC` (90 s).
- **Lines 104–105**: still pending: someone else got the GPU between `--test-only` and our
  submission. Cancel it and report failure, so the caller moves on.

Two edge cases (see section 7): a transient `squeue` error also produces empty output and is
read as "running or gone"; and a job in state `CONFIGURING` (node still booting) for over 90 s
is cancelled.

### 3.11 `final_state`: wait for the end, then ask how it ended (lines 108–117)

```bash
108  final_state() {
109      local jid="$1" state="" i
110      while squeue -h -j "$jid" -o %T 2>/dev/null | grep -q .; do sleep "$WAIT_SEC"; done
111      for i in 1 2 3 4 5 6; do  # sacct can lag behind squeue
112          state=$(sacct -n -X -j "$jid" -o State%30 2>/dev/null | head -1 | awk '{print $1}')
113          [ -n "$state" ] && break
114          sleep 20
115      done
116      echo "${state:-UNKNOWN}"
117  }
```

- **Line 110**: `grep -q .` succeeds if there is at least one character of output (`.` matches
  any character; `-q` prints nothing, just sets the exit status). So: "while the job is still in
  `squeue`, sleep 5 minutes".
- **Line 112**: `sacct` is the accounting database. `-n` no header, `-X` only the job itself (not
  its "steps"), `-o State%30` the state in a 30-wide column. A cancelled job reads
  `CANCELLED by 12345`; `awk '{print $1}'` keeps just `CANCELLED`.
- **Lines 111–115**: `sacct` is sometimes a few seconds behind, so try up to 6 times, 20 s apart.
- **Line 116**: `UNKNOWN` if `sacct` never answered.

### 3.12 `discover` (lines 119–131)

```bash
119  discover() {
120      echo "== partitions: name | time limit | GRES | nodes | state"
121      sinfo -h -o "%P|%l|%G|%D|%t" | grep -i gpu | sort -u
122      echo
123      echo "== GPU nodes: partition node state | GRES | GRES used | features"
124      sinfo -h -N -O "Partition:20,NodeList:20,StateCompact:12,Gres:60,GresUsed:60,Features:80" | grep -i gpu
125      echo
126      echo "== free GPUs now, per configured tier"
127      for tier in "${TIERS[@]}"; do
128          IFS='|' read -r label part pattern gres mem extra <<< "$tier"
129          printf '%-8s partition=%-12s %sGB  free=%s\n' "$label" "$part" "$mem" "$(free_gpus "$part" "$pattern")"
130      done
131  }
```

- **Line 121**: per partition: name (`%P`), time limit (`%l`), GRES (`%G`), node count (`%D`),
  state (`%t`); only lines mentioning gpu; `sort -u` sorts and drops duplicates.
- **Line 124**: per node, including `Features` — that is where you'd find something like
  `a100_80gb` to put in a tier's `--constraint`.
- **Lines 127–130**: run `free_gpus` for each configured tier, so you can see whether the patterns
  actually match anything. A tier that always shows `free=0` on a cluster that clearly has such
  GPUs has a wrong pattern or partition.
- `printf '%-8s'` pads a string to 8 characters, left-aligned, for a neat table.

Run this once before the first real run. It changes nothing.

### 3.13 `run_stage`: the heart (lines 133–195)

The argument is one stage line: `name|sbatch script|minimum GPU GB|done-file|exports`.

```bash
133  run_stage() {  # name|sbatch script|minimum GPU GB|done-file|exports (KEY=VAL,KEY=VAL)
134      local name script min_mem done_file exports
135      IFS='|' read -r name script min_mem done_file exports <<< "$1"
136      local out_dir; out_dir=$(dirname "$done_file")
137      [ -e "$done_file" ] && { log "[$name] already done ($done_file)"; return 0; }
138      [ -f "$script" ] || { log "[$name] no such script: $script"; return 1; }
139      local attempts=0 min_rank=${#TIERS[@]} jid tier_label tier_mem tier_rank
140      log "[$name] needs >= ${min_mem} GB GPU memory; done when $done_file exists"
```

- **Line 135**: split the stage line into five variables; `exports` gets the rest of the line.
- **Line 136**: `dirname /a/b/report.json` is `/a/b`. The output directory used for the progress
  fingerprint is **the done-file's folder**. (`local x; x=$(...)` on two statements is a common
  habit: `local x=$(cmd)` would hide `cmd`'s failure status.)
- **Line 137**: `-e` = exists. Already done → success, nothing to do.
- **Line 138**: `-f` = is a regular file. A typo'd script path stops the watcher immediately.
- **Line 139**: `${#TIERS[@]}` is the number of elements (6). `min_rank=6` means "all ranks
  0–5 allowed".

```bash
141      while true; do
142          jid=""
143          for rank in "${!TIERS[@]}"; do
144              [ "$rank" -lt "$min_rank" ] || break  # after a no-progress timeout, only faster tiers
145              IFS='|' read -r label part pattern gres mem extra <<< "${TIERS[$rank]}"
146              [ "$mem" -ge "$min_mem" ] || continue
147              free=$(free_gpus "$part" "$pattern")
148              [ "$free" -gt 0 ] || continue
149              minutes=$(job_minutes "$script" "$part")
```

- **Line 143**: `"${!TIERS[@]}"` with the `!` gives the array's **indices** (0 1 2 3 4 5), not
  its values. That's the rank.
- **Line 144**: ranks at or beyond `min_rank` are too slow now, and since tiers are ordered,
  all later ones are too, so `break` leaves the `for` loop.
- **Line 146**: tier too small for this stage → `continue` (skip to the next tier).
- **Lines 147–148**: no free GPU of this type → next tier.
- **Line 149**: how many minutes to request on this partition.

```bash
150              env_extra=""
151              declare -F tier_env > /dev/null && env_extra=$(tier_env "$name" "$mem")
152              args=(--account="$JEVAL_ACCOUNT" --partition="$part" --gres="$gres" --time="$minutes"
153                    --output="$LOG_DIR/${name}-%j.log" --job-name="$name")
154              [ -n "$extra" ] && read -ra extra_args <<< "$extra" && args+=("${extra_args[@]}")
```

- **Line 151**: `declare -F name` succeeds if a **function** called `name` is defined (and prints
  its name, which we discard). The stages file *may* define `tier_env`; if it does, call it with
  the stage name and the tier's GPU memory, and capture what it prints, e.g. `JEVAL_VJP_BATCH=2`.
- **Lines 152–153**: build the `sbatch` options as an **array**, so each option stays one word
  even if a value has spaces. `--time=$minutes` with a bare number means minutes. In
  `--output=.../${name}-%j.log`, `%j` is filled in by Slurm with the job id, e.g.
  `grab-logs/e15-4242.log`. These command-line options override the script's own `#SBATCH`
  lines (e.g. the generic `--gres=gpu:1` becomes `--gres=gpu:h100:1`). Its other `#SBATCH` lines
  (`--mem=96G`, `--cpus-per-task=8`) stay in force.
- **Line 154**: if the tier has extra arguments, split them on spaces (`read -ra` = into an
  array) and append (`args+=(...)`).

```bash
155              log "[$name] $label: $free free on $part; asking the scheduler"
156              starts_now "${args[@]}" "$script" || { log "[$name] $label would not start now"; continue; }
157              jid=$(sbatch --parsable "${args[@]}" --export="ALL${exports:+,$exports}${env_extra:+,$env_extra}" "$script" 2>>"$LOG" | cut -d';' -f1)
158              [ -n "$jid" ] || { log "[$name] submission to $label failed"; continue; }
```

- **Line 156**: the scheduler's opinion on this exact request. "Later" → next tier.
- **Line 157**, the submission, piece by piece:
  - `--parsable`: print just `jobid` (or `jobid;cluster` on multi-cluster setups; `cut -d';' -f1`
    keeps the part before `;`).
  - `--export=ALL,...` passes the watcher's whole environment into the job, plus the extra
    `KEY=VAL` pairs.
  - `${exports:+,$exports}`: the `:+` form means "if `exports` is non-empty, substitute
    `,$exports`; otherwise substitute nothing". Same for `env_extra`. So the result is e.g.
    `ALL,JEVAL_RUN_DIR=/scratch/.../e15,JEVAL_LENS_MODEL=...,JEVAL_VJP_BATCH=2`, and never a
    dangling comma.
  - `2>>"$LOG"`: `sbatch`'s error messages are appended to the watcher log.
- **Line 158**: no job id → submission failed (bad account, invalid option, ...); try the next tier.

```bash
159              if claim "$jid"; then
160                  tier_label=$label; tier_mem=$mem; tier_rank=$rank
161                  log "[$name] job $jid running on $label (${minutes} min limit${env_extra:+, $env_extra})"
162                  break
163              fi
164              log "[$name] job $jid stayed pending on $label; cancelled, looking again"
165              jid=""
166          done
167          if [ -z "$jid" ]; then sleep "$POLL_SEC"; continue; fi
```

- **Lines 159–163**: running → remember which tier it's on (needed for the OOM and
  no-progress rules) and leave the tier loop.
- **Lines 164–165**: lost the race → clear `jid` and try the next tier.
- **Line 167**: went through every tier with no running job → wait a minute and start over.

```bash
169          before=$(progress_signature "$out_dir")
170          state=$(final_state "$jid")
171          joblog="$LOG_DIR/${name}-${jid}.log"
172          log "[$name] job $jid ended: $state"
173          if [ -e "$done_file" ]; then log "[$name] done"; return 0; fi
174          attempts=$((attempts + 1))
175          [ "$attempts" -le "$MAX_ATTEMPTS" ] || { log "[$name] giving up after $MAX_ATTEMPTS attempts"; return 1; }
```

- **Line 169**: fingerprint the output directory now that the job is running.
- **Line 170**: block until the job ends (could be 12 hours).
- **Line 173**: the done-file is the **only** definition of success. A `COMPLETED` state without
  it is not success.
- **Lines 174–175**: count failed runs. With `MAX_ATTEMPTS=6` the watcher allows 7 runs in total
  (the first plus 6 resubmissions); on the 7th failure it gives up.

```bash
176          if grep -qiE 'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED' "$joblog" 2>/dev/null; then
177              min_mem=$((tier_mem + 1))
178              log "[$name] GPU out of memory on $tier_label (${tier_mem} GB); now only tiers above ${tier_mem} GB"
179              continue
180          fi
```

- **Line 176**: search the job's log, case-insensitively, for any of the three ways PyTorch
  reports running out of GPU memory. (`CUBLAS_STATUS_ALLOC_FAILED` is what you get when the
  out-of-memory happens inside a matrix-multiply library call.)
- **Line 177**: raise the stage's minimum just above the tier that failed. On an 80 GB H100,
  `min_mem` becomes 81, so only the 141 GB H200 qualifies from then on.
- **Line 179**: `continue` jumps back to the top of `while true`: look again.

One subtlety specific to E15: the batched backward pass in
[`horizon_lens.py`](../jeval_v2/horizon_lens.py) (`binned_vjp`) catches `RuntimeError` and falls
back to one row per backward pass. PyTorch's out-of-memory error is a subclass of
`RuntimeError`, so **an OOM during a batched backward is swallowed silently** and the job keeps
going, slower. Only an OOM in the forward pass or in a single-row backward reaches the log.
That is mostly good (it degrades instead of dying), but it means you can't tell from the log
whether E15 is running batched or not.

```bash
181          case "$state" in
182              TIMEOUT|PREEMPTED|NODE_FAIL|BOOT_FAIL|REQUEUED|DEADLINE|COMPLETED)
183                  if [ "$(progress_signature "$out_dir")" = "$before" ]; then
184                      min_rank=$tier_rank
185                      log "[$name] no progress on $tier_label; only faster tiers from now on"
186                      [ "$min_rank" -gt 0 ] || { log "[$name] no progress even on the fastest tier; stopping"; return 1; }
187                  else
188                      log "[$name] progress made; resubmitting to continue (attempt $attempts)"
189                  fi ;;
190              *)
191                  log "[$name] $state: not retrying automatically, see $joblog"
192                  return 1 ;;
193          esac
194      done
195  }
```

- `case WORD in PATTERN) ... ;; esac` is bash's switch statement. `A|B|C)` matches any of the
  listed words; `*)` is the catch-all; `;;` ends a branch.
- **Line 182**: states that mean "the environment stopped us, not a bug": out of time, kicked off
  by a higher-priority job, node died, node failed to boot, requeued, deadline passed, or
  "completed" without writing the done-file.
- **Lines 183–186**: compare the fingerprint now with the one taken at the start.
  - Same → the job ran for its whole slot and saved nothing. A slower tier won't do better, so
    only tiers with rank below this one are allowed from now on (`min_rank=$tier_rank`).
    If this was already rank 0 (the fastest), there is nowhere to go: stop.
  - Different → it saved something; the stage scripts skip finished work, so just resubmit.
- **Lines 190–192**: everything else (`FAILED`, `CANCELLED`, `OUT_OF_MEMORY` — host RAM, not
  GPU — or `UNKNOWN`): stop the watcher and point at the log. A Python traceback should be read by
  a human, not retried six times on an H200.

### 3.14 The dispatch at the bottom (lines 197–213)

```bash
197  case "${1:-}" in
198      discover)
199          [ -n "${2:-}" ] && source "$2"
200          discover ;;
201      run)
202          : "${JEVAL_ACCOUNT:?Set JEVAL_ACCOUNT}"
203          [ -f "${2:-}" ] || { echo "usage: $0 run STAGES_FILE" >&2; exit 2; }
204          source "$2"  # sets STAGES, and may override TIERS or define tier_env NAME MEM
205          log "watcher started: ${#STAGES[@]} stages, ${#TIERS[@]} tiers, polling every ${POLL_SEC}s"
206          for stage in "${STAGES[@]}"; do
207              run_stage "$stage" || { log "stopped at stage: ${stage%%|*}"; exit 1; }
208          done
209          log "all stages done" ;;
210      *)
211          echo "usage: $0 discover [STAGES_FILE] | $0 run STAGES_FILE" >&2
212          exit 2 ;;
213  esac
```

- **Line 197**: `${1:-}` is the first command-line argument, or empty (so `set -u` doesn't
  complain when there is none).
- **Line 199**: `source FILE` runs the file **inside the current shell**, so variables and
  functions it defines (like a replacement `TIERS`) become visible here. A sourced stages file
  can change what `discover` shows.
- **Line 202**: the account must be set. `${VAR:?}` aborts the whole script even without `set -e`,
  because a failed parameter expansion is fatal in a non-interactive shell.
- **Line 203**: `$0` is the script's own name; `>&2` writes to stderr; exit code 2 is the
  conventional "usage error".
- **Lines 206–208**: run stages in order. If any returns failure, log the stage name and exit.
  `${stage%%|*}` deletes the longest suffix starting with `|`, leaving just the name.

### 3.15 An example run, as a timeline

This is an **illustration** of what the log would look like if things go as designed; it
has not been observed on the cluster.

```
 time   watcher                                         Slurm
 ─────  ──────────────────────────────────────────────  ───────────────────────────────
 09:00  watcher started: 3 stages, 6 tiers
 09:00  [e15] needs >= 80 GB; done when .../report.json
 09:00  h200: 0 free -> skip; h100: 0 free -> skip;
        a100..v100 < 80 GB -> skip;  sleep 60 s
  ...   (same every minute)
 10:14  [e15] h100: 1 free on gpu; asking the scheduler  --test-only: "start at 10:14:30"
 10:14  sbatch -> job 5001 (JEVAL_VJP_BATCH=2)            5001 PENDING
 10:14  claim: poll every 10 s                            5001 RUNNING
 10:15  job 5001 running on h100 (720 min limit)
 10:15  fingerprint(out_dir) = 9e1c...
  ...   squeue every 5 min
 22:15                                                   5001 TIMEOUT (fold 0 saved, fold 1 not)
 22:16  [e15] job 5001 ended: TIMEOUT
        fingerprint now 41ab... != 9e1c... -> progress; resubmit (attempt 1)
 22:16  h200: 1 free -> --test-only "start at 22:16:40" -> job 5002 (JEVAL_VJP_BATCH=8)
 22:17  job 5002 running on h200                          (lens-fold0.npz skipped, fold 1 fitted)
 ...
 01:40  job 5002 ended: COMPLETED; report.json exists -> [e15] done
 01:40  [e16-pilot] needs >= 40 GB ...                   (now A100/L40S/A6000 also qualify)
```

### 3.16 The stage files

#### `stages_e15_e16.sh`

File: [`experiments/hpc/stages_e15_e16.sh`](../experiments/hpc/stages_e15_e16.sh). It is
`source`d by `grab.sh`, so it's plain bash defining variables and (optionally) a function.

```bash
12  E15_DIR="${E15_DIR:-/scratch/$USER/runs/e15-horizon-qwen25-7b-s0}"
13  E16_DIR="${E16_DIR:-/scratch/$USER/runs/e16-thought-swap-s0}"
14  : "${JEVAL_LLM:?Set JEVAL_LLM to the E11 compressor (Qwen/Qwen2.5-7B-Instruct)}"
15  : "${JEVAL_LLM_REVISION:?Set JEVAL_LLM_REVISION to the E11 compressor commit}"
16  REPO="${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT}"
```

- **Lines 12–13**: run directories with defaults on scratch; `$USER` is your login name.
- **Lines 14–15**: fail early, at watcher start, if the model or its exact commit is missing.
- **Line 16**: `${VAR:?msg}` can also be used as a value: `REPO` gets the repo root, or the script stops.

```bash
18  STAGES=(
19      "e15|$REPO/experiments/exp01_horizon_lens/run.sbatch|80|$E15_DIR/report.json|JEVAL_RUN_DIR=$E15_DIR,JEVAL_LENS_MODEL=$JEVAL_LLM,JEVAL_LENS_REVISION=$JEVAL_LLM_REVISION"
20      "e16-pilot|$REPO/experiments/exp02_text_vs_thought_swap/pilot.sbatch|40|$E16_DIR/pilot/selection.json|JEVAL_RUN_DIR=$E16_DIR,JEVAL_E15_DIR=$E15_DIR"
21      "e16-main|$REPO/experiments/exp02_text_vs_thought_swap/main.sbatch|40|$E16_DIR/main/report.json|JEVAL_RUN_DIR=$E16_DIR"
22  )
```

| stage | script | min GB | done-file (and so the fingerprinted folder) | extra exports |
|---|---|---|---|---|
| `e15` | E15 `run.sbatch` | 80 | `$E15_DIR/report.json` → `$E15_DIR/` | run dir; lens model = the compressor |
| `e16-pilot` | E16 `pilot.sbatch` | 40 | `$E16_DIR/pilot/selection.json` → `$E16_DIR/pilot/` | run dir; where E15's lenses are |
| `e16-main` | E16 `main.sbatch` | 40 | `$E16_DIR/main/report.json` → `$E16_DIR/main/` | run dir |

The order is a real dependency: the pilot needs E15's two fold lenses (to build the "rule"
direction), and the main run needs the pilot's `selection.json` (`main.sbatch` checks it and
exits otherwise). The variables are expanded **when the file is sourced**, so the stage strings
contain the actual paths.

Variables the sbatch scripts need but this file doesn't check (`JEVAL_PYTHON`,
`JEVAL_CACHE_DIR`, `JEVAL_LOCOMO`, `JEVAL_SEGMENTS`, `JEVAL_TRIAGE_REPO`) reach the jobs through
`--export=ALL`. If one is missing, the job dies in its first second at the `:?` guard, Slurm marks
it `FAILED`, and the watcher stops — correct, but only after waiting for a GPU. Export everything
before starting.

```bash
24  # Per-GPU settings that change speed, never results.
25  tier_env() {  # NAME GPU_GB -> extra exports
26      case "$1" in
27          e15*) if [ "$2" -ge 120 ]; then echo "JEVAL_VJP_BATCH=8"; else echo "JEVAL_VJP_BATCH=2"; fi ;;
28          e16*) if [ "$2" -ge 80 ]; then echo "JEVAL_BATCH=8"; else echo "JEVAL_BATCH=4"; fi ;;
29      esac
30  }
```

- `case "$1" in e15*)`: glob patterns, so `e15*` matches the stage named `e15` (and
  `e15-qwen3-8b`); `e16*` matches both E16 stages.
- E15: on an H200 (141 ≥ 120), 8 readout rows per batched backward; otherwise 2.
  `JEVAL_VJP_BATCH` feeds `--batch` in `run.sbatch`. A batched backward gives the same numbers as
  doing the rows one by one (it's the same gradient), just with more memory in flight at once.
- E16: on ≥ 80 GB, 8 compression runs per `generate` call; otherwise 4 (`JEVAL_BATCH` feeds
  `--batch` in the E16 sbatch scripts). Sampling with a fixed seed but a different batch size
  may not give bit-identical samples, so "never results" is true in distribution, maybe not to
  the last token; worth keeping in mind if you ever compare two runs text by text.

#### `stages_e15_replication.sh`

File: [`experiments/hpc/stages_e15_replication.sh`](../experiments/hpc/stages_e15_replication.sh).

```bash
2  E15R_DIR="${E15R_DIR:-/scratch/$USER/runs/e15-horizon-qwen3-8b-s0}"
3  REPO="${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT}"
4  STAGES=(
5      "e15-qwen3-8b|$REPO/experiments/exp01_horizon_lens/run.sbatch|80|$E15R_DIR/report.json|JEVAL_RUN_DIR=$E15R_DIR,JEVAL_LENS_MODEL=Qwen/Qwen3-8B,JEVAL_LENS_REVISION=b968826d9c46dd6066d109eabc6255188de91218"
6  )
7  tier_env() {
8      if [ "$2" -ge 120 ]; then echo "JEVAL_VJP_BATCH=8"; else echo "JEVAL_VJP_BATCH=2"; fi
9  }
```

One stage: the same E15 script on Qwen3-8B, with the model commit pinned in the file. It is
independent of E16, so the README suggests running it in a **second** watcher (second tmux
window). Both watchers share `grab-logs/grab.log` unless you set a different `LOG_DIR`; lines are
prefixed by stage name, so they're distinguishable. Both watchers will compete for the same
H100/H200s; whoever loses the race cancels and looks again, which is fine.

### 3.17 The README, briefly

[`experiments/hpc/README.md`](../experiments/hpc/README.md) says the same things in table form:
how to launch (lines 5–10), the old-vs-new comparison (lines 12–21), three things to do before the
first real run (run `discover`; check that long-running processes are allowed on login nodes,
otherwise run the watcher itself as a small CPU job; the stage minimums are estimates), the
settings table, and what the dry run covered. Its claims match the code, with two caveats:
"every stage resumes where it stopped" is true only at the granularity of each stage's
checkpoints (section 7), and the dry run used fake Slurm commands on a Mac whose stock `date`
has no `-d` and which has no `timeout` command, so `starts_now` and `free_gpus` timing details
were exercised only as far as the fakes and the local tools allowed. I can't tell from the
repository how those were stubbed.

---

## 4. GPU memory: why 80 GB for E15, 40 GB for E16, and no V100

**Everything in this section is an estimate** made with simple arithmetic. The real number
depends on PyTorch's allocator, the attention kernel, and the transformers version. The
watcher's OOM rule exists precisely because estimates can be wrong.

The model, Qwen2.5-7B-Instruct, in numbers:

| quantity | symbol | value |
|---|---|---|
| parameters | | about 7.6 billion |
| layers | L | 28 |
| hidden size | d | 3584 |
| MLP intermediate size | I | 18944 |
| query heads / key-value heads | | 28 / 4 |
| head dimension | | 128 |
| vocabulary | V | 152064 |
| context in E15 | T | 8192 tokens |

bf16 ("bfloat16") stores each number in 2 bytes.

### 4.1 E15: forward with gradients through 8192 tokens

E15 fits the horizon lens by back-propagating from the last K = 128 positions to every earlier
position at every layer (chapter 05). The model's **weights are frozen** (`requires_grad_(False)`
in `jlens_trace.load`), so there are no weight gradients and no optimizer state. What we pay for
is the **saved activations**: to run backprop, PyTorch keeps the intermediate tensors of the
forward pass.

**Weights:** 7.6 × 10⁹ × 2 bytes ≈ **15.2 GB**.

**Saved activations, per layer.** A rough count of what one transformer block keeps per token:

```
 attention half (about 6 vectors of size d):
   input to the block (residual) ........ d
   RMSNorm output ........................ d
   queries ............................... d
   attention output (before o_proj) ...... d
   residual after attention .............. d
   second RMSNorm output ................. d
   (keys and values are only 2 x 512 wide with 4 KV heads: small, ignored)
 MLP half (about 3 vectors of size I):
   gate projection output ................ I
   up projection output .................. I
   activation x up (input to down_proj) .. I
```

So per layer: T × (6d + 3I) × 2 bytes.

```
 6d + 3I   = 6 × 3584 + 3 × 18944 = 21,504 + 56,832 = 78,336 numbers per token
 × 2 bytes = 156,672 bytes per token per layer
 × T=8192  = 1,283,457,024 bytes ≈ 1.28 GB per layer
 × 28      ≈ 35.9 GB
```

That's the "about 36 GB" (and the setup file's "35–40 GB").

**This assumes a fused attention kernel** (PyTorch's SDPA with a flash or memory-efficient
backend) that does **not** store the T × T attention matrix. If an eager kernel stored it, that
would be T² × 28 heads × 2 bytes = 8192² × 56 ≈ 3.76 GB *per layer*, 105 GB in total, and E15
would not fit on any single GPU. The code doesn't set `attn_implementation`, so it relies on
transformers' default (SDPA).

**Logits:** the forward pass computes logits at every position:
8192 × 152064 × 2 bytes ≈ 2.5 GB (5 GB if kept in float32).

**Batched gradients.** `binned_vjp` asks `torch.autograd.grad` for the gradient of the window's
readout with respect to all 28 layers' hidden states, for B readout rows at once
(`is_grads_batched=True`). Each row's gradient is the same shape as the 28 hidden states:

```
 one row:  28 × 8192 × 3584 × 2 bytes ≈ 1.64 GB
 B = 8:    ≈ 13.2 GB          B = 2:  ≈ 3.3 GB
```

plus transient backward buffers that also scale with B (an MLP gradient of size B × T × I × 2
bytes is 2.5 GB at B = 8).

**Adding up:**

```
                          H100 (80 GB), B=2      H200 (141 GB), B=8
 weights                       15.2                    15.2
 saved activations             35.9                    35.9
 logits                        2.5–5                   2.5–5
 batched gradients              3.3                    13.2
 transient backward          ~1–3                    ~3–6
 ───────────────────────────────────────────────────────────
 total (estimate)             ~58–62                  ~70–75
```

Weights + activations alone are about 51 GB, already more than a 40 GB A100 or a 48 GB L40S.
Hence **minimum 80 GB**, and `tier_env` picks B = 8 only on the big card. The Qwen3-8B
replication is similar: d = 4096, I = 12288, 36 layers gives 8192 × (6·4096 + 3·12288) × 2 × 36
≈ 36 GB of activations, plus about 16 GB of weights.

### 4.2 E16: generation only

E16 compresses text with the model (transformers `generate`, with hooks that edit hidden states
during prefill), then asks questions with vLLM. No backprop, so no saved activations. The memory
is weights plus the **KV cache** (the keys and values each layer stores for every token already
seen, so generation doesn't recompute them).

```
 KV cache per token = layers × (K and V) × KV heads × head dim × bytes
                    = 28 × 2 × 4 × 128 × 2
                    = 57,344 bytes ≈ 56 KB per token
 an 8192-token sequence:  8192 × 57,344 ≈ 0.47 GB
```

Grouped-query attention (only 4 KV heads for 28 query heads) is why this is so small. In
compression, a `generate` call holds `--batch` runs × `--n` samples, e.g. 4 × 8 = 32 sequences of
roughly a thousand tokens: 32 × 1000 × 56 KB ≈ 1.8 GB. vLLM simply reserves a fraction (by default
90%) of the card and fills what's left after the 15 GB of weights with cache.

So 15 GB + a few GB fits comfortably in **40 GB**, with room for `JEVAL_BATCH=4`; 80 GB cards get
`JEVAL_BATCH=8`.

### 4.3 Why no V100

The V100 tier has 32 GB, which is below both minimums, so the watcher never picks it. But the
deeper reason is that a V100 (compute capability 7.0) has **no native bf16**; bf16 needs Ampere
(A100, compute capability 8.0) or newer. Everything here runs in bf16, and vLLM refuses bf16 on
GPUs below compute capability 8.0. In raw memory, E16 (~17 GB) would fit on 32 GB; the 40 GB
minimum is what encodes "not a V100". All the other tiers (A100, L40S, A6000, H100, H200) support
bf16.

---

## 5. The laptop smoke test

A **smoke test** asks one question: "if I turn it on, does smoke come out?" It runs every stage
of E15 and E16 end to end, on a tiny model on the laptop CPU, on fake data, to catch crashes,
missing files, wrong shapes and argument typos before any GPU hour is spent. Its numbers mean
nothing.

### 5.1 `make_data.py`: fake LoCoMo conversations

File: [`experiments/smoke/make_data.py`](../experiments/smoke/make_data.py).

```python
 1  """Synthetic LoCoMo-format data for the laptop smoke test: 4 conversations of 5 sessions x 60 turns
 2  (about 3,150 Qwen tokens each), one "moved to <city>" fact per session with a question on it.
 ...
 6  """
 7  import json
 8  import random
 9  import sys
10  from pathlib import Path
11
12  from jeval_v2.locomo import segment_sample
```

- The docstring states the shape: 4 conversations × 5 sessions × 60 turns, about 3,150 tokens
  per conversation. That's long enough to have 1200-token contexts (section 5.2).
- **Line 12**: reuses the real segmenter, so the fake data goes through the same code path as E11.

```python
14  CITIES = ["Boston", "Denver", "Austin", "Seattle", "Chicago", "Portland"]
15  FILLERS = ["That sounds great, tell me more about it.", "I have been busy with work lately.",
16             "We should catch up over coffee soon.", "The weather has been nice this week.",
17             "I finished reading a long novel yesterday.", "My dog keeps chewing the furniture."]
```

Six cities for the facts and six chit-chat sentences for everything else.

```python
20  def main(out):
21      out = Path(out)
22      out.mkdir(parents=True, exist_ok=True)
23      rng = random.Random(0)
24      samples = []
25      for c in range(4):
26          conv, qa = {"speaker_a": "Al", "speaker_b": "Bo"}, []
27          for s in range(1, 6):
28              turns = []
29              for t in range(60):
30                  if t == 10:
31                      city = CITIES[(c + s) % len(CITIES)]
32                      text = f"I finally moved to {city} last month for the new job."
33                      qa.append({"question": "Where did they move?", "answer": city, "category": 4,
34                                 "evidence": [f"D{s}:{t + 1}"]})
35                  else:
36                      text = rng.choice(FILLERS)
37                  turns.append({"speaker": "Al" if t % 2 == 0 else "Bo", "dia_id": f"D{s}:{t + 1}", "text": text})
38              conv[f"session_{s}"] = turns
39              conv[f"session_{s}_date_time"] = f"{s} May 2023"
40          samples.append({"sample_id": f"conv-{c}", "conversation": conv, "qa": qa})
```

- **Line 23**: a private random generator seeded with 0: the data is identical every run.
- **Line 25**: 4 conversations (`conv-0` … `conv-3`), enough for two folds of two.
- **Line 26**: two speakers, Al and Bo, and an empty QA list.
- **Lines 27–29**: sessions 1–5, 60 turns each.
- **Lines 30–34**: turn index 10 (the 11th turn, said by Al since 10 is even) is the fact. The
  city cycles with `(c + s) % 6`. A QA item with LoCoMo's fields: `category` 4 and `evidence`
  pointing at the turn id, e.g. `D1:11` (dialogue 1, turn 11, 1-based like real LoCoMo).
- **Line 36**: every other turn is random filler.
- **Line 37**: speakers alternate; `dia_id` like the real dataset.
- **Lines 38–39**: LoCoMo's layout: `session_1`, `session_1_date_time`, ...
- **Line 40**: one LoCoMo "sample".

```python
41      (out / "locomo_smoke.json").write_text(json.dumps(samples))
42      with (out / "segments.jsonl").open("w") as f:
43          for sample in samples:
44              for seg in segment_sample(sample, 12):
45                  f.write(json.dumps(seg) + "\n")
```

- **Line 41**: the whole fake dataset in LoCoMo format.
- **Lines 42–45**: cut each session into 12-turn segments (as in E11), one JSON object per line.
  60 / 12 = 5 segments per session, × 5 sessions × 4 conversations = **100 segments**, 20 of which
  contain a fact turn.

```python
48  if __name__ == "__main__":
49      main(sys.argv[1])
```

Run as a script, use the first command-line argument as the output folder.

### 5.2 `smoke.sh`, line by line

File: [`experiments/smoke/smoke.sh`](../experiments/smoke/smoke.sh).

```bash
 1  #!/bin/bash
 2  # Laptop smoke test of E15 and E16 with Qwen3-0.6B on CPU and synthetic data. It checks that every stage
 3  # runs end to end on a real model; its numbers mean nothing. The vLLM stages (reader, QA) are skipped.
 4  # Usage: PY=/path/to/python experiments/smoke/smoke.sh [OUTPUT_DIR] [TRIAGE_REPO]
 5  set -euo pipefail
 6  cd "$(dirname "$0")/../.."
 7  PY="${PY:-python}"
 8  OUT="${1:-${TMPDIR:-/tmp}/jeval-smoke}"
 9  TRIAGE="${2:-$HOME/jlens-local/cikm26-knowledge-triage}"
10  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
11  rm -rf "$OUT"; mkdir -p "$OUT"
12  "$PY" experiments/smoke/make_data.py "$OUT"
13  LLM=(--model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca)
```

- **Line 5**: unlike the watcher, the smoke test *wants* `-e`: any failure should stop it loudly.
  With `pipefail`, a crash in `python ... | tail -1` also counts as a failure even though `tail`
  succeeded.
- **Line 6**: `$0` is this script's path, `dirname` its folder (`experiments/smoke`), and `/../..`
  climbs two levels to the repo root. Now relative paths work from wherever you launched.
- **Line 7**: which Python; override with `PY=...` (e.g. your venv).
- **Line 8**: nested defaults: first argument, else `$TMPDIR/jeval-smoke`, else `/tmp/jeval-smoke`.
- **Line 9**: the knowledge-triage checkout (source of the "rules" E16 uses), second argument
  or a default path.
- **Line 10**: make `jeval_v2` importable. `${PYTHONPATH:+:$PYTHONPATH}` appends `:` plus the old
  value only if there was one, avoiding a trailing `:` (which Python would read as "the current
  directory").
- **Line 11**: wipe and recreate the output folder, so every run starts clean. **Careful**: this is
  `rm -rf` on whatever you pass as the first argument. `smoke.sh ~` would delete your home folder.
  Always pass a dedicated folder or none.
- **Line 12**: build the fake data.
- **Line 13**: the tiny model, pinned to an exact commit. Qwen3-0.6B has 28 layers like
  Qwen2.5-7B, so per-layer loops and the "layer 14" choice below are exercised at realistic depth.

```bash
15  echo "== E15: fit, read, report"
16  M=("${LLM[@]}" --locomo "$OUT/locomo_smoke.json" --device cpu --dtype float32 --context 1200)  # 8 GB laptop: the 2048+ bin stays empty
17  for f in 0 1; do
18    "$PY" -m jeval_v2.horizon_lens fit "${M[@]}" --fold $f --contexts 1 --window 32 --cap 8 --batch 2 \
19      --output "$OUT/lens-fold$f.npz" | tail -1
20  done
21  for f in 0 1; do
22    "$PY" -m jeval_v2.horizon_lens read "${M[@]}" --lens "$OUT/lens-fold$f.npz" --output-dir "$OUT/read-fold$f" | tail -1
23  done
24  "$PY" -m jeval_v2.horizon_lens report --read-dir "$OUT/read-fold0" "$OUT/read-fold1" \
25    --lens "$OUT/lens-fold0.npz" "$OUT/lens-fold1.npz" --bootstrap 200 --output "$OUT/e15-report.json" > /dev/null
```

- **Line 16**: common arguments in an array `M`. CPU, **float32** (CPU bf16 is slow and
  imprecise), and **1200-token contexts** instead of 8192.
- **Lines 17–20**: fit the lens on each fold with the smallest settings that still run every code
  path: 1 context, a 32-token target window, at most 8 answer tokens (plus the fixed words) as
  readout rows, and **`--batch 2`** so the batched backward path (`is_grads_batched`) is tried
  (if it isn't supported, it falls back silently, see 3.13). `| tail -1` shows only the last
  line of output, the JSON summary.
- **Lines 21–23**: read each lens on the other fold's conversations.
- **Lines 24–25**: the report with 200 bootstrap resamples instead of 2000; output hidden.

**Why 1200 tokens.** The horizon lens sorts source tokens by distance into bins with edges
64, 512 and 2048 (`BIN_EDGES` in `horizon_lens.py`). With a 1200-token context, no source is
2048 tokens away, so the `b3_2048+` bin stays empty; the comment on line 16 says so. The earlier
attempt with a 2600-token context was **killed for running out of memory** on the 8 GB laptop.
Rough float32 arithmetic for Qwen3-0.6B (d = 1024, I = 3072, 28 layers, all estimates):

```
 weights:            ~0.6 × 10⁹ × 4 bytes                     ≈ 2.4 GB
 saved activations:  (6·1024 + 3·3072) × 4 bytes × 28 layers  ≈ 1.7 MB per token
                       at 2600 tokens ≈ 4.5 GB    at 1200 ≈ 2.1 GB
 logits:             151,936 × 4 bytes                        ≈ 0.6 MB per token
                       at 2600 ≈ 1.6 GB           at 1200 ≈ 0.7 GB
 ───────────────────────────────────────────────────────────────────
 total               at 2600 ≈ 8.5+ GB (more than the laptop has free)
                     at 1200 ≈ 5.2+ GB
```

(Plus whatever the CPU attention kernel keeps; if it stores the T × T attention weights, that
adds 16 heads × T² × 4 bytes × 28 layers, another 12 GB at 2600 tokens.) Activations grow
linearly with T, so halving T roughly halves the biggest term.

The cost: the 2048+ bin, which is the **headline** bin for E15, gets no data in the smoke test.
The code that fills it is the same loop as for the other bins, but it has never actually
produced a non-empty b3 average.

```bash
27  echo "== E16: directions, pilot cell, selection, main unit and fact segment, report"
28  E16="$OUT/e16"
29  "$PY" -m jeval_v2.thought_swap directions "${LLM[@]}" --lens "$OUT/lens-fold0.npz" "$OUT/lens-fold1.npz" \
30    --segments "$OUT/segments.jsonl" --device cpu --output "$E16/directions.npz" > /dev/null
31  "$PY" -m jeval_v2.thought_swap runs --stage pilot --triage-repo "$TRIAGE" --segments "$OUT/segments.jsonl" \
32    --directions "$E16/directions.npz" --output-dir "$E16"
```

- **Lines 29–30**: build the E16 directions (the "rule" direction `c` and a random control `r`)
  from the two smoke lenses. Note `thought_swap` always loads the model in **bf16**, even on CPU,
  unlike `horizon_lens`, which honoured `--dtype float32`.
- **Lines 31–32**: write the list of pilot runs (rules × hosts × arms) to `$E16/pilot/runs.jsonl`.

```bash
33  # one complete pilot cell of one unit: baseline, rule injection and random injection at layer 14, alpha 8
34  "$PY" -m jeval_v2.thought_swap compress --stage pilot "${LLM[@]}" --directions "$E16/directions.npz" --device cpu \
35    --n 2 --batch 3 --only ':(A0|inject_[cr]_l14_a8)$' --limit 3 --output-dir "$E16"
36  "$PY" -m jeval_v2.thought_swap select --output-dir "$E16"
```

- **Lines 34–35**: compress only a sliver of the pilot:
  - `--only REGEX` keeps runs whose id matches (a smoke-test option). Run ids end in
    `:ARM`; the regex `:(A0|inject_[cr]_l14_a8)$` means "ends with `:A0` (no edit), or
    `:inject_c_l14_a8` / `:inject_r_l14_a8`" (rule or random direction, layer 14, strength 8).
    `[cr]` is "c or r", `$` is end of string.
  - `--limit 3`: only the first three matching runs — one baseline plus the two injections of
    a single unit, assuming the run list puts a unit's arms together (the comment says so).
  - `--n 2`: 2 samples per run instead of 8; `--batch 3`: all three in one `generate` call.
- **Line 36**: the pilot's pre-registered choice of (layer, alpha). With only one cell compressed,
  the choice is trivially that cell, but the code path (reading compressions, fluency limits,
  writing `pilot/selection.json`) is exercised. If the 0.6B model's text failed the fluency limits,
  `select` would stop with "the pilot found no (layer, alpha) within the fluency limits".

```bash
37  "$PY" -m jeval_v2.thought_swap runs --stage main --triage-repo "$TRIAGE" --segments "$OUT/segments.jsonl" \
38    --locomo "$OUT/locomo_smoke.json" --directions "$E16/directions.npz" --output-dir "$E16"
39  # every arm of one unit, its host control, and one fact segment (baseline, rule, random)
40  UNIT=$(head -1 "$E16/main/runs.jsonl" | "$PY" -c "import json,sys; print(json.load(sys.stdin)['unit'])")
41  SEG=$(grep '"arm": "F0"' "$E16/main/runs.jsonl" | head -1 | "$PY" -c "import json,sys; print(json.load(sys.stdin)['segment_id'])")
42  "$PY" -m jeval_v2.thought_swap compress --stage main "${LLM[@]}" --directions "$E16/directions.npz" --device cpu \
43    --n 2 --batch 4 --only "^(${UNIT}:|${UNIT%:*}:control|fact:${SEG}:)" --output-dir "$E16"
44  "$PY" -m jeval_v2.thought_swap report --bootstrap 50 --output-dir "$E16" > /dev/null
45  echo "SMOKE-OK: outputs in $OUT"
```

- **Lines 37–38**: the main run list, using the selection; includes rule runs, their host
  controls, and fact runs built from the LoCoMo QA evidence (our "moved to" turns).
- **Line 40**: take the first run's `unit` id. `head -1` = first line; the inline Python
  `python -c "..."` parses the JSON from stdin and prints one field. In
  [`thought_swap.py`](../jeval_v2/thought_swap.py) a unit is `base:content` and its control is
  `base:control`.
- **Line 41**: the `segment_id` of the first fact baseline (arm `F0`). `grep '"arm": "F0"'`
  relies on `json.dumps`' default formatting (`": "` with a space).
- **Line 43**: `${UNIT%:*}` strips the shortest `:...` suffix, turning `base:content` into
  `base`. The regex then selects: all arms of that unit (`^base:content:`), its control
  (`^base:control`), and every run of that fact segment (`^fact:SEG:`). The ids are pasted into
  a regex unescaped; that's fine as long as they contain no regex special characters other than
  `.` (which would just match itself among others).
- **Line 44**: the E16 report with 50 bootstrap resamples, on whatever exists. It has to cope with
  the reader-answer and QA files being absent, because those are vLLM stages.
- **Line 45**: the success marker. Because of `set -e`, reaching this line means every command
  above exited with status 0.

### 5.3 What the smoke test proves, and what it doesn't

| Proven (on the laptop, CPU, Qwen3-0.6B) | Not proven |
|---|---|
| Every E15 command (`fit`, `read`, `report`) runs end to end on a real Hugging Face model | Anything about GPU memory: E15's ~60–75 GB, E16's batch sizes |
| The batched-VJP code path at least runs (or falls back) without crashing | That batched VJP works with the cluster's CUDA attention kernel (and you can't tell from the log if it fell back) |
| Bins b0–b2 get filled; shapes line up from lens to read to report | Bin b3 (2048+), the headline bin, ever holding data |
| E16 `directions` → `runs` → `compress` (with hooks editing hidden states) → `select` → `runs main` → `compress` → `report` connect: file names, JSON fields, arguments | The vLLM stages: `jlens_swaps ask` and `thought_swap qa` are skipped entirely |
| The scripts' argument lists are valid | Qwen2.5-7B specifics (chat template, tokenizer) in these new code paths; bf16 on CUDA |
| | Slurm, the sbatch scripts, `HF_HUB_OFFLINE` with the cluster cache, time per stage |
| | Any scientific number: synthetic data, tiny model, 1 context, n = 2 |

It is a "the pipes are connected" test, not a "the water is clean" test.

---

## 6. The sbatch header pattern (`run.sbatch` as the example)

All experiment sbatch scripts in `experiments/` share the same skeleton. Here is E15's,
[`experiments/exp01_horizon_lens/run.sbatch`](../experiments/exp01_horizon_lens/run.sbatch).

```bash
 1  #!/bin/bash
 2  #SBATCH --job-name=jeval-e15-horizon-lens
 3  #SBATCH --gres=gpu:1
 4  #SBATCH --cpus-per-task=8
 5  #SBATCH --mem=96G
 6  #SBATCH --time=12:00:00
 7  #SBATCH --output=jeval-e15-horizon-lens-%j.log
```

- `#SBATCH` lines look like comments to bash but are read by `sbatch` as options. They must
  come before the first real command.
- **Line 3**: any one GPU; `grab.sh` overrides this with a specific type.
- **Line 4**: 8 CPU cores (tokenizing, data loading).
- **Line 5**: 96 GB of **host** RAM (loading the model, the float64 accumulator on CPU, the
  lens files). Exceeding it gives Slurm state `OUT_OF_MEMORY`, which the watcher treats as a
  real failure and stops.
- **Line 6**: 12 hours. `grab.sh`'s `job_minutes` reads exactly this line.
- **Line 7**: log file; `%j` = job id. `grab.sh` overrides it to put the log in `grab-logs/`.

```bash
 8  # E15: fit the long-horizon lens on each fold, read it on the other fold, report. A rerun skips finished stages.
 9  set -euo pipefail
10  # the venv python needs libpython from this module on compute nodes
11  module load "${JEVAL_PYTHON_MODULE:-python/3.13.5}"
```

- **Line 9**: in a job, fail fast is right: a crash should end the job with a non-zero code, so
  Slurm records `FAILED`.
- **Line 11**: `module load` is the cluster's "environment modules" system, which puts a software
  package on `PATH`/`LD_LIBRARY_PATH`. The venv's Python binary was built against this Python's
  shared library (`libpython`), so without it the venv Python wouldn't start on a compute node.
  The version can be overridden with `JEVAL_PYTHON_MODULE`.

```bash
12  : "${JEVAL_REPO_ROOT:?Set JEVAL_REPO_ROOT to the absolute repository root}"
13  cd "${JEVAL_REPO_ROOT}"
14  : "${JEVAL_PYTHON:?Set JEVAL_PYTHON to your venv Python executable}"
15  : "${JEVAL_RUN_DIR:?Set JEVAL_RUN_DIR to the output directory for this run}"
16  : "${JEVAL_CACHE_DIR:?Set JEVAL_CACHE_DIR to an absolute scratch/project cache path}"
17  : "${JEVAL_LOCOMO:?Set JEVAL_LOCOMO to locomo10.json}"
18  : "${JEVAL_LENS_MODEL:?Set JEVAL_LENS_MODEL (primary: the E11 compressor, Qwen/Qwen2.5-7B-Instruct)}"
19  : "${JEVAL_LENS_REVISION:?Set JEVAL_LENS_REVISION to the exact model commit}"
```

- The `: "${VAR:?message}"` **guards** (explained in section 2). Each states what it wants, so a
  missing variable produces a self-explaining one-line error in the job log rather than a
  confusing Python traceback ten minutes later.
- **Line 13**: run from the repo root, so `python -m jeval_v2....` finds the package.
- A model **revision** (a commit hash on the Hugging Face Hub) is required, never a branch name,
  so the exact weights are recorded and reproducible.

```bash
20  export HF_HOME="${JEVAL_CACHE_DIR}/hf"
21  export HF_HUB_CACHE="${HF_HOME}/hub"
22  # compute nodes have no route to huggingface.co; models are pre-downloaded
23  export HF_HUB_OFFLINE=1
24  mkdir -p "${JEVAL_RUN_DIR}"
```

- **Lines 20–21**: where Hugging Face libraries look for downloaded models: on scratch, not in
  your small home quota.
- **Line 23**: `HF_HUB_OFFLINE=1` tells the libraries never to contact the Hub. Compute nodes
  have no internet, so without it, loading would hang on network timeouts or fail. The flip side:
  the model at that exact revision must already be in the cache (download it on a login node
  first), or loading fails immediately with a "not found in cache" error. That's a `FAILED` job,
  and the watcher stops, which is what you want.
- **Line 24**: create the output folder.

```bash
25  model=(--model "${JEVAL_LENS_MODEL}" --revision "${JEVAL_LENS_REVISION}" --locomo "${JEVAL_LOCOMO}"
26         --context "${JEVAL_CONTEXT:-8192}")
27  for fold in 0 1; do
28    [ -s "${JEVAL_RUN_DIR}/lens-fold${fold}.npz" ] || "${JEVAL_PYTHON}" -m jeval_v2.horizon_lens fit "${model[@]}" \
29      --fold "${fold}" --contexts "${JEVAL_CONTEXTS:-32}" --window "${JEVAL_WINDOW:-128}" --cap "${JEVAL_CAP:-256}" \
30      --batch "${JEVAL_VJP_BATCH:-8}" --seed "${JEVAL_SEED:-0}" --output "${JEVAL_RUN_DIR}/lens-fold${fold}.npz"
31  done
```

- **Lines 25–26**: shared arguments as an array; every knob has a default (`${X:-default}`) and
  can be overridden through the environment (or, from `grab.sh`, through `--export` and `tier_env`).
- **Line 28**, the **skip-if-exists** pattern: `[ -s FILE ]` is true if FILE exists **and is
  non-empty**. `A || B` runs B only if A is false. So: "if this fold's lens is already saved, skip;
  otherwise fit it". This is what makes the whole script resumable after a timeout, and what
  `grab.sh`'s "resubmit on progress" relies on.
- **Line 30**: if run directly with plain `sbatch` (no watcher), the default batch is 8, which on
  an 80 GB card may OOM inside the batched backward; that's caught and it falls back to batch 1
  (section 3.13), so it still runs, slower.

```bash
32  for fold in 0 1; do
33    # the lens fitted on fold f is read on the other fold's conversations
34    [ -s "${JEVAL_RUN_DIR}/read-fold${fold}/scores.npy" ] || "${JEVAL_PYTHON}" -m jeval_v2.horizon_lens read "${model[@]}" \
35      --lens "${JEVAL_RUN_DIR}/lens-fold${fold}.npz" --output-dir "${JEVAL_RUN_DIR}/read-fold${fold}"
36  done
37  "${JEVAL_PYTHON}" -m jeval_v2.horizon_lens report --read-dir "${JEVAL_RUN_DIR}/read-fold0" "${JEVAL_RUN_DIR}/read-fold1" \
38    --lens "${JEVAL_RUN_DIR}/lens-fold0.npz" "${JEVAL_RUN_DIR}/lens-fold1.npz" --seed "${JEVAL_SEED:-0}" \
39    --output "${JEVAL_RUN_DIR}/report.json"
```

- **Lines 32–36**: same skip pattern for the reads; the marker is `scores.npy`, written last.
- **Lines 37–39**: the report always runs (CPU, minutes), and writes `report.json`, which is
  exactly the done-file the watcher waits for.

The E16 scripts ([`pilot.sbatch`](../experiments/exp02_text_vs_thought_swap/pilot.sbatch),
[`main.sbatch`](../experiments/exp02_text_vs_thought_swap/main.sbatch)) follow the same pattern,
with two extras: their `compress` step has no skip guard because it resumes **inside** itself
(runs already in `compressions.jsonl` are skipped), and `main.sbatch` sets
`VLLM_USE_FLASHINFER_SAMPLER=0` (the E13 lesson: FlashInfer's sampler JIT-compiles on H200 and
needs `ninja`).

---

## 7. Bugs and risks found while writing this chapter

Ordered roughly by how much they could hurt.

> **Update after this chapter was written:** bugs 1, 2, 3, 5, 6, 7, 8, 9 and 12 are now fixed, and the fixes
> were dry-run against the fake Slurm commands (an adopted job after a restart, two failed `squeue` calls
> mid-run, a minimum above every tier, and an out-of-memory error on the largest tier, which now stops
> with a message). In short:
> - `final_state` waits until `squeue` *answers* with an empty list; a failed call means "ask again".
> - Before submitting, `run_stage` looks for a live job of yours with the stage's name and waits on it
>   instead (its tier is read from its GPU request, so the out-of-memory rule still works).
> - If no tier can satisfy the stage, the watcher logs it and stops.
> - Stages take an optional sixth field, the folder to fingerprint for progress; the E16 pilot uses `$E16_DIR`.
> - `claim` treats `CONFIGURING`/`COMPLETING` as started and retries a failed `squeue`.
> - `binned_vjp` prints a line to the job log when it falls back to one row at a time.
> - `to_minutes` reads `D-HH` and `D-HH:MM` correctly.
> - `smoke.sh` refuses to wipe a folder whose name does not contain `smoke`.
> The line numbers quoted in this chapter refer to the version before these fixes.
> Still open: 4 (progress granularity), 10 (GNU-only tools), 11 (attention kernel assumed), 13 (80 GB A100s), 14 (coverage).

| # | Where | What | Consequence | Suggested fix |
|---|---|---|---|---|
| 1 | `grab.sh` 110, `final_state` | A single failed `squeue` call (slurmctld timeout) prints nothing, so the "still running" loop ends early. `sacct` then says `RUNNING`, which falls into `*)` | The watcher **exits** while the job keeps running, possibly days in | Loop on `sacct` state, or treat `RUNNING`/`PENDING` from `sacct` as "keep waiting" |
| 2 | Restarting the watcher | No lock and no check for an already-running job of the same stage. If the watcher dies (login node reboot, no tmux) and you restart it while a job is running, the done-file is missing, so it submits a **second** job into the same run dir. Same if you run the same stages file in two watchers | Two jobs write the same files at once; corrupted or duplicated outputs | Before restarting, `squeue -u $USER`; or have `run_stage` skip a stage whose `--job-name` is already in `squeue` |
| 3 | `grab.sh` 177 + 143–167 | After an OOM on the **largest** tier, `min_mem` exceeds every tier. Same if a stage's minimum is above every tier from the start (typo, or `TIERS` overridden). The tier loop finds nothing and sleeps forever **without logging anything**; `attempts` never grows, so `MAX_ATTEMPTS` never trips | A silent, eternal watcher | If no tier satisfies `min_mem` and `min_rank`, log and `return 1` |
| 4 | Progress granularity | `progress_signature` only sees files. E15 saves nothing until a whole fold is fitted (setup.md estimates ~2.7 h per fold on an H200; slower elsewhere). If the partition's time cap is shorter than one fold, every run makes "no progress" | Watcher moves to faster tiers, then stops with "no progress even on the fastest tier", even though nothing is wrong | Check partition limits in `discover` against per-fold time; or checkpoint per context inside `fit` |
| 5 | `stages_e15_e16.sh`, e16-pilot | The pilot's fingerprinted folder is `$E16_DIR/pilot/`, but its first step writes `$E16_DIR/directions.npz`, outside it | A timeout after writing only the directions is judged "no progress" and pushes the stage to faster tiers | Use `$E16_DIR` as the folder, or fingerprint the run dir from the exports |
| 6 | `claim` 101 | Empty `squeue` output (transient error) is read as "running or already ended" | A still-pending job can be left in the queue, and `final_state` then waits on it | Distinguish "squeue failed" from "no such job" by checking its exit status |
| 7 | `claim` | A job in `CONFIGURING` (node booting/powering up) for more than `GRACE_SEC` = 90 s is cancelled | On clusters with power-saving nodes, the watcher could keep cancelling jobs that were about to start | Treat `CONFIGURING` like `RUNNING`, or raise `GRACE_SEC` |
| 8 | `binned_vjp` (E15) | OOM during the batched backward is caught as `RuntimeError` and falls back to one row, silently | Not a crash, but you can't tell from the log whether E15 ran batched; runs may be much slower than estimated; `grab.sh`'s OOM rule won't fire for this case | Log a line when falling back |
| 9 | `to_minutes` 67–69 | `D-HH` (e.g. `1-12`) read as day + minutes; `0-HH:MM` read as minutes:seconds | Wrong `--time` if such a value ever appears; `sinfo %l` usually prints the full form, so probably latent | Handle the "day part, one field" case as hours |
| 10 | GNU-only tools | `date -d`, `find -printf`, `timeout` are GNU/Linux. On a Mac, `date -d` fails and `starts_now` then says "yes" every time | Fine on the cluster; it limits what a laptop dry run can prove | None needed on Linux; note it |
| 11 | Memory estimates | Assume SDPA's fused attention (no T × T matrix saved). The code doesn't force it | If a non-fused path were used, E15 at 8192 tokens would need ~100 GB more and OOM on every tier (and then hit bug 3) | Pass `attn_implementation="sdpa"` explicitly; measure peak memory in the first real run |
| 12 | `smoke.sh` 11 | `rm -rf "$OUT"` on the first argument | A wrong argument deletes a real folder | Refuse to run unless the folder name contains `smoke` |
| 13 | A100 tier at 40 GB | 80 GB A100s are invisible to E15 unless a tier with a `--constraint` is added | Fewer GPUs for E15 than the cluster really has | Run `discover`, look at Features |
| 14 | Smoke coverage | The 2048+ bin is empty; vLLM stages skipped | The parts most likely to differ on the cluster are untested | First cluster run: watch the first E15 fold's `pairs_per_bin` and the first vLLM stage closely |

None of these is visible in the dry run because the fakes don't simulate a flaky `squeue`, a
restarted watcher, or a stage too big for every tier. Bugs 1–3 are worth fixing before the
first real multi-day run.
