#!/bin/bash
# Watch and grab: run a list of GPU stages one after another without waiting in the Slurm queue.
#
# For each stage, in order:
#   1. Skip it if its done-file exists.
#   2. Walk the GPU tiers from most to least powerful, keeping only tiers with at least the stage's minimum
#      GPU memory. A tier is tried when one of its nodes really has a free GPU (total minus used, from sinfo)
#      and `sbatch --test-only` says the job would start now.
#   3. Submit there and give it GRACE_SEC to start. If it is still pending (someone took the GPU first),
#      cancel it and keep looking. A job that is not running is never left in the queue.
#   4. Wait for the job to end, then:
#        - completed with the done-file          -> next stage
#        - timed out, preempted, node failure     -> resubmit (every stage resumes where it stopped);
#          if the attempt made no progress at all, only faster tiers are tried from then on
#        - CUDA out of memory in the job log      -> only tiers with more GPU memory are tried from then on
#        - any other failure                      -> stop, so a bug does not burn GPU hours
# The requested time is capped at each partition's limit, since the stages resume.
#
# Usage (on a login node, inside tmux or screen, or with nohup):
#   export JEVAL_ACCOUNT=... and every JEVAL_* variable the stages need, then
#   bash experiments/hpc/grab.sh discover            # what GPUs, partitions and limits this cluster has
#   bash experiments/hpc/grab.sh run STAGES_FILE     # e.g. experiments/hpc/stages_e15_e16.sh
set -uo pipefail  # not -e: a transient Slurm error must not kill a watcher that runs for days

POLL_SEC="${POLL_SEC:-60}"            # how often to look for a free GPU
GRACE_SEC="${GRACE_SEC:-90}"          # how long a submitted job may stay pending before it is cancelled
START_SLACK_SEC="${START_SLACK_SEC:-120}"  # --test-only start time must be within this of now
WAIT_SEC="${WAIT_SEC:-300}"           # how often to check a running job
MAX_ATTEMPTS="${MAX_ATTEMPTS:-6}"     # resubmissions per stage before giving up
LOG_DIR="${LOG_DIR:-$PWD/grab-logs}"
mkdir -p "$LOG_DIR"
LOG="$LOG_DIR/grab.log"

# label|partition|gres type pattern in sinfo|--gres request|GPU memory (GB)|extra sbatch arguments
# Most powerful first. Check names, memory and partitions against `grab.sh discover`, and override TIERS in
# the stages file if they differ. An A100 is listed at 40 GB because sinfo does not tell 40 GB and 80 GB
# A100s apart; add an 80 GB tier with the right --constraint if the cluster has them.
TIERS=(
    "h200|gpu|h200|gpu:h200:1|141|"
    "h100|gpu|h100|gpu:h100:1|80|"
    "a100|gpu|a100|gpu:a100:1|40|"
    "l40s|gpu|l40s|gpu:l40s:1|48|"
    "a6000|gpu|a6000|gpu:a6000:1|48|"
    "v100|gpu|v100|gpu:v100-sxm2:1|32|"
)

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# free GPUs of a type on idle or mixed nodes of a partition: total minus used, summed over nodes
free_gpus() {
    local part="$1" pattern="$2"
    timeout 20 sinfo -h -N -p "$part" -O "NodeList:60,StateCompact:20,Gres:200,GresUsed:200" 2>/dev/null | awk -v pat="$pattern" '
        function count(s,   n, parts, i, m) {
            n = 0; split(tolower(s), parts, ",")
            for (i in parts) if (match(parts[i], "gpu:" pat "[^:,]*:[0-9]+")) {
                m = substr(parts[i], RSTART, RLENGTH); sub(/.*:/, "", m); n += m }
            return n }
        $2 ~ /^(idle|mix|mixed)$/ { f = count($3) - count($4); if (f > 0) total += f }
        END { print total + 0 }'
}

to_minutes() {  # Slurm time (D-HH:MM:SS, HH:MM:SS, MM:SS, MM, infinite) -> minutes
    local t="$1" d=0 h=0 m=0 s=0
    [[ "$t" == infinite || "$t" == UNLIMITED || -z "$t" ]] && { echo 100000; return; }
    local has_day=0
    [[ "$t" == *-* ]] && { has_day=1; d="${t%%-*}"; t="${t#*-}"; }
    local a b c; IFS=: read -r a b c <<< "$t"
    if [ -n "${c:-}" ]; then h=$a; m=$b; s=$c
    elif [ -n "${b:-}" ]; then
        if [ "$has_day" = 1 ]; then h=$a; m=$b; else m=$a; s=$b; fi   # D-HH:MM vs MM:SS
    elif [ "$has_day" = 1 ]; then h=$a                                 # D-HH
    else m=$a; fi
    echo $(( 10#$d * 1440 + 10#$h * 60 + 10#$m + (10#$s > 0 ? 1 : 0) ))
}

job_minutes() {  # the stage script's own --time, capped at the partition's limit
    local script="$1" part="$2" want limit
    want=$(grep -m1 -oE '^#SBATCH[[:space:]]+(--time=|-t[[:space:]]*)[^[:space:]]+' "$script" | sed -E 's/.*(--time=|-t[[:space:]]*)//')
    want=$(to_minutes "${want:-08:00:00}")
    limit=$(to_minutes "$(timeout 20 sinfo -h -p "$part" -o '%l' 2>/dev/null | head -1)")
    echo $(( want < limit ? want : limit ))
}

starts_now() {  # does the scheduler say this exact request would start within START_SLACK_SEC?
    local out when
    out=$(timeout 30 sbatch --test-only "$@" 2>&1)
    when=$(grep -oE 'to start at [0-9T:-]+' <<< "$out" | awk '{print $4}')
    if [ -z "$when" ]; then
        log "  --test-only gave no start time: $(tr '\n' ' ' <<< "$out" | cut -c1-200)"
        return 1
    fi
    [ $(( $(date -d "$when" +%s) - $(date +%s) )) -le "$START_SLACK_SEC" ]
}

progress_signature() {  # changes whenever a stage writes anything under its output directory
    find "$1" -type f -printf '%s %T@ %p\n' 2>/dev/null | sort | md5sum | cut -c1-32
}

# Wait until the job is RUNNING; cancel it if it is still pending after GRACE_SEC. 0 = running (or already ended).
claim() {
    local jid="$1" waited=0 state
    while [ "$waited" -lt "$GRACE_SEC" ]; do
        if state=$(squeue -h -j "$jid" -o %T 2>/dev/null); then
            case "$state" in
                RUNNING|CONFIGURING|COMPLETING|"") return 0 ;;  # has its node, or already ended
            esac
        fi  # a failed squeue call says nothing; ask again
        sleep 10; waited=$((waited + 10))
    done
    scancel "$jid" 2>/dev/null
    return 1
}

final_state() {
    local jid="$1" state="" i
    local out
    while true; do
        if out=$(squeue -h -j "$jid" -o %T 2>/dev/null) && [ -z "$out" ]; then break; fi
        sleep "$WAIT_SEC"  # still queued or running, or squeue failed (ask again later)
    done
    for i in 1 2 3 4 5 6; do  # sacct can lag behind squeue
        state=$(sacct -n -X -j "$jid" -o State%30 2>/dev/null | head -1 | awk '{print $1}')
        [ -n "$state" ] && break
        sleep 20
    done
    echo "${state:-UNKNOWN}"
}

discover() {
    echo "== partitions: name | time limit | GRES | nodes | state"
    sinfo -h -o "%P|%l|%G|%D|%t" | grep -i gpu | sort -u
    echo
    echo "== GPU nodes: partition node state | GRES | GRES used | features"
    sinfo -h -N -O "Partition:20,NodeList:20,StateCompact:12,Gres:60,GresUsed:60,Features:80" | grep -i gpu
    echo
    echo "== free GPUs now, per configured tier"
    for tier in "${TIERS[@]}"; do
        IFS='|' read -r label part pattern gres mem extra <<< "$tier"
        printf '%-8s partition=%-12s %sGB  free=%s\n' "$label" "$part" "$mem" "$(free_gpus "$part" "$pattern")"
    done
}

eligible_tiers() {  # how many tiers a stage may still use
    local min_mem="$1" min_rank="$2" n=0 rank label part pattern gres mem extra
    for rank in "${!TIERS[@]}"; do
        [ "$rank" -lt "$min_rank" ] || break
        IFS='|' read -r label part pattern gres mem extra <<< "${TIERS[$rank]}"
        [ "$mem" -ge "$min_mem" ] && n=$((n + 1))
    done
    echo "$n"
}

run_stage() {  # name|sbatch script|minimum GPU GB|done-file|exports (KEY=VAL,KEY=VAL)|progress dir (optional)
    local name script min_mem done_file exports progress_dir
    IFS='|' read -r name script min_mem done_file exports progress_dir <<< "$1"
    local out_dir; out_dir="${progress_dir:-$(dirname "$done_file")}"
    [ -e "$done_file" ] && { log "[$name] already done ($done_file)"; return 0; }
    [ -f "$script" ] || { log "[$name] no such script: $script"; return 1; }
    local attempts=0 min_rank=${#TIERS[@]} jid tier_label tier_mem tier_rank
    log "[$name] needs >= ${min_mem} GB GPU memory; done when $done_file exists"
    while true; do
        jid=""
        if [ "$(eligible_tiers "$min_mem" "$min_rank")" -eq 0 ]; then
            log "[$name] no configured tier has >= ${min_mem} GB (and is faster than the last no-progress tier); stopping"
            return 1
        fi
        # never run a stage twice: adopt a job of ours with this stage's name (e.g. after a watcher restart)
        local existing
        existing=$(squeue -h -u "$USER" -n "$name" -o '%i %T' 2>/dev/null | head -1)
        if [ -n "$existing" ]; then
            jid=${existing%% *}
            log "[$name] job $jid already in the queue (${existing#* }); waiting for it instead of submitting"
            if ! claim "$jid"; then log "[$name] job $jid was pending; cancelled it, looking for a GPU"; jid=""; fi
            tier_label=unknown; tier_mem=$((min_mem - 1)); tier_rank=$min_rank  # if its GPU type is unknown
            local req; req=$(squeue -h -j "${jid:-0}" -o %b 2>/dev/null | tr 'A-Z' 'a-z')
            for rank in "${!TIERS[@]}"; do
                IFS='|' read -r label part pattern gres mem extra <<< "${TIERS[$rank]}"
                if [ -n "$req" ] && [[ "$req" == *"gpu:$pattern"* ]]; then
                    tier_label=$label; tier_mem=$mem; tier_rank=$rank; break
                fi
            done
        fi
        for rank in "${!TIERS[@]}"; do
            [ -z "$jid" ] || break                # adopted a running job
            [ "$rank" -lt "$min_rank" ] || break  # after a no-progress timeout, only faster tiers
            IFS='|' read -r label part pattern gres mem extra <<< "${TIERS[$rank]}"
            [ "$mem" -ge "$min_mem" ] || continue
            free=$(free_gpus "$part" "$pattern")
            [ "$free" -gt 0 ] || continue
            minutes=$(job_minutes "$script" "$part")
            env_extra=""
            declare -F tier_env > /dev/null && env_extra=$(tier_env "$name" "$mem")
            args=(--account="$JEVAL_ACCOUNT" --partition="$part" --gres="$gres" --time="$minutes"
                  --output="$LOG_DIR/${name}-%j.log" --job-name="$name")
            [ -n "$extra" ] && read -ra extra_args <<< "$extra" && args+=("${extra_args[@]}")
            log "[$name] $label: $free free on $part; asking the scheduler"
            starts_now "${args[@]}" "$script" || { log "[$name] $label would not start now"; continue; }
            jid=$(sbatch --parsable "${args[@]}" --export="ALL${exports:+,$exports}${env_extra:+,$env_extra}" "$script" 2>>"$LOG" | cut -d';' -f1)
            [ -n "$jid" ] || { log "[$name] submission to $label failed"; continue; }
            if claim "$jid"; then
                tier_label=$label; tier_mem=$mem; tier_rank=$rank
                log "[$name] job $jid running on $label (${minutes} min limit${env_extra:+, $env_extra})"
                break
            fi
            log "[$name] job $jid stayed pending on $label; cancelled, looking again"
            jid=""
        done
        if [ -z "$jid" ]; then sleep "$POLL_SEC"; continue; fi

        before=$(progress_signature "$out_dir")
        state=$(final_state "$jid")
        joblog="$LOG_DIR/${name}-${jid}.log"
        log "[$name] job $jid ended: $state"
        if [ -e "$done_file" ]; then log "[$name] done"; return 0; fi
        attempts=$((attempts + 1))
        [ "$attempts" -le "$MAX_ATTEMPTS" ] || { log "[$name] giving up after $MAX_ATTEMPTS attempts"; return 1; }
        if grep -qiE 'CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED' "$joblog" 2>/dev/null; then
            min_mem=$((tier_mem + 1))
            log "[$name] GPU out of memory on $tier_label (${tier_mem} GB); now only tiers above ${tier_mem} GB"
            continue
        fi
        case "$state" in
            TIMEOUT|PREEMPTED|NODE_FAIL|BOOT_FAIL|REQUEUED|DEADLINE|COMPLETED)
                if [ "$(progress_signature "$out_dir")" = "$before" ]; then
                    min_rank=$tier_rank
                    log "[$name] no progress on $tier_label; only faster tiers from now on"
                    [ "$min_rank" -gt 0 ] || { log "[$name] no progress even on the fastest tier; stopping"; return 1; }
                else
                    log "[$name] progress made; resubmitting to continue (attempt $attempts)"
                fi ;;
            *)
                log "[$name] $state: not retrying automatically, see $joblog"
                return 1 ;;
        esac
    done
}

case "${1:-}" in
    discover)
        [ -n "${2:-}" ] && source "$2"
        discover ;;
    run)
        : "${JEVAL_ACCOUNT:?Set JEVAL_ACCOUNT}"
        [ -f "${2:-}" ] || { echo "usage: $0 run STAGES_FILE" >&2; exit 2; }
        source "$2"  # sets STAGES, and may override TIERS or define tier_env NAME MEM
        log "watcher started: ${#STAGES[@]} stages, ${#TIERS[@]} tiers, polling every ${POLL_SEC}s"
        for stage in "${STAGES[@]}"; do
            run_stage "$stage" || { log "stopped at stage: ${stage%%|*}"; exit 1; }
        done
        log "all stages done" ;;
    *)
        echo "usage: $0 discover [STAGES_FILE] | $0 run STAGES_FILE" >&2
        exit 2 ;;
esac
