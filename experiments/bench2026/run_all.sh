#!/bin/bash
# The whole benchmark, unattended. Safe to run again after any interruption: finished runs are skipped.
# Writes experiments/results_bench2026/DONE.txt before Lending Club and again at the very end.
#
# WORKERS: parallel runs; by default one per 2.7 GB of memory (the most seen in a trial) after 2 GB for the
#          system, at most one per core less one. Lending Club always runs with 2.
# SEEDS:   a subset of seeds, e.g. SEEDS="0 1 2 3", to split the runs across machines. Such a shard skips the
#          report and the timing: merge the raw/ folders, then run report and timing on one idle machine.
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=experiments/results_bench2026
PY=.venv/bin/python
SEEDS="${SEEDS:-}"
mkdir -p "$OUT" tmp

if [ -z "${WORKERS:-}" ]; then
    WORKERS=$("$PY" -c '
import os
try:
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
except (ValueError, OSError):
    memory = 16 * 2**30
print(max(1, min((os.cpu_count() or 2) - 1, int((memory / 2**30 - 2) / 2.7))))')
fi

if [ -n "$(git status --porcelain gpe baselines experiments/bench2026)" ]; then
    echo "Stop: the code has uncommitted changes, so the results could not be traced to a commit:"
    git status --short gpe baselines experiments/bench2026
    exit 1
fi

# Keeps a Mac awake for as long as this script lives
if command -v caffeinate >/dev/null; then
    caffeinate -dimsu -w $$ &
fi

seed_args=()
if [ -n "$SEEDS" ]; then
    seed_args=(--seeds $SEEDS)
fi

started=$(date +%s)
log() { grep --line-buffered -v "no variables in this model" | tee -a "$OUT/run_all.log"; }

# A run that loses a worker (out of memory) exits with an error; finished runs are kept, so try again
run() {
    for attempt in 1 2 3; do
        "$PY" -m experiments.bench2026.run "$@" ${seed_args[@]+"${seed_args[@]}"} && return 0
        echo "=== attempt $attempt ended with an error, $(date)"
    done
    return 1
}

summary() {
    {
        echo "stage: $1"
        echo "written: $(date)"
        echo "hours so far: $(( ($(date +%s) - started) / 3600 ))"
        echo "commit: $(git rev-parse HEAD)"
        echo "seeds: ${SEEDS:-all}"
        echo "runs finished: $(ls "$OUT"/raw/*.csv.gz 2>/dev/null | wc -l | tr -d ' ') of 660 for all seeds"
        echo "runs failed: $(ls "$OUT"/errors/* 2>/dev/null | wc -l | tr -d ' ') (see errors/)"
        echo "tables: $(ls "$OUT"/tables 2>/dev/null | wc -l | tr -d ' ')"
        echo "timing: $([ -f "$OUT/timing_summary.csv" ] && echo done || echo 'not done, run python -m experiments.bench2026.timing on an idle machine')"
    } | tee "$OUT/DONE.txt"
}

rm -f "$OUT/DONE.txt"
{
    echo "=== start $(date) at $(git rev-parse --short HEAD), $WORKERS workers, seeds ${SEEDS:-all}"
    run --workers "$WORKERS"
    echo "=== case studies $(date)"
    run --workers "$WORKERS" --datasets credit-risk credit-card-fraud --models DT-6 DT-12
    if [ -z "$SEEDS" ]; then
        echo "=== report $(date)"
        "$PY" -m experiments.bench2026.report

        echo "=== waiting for the machine to go quiet before timing, $(date)"
        waited=0
        while [ "$("$PY" -c 'import os; print(int(os.getloadavg()[0] < 2))')" != 1 ] && [ $waited -lt 21600 ]; do
            sleep 300
            waited=$((waited + 300))
        done
        "$PY" -m experiments.bench2026.timing && timing=done || timing="NOT DONE: machine was busy"
        echo "=== timing: $timing"
    fi
} 2>&1 | log
summary "everything except Lending Club is done; Lending Club is running and may be stopped with Ctrl+C"

# Last on purpose: its time was not measured, and each process needs several GB of memory
{
    echo "=== Lending Club, 2 workers, $(date)"
    run --workers 2 --datasets lending-club --models DT-6 DT-12
    if [ -z "$SEEDS" ]; then
        "$PY" -m experiments.bench2026.report
    fi
} 2>&1 | log
summary "finished, with Lending Club"
