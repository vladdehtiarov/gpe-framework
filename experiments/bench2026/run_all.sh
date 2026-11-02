#!/bin/bash
# The whole benchmark, unattended. Safe to run again after any interruption: finished runs are skipped.
# Ends with experiments/results_bench2026/DONE.txt; the log is run_all.log next to it.
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=experiments/results_bench2026
PY=.venv/bin/python
WORKERS="${WORKERS:-12}"
mkdir -p "$OUT" tmp

if [ -n "$(git status --porcelain gpe baselines experiments/bench2026)" ]; then
    echo "Stop: the code has uncommitted changes, so the results could not be traced to a commit:"
    git status --short gpe baselines experiments/bench2026
    exit 1
fi

# Keeps the Mac awake for as long as this script lives
caffeinate -dimsu -w $$ &

rm -f "$OUT/DONE.txt"
started=$(date +%s)
{
    echo "=== start $(date) at $(git rev-parse --short HEAD), $WORKERS workers"
    "$PY" -m experiments.bench2026.run --workers "$WORKERS"
    echo "=== case studies $(date)"
    "$PY" -m experiments.bench2026.run --workers "$WORKERS" \
        --datasets credit-risk credit-card-fraud --models DT-6 DT-12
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
} 2>&1 | grep --line-buffered -v "no variables in this model" | tee -a "$OUT/run_all.log"

{
    echo "finished: $(date)"
    echo "hours: $(( ($(date +%s) - started) / 3600 ))"
    echo "commit: $(git rev-parse HEAD)"
    echo "runs finished: $(ls "$OUT"/raw/*.csv.gz 2>/dev/null | wc -l | tr -d ' ') of 640"
    echo "runs failed: $(ls "$OUT"/errors/* 2>/dev/null | wc -l | tr -d ' ') (see errors/)"
    echo "tables: $(ls "$OUT"/tables 2>/dev/null | wc -l | tr -d ' ')"
    echo "timing: $([ -f "$OUT/timing_summary.csv" ] && echo done || echo 'not done, run python -m experiments.bench2026.timing on an idle machine')"
} | tee "$OUT/DONE.txt"
