#!/usr/bin/env bash
set -u

project="$HOME/steam-review-work"
output="$project/full_english"

printf 'Queue\n'
squeue -u "$(id -un)"

printf '\nDataset status\n'
if [[ -f "$output/_SUCCESS.json" ]]; then
    printf 'READY: the full dataset completed successfully.\n'
    cat "$output/_SUCCESS.json"
else
    printf 'The full dataset is not marked complete yet.\n'
fi

if [[ -f "$output/progress.json" ]]; then
    printf '\nSaved progress\n'
    cat "$output/progress.json"
fi

latest_log=""
for logfile in "$project"/logs/steam-*.out; do
    if [[ -f "$logfile" && ( -z "$latest_log" || "$logfile" -nt "$latest_log" ) ]]; then
        latest_log="$logfile"
    fi
done
if [[ -n "$latest_log" ]]; then
    printf '\nLatest log: %s\n' "$latest_log"
    tail -n 40 "$latest_log"
else
    printf '\nNo job log has appeared yet. The job may still be queued.\n'
fi
