#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$1
exec 9>"$work/submit.lock"
flock -n 9
for node in class25t class21t class22t; do
    tag=gpul40s
    if [[ "$node" == class25t ]]; then tag=gpu4090; fi
    job_file="$work/gpu-$node.job"
    if [[ -s "$job_file" ]]; then
        printf '%s existing job %s\n' "$node" "$(cat "$job_file")"
        continue
    fi
    id=$(sbatch --parsable --account=csds438 --partition=markov_gpu --nodelist="$node" \
        --constraint="$tag" --nodes=1 --ntasks=4 --cpus-per-task=6 --mem=84G --gres=gpu:4 \
        --time=2-00:00:00 --job-name="steam-$tag" --output="$work/logs/allocation-%j.log" \
        "$work/production_gpu.slurm" "$work")
    printf '%s\n' "$id" > "$job_file"
    printf '%s %s\n' "$node" "$id"
done
