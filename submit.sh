#!/usr/bin/env bash
set -euo pipefail

project="$HOME/steam-review-work"
package="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
mode="${1:-}"
case "$mode" in
    smoke|full|all) ;;
    *) printf 'Usage: bash submit.sh smoke | full | all\n' >&2; exit 1 ;;
esac

mkdir -p "$project/logs"
export STEAM_PACKAGE="$package"
cd "$project"

if [[ "$mode" == smoke || "$mode" == all ]]; then
    smoke_job=$(STEAM_SMOKE=1 sbatch --parsable --time=00:20:00 "$package/run_full.sbatch")
    smoke_job="${smoke_job%%;*}"
    printf 'Submitted smoke job %s\n' "$smoke_job"
    printf 'Smoke log: %s/logs/steam-%s.out\n' "$project" "$smoke_job"
fi

if [[ "$mode" == full || "$mode" == all ]]; then
    dependency=()
    if [[ "$mode" == all ]]; then
        dependency=(--dependency="afterok:$smoke_job" --kill-on-invalid-dep=yes)
    fi
    full_job=$(STEAM_SMOKE=0 sbatch --parsable --time=12:00:00 "${dependency[@]}" "$package/run_full.sbatch")
    full_job="${full_job%%;*}"
    printf 'Submitted full job %s\n' "$full_job"
    printf 'Full log: %s/logs/steam-%s.out\n' "$project" "$full_job"
    if [[ "$mode" == all ]]; then
        printf 'The full job starts only if the smoke job succeeds.\n'
    fi
fi

printf 'Check queue: squeue -u %s\n' "$(id -un)"
printf 'Check progress: bash %s/status.sh\n' "$package"
