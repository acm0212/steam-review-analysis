#!/usr/bin/env bash
#SBATCH --job-name=steam-merge
#SBATCH --account=csds438
#SBATCH --partition=markov_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=logs/steam-%j.out
#SBATCH --error=logs/steam-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf 'Submit this file with sbatch. Do not run it on the login node.\n' >&2
    exit 1
fi

project="$HOME/steam-review-work"
package="${STEAM_PACKAGE:?Submit from the code directory with bash submit.sh}"
venv="$project/.steam_full_venv"
cache="$project/.steam_download_cache"
output="$project/full_english"
extra=()
if [[ "${STEAM_SMOKE:-0}" == 1 ]]; then
    output="$project/smoke_full"
    extra=(--limit 1)
fi

exec 9>"$project/.steam_full.lock"
if ! flock -n 9; then
    printf 'Another Steam setup or merge job is running. Wait for it to finish.\n' >&2
    exit 1
fi

if [[ -f "$venv/.module_name" ]]; then
    selected_module=$(cat "$venv/.module_name")
    if [[ "$selected_module" != system ]]; then
        module load "$selected_module"
    fi
else
    selected_module=system
    if type module >/dev/null 2>&1; then
        for candidate in Python/3.11.5-GCCcore-13.2.0 Python/3.12.3-GCCcore-13.3.0; do
            if module load "$candidate" >/dev/null 2>&1; then
                selected_module="$candidate"
                break
            fi
        done
    fi
    python3 -c 'import sys; assert (3, 9) <= sys.version_info[:2] <= (3, 12), "Load a Python 3.9-3.12 module first."'
    python3 -m venv "$venv"
    chmod 700 "$venv"
    printf '%s\n' "$selected_module" > "$venv/.module_name"
fi

python="$venv/bin/python"
if ! "$python" -c 'import numpy, pandas, pyarrow; assert (numpy.__version__, pandas.__version__, pyarrow.__version__) == ("1.26.4", "2.2.3", "20.0.0")' >/dev/null 2>&1; then
    "$python" -m pip install --only-binary=:all: -r "$package/requirements.txt"
fi

mkdir -p "$cache" "$output"
chmod 700 "$cache"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export ARROW_NUM_THREADS=2

printf 'Job: %s\nPython module: %s\nOutput: %s\n' "$SLURM_JOB_ID" "$selected_module" "$output"
"$python" "$package/merge_full.py" --output "$output" --cache "$cache" "${extra[@]}"
printf 'Job finished successfully.\n'
