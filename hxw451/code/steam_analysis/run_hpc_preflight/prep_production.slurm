#!/usr/bin/env bash
set -euo pipefail

work=$1
source=${2:?Provide the path to steam_reviews_merged_english.csv.gz}
module load Python/3.11.5-GCCcore-13.2.0
exec python -u "$work/prepare_production_partition.py" "$source" "$work"
