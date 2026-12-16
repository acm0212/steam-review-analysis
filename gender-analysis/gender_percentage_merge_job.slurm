#!/bin/bash
#SBATCH --job-name=steam_gender_merge
#SBATCH --account=csds438
#SBATCH --partition=markov_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=gender_merge_%j.out
#SBATCH --error=gender_merge_%j.err

set -euo pipefail

echo "============================================================"
echo "STEAM GENDER CLASSIFICATION MERGE"
echo "============================================================"

echo "Job ID: $SLURM_JOB_ID"
echo "Start time: $(date)"
echo ""

WORKING_DIR="/home/dhb57/csds438/full_english"

cd "$WORKING_DIR"

echo "Working directory:"
pwd
echo ""

echo "Python version:"
python3 --version
echo ""

echo "Checking input files..."

if [[ ! -f "steam_reviews_merged_english.csv.gz" ]]; then
    echo "ERROR: Steam input file not found."
    exit 1
fi

if [[ ! -f "games_list_with_unclassified_guesses.csv" ]]; then
    echo "ERROR: Game classification file not found."
    exit 1
fi

if [[ ! -f "gender_percentage_merge.py" ]]; then
    echo "ERROR: Python script not found."
    exit 1
fi

echo "All input files found."
echo ""

echo "Starting Python merge..."
echo ""

srun python3 -u gender_percentage_merge.py

echo ""
echo "============================================================"
echo "SLURM JOB COMPLETED SUCCESSFULLY"
echo "============================================================"

echo "End time: $(date)"
