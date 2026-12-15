
# Vocabulary and Writing Style Analysis



Which Steam game genres have the most "intelligent-sounding" (complex) reviews? Scores reviews on average word length, uncommon-word ratio, Flesch-Kincaid grade and MATTR, combined into one composite score; compared across genres. Processed in parallel with MPI (mpi4py + OpenMPI) on the Markov HPC cluster (CPU partition).



## Files

- `intel_metrics.py` - per-review metrics (25-word minimum, stop-word language filter)

- `score_mpi.py` - MPI pipeline: each rank scores its share of the 663 Parquet parts; summary tables are combined with gather/reduce

- `score.slurm` - Slurm batch script

- `analyze.py`, `length_check.py`, `compare_cutoffs.py` - genre comparison, length check, cutoff sensitivity

- `genre_plots.py`, `genre_index.py`, `combine_benchmarks.py`, `plot_scaling.py` - figures and scaling results

- `results/` - figures and printed run outputs (including the scaling results)




## Data

The merged review data (51,544,612 reviews) is the shared dataset prepared by the merge step on Markov (`/home/lsc91/csds438/steam_project/full_english`). Generate the part list with `ls <folder-with-parts>/*.parquet > partlist.txt`.



## Running instructions

Before running, edit `score.slurm` for your setup: the account and partition, and the `cd` and `source` paths. Then create `partlist.txt` as described above.



    module load Python/3.13.5-GCCcore-14.3.0 OpenMPI/5.0.8-GCC-14.3.0

    python3 -m venv hpdcvenv && source hpdcvenv/bin/activate

    pip install -r requirements.txt

    mkdir -p logs results

    NPARTS=0 TAG=full sbatch --ntasks=16 --time=02:00:00 score.slurm

    python3 analyze.py



`MIN_WORDS` and `MATTR_WINDOW` environment variables change the length cutoff (defaults 25 and 25).



## Main results

- 16.7M of 51.5M reviews scored

- Genre differences are small (about 0.1 SD from top to bottom); Strategy and RPG highest, Casual, Racing, Free To Play and Sports lowest.

- Ranking stable across 15/25/50-word cutoffs and at game level.

- Full run: 5 min 14 s on 16 MPI ranks; 10x speedup at 16 ranks on a 64-part test.



## Limitations

The score measures writing complexity, not intelligence; only reviews of 25+ words were scored; typos, slang and game names count as uncommon words.


## Plots and benchmarks
`analyze.py` writes `results/analysis/genre_review_level.csv`, which `genre_plots.py` and `genre_index.py` read. `combine_benchmarks.py` combines the `results/*/benchmark.csv` files into `results/benchmark_all.csv`, which `plot_scaling.py` reads. These intermediate tables are not stored in this repo; the printed results are in `results/*_output.txt`.
