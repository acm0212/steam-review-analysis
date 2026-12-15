# RQ4 — Praise and criticism across Steam genres

Haotian Wu (hxw451)

This package covers my part of the CSDS 438 team project: review deduplication and partitioning, aspect-level sentiment extraction with Qwen3, GPU batch inference, and review-level comparison across Steam genres. Results are frozen at the December 6, 2026 presentation snapshot.

## Results

| Measure | Value |
| --- | ---: |
| English-language rows in the shared dataset | 51,544,612 |
| Distinct nonempty inputs after text deduplication | 39,474,916 |
| Structured reviews included in the snapshot | 37,820,420 |
| Elapsed time from first production job to snapshot | 82 h 18 min 16 s |
| Logged processing time | About 943 accelerator-hours |

Gameplay was praised in 26.3% of structured reviews and criticized in 13.9%. Story or character praise appeared in 18.0% of Adventure reviews and 11.2% of Action reviews, a 6.7-percentage-point gap calculated before rounding. Community or moderation criticism appeared in 10.0% of Massively Multiplayer reviews, 6.1% of Action reviews, and 4.1% of Strategy reviews.

- `results/summary.json` records counts, analysis scope, and timing.
- `results/overall_aspects.csv` contains the overall count and share for each aspect and sentiment pair.
- `results/genre_aspects.csv` contains the corresponding counts and shares by Steam genre tag. `share` is a fraction between 0 and 1. The denominator is all structured reviews in the row's population, including those with no explicit opinion. Reviews can contribute to multiple genres because tags overlap.
- `results/gpu_timing.csv` and `results/annotation_stages.csv` show processing hours by GPU model and Qwen3 stage. Each hour on one physical GPU or H100 MIG slice counts as one accelerator-hour.
- `results/throughput_benchmark.csv` contains the five 6,144-row batch configurations tested on RTX PRO 6000 cards. The baseline processed about 1,870 reviews/min and the selected graph-plus-wider-batch setup processed about 2,756 reviews/min, a 1.47× increase. The separately labeled eight-card run used a larger workload and reports observed aggregate throughput. Run time excludes model initialization and warm-up.
- `results/example_structured_review.json` contains the public Steam review example used in the presentation and its structured annotation.

These figures describe the analyzed English-language reviews. Review-weighted estimates give popular games more influence, genre tags are nonexclusive, and model-extracted labels can miss or misclassify opinions. The snapshot's record count measures eligible outputs for analysis.

## Reproduce the result tables

From the `hxw451/` directory, run this command using Python 3.10 or newer. It needs only the standard library.

```text
python code/export_snapshot.py
```

The command regenerates the five aggregate result files from the frozen counts and timing evidence in `evidence/`. The example and throughput benchmark preserve separate observations from the experiment.

## Production code

- `code/steam_analysis/labeling.py` defines the aspect vocabulary, JSON schema, review chunking, and evidence extraction. `source_csv.py` streams the compressed input.
- `code/steam_analysis/run_hpc_preflight/` contains the production partitioner, Slurm launch scripts, staged retry workers, and GPU benchmarks. The partitioner checks the input fingerprint. A SHA-256 digest of the restored review text assigns identical reviews to the same partition, and the first row with a matching digest is kept.
- `code/steam_analysis/run_rental_benchmark/` contains the complementary partition upload, the vLLM worker, and the benchmark configuration scripts. Workers claim independent shards and publish completed result blocks and timing records. Slurm binds one worker to one GPU or MIG slice.
- `code/local/production.py` contains the local llama.cpp worker. Its local server receives the same structured-output requests.
- `code/aggregate_blocks.py` summarizes original `block-*.jsonl.gz` output directories. Given the relevant production shards, use `python code/aggregate_blocks.py run_counts.json 4 /path/to/run/results`. This produces counts per run, keyed by the parent folder name. The snapshot export uses the already consolidated counts for each annotation stage in `evidence/stage_counts.json`.

The GPU runs used vLLM 0.10.2 with Transformers 4.55.2 or newer in the 4.x series. The local Windows runner uses llama.cpp and the Python packages `httpx` and `filelock`. The original Slurm scripts reference course scheduler accounts, nodes, and runtime modules. Running them elsewhere requires adapting those settings and supplying the input, model files, and a work directory. For the HPC worker, the shared job directory holds the worker, benchmark, schema, and helper scripts plus `inputs/`, `results/`, `locks/`, and `logs/` as applicable.

### Staging the Markov jobs

From `hxw451/`, set `WORK` to a new absolute path on shared storage and `CSV` to the original compressed CSV. The scripts expect the imports and launchers together in the job directory. Check the node names, GPU constraints, account and partitions against the current cluster before submitting. Use a CPU allocation with enough memory for the digest map.

```bash
mkdir -p "$WORK"/{logs,locks,inputs,results,trials}
cp code/steam_analysis/{labeling,source_csv}.py "$WORK/"
cp code/steam_analysis/run_hpc_preflight/*.{py,slurm,sh} "$WORK/"
cp -r code/steam_analysis/run_hpc_preflight/mig_runtime "$WORK/"
cp code/steam_analysis/run_rental_benchmark/production_worker.py "$WORK/"
bash "$WORK/prep_production.slurm" "$WORK" "$CSV"
# After preparation completes and the cluster settings have been checked
bash "$WORK/submit_production_gpus.sh" "$WORK"
```

This launches the first pass for the Markov partition only. The first byte of the text digest assigns values 51–255 to Markov and 0–50 to the separate rental upload (`upload_production.py`, which requires Paramiko). The original CSV fingerprint is checked before staging. A new merge may have different compressed bytes. Verify the content before changing the fingerprint. The rental launchers and retry monitors retain run-specific paths and job IDs. Adapt those before reuse. The Slurm wrapper accepts an optional `STEAM_RUNTIME` path to a prepared runtime in place of the original temporary node caches.

## Data provenance

The team joined English Steam reviews with game-level metadata by AppID. The merge removed the author SteamID before this analysis. Dataset revisions and the merged CSV checksum are recorded in `evidence/data_provenance.json`.

- Steam reviews — https://huggingface.co/datasets/adde023/steam-reviews
- Steam game metadata — https://huggingface.co/datasets/Z02Z/steam-games-dataset

This delivery contains aggregate tables and one presentation example. The large merged corpus, model weights, and per-review result shards are stored separately.
