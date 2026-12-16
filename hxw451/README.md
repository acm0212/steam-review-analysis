# RQ4. What do Steam reviewers praise and criticize?

Haotian Wu (hxw451), CSDS 438

**Gameplay drew the most praise and the most criticism in all nine genres compared in the report.** Of the 37,820,420 reviews analyzed, 26.3% praised gameplay and 13.9% criticized it. Reviews criticized performance or stability more than four times as often as they praised it (8.5% vs. 2.0%).

| Genre | Reviews | Gameplay praise | Story or character praise | Community or moderation criticism |
| --- | ---: | ---: | ---: | ---: |
| Action | 22,818,991 | 26.6% | 11.2% | 6.1% |
| Adventure | 14,302,091 | 26.6% | 18.0% | 5.0% |
| Massively Multiplayer | 3,411,316 | 22.2% | 5.4% | 10.0% |
| Strategy | 6,576,545 | 32.0% | 11.1% | 4.1% |

Adventure and Action had nearly equal numbers of reviews praising the story or characters (2,568,864 and 2,565,447). Since Adventure had fewer reviews, its rate was 6.7 percentage points higher before rounding. The share praising gameplay rounded to 26.6% for both genres.

[All 33 genre tags](results/genre_aspects.csv) | [Overall results](results/overall_aspects.csv) | [Summary](results/summary.json)

## How to read the percentages

Each review counts at most once per feature and sentiment. For example, a [Rogue Reaper reviewer](results/example_structured_review.json) recommended the game, praised the gameplay and criticized performance. Both opinions count. The rankings of the 12 features exclude general recommendations and the catch-all `other` category.

In the CSV files, `share = review_count / denominator`. The denominator includes all reviews with valid output in that group, even those with no recorded opinion. A review counts under each of its game's tags, so genre totals overlap. Popular games carry more weight.

## Reproduce the results

From `hxw451/`, run the following command with Python 3.10 or later. It requires only the standard library.

```bash
python code/export_snapshot.py
```

This regenerates the summary, the two feature tables, [GPU hours](results/gpu_timing.csv) and [coverage by model stage](results/annotation_stages.csv) from [saved counts and timings](evidence/). The example review and [throughput measurements](results/throughput_benchmark.csv) are separate observations.

## Coverage and computing cost

Of 51,544,612 English reviews, 39,474,916 had distinct, nonempty text. Qwen3 produced usable output for 95.8% of those texts. Inference took 82 hours and 18 minutes of elapsed time and about 943 accelerator-hours, counting each H100 MIG slice separately.

On one RTX PRO 6000, enabling CUDA graphs and increasing batch limits raised throughput from 1,870 to 2,756 reviews per minute on the same 6,144 reviews. Eight cards processed 49,152 reviews at a combined 21,243 reviews per minute. These measurements exclude model loading and warm-up.

## Run the annotation pipeline

The team joined [English Steam reviews](https://huggingface.co/datasets/adde023/steam-reviews) to [game metadata](https://huggingface.co/datasets/Z02Z/steam-games-dataset) by AppID and removed the author SteamID. [Data provenance](evidence/data_provenance.json) lists the dataset revisions and CSV checksum. Full inference requires the merged CSV and model weights. The review-level outputs are stored separately.

The [CSV reader](code/steam_analysis/source_csv.py) restores the review text before hashing. The partitioner keeps the first occurrence of each SHA-256 digest across games. The first byte assigns values 51–255 to [Markov](code/steam_analysis/run_hpc_preflight/) and 0–50 to the [rented GPUs](code/steam_analysis/run_rental_benchmark/). The rental upload requires Paramiko.

Slurm assigns one [vLLM worker](code/steam_analysis/run_rental_benchmark/production_worker.py) per GPU or MIG slice. The GPU jobs use vLLM 0.10.2 and Transformers 4.55.2 or later in the 4.x series. The [Windows worker](code/local/production.py) uses llama.cpp, `httpx` and `filelock`. Both use the same [feature definitions and quote checks](code/steam_analysis/labeling.py).

### Markov partition

Set `WORK` to a new absolute path on shared storage and `CSV` to the original compressed CSV. Check the Slurm account, partition, node names and GPU constraints before submitting. Run from `hxw451/` in a CPU allocation with enough memory for the hash table.

```bash
mkdir -p "$WORK"/{logs,locks,inputs,results,trials}
cp code/steam_analysis/{labeling,source_csv}.py "$WORK/"
cp code/steam_analysis/run_hpc_preflight/*.{py,slurm,sh} "$WORK/"
cp -r code/steam_analysis/run_hpc_preflight/mig_runtime "$WORK/"
cp code/steam_analysis/run_rental_benchmark/production_worker.py "$WORK/"
bash "$WORK/prep_production.slurm" "$WORK" "$CSV"
bash "$WORK/submit_production_gpus.sh" "$WORK"
```

Preparation checks the CSV fingerprint. Recompressing the same data can change the fingerprint, so verify the contents before updating it. Set `STEAM_RUNTIME` to reuse an existing runtime. Adjust the rental paths and retry job IDs for your cluster.

### Aggregate review-level output

With the original `block-*.jsonl.gz` files, use the following command to count labels by run.

```bash
python code/aggregate_blocks.py run_counts.json 4 /path/to/run/results
```

The parent folder name (`run` here) identifies each run. The table export uses [counts combined by model stage](evidence/stage_counts.json).
