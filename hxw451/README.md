# RQ4. What do Steam reviewers praise and criticize?

Haotian Wu (hxw451), CSDS 438

A [Rogue Reaper reviewer](results/example_structured_review.json) wrote “nice gameplay” and “a little bit of optimization problems” in the same sentence. The player recommended the game. I counted both the praise for gameplay and the complaint about performance.

## Reproduce the tables

Run this from `hxw451/` with Python 3.10 or later. The script uses only the standard library and runs on a CPU.

```bash
python code/export_snapshot.py
```

The script reads the counts and timings saved on December 6, 2026 in [evidence/](evidence/) and rewrites five files in [results/](results/).

| File | What to look for |
| --- | --- |
| [summary.json](results/summary.json) | Review counts before and after deduplication and labeling |
| [overall_aspects.csv](results/overall_aspects.csv) | Praise and criticism for each feature across all reviews with usable labels |
| [genre_aspects.csv](results/genre_aspects.csv) | The same counts and proportions for 33 Steam tags |
| [annotation_stages.csv](results/annotation_stages.csv) | Reviews recovered on each retry and time spent on each pass |
| [gpu_timing.csv](results/gpu_timing.csv) | Accelerator-hours by GPU model, counting each H100 MIG slice separately |

## Reading the results

Of 51,544,612 English reviews, 39,474,916 had distinct, nonempty text. Qwen3 returned usable results for 37,820,420 of them. The run took 82 hours and 18 minutes. The GPUs and MIG slices logged about 943 accelerator-hours in total.

Across the full sample, 26.3% of reviews praised gameplay and 13.9% criticized it. In the two feature tables, `share` is `review_count / denominator`. For example, 2,568,864 of the 14,302,091 Adventure reviews praised the story or characters (18.0%). For Action, the count was nearly identical, but the denominator was much larger. In that group, 2,565,447 of 22,818,991 reviews (11.2%) praised the story or characters.

A review counts once per feature and sentiment, even if the reviewer repeats a complaint. The denominator includes reviews where the model found no particular opinion. A game can have several tags, so adding the genre totals will double-count some reviews. Games with more reviews also carry more weight.

The example review and [throughput benchmark](results/throughput_benchmark.csv) come from the original runs. The export script leaves both files alone. On the same 6,144 reviews, enabling CUDA graphs and increasing the batch limits raised throughput on one RTX PRO 6000 from 1,870 to 2,756 reviews per minute. The eight-card run used 49,152 reviews. Both timings exclude model loading and warm-up.

## Running the annotation code

The team joined [English Steam reviews](https://huggingface.co/datasets/adde023/steam-reviews) to [game metadata](https://huggingface.co/datasets/Z02Z/steam-games-dataset) by AppID and dropped the author SteamID. [data_provenance.json](evidence/data_provenance.json) lists the dataset revisions and CSV checksum. The merged CSV, model weights and individual review outputs are stored separately.

[Source reading](code/steam_analysis/source_csv.py) and [label definitions](code/steam_analysis/labeling.py) are shared across workers. The partitioner hashes the review text with SHA-256 and keeps the first occurrence, even when the same text appears under another game. The first byte of the hash determines where the review goes.

- **51–255** goes to [Markov](code/steam_analysis/run_hpc_preflight/). Slurm starts one [vLLM worker](code/steam_analysis/run_rental_benchmark/production_worker.py) per GPU or MIG slice.
- **0–50** goes to the [rented GPUs](code/steam_analysis/run_rental_benchmark/) via `upload_production.py`, which uses Paramiko.

The GPU jobs used vLLM 0.10.2 and Transformers 4.55.2 or later in the 4.x series. The [local Windows worker](code/local/production.py) uses llama.cpp, `httpx` and `filelock`.

### First pass on Markov

Set `WORK` to a new absolute path on shared storage and `CSV` to the original compressed CSV. Run the commands below from `hxw451/` in a CPU allocation with enough memory for the hash table. Check the Slurm account, partition, node names and GPU constraints before submitting. The scripts import each other from the job directory.

```bash
mkdir -p "$WORK"/{logs,locks,inputs,results,trials}
cp code/steam_analysis/{labeling,source_csv}.py "$WORK/"
cp code/steam_analysis/run_hpc_preflight/*.{py,slurm,sh} "$WORK/"
cp -r code/steam_analysis/run_hpc_preflight/mig_runtime "$WORK/"
cp code/steam_analysis/run_rental_benchmark/production_worker.py "$WORK/"
bash "$WORK/prep_production.slurm" "$WORK" "$CSV"
bash "$WORK/submit_production_gpus.sh" "$WORK"
```

Preparation checks the original CSV fingerprint. If you regenerate the CSV, check the contents before updating the fingerprint because compression alone can change the file. Set `STEAM_RUNTIME` if you already have a prepared runtime. The rental launchers and retry monitors still refer to specific paths and job IDs from the December run. Update those before reusing them.

### Count labels from the original blocks

If you have the original `block-*.jsonl.gz` files, run the following command with the path to their directory.

```bash
python code/aggregate_blocks.py run_counts.json 4 /path/to/run/results
```

The output groups counts by the parent directory name (`run` here). The table export uses [stage_counts.json](evidence/stage_counts.json), which combines runs by annotation stage.
