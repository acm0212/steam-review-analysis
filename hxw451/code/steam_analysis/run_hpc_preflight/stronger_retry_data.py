"""Stage only the records that failed the completed Qwen3-4B validation pass."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import random

from transfer_local_validation import (
    CHECKPOINT_ROWS, assigned_ids, atomic_json, checksum, read_records, write_shard,
)


BLOCK_ROWS = 2048
TRIAL_ROWS = 96


def rejected(source_rows, result):
    output = read_records(result)
    if len(source_rows) != len(output):
        raise ValueError(f"Result count differs from its input: {result}")
    failures = []
    for source, row in zip(source_rows, output):
        if row["review_id"] != f"csv-{source[0]}" or row["status"] not in ("ok", "error"):
            raise ValueError(f"Result status or ID differs from its input: {result}")
        if row["status"] == "error":
            failures.append(source)
    stats = json.loads(result.with_name(result.name.replace(".jsonl.gz", ".stats.json")).read_text())
    if (stats["rows"], stats["error"], stats["ok"]) != (len(output), len(failures), len(output)-len(failures)):
        raise ValueError(f"Unexpected result counts: {result}")
    return failures, len(output)


def write_input(path, rows):
    temp = path.with_suffix(".part")
    write_shard(temp, rows)
    os.replace(temp, path)


def local_seed(local, out):
    from filelock import FileLock

    progress = json.loads((local / "progress.json").read_text())
    if not (local / "results" / "STOP").is_file() or progress.get("remaining_on_local") != 0:
        raise RuntimeError("The previous local handoff must be complete first.")
    rejected_rows = []
    processed = 0
    with FileLock(str(local / "results" / "worker.lock"), timeout=10):
        for source in sorted((local / "inputs").glob("retry-*.jsonl.gz")):
            rows = read_records(source)
            result = local / "results" / source.name
            if result.is_file():
                failures, count = rejected(rows, result)
                rejected_rows.extend(failures)
                processed += count
                continue
            parts = local / "results" / "partials" / source.name.removesuffix(".jsonl.gz")
            for start in range(0, len(rows), CHECKPOINT_ROWS):
                output = parts / f"part-{start:05d}.jsonl.gz"
                if output.is_file():
                    failures, count = rejected(rows[start:start + CHECKPOINT_ROWS], output)
                    rejected_rows.extend(failures)
                    processed += count
        ids = {row[0] for row in rejected_rows}
        if (processed != progress["rows"] or len(ids) != len(rejected_rows) or len(ids) != progress["error"]
                or not ids <= assigned_ids(local / "local-retained.ids.gz")):
            raise ValueError("Local rejects do not match the completed handoff snapshot.")
        write_input(out, rejected_rows)
    print(json.dumps({"rows": len(ids), "sha256": checksum(out)}, indent=2), flush=True)


def check_previous(old):
    previously = json.loads((old / "inputs.complete").read_text())
    finished = json.loads((old / "retry.complete").read_text())
    inputs = {p.name: p for p in (old / "inputs").glob("block-*.jsonl.gz")}
    results = {p.name: p for p in (old / "results").glob("block-*.jsonl.gz")}
    if (set(inputs) != set(results) or len(results) != previously["blocks"] or len(results) != finished["done_blocks"]
            or previously["unique"] != finished["rows"] or finished["ok"] + finished["error"] != finished["rows"]):
        raise RuntimeError("The previous retry queue has not fully committed.")
    return finished, [(inputs[name], results[name]) for name in sorted(inputs)]


def rejected_block(pair):
    source, output = pair
    return rejected(read_records(source), output)


def stage(old, work):
    ready = work / "inputs.complete"
    if ready.exists():
        return
    finished, pairs = check_previous(old)
    handoff = json.loads((old / "local-handoff.complete").read_text())
    local = read_records(work / "local-failed-inputs.jsonl.gz")
    if len(local) != handoff["local_failed"]:
        raise ValueError("Local rejected inputs do not match the handoff receipt.")

    seen = set()
    sample = []
    rng = random.Random(438)
    shard = []
    blocks = 0
    scanned = 0

    def publish():
        nonlocal blocks
        write_input(work / "inputs" / f"block-{blocks:06d}.jsonl.gz", shard)
        blocks += 1
        shard.clear()

    def retain(rows):
        for row in rows:
            if row[0] in seen:
                raise ValueError(f"Duplicate review in the stronger-model queue: {row[0]}")
            seen.add(row[0])
            if len(sample) < TRIAL_ROWS:
                sample.append(row)
            else:
                position = rng.randrange(len(seen))
                if position < TRIAL_ROWS:
                    sample[position] = row
            shard.append(row)
            if len(shard) == BLOCK_ROWS:
                publish()

    retain(local)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, (failures, count) in enumerate(pool.map(rejected_block, pairs, chunksize=4), 1):
            scanned += count
            retain(failures)
            if i % 200 == 0:
                print(f"Read {i}/{len(pairs)} previous result blocks; staged {len(seen)} rejects.", flush=True)
    if shard:
        publish()
    if (scanned != finished["rows"] or len(seen) != finished["error"] + len(local)
            or len(list((work / "inputs").glob("block-*.jsonl.gz"))) != blocks):
        raise ValueError("The stronger-model queue does not match the previous rejection counts.")
    if sample:
        write_input(work / "trial-input.jsonl.gz", sample)
    manifest = {"unique": len(seen), "blocks": blocks, "markov_rejects": finished["error"],
                "local_rejects": len(local), "trial_rows": len(sample)}
    atomic_json(ready, manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export-local", "stage"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    (local_seed if args.mode == "export-local" else stage)(args.source, args.destination)
