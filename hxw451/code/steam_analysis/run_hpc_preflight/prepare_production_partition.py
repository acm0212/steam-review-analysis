"""Write Markov's unique-review input and duplicate map on shared course storage."""

import argparse
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path

from source_csv import csv_rows, parse_vote, restore, source_identity, split_genres


HPC_FIRST_BYTE = 51
TOTAL_ROWS = 51_544_612
BLOCK_ROWS = 6144
SOURCE = {
    "name": "steam_reviews_merged_english.csv.gz", "size_bytes": 8_341_538_289,
    "edge_sha256": "9f4f255a24b0d168dc703cc39e2f3d8bdd55f98f74458f2b6340d2b8ae7a200c",
}


def write_json(path, payload):
    temp = path.with_suffix(".part")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def write_block(path, rows):
    temp = path.with_suffix(".part")
    with temp.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1, mtime=0) as stream:
            for row in rows:
                stream.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        raw.flush()
        os.fsync(raw.fileno())
    os.replace(temp, path)


def stage(source, work):
    if source_identity(source) != SOURCE:
        raise RuntimeError("The Markov source differs from the one assigned to the rental machine.")
    inputs, aliases = (work / name for name in ("inputs", "aliases"))
    for path in (inputs, aliases):
        path.mkdir(exist_ok=True)
    write_json(work / "source.json", {
        "source_csv": SOURCE, "start_row": 1, "end_row": TOTAL_ROWS, "block_rows": BLOCK_ROWS,
        "input_format": 2, "hash": "sha256(UTF-8 restored review)", "hpc_first_byte_ge": HPC_FIRST_BYTE,
        "canonical_row": "first logical CSV row with this review digest",
        "aliases_format": ["row", "canonical_row"], "blank_owner": "rental",
    })
    seen = {}
    rows, links = [], []
    index = duplicates = blanks = row = 0

    def publish():
        name = f"block-{index:06d}.jsonl.gz"
        if not (inputs / name).is_file():
            write_block(aliases / name, links)
            write_block(inputs / name, rows)
        rows.clear()
        links.clear()

    for row, appid, game, genres, vote, raw in csv_rows(source):
        text = restore(raw)
        if not text.strip():
            blanks += 1
            continue
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        if digest[0] < HPC_FIRST_BYTE:
            continue
        canonical = seen.setdefault(digest, row)
        if canonical != row:
            links.append([row, canonical])
            continue
        rows.append([row, int(appid), restore(game), split_genres(genres), parse_vote(vote), text])
        if len(rows) == BLOCK_ROWS:
            duplicates += len(links)
            publish()
            index += 1
            if index == 1 or index % 100 == 0:
                print(f"Scanned {row:,}/{TOTAL_ROWS:,}; published {index:,} blocks; {len(seen):,} unique.", flush=True)
    if row != TOTAL_ROWS:
        raise RuntimeError(f"The source has {row} records, expected {TOTAL_ROWS}.")
    if rows or links:
        duplicates += len(links)
        publish()
        index += 1
    summary = {"blocks": index, "unique": len(seen), "duplicates": duplicates,
               "blanks_held_by_rental": blanks, "csv_rows_scanned": row}
    expected = {f"block-{number:06d}.jsonl.gz" for number in range(index)}
    for directory in (inputs, aliases):
        if {file.name for file in directory.glob("block-*.jsonl.gz")} != expected:
            raise RuntimeError(f"The inventory in {directory} differs from the completed scan.")
    write_json(work / "inputs.complete", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    with (args.work / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (args.work / "inputs.complete").is_file():
            stage(args.source, args.work)
