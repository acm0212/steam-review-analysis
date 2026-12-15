"""Construct a Markov-only retry queue once the full first pass has committed."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import sys

from export_retry_ids import failed_rows
from source_csv import csv_rows, parse_vote, restore, source_identity, split_genres


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def read_ids(path):
    with gzip.open(path, "rt", encoding="ascii") as stream:
        yield from map(int, stream)


def committed(run):
    expected = {p.name for p in (run / "inputs").glob("block-*.jsonl.gz")}
    found = {p.name: p for p in (run / "results").glob("block-*.jsonl.gz")}
    if expected != set(found):
        raise RuntimeError(f"First-pass queue {run} has {len(expected - set(found)):,} uncommitted blocks.")
    return sorted(found.values())


def stage(work, primary, tail, source):
    if (work / "inputs.complete").is_file():
        print((work / "inputs.complete").read_text(), flush=True)
        return
    first_pass = committed(primary) + committed(tail)
    config = json.loads((primary / "source.json").read_text())
    if source_identity(source) != config["source_csv"]:
        raise RuntimeError("First-pass input and retry input differ.")
    selected = bytearray(config["end_row"] + 1)
    local = 0
    for row in read_ids(work / "local-retained.ids.gz"):
        if selected[row]:
            raise ValueError(f"Duplicate local retry ID {row}.")
        selected[row] = 2
        local += 1
    if local != json.loads((work / "local-retained.json").read_text())["rows"]:
        raise ValueError("Local retry assignment and index differ.")

    def classify(ids):
        selected_rows = excluded = 0
        for row in ids:
            if selected[row] == 1:
                raise ValueError(f"Duplicate first-pass failure ID {row}.")
            if selected[row] == 2:
                excluded += 1
            else:
                selected[row] = 1
                selected_rows += 1
        return selected_rows, excluded

    rental, rental_local = classify(read_ids(work / "rental-failed.ids.gz"))
    if rental + rental_local != 1450524:
        raise ValueError("Rental failure count differs from the verified download.")
    markov = markov_local = 0
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, ids in enumerate(pool.map(failed_rows, first_pass, chunksize=8), 1):
            n, excluded = classify(ids)
            markov += n
            markov_local += excluded
            if i % 500 == 0:
                print(f"Indexed {i:,}/{len(first_pass):,} Markov result blocks.", flush=True)
    if rental_local + markov_local != local - 86473:
        raise ValueError("Shared local retry IDs do not match the first-pass failure indices.")
    total = rental + markov
    plan = {"unique": total, "rental_rows": rental, "markov_rows": markov,
            "local_rows_excluded": local, "source_csv": config["source_csv"]}
    write_json(work / "retry-source.json", plan)
    print(json.dumps(plan), flush=True)

    block = []
    count = number = 0
    folder = work / "inputs"

    def publish():
        target = folder / f"block-{number:06d}.jsonl.gz"
        if not target.is_file():
            temp = target.with_suffix(".part")
            with gzip.open(temp, "wt", encoding="utf-8", compresslevel=1) as stream:
                for row in block:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            os.replace(temp, target)
        block.clear()

    for row, appid, game, genres, vote, text in csv_rows(source):
        if selected[row] != 1:
            continue
        block.append([row, int(appid), restore(game), split_genres(genres), parse_vote(vote), restore(text)])
        count += 1
        if len(block) == 4096:
            publish()
            number += 1
            if number == 1 or number % 100 == 0:
                print(f"Staged {count:,}/{total:,} candidate rows ({number:,} blocks).", flush=True)
    if block:
        publish()
        number += 1
    if count != total or len(list(folder.glob("block-*.jsonl.gz"))) != number:
        raise ValueError("The retry queue does not match its failure IDs.")
    write_json(work / "inputs.complete", {**plan, "blocks": number})
    print(json.dumps({**plan, "blocks": number}), flush=True)


if __name__ == "__main__":
    stage(*(Path(arg) for arg in sys.argv[1:]))
