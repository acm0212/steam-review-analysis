import argparse
from collections import Counter
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


VERSION = 1
BATCH_SIZE = 32768
DROP_COLUMNS = {"author_steamid", "__null_dask_index__"}
GAME_COLUMNS = {
    "AppID": "appid",
    "Name": "game_name",
    "Genres": "genres",
    "Publishers": "publishers",
    "Average playtime forever": "game_average_playtime_minutes",
    "Median playtime forever": "game_median_playtime_minutes",
}
COUNTS = ["source_rows", "english_rows", "matched_rows", "unmatched_rows",
          "invalid_appids", "missing_genres", "missing_publishers"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checked_file(path, entry):
    return (path.is_file() and path.stat().st_size == entry["bytes"]
            and sha256(path) == entry["sha256"])


def get_source(repo, entry, cache, local_source=None):
    if local_source:
        path = local_source / entry["name"]
        if not checked_file(path, entry):
            raise ValueError(f"Local input missing or checksum differs: {path}")
        return path
    path = cache / entry["name"]
    if checked_file(path, entry):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".download")
    url = (f"https://huggingface.co/datasets/{repo['repo']}/resolve/"
           f"{repo['revision']}/{quote(entry['name'])}?download=true")
    for attempt in range(1, 6):
        try:
            request = Request(url, headers={"User-Agent": "CSDS438-SteamProject/1.0"})
            with urlopen(request, timeout=120) as response, temporary.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            if not checked_file(temporary, entry):
                raise ValueError(f"Download checksum differs: {entry['name']}")
            temporary.replace(path)
            return path
        except Exception as error:
            if attempt == 5:
                raise RuntimeError(f"Download failed: {entry['name']}: {error}") from error
            print(f"Download retry {attempt}/5 for {entry['name']}: {error}", flush=True)
            time.sleep(min(5 * attempt, 20))


def read_games(path, expected_rows):
    csv.field_size_limit(sys.maxsize)
    rows = []
    fixed_header = False
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if "DiscountDLC count" in header:
            index = header.index("DiscountDLC count")
            header[index:index + 1] = ["Discount", "DLC count"]
            fixed_header = True
        positions = [header.index(name) for name in GAME_COLUMNS]
        for number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(f"Game CSV record {number}: {len(row)} fields, expected {len(header)}")
            rows.append([row[index] or None for index in positions])
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} games, found {len(rows)}")
    games = pd.DataFrame(rows, columns=list(GAME_COLUMNS.values()))
    valid_ids = games["appid"].astype("string").str.fullmatch(r"[0-9]+").fillna(False)
    if not valid_ids.all():
        raise ValueError("Game CSV contains invalid AppIDs. Check its column alignment.")
    games["appid"] = games["appid"].astype("Int64")
    if games["appid"].duplicated().any() or games["appid"].le(0).any():
        raise ValueError("Game CSV contains duplicate or nonpositive AppIDs")
    for column in ("game_average_playtime_minutes", "game_median_playtime_minutes"):
        games[column] = pd.to_numeric(games[column], errors="raise").astype("Int64")
    return games, fixed_header


def clean_merge(frame, games):
    frame = frame.loc[frame["language"].eq("english")].copy()
    numeric_ids = pd.to_numeric(frame["appid"], errors="coerce")
    valid = np.isfinite(numeric_ids) & numeric_ids.gt(0) & numeric_ids.lt(2**53)
    valid &= numeric_ids.mod(1).eq(0)
    invalid_count = int((~valid).sum())
    frame["appid"] = numeric_ids.where(valid).astype("Int64")
    merged = frame.merge(games, on="appid", how="left", validate="many_to_one", indicator=True)
    merged["game_metadata_found"] = merged.pop("_merge").eq("both")
    if len(merged) != len(frame):
        raise ValueError("Merge changed the number of selected reviews")
    if DROP_COLUMNS.intersection(merged.columns):
        raise ValueError("An excluded identifier or storage index reached the output")
    return merged, invalid_count


def output_schema(source_schema):
    fields = []
    for field in source_schema:
        if field.name in DROP_COLUMNS:
            continue
        fields.append(pa.field(field.name, pa.int64() if field.name == "appid" else field.type))
    for name in ("game_name", "genres", "publishers"):
        fields.append(pa.field(name, pa.string()))
    fields.extend([pa.field("game_average_playtime_minutes", pa.int64()),
                   pa.field("game_median_playtime_minutes", pa.int64()),
                   pa.field("game_metadata_found", pa.bool_())])
    return pa.schema(fields)


def process_part(source, target, games):
    parquet = pq.ParquetFile(source)
    if "author_steamid" not in parquet.schema_arrow.names:
        raise ValueError("Review source schema changed: author_steamid is absent")
    columns = [name for name in parquet.schema_arrow.names if name not in DROP_COLUMNS]
    schema = output_schema(parquet.schema_arrow)
    counts = dict.fromkeys(COUNTS, 0)
    missing_games = Counter()
    temporary = target.with_name(target.name + ".tmp")
    with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=columns):
            frame = batch.to_pandas()
            counts["source_rows"] += len(frame)
            merged, invalid = clean_merge(frame, games)
            counts["english_rows"] += len(merged)
            counts["invalid_appids"] += invalid
            counts["matched_rows"] += int(merged["game_metadata_found"].sum())
            counts["missing_genres"] += int(merged["genres"].isna().sum())
            counts["missing_publishers"] += int(merged["publishers"].isna().sum())
            missing = merged.loc[~merged["game_metadata_found"], "appid"]
            missing_games.update(missing.astype("string").fillna("missing_or_invalid").tolist())
            table = pa.Table.from_pandas(merged, schema=schema, preserve_index=False)
            writer.write_table(table)
    counts["unmatched_rows"] = counts["english_rows"] - counts["matched_rows"]
    if counts["source_rows"] != parquet.metadata.num_rows:
        raise ValueError("Not all source rows were read")
    result = pq.ParquetFile(temporary)
    if result.metadata.num_rows != counts["english_rows"]:
        raise ValueError("Written Parquet row count differs")
    temporary.replace(target)
    return {**counts, "missing_games": dict(missing_games),
            "output_bytes": target.stat().st_size, "output_sha256": sha256(target)}


def combine_csv(parts, destination, expected_rows):
    temporary = destination.with_name(destination.name + ".tmp")
    written = 0
    first = True
    columns = None
    with gzip.open(temporary, "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
        for index, part in enumerate(parts, start=1):
            parquet = pq.ParquetFile(part)
            if columns is None:
                columns = parquet.schema_arrow.names
            if parquet.schema_arrow.names != columns:
                raise ValueError(f"Column mismatch: {part.name}")
            for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
                frame = batch.to_pandas()
                frame.to_csv(stream, index=False, header=first)
                first = False
                written += len(frame)
            if index % 25 == 0:
                print(f"CSV export: {index}/{len(parts)} files, {written:,} reviews", flush=True)
        if first:
            pd.DataFrame(columns=columns).to_csv(stream, index=False)
    if written != expected_rows:
        raise ValueError("CSV export row count differs from merged parts")
    temporary.replace(destination)
    return {"name": destination.name, "rows": written,
            "bytes": destination.stat().st_size, "sha256": sha256(destination)}


def write_notes(output, manifest, receipts, complete, fixed_header, csv_info=None):
    totals = {key: sum(part[key] for part in receipts) for key in COUNTS}
    missing = Counter()
    for receipt in receipts:
        missing.update(receipt["missing_games"])
    with (output / "unmatched_games.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["appid", "english_reviews_without_game_metadata"])
        writer.writerows(missing.most_common())
    status = "COMPLETE" if complete else "IN PROGRESS OR TEST RUN"
    notes = [f"Status: {status}",
             f"Processed files: {len(receipts)} / {len(manifest['reviews']['files'])}",
             f"Source reviews processed: {totals['source_rows']:,}",
             f"English reviews retained: {totals['english_rows']:,}",
             f"Matched to game metadata: {totals['matched_rows']:,}",
             f"Without game metadata: {totals['unmatched_rows']:,}",
             f"Missing or invalid review AppIDs: {totals['invalid_appids']:,}",
             f"Missing genres: {totals['missing_genres']:,}",
             f"Missing publishers: {totals['missing_publishers']:,}", "",
             "English reviews only. Join key: appid.",
             "Removed columns: author_steamid, __null_dask_index__.",
             "Playtime is in minutes. Game and reviewer playtime fields are separate.",
             "Zero playtime values were kept.",
             "Unmatched game metadata is blank; game_metadata_found is False.",
             "Reviews were not deduplicated or removed for missing text.",
             "The compressed CSV and parts/ contain the same rows.",
             f"Game CSV header correction applied: {fixed_header}", "",
             f"Reviews: https://huggingface.co/datasets/{manifest['reviews']['repo']}",
             f"Games: https://huggingface.co/datasets/{manifest['games']['repo']}",
             ]
    if csv_info:
        notes.append(f"CSV bytes: {csv_info['bytes']:,}")
    (output / "merge_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")
    save_json(output / "progress.json", {"status": status, "files_done": len(receipts),
              "files_total": len(manifest['reviews']['files']), **totals})
    return totals


def run(args):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    config = {"pipeline_version": VERSION, "language": "english", "sources": manifest}
    output, cache = args.output.resolve(), args.cache.resolve()
    if output == cache or output in cache.parents or cache in output.parents:
        raise ValueError("Use separate sibling directories for the output and private cache")
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another job is already working in this output directory") from error
    config_path = output / "run_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Output directory belongs to a different pipeline/source version")
    else:
        if any(path.name != ".run.lock" for path in output.iterdir()):
            raise ValueError("Output directory is not empty and has no pipeline configuration")
        save_json(config_path, config)
    for directory in (output / "parts", output / "state"):
        directory.mkdir(exist_ok=True)
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache.chmod(0o700)
    if shutil.disk_usage(output).free < 2 * 1024**3:
        raise RuntimeError("Less than 2 GiB filesystem space available. Check quota and storage.")
    success_path = output / "_SUCCESS.json"
    previous = json.loads(success_path.read_text()) if success_path.exists() else None
    if previous and args.limit and args.limit < len(manifest["reviews"]["files"]):
        raise ValueError("Use a separate output directory for a limited test of a completed dataset")
    if previous:
        success_path.unlink()
    game_source = get_source(manifest["games"], manifest["games"]["files"][0], cache, args.local_source)
    games, fixed_header = read_games(game_source, manifest["expected_game_rows"])
    print(f"Game metadata ready: {len(games):,} games", flush=True)
    files = manifest["reviews"]["files"]
    chosen = files[:args.limit] if args.limit else files
    receipts = []
    schema = None
    for index, entry in enumerate(chosen, start=1):
        target = output / "parts" / entry["name"]
        receipt_path = output / "state" / (entry["name"] + ".json")
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["source_sha256"] != entry["sha256"]:
                raise ValueError(f"Source checksum changed: {entry['name']}")
            if (not target.exists() or target.stat().st_size != receipt["output_bytes"]
                    or sha256(target) != receipt["output_sha256"]):
                raise ValueError(f"Completed output was changed or removed: {target}")
            print(f"[{index}/{len(chosen)}] Already complete: {entry['name']}", flush=True)
        else:
            print(f"[{index}/{len(chosen)}] Downloading and merging {entry['name']}", flush=True)
            source = get_source(manifest["reviews"], entry, cache, args.local_source)
            receipt = process_part(source, target, games)
            receipt.update({"source_name": entry["name"], "source_sha256": entry["sha256"]})
            save_json(receipt_path, receipt)
            if not args.local_source:
                source.unlink()
            print(f"  {receipt['english_rows']:,} English reviews, {receipt['unmatched_rows']:,} unmatched", flush=True)
        part_schema = pq.ParquetFile(target).schema_arrow.remove_metadata()
        if schema is None:
            schema = part_schema
        elif not schema.equals(part_schema):
            raise ValueError(f"Output schema changed in {entry['name']}")
        receipts.append(receipt)
        totals = write_notes(output, manifest, receipts, False, fixed_header)
    complete = len(chosen) == len(files)
    if complete and totals["source_rows"] != manifest["expected_review_rows"]:
        raise ValueError(f"Expected {manifest['expected_review_rows']:,} source rows, read {totals['source_rows']:,}")
    if not totals["english_rows"]:
        raise ValueError("No English reviews were selected")
    csv_path = output / "steam_reviews_merged_english.csv.gz"
    if (complete and previous and previous["csv"]["rows"] == totals["english_rows"]
            and checked_file(csv_path, previous["csv"])):
        csv_info = previous["csv"]
    else:
        print("Writing the single compressed CSV from the completed Parquet files...", flush=True)
        csv_info = combine_csv([output / "parts" / entry["name"] for entry in chosen], csv_path,
                               totals["english_rows"])
    totals = write_notes(output, manifest, receipts, complete, fixed_header, csv_info)
    if complete:
        save_json(success_path, {"status": "COMPLETE", "source_files": len(files),
                  **totals, "csv": csv_info, "pipeline_version": VERSION})
        print(f"COMPLETE: {totals['english_rows']:,} English reviews in {output}", flush=True)
    else:
        print(f"TEST COMPLETE: processed {len(chosen)}/{len(files)} files. This is not the full dataset.", flush=True)
    lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and merge the Steam review corpus in batches.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("sources.json"))
    parser.add_argument("--local-source", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    run(args)
