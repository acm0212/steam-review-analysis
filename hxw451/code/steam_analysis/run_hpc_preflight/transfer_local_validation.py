"""Hand off only unprocessed local validation rows to the Markov retry queue."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile


CHECKPOINT_ROWS = 512
HANDOFF_ROWS = 2048
PREFIX = "block-000000-local-"
MANIFEST = "local-handoff.json"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def assigned_ids(path):
    with gzip.open(path, "rt", encoding="ascii") as stream:
        ids = list(map(int, stream))
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs in the original local assignment.")
    return set(ids)


def atomic_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def validate_results(path, inputs):
    rows = read_records(path)
    if [record["review_id"] for record in rows] != [f"csv-{row[0]}" for row in inputs]:
        raise ValueError(f"Checkpoint IDs do not match their source: {path.name}")
    statuses = [row["status"] for row in rows]
    ok = statuses.count("ok")
    error = statuses.count("error")
    stats = json.loads(path.with_name(path.name.replace(".jsonl.gz", ".stats.json")).read_text())
    if len(rows) != ok + error or (len(rows), ok, error) != (stats["rows"], stats["ok"], stats["error"]):
        raise ValueError(f"Checkpoint rows and statistics disagree: {path.name}")
    return ok, error


def write_shard(path, records):
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1, mtime=0) as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")


def export_local(run, archive):
    from filelock import FileLock

    stop = run / "results" / "STOP"
    if not stop.is_file():
        raise RuntimeError("The local stop marker must be in place before exporting.")
    parts = archive.parent / "transfer-shards"
    parts.mkdir(parents=True, exist_ok=True)
    with FileLock(str(run / "results" / "worker.lock"), timeout=900):
        sources = sorted((run / "inputs").glob("retry-*.jsonl.gz"))
        assignment = json.loads((run / "local-retained.json").read_text())
        if len(sources) != assignment["blocks"]:
            raise ValueError("The local input folder does not match its assignment.")
        index = run / "local-retained.ids.gz"
        seen = set()
        ok = failed = 0
        pending = []
        shards = []

        def pack(records):
            name = f"{PREFIX}{len(shards):06d}.jsonl.gz"
            target = parts / name
            write_shard(target, records)
            shards.append({"name": name, "rows": len(records), "sha256": checksum(target)})

        for source in sources:
            records = read_records(source)
            ids = {row[0] for row in records}
            if len(ids) != len(records) or ids & seen:
                raise ValueError(f"Duplicate local review ID in {source.name}")
            seen.update(ids)
            result = run / "results" / source.name
            if result.is_file():
                p, f = validate_results(result, records)
                ok += p
                failed += f
                continue
            partials = run / "results" / "partials" / source.name.removesuffix(".jsonl.gz")
            for start in range(0, len(records), CHECKPOINT_ROWS):
                batch = records[start:start + CHECKPOINT_ROWS]
                part = partials / f"part-{start:05d}.jsonl.gz"
                if part.is_file():
                    p, f = validate_results(part, batch)
                    ok += p
                    failed += f
                else:
                    pending.extend(batch)
                    if len(pending) >= HANDOFF_ROWS:
                        pack(pending[:HANDOFF_ROWS])
                        del pending[:HANDOFF_ROWS]
        if pending:
            pack(pending)
        remaining = sum(shard["rows"] for shard in shards)
        if seen != assigned_ids(index) or ok + failed + remaining != assignment["rows"]:
            raise ValueError("The remaining IDs and committed records do not account for the local assignment.")
        handoff = {"assigned_locally": assignment["rows"], "completed_locally": ok + failed,
                   "local_validated": ok, "local_failed": failed, "transferred": remaining,
                   "source_assignment_sha256": checksum(index), "shards": shards}
        atomic_json(parts / MANIFEST, handoff)
        temporary = archive.with_suffix(".part")
        with tarfile.open(temporary, "w") as bundle:
            for name in [MANIFEST, *(shard["name"] for shard in shards)]:
                bundle.add(parts / name, arcname=name)
        os.replace(temporary, archive)
    print(json.dumps({key: value for key, value in handoff.items() if key != "shards"} | {"blocks": len(shards)}, indent=2))


def unpack(work, archive):
    staging = work / "local-handoff-incoming" / "verified"
    staging.mkdir(exist_ok=True)
    with tarfile.open(archive, "r") as bundle:
        members = bundle.getmembers()
        if (len({item.name for item in members}) != len(members)
                or any(not item.isfile() or not (item.name == MANIFEST or re.fullmatch(
                    r"block-000000-local-\d{6}\.jsonl\.gz", item.name)) for item in members)):
            raise ValueError("Invalid member in the handoff archive.")
        manifest = json.load(bundle.extractfile(MANIFEST))
        expected = {MANIFEST, *(shard["name"] for shard in manifest["shards"])}
        if expected != {item.name for item in members} or len(expected) != len(manifest["shards"]) + 1:
            raise ValueError("Handoff archive and manifest disagree.")
        for shard in manifest["shards"]:
            target = staging / shard["name"]
            with bundle.extractfile(shard["name"]) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            if checksum(target) != shard["sha256"]:
                raise ValueError(f"Handoff checksum mismatch for {target.name}")
    return manifest, staging


def publish_markov(work, archive):
    import fcntl

    with (work / "local-handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        handoff, staging = unpack(work, archive)
        ids = assigned_ids(work / "local-retained.ids.gz")
        if checksum(work / "local-retained.ids.gz") != handoff["source_assignment_sha256"]:
            raise ValueError("Handoff uses a different original local assignment.")
        seen = set()
        for shard in handoff["shards"]:
            rows = read_records(staging / shard["name"])
            current = {row[0] for row in rows}
            if len(current) != len(rows) or len(rows) != shard["rows"] or current & seen or current - ids:
                raise ValueError(f"Transferred IDs overlap or are outside the original local assignment: {shard['name']}")
            seen.update(current)
        if (len(seen) != handoff["transferred"] or len(seen) + handoff["completed_locally"] != len(ids)
                or len(ids) != handoff["assigned_locally"]):
            raise ValueError("The handoff does not account for the original local assignment.")

        receipt = {key: value for key, value in handoff.items() if key != "shards"}
        receipt.update(blocks=len(handoff["shards"]), archive_sha256=checksum(archive))
        inputs = work / "inputs"
        queue_path = work / "inputs.complete"
        queue = json.loads(queue_path.read_text())
        prior = queue.get("local_handoff")
        if prior is not None and prior != receipt:
            raise RuntimeError("Markov already records a different local handoff.")
        own = len(list(inputs.glob("block-*.jsonl.gz"))) - len(list(inputs.glob(f"{PREFIX}*.jsonl.gz")))
        base_blocks = queue["blocks"] - (receipt["blocks"] if prior else 0)
        if own != base_blocks or queue["local_rows_excluded"] != len(ids):
            raise RuntimeError("The existing Markov manifest does not match the original assignment.")
        for shard in handoff["shards"]:
            destination = inputs / shard["name"]
            if destination.exists() and checksum(destination) != shard["sha256"]:
                raise RuntimeError(f"A different file already occupies {destination.name}.")
        if prior is None:
            if (work / "retry.complete").exists():
                raise RuntimeError("The previous Markov queue already completed and needs a new allocation.")
            queue["unique"] += receipt["transferred"]
            queue["blocks"] += receipt["blocks"]
            queue["local_handoff"] = receipt
            atomic_json(work / "local-handoff-previous-inputs.json", json.loads(queue_path.read_text()))
            atomic_json(queue_path, queue)
        for shard in handoff["shards"]:
            destination = inputs / shard["name"]
            if not destination.exists():
                os.replace(staging / shard["name"], destination)
        if len(list(inputs.glob("block-*.jsonl.gz"))) != queue["blocks"]:
            raise RuntimeError("The expanded Markov manifest is not fully published.")
        atomic_json(work / MANIFEST, handoff)
        atomic_json(work / "local-handoff.complete", receipt)
        print(json.dumps(queue, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("export", "publish"))
    parser.add_argument("work", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    (export_local if args.mode == "export" else publish_markov)(args.work, args.archive)
