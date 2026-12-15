"""Transfer unclaimed tail shards to the overnight workstation queue."""

from contextlib import ExitStack
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tarfile

from transfer_local_validation import atomic_json, checksum


def row_count(path):
    with gzip.open(path, "rb") as stream:
        return sum(1 for _ in stream)


def lock_shard(run, stack, name):
    import fcntl

    lock = stack.enter_context((run / "locks" / name).open("ab"))
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def prepare(run, limit):
    handoff = run / "deadline-local"
    handoff.mkdir(exist_ok=True)
    archive = handoff / "inputs.tar"
    if archive.exists():
        print(checksum(archive))
        return
    candidates = sorted((run / "inputs").glob("block-*.jsonl.gz"), reverse=True)
    files = []
    with ExitStack() as locks:
        for source in candidates:
            if (run / "results" / source.name).exists():
                continue
            try:
                lock_shard(run, locks, source.name)
            except BlockingIOError:
                continue
            if (run / "results" / source.name).exists():
                continue
            files.append({"name": source.name, "rows": row_count(source), "sha256": checksum(source)})
            if len(files) == limit:
                break
        if len(files) != limit:
            raise RuntimeError("Insufficient unclaimed tail shards for the requested transfer.")
        manifest = {"shards": sorted(files, key=lambda x: x["name"]), "rows": sum(x["rows"] for x in files)}
        atomic_json(handoff / "manifest.json", manifest)
        with tarfile.open(handoff / "inputs.part", "w") as bundle:
            bundle.add(handoff / "manifest.json", arcname="manifest.json")
            for file in files:
                bundle.add(run / "inputs" / file["name"], arcname=file["name"])
        os.replace(handoff / "inputs.part", archive)
    print(json.dumps({"sha256": checksum(archive), "rows": manifest["rows"], "blocks": len(files)}))


def receive(archive, local):
    target = local / "inputs"
    results = local / "results"
    for folder in (target, results / "partials"):
        folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r") as bundle:
        plan = json.load(bundle.extractfile("manifest.json"))
        for file in plan["shards"]:
            name = file["name"]
            if re.fullmatch(r"block-\d{6}\.jsonl\.gz", name) is None:
                raise ValueError(f"Invalid input shard name: {name}")
            item = bundle.getmember(name)
            if not item.isfile():
                raise ValueError(f"Unexpected input member type: {name}")
            destination = target / ("retry-" + name.removeprefix("block-"))
            temp = destination.with_suffix(".part")
            with bundle.extractfile(item) as source, temp.open("wb") as out:
                shutil.copyfileobj(source, out)
            if checksum(temp) != file["sha256"] or row_count(temp) != file["rows"]:
                raise RuntimeError(f"Input verification failed: {name}")
            os.replace(temp, destination)
    if len(list(target.glob("retry-*.jsonl.gz"))) != len(plan["shards"]):
        raise ValueError("Local shard count disagrees with the transfer manifest.")
    atomic_json(local / "transfer-manifest.json", plan)
    assignment = {"rows": plan["rows"], "blocks": len(plan["shards"])}
    atomic_json(local / "local-retained.json", assignment)
    atomic_json(target / "queue.complete", assignment)
    print(json.dumps(assignment | {"sha256": checksum(archive)}))


def commit(run, archive_hash):
    handoff = run / "deadline-local"
    archive = handoff / "inputs.tar"
    if checksum(archive) != archive_hash:
        raise ValueError("Local archive digest differs from the prepared transfer.")
    job_file = run / "inputs.complete"
    state = json.loads(job_file.read_text())
    plan = json.loads((handoff / "manifest.json").read_text())
    destination = handoff / "inputs"
    destination.mkdir(exist_ok=True)
    receipt = {"rows": plan["rows"], "blocks": len(plan["shards"]), "sha256": archive_hash}
    existing = state.get("deadline_local")
    if existing is not None and existing != receipt:
        raise ValueError("A different overnight transfer is already registered.")
    with ExitStack() as locks:
        for file in plan["shards"]:
            name = file["name"]
            lock_shard(run, locks, name)
            if (run / "results" / name).exists():
                raise RuntimeError(f"Markov already completed {name}.")
            active = run / "inputs" / name
            archived = destination / name
            if active.is_file() == archived.is_file():
                raise RuntimeError(f"Unexpected ownership of {name}.")
            if checksum(active if active.is_file() else archived) != file["sha256"]:
                raise ValueError(f"Input changed since preparation: {name}")
        if existing is None and (run / "stronger.complete").exists():
            raise RuntimeError("Markov completed before the transfer could be committed.")
        for file in plan["shards"]:
            active = run / "inputs" / file["name"]
            if active.is_file():
                os.replace(active, destination / active.name)
        new_blocks = state["blocks"] - (receipt["blocks"] if existing is None else 0)
        if len(list((run / "inputs").glob("block-*.jsonl.gz"))) != new_blocks:
            raise RuntimeError("Unexpected Markov input count after transfer.")
        if existing is None:
            state.update(blocks=new_blocks, unique=state["unique"] - receipt["rows"], deadline_local=receipt)
            atomic_json(job_file, state)
        atomic_json(handoff / "committed.json", receipt)
    print(json.dumps({"markov_total": state["unique"], "local": receipt}))


if __name__ == "__main__":
    mode, path, value = sys.argv[1:]
    if mode == "prepare":
        prepare(Path(path), int(value))
    elif mode == "receive":
        receive(Path(path), Path(value))
    elif mode == "commit":
        commit(Path(path), value)
    else:
        raise ValueError(f"Unknown transfer mode: {mode}")
