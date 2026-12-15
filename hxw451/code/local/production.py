"""Run the Steam production schema on a Windows llama.cpp worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import secrets
import subprocess
import sys
import time

import httpx
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "steam_analysis"
sys.path[:0] = [str(PROJECT / "run_rental_benchmark"), str(PROJECT / "run_hpc_preflight"), str(PROJECT)]
from production_worker import deadline_messages, expand_deadline_output, process_block, process_records, write_block
from rental_throughput import SCHEMA
from benchmark_vllm import COMPACT_SCHEMA


def request(client, messages, schema=SCHEMA, max_output=1400):
    data = {"model": "local", "messages": messages, "temperature": 0, "seed": 438,
            "max_tokens": max_output, "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "steam_review_aspects", "schema": schema, "strict": True}}}
    for attempt in range(3):
        try:
            result = client.post("/v1/chat/completions", json=data)
        except httpx.TransportError:
            if attempt == 2:
                raise
        else:
            if result.status_code < 500 or attempt == 2:
                result.raise_for_status()
                payload = result.json()
                choice = payload["choices"][0]
                usage = payload["usage"]
                return (choice["message"].get("content") or "", choice["finish_reason"],
                        usage["prompt_tokens"], usage["completion_tokens"])
        time.sleep(1 + attempt)


def launch(args, api_key):
    cache_mode = ["--no-kv-unified"] if getattr(args, "separate_kv", False) else ["--kv-unified", "--kv-unified-per-slot", "16384"]
    command = [str(args.server), "--model", str(args.model), "--host", "127.0.0.1", "--port", str(args.port),
               "--parallel", str(args.slots), "--ctx-size", str(args.context_size), *cache_mode,
               "--n-gpu-layers", "999", "--fit", "off",
               "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
               "--reasoning", "off", "--no-webui", "--no-context-shift", "--log-verbosity", "2",
               "--api-key", api_key]
    log = args.out / "server.log"
    with log.open("ab") as stream:
        return subprocess.Popen(command, cwd=args.server.parent, stdout=stream,
                                stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)


def warm_up(client, server):
    deadline = time.monotonic() + 180
    while server.poll() is None and time.monotonic() < deadline:
        try:
            if client.get("/health", timeout=2).is_success:
                return
        except httpx.TransportError:
            pass
        time.sleep(1)
    raise RuntimeError("The server did not become ready. See server.log.")


def production_batch(source, dest, args, generate):
    partial_dir = args.out / "partials" / source.name.removesuffix(".jsonl.gz")
    partial_dir.mkdir(parents=True, exist_ok=True)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    complete = []
    elapsed = 0.0
    for start in range(0, len(records), args.checkpoint_rows):
        if (args.out / "STOP").exists():
            return None
        part = partial_dir / f"part-{start:05d}.jsonl.gz"
        meta = part.with_name(part.name.replace(".jsonl.gz", ".stats.json"))
        records_part = records[start:start + args.checkpoint_rows]
        if part.is_file():
            with gzip.open(part, "rt", encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            if [f"csv-{record[0]}" for record in records_part] != [row["review_id"] for row in rows]:
                raise RuntimeError(f"Checkpoint rows differ from the assigned input: {part}")
            stats = json.loads(meta.read_text())
        else:
            started = time.perf_counter()
            rows = process_records(records_part, generate)
            for row in rows:
                row["model"] = args.model.name + (":compact-2" if args.compact_deadline else "")
            stats = write_block(part, rows, "RTX 5090", time.perf_counter() - started)
            print(json.dumps({"block": source.name, "checkpoint": part.name, **stats}), flush=True)
        elapsed += stats["seconds"]
        complete.extend(rows)
    return write_block(dest, complete, "RTX 5090", elapsed)


def watch_sources(args):
    while not (args.out / "STOP").exists():
        for source in sorted(args.inputs.glob("retry-*.jsonl.gz")):
            if not (args.out / source.name).is_file():
                yield source
                break
        else:
            if (args.inputs / "queue.complete").is_file():
                return
            time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--watch-inputs", action="store_true")
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--sample-size", type=int, default=768)
    parser.add_argument("--slots", type=int, default=48)
    parser.add_argument("--context-size", type=int)
    parser.add_argument("--separate-kv", action="store_true", help="Reserve a fixed KV context for each server slot.")
    parser.add_argument("--compact-deadline", action="store_true")
    parser.add_argument("--port", type=int, default=18109)
    parser.add_argument("--checkpoint-rows", type=int, default=1024)
    args = parser.parse_args()
    if args.context_size is None:
        args.context_size = args.slots * 2048
    if bool(args.inputs) == bool(args.sample):
        parser.error("Provide exactly one input directory or benchmark sample.")
    args.model = args.model.resolve(strict=True)
    args.server = args.server.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.sample:
        sample = args.out / "sample.jsonl.gz"
        with args.sample.open(encoding="utf-8") as source, gzip.open(sample, "wt", encoding="utf-8") as stream:
            written = 0
            for line in source:
                row = json.loads(line)
                if len(row["chunks"]) != 1:
                    continue
                record = [int(row["review_id"].split("-")[1]), row["appid"], row["game"], row["genres"],
                          row["voted_up"], row["chunks"][0]]
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
                if written == args.sample_size:
                    break
        sources = [sample]
    elif args.watch_inputs:
        sources = watch_sources(args)
    else:
        assignment = json.loads((args.inputs.parent / "assignment.json").read_text())
        sources = [args.inputs / name for name in sorted(assignment["names"])]
        if not sources:
            parser.error("The local assignment has no input blocks.")
        if any(not source.is_file() for source in sources):
            parser.error("A block listed in the assignment is absent from the input directory.")

    with FileLock(args.out / "worker.lock", timeout=0):
        run(args, sources)


def run(args, sources):
    api_key = secrets.token_urlsafe(24)
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=180, trust_env=False,
                      headers={"Authorization": f"Bearer {api_key}"},
                      limits=httpx.Limits(max_connections=args.slots * 2,
                                          max_keepalive_connections=args.slots)) as client:
        server = launch(args, api_key)
        try:
            warm_up(client, server)
            print(f"Model ready: {args.model.name}", flush=True)
            with ThreadPoolExecutor(max_workers=args.slots * 2) as pool:
                def annotate(messages):
                    if args.compact_deadline:
                        return expand_deadline_output(request(client, deadline_messages(messages), COMPACT_SCHEMA, 224))
                    return request(client, messages)

                def generate(prompts):
                    return pool.map(annotate, prompts)

                for source in sources:
                    if (args.out / "STOP").exists():
                        break
                    dest = args.out / ("sample-results.jsonl.gz" if args.sample else source.name)
                    if dest.is_file():
                        continue
                    print(f"Starting {source.name}", flush=True)
                    if args.sample:
                        started = time.perf_counter()
                        rows = process_block(source, generate)
                        stats = write_block(dest, rows, "RTX 5090", time.perf_counter() - started)
                    else:
                        stats = production_batch(source, dest, args, generate)
                        if stats is None:
                            break
                    stats["rows_per_minute"] = stats["rows"] * 60 / stats["seconds"]
                    print(json.dumps({"block": source.name, **stats}), flush=True)
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == "__main__":
    main()
