"""Claim staged review batches and commit the validated results to durable storage."""

import argparse
from collections import Counter
import gzip
import io
import json
import os
from pathlib import Path
import signal
import time

from benchmark_vllm import COMPACT_INSTRUCTIONS, COMPACT_SCHEMA, SCHEMA, expand_compact, vllm_generator
from labeling import review_chunks
from rental_throughput import check_chunk, messages_for


DEADLINE_INSTRUCTIONS = COMPACT_INSTRUCTIONS + (
    "\nKeep at most two clearly supported mentions per segment. "
    "Use the shortest verbatim quote that supports each label, including any necessary negation."
)


def deadline_messages(prompt):
    return [{"role": "system", "content": DEADLINE_INSTRUCTIONS}, prompt[-1]]


def expand_deadline_output(output):
    answer, finish, input_tokens, output_tokens = output
    if finish == "stop":
        try:
            expanded = json.loads(expand_compact(answer))
            expanded["mentions"] = expanded["mentions"][:2]
            answer = json.dumps(expanded, ensure_ascii=False)
        except (KeyError, TypeError, ValueError):
            answer = ""
    return answer, finish, input_tokens, output_tokens


def compact_generator(args):
    generate = vllm_generator(args, COMPACT_SCHEMA)

    def expand(prompts):
        for output in generate([deadline_messages(prompt) for prompt in prompts]):
            yield expand_deadline_output(output)

    return expand


def safe_chunks(text):
    for chunk in review_chunks(text):
        if len(chunk.encode("utf-8")) <= 14_000:
            yield chunk
            continue
        # A byte-level tokenizer needs at most four token bytes per Unicode character.
        for start in range(0, len(chunk), 3_000):
            yield chunk[start:start + 3_500]
            if start + 3_500 >= len(chunk):
                break


def process_block(source, generate):
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    return process_records(records, generate)


def process_records(records, generate):
    chunks = []
    output = []
    for row, appid, game, genres, vote, text in records:
        review_id = f"csv-{row}"
        pieces = list(safe_chunks(text))
        chunks.extend((review_id, index, chunk) for index, chunk in enumerate(pieces))
        output.append({"review_id": review_id, "appid": appid, "game": game, "genres": genres,
                       "voted_up": vote, "chunks": len(pieces)})

    if not chunks:
        return output

    prompts = [messages_for(text) for _, _, text in chunks]
    results = iter(generate(prompts))
    position = 0
    for row in output:
        errors = set()
        aspects = {}
        input_tokens = output_tokens = 0
        for _ in range(row["chunks"]):
            result = check_chunk(*chunks[position], next(results))
            position += 1
            input_tokens += result["input_tokens"]
            output_tokens += result["output_tokens"]
            if result["status"] == "error":
                errors.add(result["error"])
                continue
            for mention in result["mentions"]:
                aspect = mention["aspect"]
                entry = aspects.setdefault(aspect, {"aspect": aspect, "praise": None, "criticism": None})
                mood = mention["sentiment"]
                entry[mood] = entry[mood] or mention["evidence"]
        row.update(status="error" if errors else "ok", errors=sorted(errors),
                   aspects=[] if errors else list(aspects.values()),
                   input_tokens=input_tokens, output_tokens=output_tokens)
    if next(results, None) is not None:
        raise RuntimeError("The inference batch returned extra responses.")
    return output


def write_block(path, rows, gpu, seconds):
    temp = path.with_suffix(".part")
    metadata = path.parent / path.name.replace(".jsonl.gz", ".stats.json")
    meta_temp = metadata.with_suffix(".part")
    counts = Counter(row["status"] for row in rows)
    stats = {"gpu": gpu, "seconds": seconds, "rows": len(rows), "ok": counts["ok"],
             "error": counts["error"], "errors": dict(Counter(e for row in rows for e in row["errors"]))}
    with temp.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="\n") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        raw.flush()
        os.fsync(raw.fileno())
    with meta_temp.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(stats) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(meta_temp, metadata)
    os.replace(temp, path)
    if hasattr(os, "O_DIRECTORY"):
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    return stats


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--max-seqs", type=int, default=384)
    parser.add_argument("--max-batched-tokens", type=int, default=32768)
    parser.add_argument("--gpu-utilization", type=float, default=0.80)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--check-one-gpu", action="store_true")
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--trial-input", type=Path)
    parser.add_argument("--model-label")
    parser.add_argument("--compact-deadline", action="store_true")
    parser.add_argument("--max-output", type=int, default=1400)
    args = parser.parse_args()

    if args.check_one_gpu:
        import torch
        if torch.cuda.device_count() != 1:
            raise RuntimeError(f"Expected one Slurm-bound GPU, found {torch.cuda.device_count()}.")
        print(f"GPU binding: {torch.cuda.get_device_name(0)}, CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')}",
              flush=True)

    work = args.work
    inputs = work / "inputs"
    outputs = work / "results"
    locks = work / "locks"
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    generate = compact_generator(args) if args.compact_deadline else vllm_generator(args, SCHEMA)
    warm = "The controls are responsive, but the game often crashes."
    outcome = check_chunk("warmup", 0, warm, next(generate([messages_for(warm)])))
    print(f"GPU {args.gpu} model ready. Warm-up status {outcome['status']}.", flush=True)
    if args.compact_deadline or args.initialize_only or args.trial_input is not None:
        if outcome["status"] != "ok" or not outcome["mentions"]:
            raise RuntimeError("The model failed the nonempty structured warm-up.")
    if args.initialize_only or args.trial_input is not None:
        if args.trial_input is not None:
            started = time.perf_counter()
            rows = process_block(args.trial_input, generate)
            for row in rows:
                row["model"] = args.model_label
            job = os.environ.get("SLURM_JOB_ID", "local")
            stats = write_block(work / "trials" / f"trial-{job}.jsonl.gz", rows, args.gpu, time.perf_counter() - started)
            print(json.dumps(stats), flush=True)
            if not any(row["status"] == "ok" and row["aspects"] for row in rows):
                raise RuntimeError("The real-review trial produced no validated nonempty annotation.")
        return

    done = set()
    while not stop and not (work / "STOP").exists():
        committed = False
        for source in sorted(inputs.glob("block-*.jsonl.gz")):
            target = outputs / source.name
            if source.name in done or target.is_file():
                done.add(source.name)
                continue
            with (locks / source.name).open("ab") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if target.is_file():
                    done.add(source.name)
                    continue
                started = time.perf_counter()
                print(f"GPU {args.gpu} started {source.name}.", flush=True)
                rows = process_block(source, generate)
                if args.model_label:
                    for row in rows:
                        row["model"] = args.model_label
                stats = write_block(target, rows, args.gpu, time.perf_counter() - started)
                print(json.dumps({"block": source.name, **stats}), flush=True)
                done.add(source.name)
                committed = True
                break
        if not committed:
            if (work / "inputs.complete").is_file():
                break
            if (work / "prepare.failed").is_file():
                raise RuntimeError("The staging job stopped before finishing the partition.")
            time.sleep(2)


if __name__ == "__main__":
    main()
