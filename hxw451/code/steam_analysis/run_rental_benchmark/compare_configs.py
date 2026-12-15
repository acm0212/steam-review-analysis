"""Compare throughput on an identical shard with the existing output validator."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

from benchmark_vllm import SCHEMA, load_rows, vllm_generator
from rental_throughput import check_chunk, messages_for


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--warmup", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-file", type=Path)
    parser.add_argument("--max-seqs", type=int, default=192)
    parser.add_argument("--max-batched-tokens", type=int, default=16384)
    parser.add_argument("--max-output", type=int, default=1400)
    parser.add_argument("--gpu-utilization", type=float, default=0.80)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--graph", dest="eager", action="store_false")
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--short-cap", type=int)
    parser.add_argument("--short-chars", type=int, default=1200)
    args = parser.parse_args()

    rows = load_rows(args.sample)
    chunks = [(row["review_id"], index, text) for row in rows for index, text in enumerate(row["chunks"])]
    prompts = [messages_for(text) for _, _, text in chunks]
    limits = None
    if args.short_cap is not None:
        limits = [args.short_cap if len(text) <= args.short_chars else args.max_output for _, _, text in chunks]

    init_started = time.perf_counter()
    generate = vllm_generator(args, SCHEMA)
    warmup = [messages_for(text) for row in load_rows(args.warmup)[:64] for text in row["chunks"]]
    for _ in generate(warmup):
        pass
    init_seconds = time.perf_counter() - init_started
    args.out.mkdir(parents=True, exist_ok=True)
    if args.start_file:
        (args.out / "ready").touch()
        while not args.start_file.is_file():
            time.sleep(0.05)
        start_at = float(args.start_file.read_text(encoding="utf-8"))
        time.sleep(max(0, start_at - time.perf_counter()))
    started = time.perf_counter()
    print(f"Ready on GPU {os.environ.get('CUDA_VISIBLE_DEVICES')}; timing {len(rows)} rows.", flush=True)
    first = [check_chunk(*chunk, result) for chunk, result in zip(chunks, generate(prompts, limits), strict=True)]
    retry_indices = [
        i for i, (limit, result) in enumerate(zip(limits or [], first))
        if limit < args.max_output and result.get("error") == "response_length"
    ]
    first_pass_seconds = time.perf_counter() - started
    retries = {}
    if retry_indices:
        retry_prompts = [prompts[i] for i in retry_indices]
        retries = {
            i: check_chunk(*chunks[i], result)
            for i, result in zip(retry_indices, generate(retry_prompts), strict=True)
        }
    input_tokens = sum(result["input_tokens"] for result in first + list(retries.values()))
    output_tokens = sum(result["output_tokens"] for result in first + list(retries.values()))
    errors = Counter()
    failed = set()
    review_labels = {}
    for i, (review_id, _, _) in enumerate(chunks):
        result = retries.get(i, first[i])
        if result["status"] == "error":
            failed.add(review_id)
            errors[result["error"]] += 1
        else:
            review_labels.setdefault(review_id, set()).update(
                (mention["aspect"], mention["sentiment"]) for mention in result["mentions"]
            )
    finished_at = time.perf_counter()
    elapsed = finished_at - started
    labels = {str(key): sorted(value) for key, value in review_labels.items() if key not in failed}
    blanks = sum(not row["chunks"] for row in rows)
    validated = len(rows) - len(failed) - blanks
    metrics = {
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "rows": len(rows),
        "blanks": blanks,
        "requests": len(chunks),
        "validated": validated,
        "validated_fraction_nonblank": validated / (len(rows) - blanks),
        "failed": len(failed),
        "errors": dict(errors),
        "first_pass_errors": dict(Counter(result["error"] for result in first if result["status"] == "error")),
        "retry_requests": len(retries),
        "retry_passes": sum(result["status"] == "ok" for result in retries.values()),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "init_and_warmup_seconds": init_seconds,
        "first_pass_seconds": first_pass_seconds,
        "finished_at": finished_at,
        "seconds": elapsed,
        "rows_per_minute": len(rows) * 60 / elapsed,
        "validated_per_minute": validated * 60 / elapsed,
        "config": {
            "eager": args.eager, "max_seqs": args.max_seqs, "max_batched_tokens": args.max_batched_tokens,
            "max_output": args.max_output, "short_cap": args.short_cap, "short_chars": args.short_chars,
        },
    }
    assert len(labels) == validated
    (args.out / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    payload = json.dumps(metrics, indent=2)
    (args.out / "metrics.json").write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
