"""Time independent, synchronized vLLM workers on one multi-GPU host."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmark_vllm import FULL_INSTRUCTIONS, SCHEMA, load_rows, vllm_generator
from labeling import parse_response


INSTRUCTIONS = FULL_INSTRUCTIONS + (
    "\nKeep each evidence quote to the shortest contiguous phrase that justifies the label, "
    "preferably 3 to 8 words. Include context such as negation when it changes the meaning."
)


def messages_for(text):
    return [{"role": "system", "content": INSTRUCTIONS}, {"role": "user", "content": text}]


def check_chunk(review_id, index, text, result):
    answer, finish, input_tokens, output_tokens = result
    return parse_response(
        {"custom_id": f"{review_id}-c{index}", "body": {"input": text}},
        {
            "status": "completed" if finish == "stop" else "incomplete",
            "incomplete_details": {"reason": finish},
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
            "output": [{"type": "message", "content": [{"type": "output_text", "text": answer}]}],
        },
    )


def worker(args):
    import torch

    rows = load_rows(args.sample)
    chunks = [
        (r["review_id"], index, text) for r in rows for index, text in enumerate(r["chunks"])
    ]
    prompts = [messages_for(text) for _, _, text in chunks]
    initialize_at = time.perf_counter()
    generate = vllm_generator(args, SCHEMA)
    initialization_seconds = time.perf_counter() - initialize_at
    warm_text = "The controls feel responsive, but the game often crashes."
    warmup = check_chunk("warmup", 0, warm_text, next(generate([messages_for(warm_text)])))
    print(f"Model ready on {torch.cuda.get_device_name(0)}; warmup {warmup['status']}.", flush=True)
    (args.output / "ready").touch()
    gate = args.output.parent / "start"
    while not gate.exists():
        time.sleep(0.05)
    start_at = float(gate.read_text(encoding="utf-8"))
    time.sleep(max(0, start_at - time.perf_counter()))
    started = time.perf_counter()
    errors = Counter()
    failed_reviews = set()
    input_tokens = output_tokens = 0
    for (review_id, index, text), result in zip(chunks, generate(prompts), strict=True):
        checked = check_chunk(review_id, index, text, result)
        input_tokens += checked["input_tokens"]
        output_tokens += checked["output_tokens"]
        if checked["status"] == "error":
            errors[checked["error"]] += 1
            failed_reviews.add(review_id)
    finished = time.perf_counter()
    blanks = sum(not row["chunks"] for row in rows)
    stats = {
        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(0),
        "rows": len(rows),
        "model_requests": len(chunks),
        "blanks": blanks,
        "validated": len(rows) - blanks - len(failed_reviews),
        "failed_reviews": len(failed_reviews),
        "errors_by_chunk": dict(errors),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "initialization_seconds": initialization_seconds,
        "inference_and_validation_seconds": finished - started,
        "finished_at": finished,
    }
    (args.output / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)


def orchestrate(args):
    args.output.mkdir(parents=True, exist_ok=False)
    gpu_ids = [0] if args.cards == 1 else list(range(args.cards))
    workers = []
    start_at = None
    try:
        for gpu in gpu_ids:
            folder = args.output / f"gpu-{gpu}"
            folder.mkdir()
            sample = args.samples / ("speed.jsonl" if args.cards == 1 else f"gpu-{gpu}.jsonl")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", RAYON_NUM_THREADS="2")
            command = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "worker", "--model", str(args.model), "--sample", str(sample),
                "--output", str(folder), "--max-seqs", str(args.max_seqs),
            ]
            if not args.eager:
                command.append("--graph")
            with (folder / "worker.log").open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            workers.append((folder, proc))

        began = time.monotonic()
        while True:
            failures = [(folder, proc.returncode) for folder, proc in workers if proc.poll() not in (None, 0)]
            if failures:
                folder, code = failures[0]
                tail = "\n".join((folder / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines()[-24:])
                raise RuntimeError(f"{folder.name} exited with {code}.\n{tail}")
            if start_at is None and all((folder / "ready").is_file() for folder, _ in workers):
                start_at = time.perf_counter() + 0.5
                (args.output / "start.tmp").write_text(str(start_at), encoding="utf-8")
                (args.output / "start.tmp").replace(args.output / "start")
                print(f"All {args.cards} GPUs warmed up; starting the timed run.", flush=True)
            if all(proc.poll() == 0 for _, proc in workers):
                break
            if time.monotonic() - began > 900:
                raise TimeoutError(f"{args.cards}-card benchmark timed out")
            time.sleep(0.2)
    finally:
        for _, proc in workers:
            if proc.poll() is None:
                proc.terminate()

    results = [json.loads((folder / "metrics.json").read_text(encoding="utf-8")) for folder, _ in workers]
    elapsed = max(r["finished_at"] for r in results) - start_at
    summary = {
        "cards": args.cards,
        "model": "Qwen3-1.7B",
        "format": "short_quotes",
        "eager": args.eager,
        "max_seqs_per_gpu": args.max_seqs,
        "seconds": elapsed,
        **{field: sum(r[field] for r in results) for field in (
            "rows", "model_requests", "blanks", "validated", "failed_reviews", "input_tokens", "output_tokens",
        )},
        "workers": results,
    }
    for field in ("rows", "validated"):
        summary[f"{field}_per_minute"] = summary[field] * 60 / elapsed
    output = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.output / "summary.json").write_text(output + "\n", encoding="utf-8")
    print(output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "worker"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--cards", type=int, choices=(1, 8), default=1)
    parser.add_argument("--max-seqs", type=int, default=192)
    parser.add_argument("--max-output", type=int, default=1400)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-utilization", type=float, default=0.80)
    parser.add_argument("--graph", dest="eager", action="store_false", default=True)
    parser.add_argument("--no-prefix-cache", action="store_true")
    args = parser.parse_args()
    if args.mode == "worker":
        args.model = str(args.model)
        worker(args)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()
