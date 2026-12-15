"""Measure offline, schema-constrained Steam review annotation on one GPU."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
from string import ascii_lowercase
import time

from labeling import ASPECTS, INSTRUCTIONS, SCHEMA, parse_response


ASPECT_CODES = dict(zip(ascii_lowercase, ASPECTS))
SENTIMENT_CODES = {"p": "praise", "c": "criticism"}
COMPACT_SCHEMA = {
    "type": "object",
    "properties": {"m": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "a": {"type": "string", "enum": list(ASPECT_CODES)},
            "s": {"type": "string", "enum": list(SENTIMENT_CODES)},
            "e": {"type": "string"},
        },
        "required": ["a", "s", "e"],
        "additionalProperties": False,
    }}},
    "required": ["m"],
    "additionalProperties": False,
}
FULL_INSTRUCTIONS = INSTRUCTIONS + (
    "\nReturn only a JSON object with a mentions array. Each item has the keys "
    'aspect, sentiment, and evidence. The only sentiment values are "praise" and "criticism". '
    'The output object must have the form {"mentions": [...]}. With no opinions, return {"mentions": []}.'
)
COMPACT_INSTRUCTIONS = INSTRUCTIONS.split("\nAspects:\n", 1)[0] + (
    '\nUse {"m":[{"a":"a","s":"p","e":"exact quote"}]}. '
    'The field a is the aspect code below, s is p for praise or c for criticism, '
    'and e is the shortest exact contiguous quote that still supports the label. '
    'Give at most one per aspect and sentiment. With no opinions, return {"m":[]}.\n'
) + "\n".join(
    f"{code}={aspect}: {ASPECTS[aspect]}" for code, aspect in ASPECT_CODES.items()
)


def expand_compact(text):
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) != {"m"} or not isinstance(data["m"], list):
        raise ValueError("invalid_compact_output")
    mentions = []
    for item in data["m"]:
        if not isinstance(item, dict) or set(item) != {"a", "s", "e"}:
            raise ValueError("invalid_compact_mention")
        mentions.append({
            "aspect": ASPECT_CODES[item["a"]], "sentiment": SENTIMENT_CODES[item["s"]],
            "evidence": item["e"],
        })
    return json.dumps({"mentions": mentions}, ensure_ascii=False)


def load_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def score(predictions, reference):
    pairs = [(predictions[key], labels) for key, labels in reference.items() if key in predictions]
    agree = sum(len(expected & found) for found, expected in pairs)
    total = sum(len(expected) + len(found) for found, expected in pairs)
    return {
        "shared_valid_reviews": len(pairs),
        "exact_label_sets": sum(found == expected for found, expected in pairs),
        "micro_f1_agreement": 2 * agree / total if total else None,
    }


def vllm_generator(args, schema):
    from vllm import LLM, SamplingParams
    try:
        from vllm.sampling_params import StructuredOutputsParams
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        constraint = {"guided_decoding": GuidedDecodingParams(json=schema)}
    else:
        constraint = {"structured_outputs": StructuredOutputsParams(json=schema)}
    engine_options = {}
    if getattr(args, "max_batched_tokens", None) is not None:
        engine_options["max_num_batched_tokens"] = args.max_batched_tokens
    engine = LLM(
        model=args.model, dtype=args.dtype, generation_config="vllm",
        gpu_memory_utilization=args.gpu_utilization, max_model_len=16384,
        max_num_seqs=args.max_seqs, enforce_eager=args.eager,
        enable_prefix_caching=not args.no_prefix_cache,
        **engine_options,
    )
    sampling = SamplingParams(temperature=0, max_tokens=args.max_output, **constraint)

    def generate(messages, token_limits=None):
        sampling_params = sampling
        if token_limits is not None:
            by_limit = {
                limit: SamplingParams(temperature=0, max_tokens=limit, **constraint)
                for limit in set(token_limits)
            }
            sampling_params = [by_limit[limit] for limit in token_limits]
        for output in engine.chat(
            messages, sampling_params=sampling_params, chat_template_kwargs={"enable_thinking": False},
            use_tqdm=False,
        ):
            candidate = output.outputs[0]
            yield candidate.text, candidate.finish_reason, len(output.prompt_token_ids), len(candidate.token_ids)

    return generate


def transformers_generator(args, schema):
    import torch
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_token_enforcer_tokenizer_data,
        build_transformers_prefix_allowed_tokens_fn,
    )
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa",
    ).to("cuda:0")
    model.eval()
    tokenizer_data = build_token_enforcer_tokenizer_data(tokenizer)

    @torch.inference_mode()
    def generate(messages):
        encoded = [
            tokenizer.apply_chat_template(m, add_generation_prompt=True, enable_thinking=False, tokenize=True)
            for m in messages
        ]
        indexes = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
        results = {}
        for offset in range(0, len(indexes), args.max_seqs):
            group = indexes[offset:offset + args.max_seqs]
            inputs = tokenizer.pad([{"input_ids": encoded[i]} for i in group], return_tensors="pt").to("cuda")
            constraint = build_transformers_prefix_allowed_tokens_fn(tokenizer_data, JsonSchemaParser(schema))
            generated = model.generate(
                **inputs, max_new_tokens=args.max_output, do_sample=False, use_cache=True,
                prefix_allowed_tokens_fn=constraint, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )[:, inputs.input_ids.shape[1]:].tolist()
            for i, tokens in zip(group, generated):
                eos = tokenizer.eos_token_id
                finish = "stop" if eos in tokens else "length"
                if finish == "stop":
                    tokens = tokens[:tokens.index(eos) + 1]
                raw = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                results[i] = (raw, finish, len(encoded[i]), len(tokens))
            if offset and offset % (args.max_seqs * 8) == 0:
                print(f"Generated {offset + len(group)}/{len(indexes)} chunks.", flush=True)
        yield from (results[i] for i in range(len(indexes)))

    return generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("samples", type=Path)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--gpu-utilization", type=float, default=0.88)
    parser.add_argument("--max-seqs", type=int, default=192)
    parser.add_argument("--max-output", type=int, default=1400)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--no-prefix-cache", action="store_true")
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--short-quotes", action="store_true")
    parser.add_argument("--backend", choices=("vllm", "transformers"), default="vllm")
    parser.add_argument("--speed-limit", type=int)
    args = parser.parse_args()

    import torch

    schema = COMPACT_SCHEMA if args.compact else SCHEMA
    instructions = COMPACT_INSTRUCTIONS if args.compact else FULL_INSTRUCTIONS
    if args.short_quotes:
        instructions += (
            "\nKeep each evidence quote to the shortest contiguous phrase that justifies the label, "
            "preferably 3 to 8 words. Include context such as negation when it changes the meaning."
        )
    print(f"CUDA device: {torch.cuda.get_device_name(0)}", flush=True)
    start = time.perf_counter()
    factory = vllm_generator if args.backend == "vllm" else transformers_generator
    generate = factory(args, schema)
    initialization = time.perf_counter() - start

    def annotate(chunks):
        messages = [
            [{"role": "system", "content": instructions}, {"role": "user", "content": text}]
            for _, _, text in chunks
        ]
        for (review_id, chunk, text), (raw, finish, input_tokens, output_tokens) in zip(
            chunks, generate(messages), strict=True,
        ):
            if review_id == "warmup":
                print(f"Warmup output: {raw!r}", flush=True)
            if args.compact and finish == "stop":
                try:
                    raw = expand_compact(raw)
                except (KeyError, TypeError, ValueError):
                    yield {
                        "custom_id": f"{review_id}-c{chunk}", "status": "error", "error": "invalid_compact_json",
                        "input_tokens": input_tokens, "output_tokens": output_tokens,
                    }
                    continue
            result = parse_response({
                "custom_id": f"{review_id}-c{chunk}", "body": {"input": text},
            }, {
                "model": args.model,
                "status": "completed" if finish == "stop" else "incomplete",
                "incomplete_details": {"reason": finish},
                "usage": {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
                "output": [{"type": "message", "content": [{"type": "output_text", "text": raw}]}],
            })
            yield result

    refs = json.loads(args.references.read_text(encoding="utf-8"))
    classes = {key: set(map(tuple, labels)) for key, labels in refs["pilot"].items()}
    manual = {key: set(map(tuple, labels)) for key, labels in refs["manual"].items()}
    args.output.mkdir(parents=True, exist_ok=False)
    warmup = list(annotate([("warmup", 0, "The controls are responsive, but the game often crashes.")]))
    if warmup[0]["status"] != "ok":
        print(f"Warmup validation failed: {warmup[0]}", flush=True)
    totals = {
        "model": args.model, "dtype": args.dtype, "gpu": torch.cuda.get_device_name(0),
        "initialization_seconds": initialization, "backend": args.backend,
        "format": "compact" if args.compact else "short_quotes" if args.short_quotes else "full",
        "max_output": args.max_output,
    }
    for group in ("pilot", "speed"):
        data = load_rows(args.samples / f"{group}.jsonl")
        if group == "speed" and args.speed_limit is not None:
            data = random.Random(438).sample(data, args.speed_limit)
        chunks = [(r["review_id"], i, text) for r in data for i, text in enumerate(r["chunks"])]
        start = time.perf_counter()
        results = {r["custom_id"]: r for r in annotate(chunks)}
        elapsed = time.perf_counter() - start
        predictions = {}
        errors = Counter()
        with (args.output / f"{group}.jsonl").open("w", encoding="utf-8") as file:
            for row in data:
                pieces = [results[f"{row['review_id']}-c{i}"] for i in range(len(row["chunks"]))]
                failed = [piece["error"] for piece in pieces if piece["status"] == "error"]
                status = "error" if failed else "ok" if pieces else "blank"
                errors.update(failed)
                mentions = {}
                if status == "ok":
                    for piece in pieces:
                        for m in piece["mentions"]:
                            mentions.setdefault((m["aspect"], m["sentiment"]), m)
                    predictions[row["review_id"]] = set(mentions)
                record = {key: value for key, value in row.items() if key != "chunks"}
                record.update(status=status, mentions=list(mentions.values()), errors=failed)
                print(json.dumps(record, ensure_ascii=False), file=file)
        totals[group] = {
            "rows": len(data), "requests": len(chunks), "validated_reviews": len(predictions),
            "blanks": sum(not r["chunks"] for r in data), "errors_by_chunk": dict(errors),
            "no_opinion": sum(not pair for pair in predictions.values()),
            "seconds": elapsed, "rows_per_minute": len(data) * 60 / elapsed,
            "validated_rows_per_minute": len(predictions) * 60 / elapsed,
            "input_tokens": sum(r["input_tokens"] for r in results.values()),
            "output_tokens": sum(r["output_tokens"] for r in results.values()),
        }
        if group == "pilot":
            totals[group]["gpt6_luna_agreement"] = score(predictions, classes)
            totals[group]["manual_subset_agreement"] = score(predictions, manual)
        summary = json.dumps(totals, indent=2, ensure_ascii=False)
        (args.output / "summary.json").write_text(summary + "\n", encoding="utf-8")
        print(summary, flush=True)


if __name__ == "__main__":
    main()
