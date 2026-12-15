from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys

try:
    from orjson import loads
except ImportError:
    from json import loads


def read_block(path):
    coverage = Counter()
    aspects = Counter()
    by_genre = defaultdict(Counter)
    with gzip.open(path, "rb") as stream:
        for line in stream:
            review = loads(line)
            coverage["rows"] += 1
            if review["status"] != "ok":
                coverage["errors"] += 1
                continue
            coverage["ok"] += 1
            items = review["aspects"]
            if items:
                coverage["with_mentions"] += 1
            if any(item["aspect"] not in ("overall", "other") for item in items):
                coverage["with_specific"] += 1
            genres = set(review["genres"])
            for genre in genres:
                by_genre[genre]["ok"] += 1
            for item in items:
                aspect = item["aspect"]
                for mood in ("praise", "criticism"):
                    if item[mood]:
                        key = f"{aspect}.{mood}"
                        aspects[key] += 1
                        for genre in genres:
                            by_genre[genre][key] += 1
    return coverage, aspects, dict(by_genre)


def main(out, workers, sources):
    sources = [Path(source) for source in sources]
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for source in sources:
            files = sorted(source.glob("block-*.jsonl.gz"))
            if not files:
                raise RuntimeError(f"No committed result blocks in {source}")
            coverage, aspects, genres = Counter(), Counter(), defaultdict(Counter)
            for number, (counts, mentions, genre_rows) in enumerate(pool.map(read_block, files, chunksize=8), 1):
                coverage.update(counts)
                aspects.update(mentions)
                for genre, tally in genre_rows.items():
                    genres[genre].update(tally)
                if number % 500 == 0:
                    print(f"{source.parent.name}: {number}/{len(files)} blocks", flush=True)
            results[source.parent.name] = {"blocks": len(files), "coverage": coverage, "aspects": aspects, "genres": genres}
            print(f"{source.parent.name}: {coverage}", flush=True)
    out = Path(out)
    temp = out.with_suffix(".tmp")
    temp.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    temp.replace(out)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3:])
