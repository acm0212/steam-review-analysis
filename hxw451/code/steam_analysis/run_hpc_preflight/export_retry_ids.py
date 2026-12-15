"""Export only original row IDs from committed first-pass validation failures."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys


def failed_rows(path):
    stats_path = path.with_name(path.name.replace(".jsonl.gz", ".stats.json"))
    expected = json.loads(stats_path.read_text())["error"]
    failed = []
    if expected:
        with gzip.open(path, "rb") as stream:
            for line in stream:
                if b'"status":"error"' in line:
                    result = json.loads(line)
                    if result["status"] == "error":
                        failed.append(int(result["review_id"].removeprefix("csv-")))
    if len(failed) != expected:
        raise RuntimeError(f"Failed row count does not match {stats_path}.")
    return failed


def export(out, runs):
    files = [path for run in runs for path in sorted((run / "results").glob("block-*.jsonl.gz"))]
    groups = {str(run): sum(p.parent.parent == run for p in files) for run in runs}
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "markov-failed.ids.gz"
    temp = archive.with_suffix(".part")
    count = 0
    with ProcessPoolExecutor(max_workers=4) as pool, gzip.open(temp, "wt", encoding="ascii", compresslevel=3) as compressed:
        for i, batch in enumerate(pool.map(failed_rows, files, chunksize=8), 1):
            compressed.writelines(f"{number}\n" for number in batch)
            count += len(batch)
            if i % 300 == 0:
                print(f"Read {i:,}/{len(files):,} committed blocks; indexed {count:,} failed rows.", flush=True)
    temp.replace(archive)
    meta = out / "markov-failed.json"
    tmp = meta.with_suffix(".tmp")
    tmp.write_text(json.dumps({"rows": count, "blocks_by_run": groups}) + "\n")
    tmp.replace(meta)
    print(meta.read_text(), flush=True)


if __name__ == "__main__":
    export(Path(sys.argv[1]), [Path(path) for path in sys.argv[2:]])
