"""Summarize only fully committed result batches."""

import argparse
from collections import Counter
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("work", type=Path, nargs="?", default=Path(__file__).resolve().parent)
parser.add_argument("--pending", action="store_true", help="List staged batches eligible to resume.")
args = parser.parse_args()
work = args.work
inputs = {p.name for p in (work / "inputs").glob("block-*.jsonl.gz")}
outputs = {p.name for p in (work / "results").glob("block-*.jsonl.gz")}
stats = {name: json.loads((work / "results" / name.replace(".jsonl.gz", ".stats.json")).read_text())
         for name in outputs}
errors = Counter()
for block in stats.values():
    errors.update(block["errors"])
manifest = work / "inputs.complete"
assigned = json.loads(manifest.read_text()) if manifest.is_file() else None
starts = work / "starts.log"
completed = sum(block["rows"] for block in stats.values())
summary = {
    "staged_blocks": len(inputs), "committed_blocks": len(outputs), "uncommitted_blocks": len(inputs - outputs),
    "supervisor_start_times": starts.read_text().splitlines() if starts.is_file() else [],
    "assigned": assigned, "completed_unique": completed,
    "validated": sum(block["ok"] for block in stats.values()),
    "failed": sum(block["error"] for block in stats.values()),
    "errors": dict(errors),
}
if assigned:
    summary["remaining_unique"] = assigned["unique"] - completed
dispatches = [json.loads(path.read_text()) for path in (work / "local-dispatch").glob("*/assignment.json")]
if dispatches:
    delegated = set().union(*(record["names"] for record in dispatches))
    delegated_rows = sum(record["rows"] for record in dispatches)
    outstanding = delegated_rows - sum(stats[name]["rows"] for name in delegated & outputs)
    summary["delegated_to_local"] = {"blocks": len(delegated), "rows": delegated_rows, "unmerged_rows": outstanding}
    if assigned:
        summary["remaining_unique_on_markov"] = assigned["unique"] - completed - outstanding
if args.pending:
    summary["pending_blocks"] = sorted(inputs - outputs)
print(json.dumps(summary, indent=2))
