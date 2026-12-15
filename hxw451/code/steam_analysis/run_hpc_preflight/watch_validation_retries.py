"""Monitor the transition and refill failed GPU workers from durable checkpoints."""

import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


TERMINAL = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "PREEMPTED", "DEADLINE"}
TAIL_JOBS = ("65841", "65842", "65843")
POOLS = {
    "class25t": ("gpu4090", 4, 6, "84G", "retry-ada"),
    "class23t": ("gpu2h100", 4, 4, "56G", "retry-mig"),
    "class24t": ("gpu2h100", 4, 4, "56G", "retry-mig"),
    "class18t": ("gpu2080", 2, 6, "36G", "retry-turing"),
    "class20t": ("gpu2080", 2, 6, "36G", "retry-turing"),
    "class17t": ("gpu2080", 2, 6, "36G", "retry-turing"),
    "class19t": ("gpu2080", 2, 6, "36G", "retry-turing"),
}
FALLBACK = {"class23t": ("class18t", "class20t"), "class24t": ("class17t", "class19t")}


def command(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=45).stdout.strip()


def atomic_text(path, content):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(content, encoding="utf-8")
    os.replace(temp, path)


def scheduler(ids):
    unique = sorted(set(ids))
    if not unique:
        return {}
    query = command("sacct", "-nPX", "-j", ",".join(unique), "-o", "JobIDRaw,State")
    return {job: state.split()[0].rstrip("+") for job, state in (line.split("|", 1) for line in query.splitlines())}


def summarize(run, cache):
    inputs = {p.name for p in (run / "inputs").glob("block-*.jsonl.gz")}
    outputs = {p.name for p in (run / "results").glob("block-*.jsonl.gz")}
    for name in outputs - cache.keys():
        meta = run / "results" / name.replace(".jsonl.gz", ".stats.json")
        cache[name] = json.loads(meta.read_text())
    records = [cache[name] for name in outputs]
    ready = run / "inputs.complete"
    return {"ready": ready.is_file(), "total": json.loads(ready.read_text())["unique"] if ready.is_file() else None,
            "staged_blocks": len(inputs), "done_blocks": len(outputs), "pending_staged_blocks": len(inputs - outputs),
            **{key: sum(r[key] for r in records) for key in ("rows", "ok", "error")}}


def reading(path):
    return path.read_text().strip().split(";", 1)[0] if path.is_file() else None


def launch(work, node, dependency=None, override=None):
    feature, tasks, cpus, memory, profile = POOLS[node]
    args = ["sbatch", "--parsable", "-A", "csds438", "-p", "markov_gpu", "--nodelist", node,
            "--constraint", feature, "--nodes=1", "--ntasks", str(tasks), "--cpus-per-task", str(cpus),
            "--mem", memory, "--gres", f"gpu:{tasks}", "--time=2-00:00:00", "--job-name=steam-validation-retry",
            "--output", str(work / "logs/allocation-%j.log")]
    if dependency:
        args.extend(("--dependency", f"afterok:{dependency}"))
    output = command(*args, str(work / "production_gpu.slurm"), str(work), override or profile)
    job = output.split(";", 1)[0]
    atomic_text(work / f"{node}.job", job + "\n")
    print(f"Submitted {node} {job}: {tasks} {feature} resources ({override or profile}).", flush=True)


def watch(work, tail):
    attempts_file = work / "monitor-restarts.json"
    retries = json.loads(attempts_file.read_text()) if attempts_file.exists() else {}
    cache, tail_cache = {}, {}
    previous_signature = None
    while True:
        now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
        stage = reading(work / "stage.job")
        smoke = {node: reading(work / f"{node}.smoke") for node in FALLBACK}
        gpu = {node: job for node in POOLS if (job := reading(work / f"{node}.job"))}
        underlying = [*TAIL_JOBS, *(j for j in smoke.values() if j), *gpu.values()]
        if stage:
            underlying.append(stage)
        states = scheduler(underlying)
        first, current = summarize(tail, tail_cache), summarize(work, cache)
        state = {"checked_at": now, "first_pass_tail": first, "retries_on_markov": current,
                 "tail_jobs": {job: states.get(job) for job in TAIL_JOBS},
                 "stage_job": {"id": stage, "state": states.get(stage)},
                 "h100_checks": {node: {"id": job, "state": states.get(job)} for node, job in smoke.items()},
                 "gpu_jobs": {node: {"id": job, "state": states.get(job)} for node, job in gpu.items()}}
        atomic_text(work / "progress.json", json.dumps(state, indent=2) + "\n")
        signature = (first["rows"], current["rows"], current["staged_blocks"], tuple(sorted(states.items())))
        if signature != previous_signature:
            print(json.dumps(state), flush=True)
            previous_signature = signature
        if current["ready"] and current["rows"] == current["total"]:
            if current["pending_staged_blocks"]:
                raise RuntimeError("The retry row count is complete with uncommitted blocks.")
            atomic_text(work / "retry.complete", json.dumps(current, indent=2) + "\n")
            return

        usable_stage = stage and states.get(stage) not in TERMINAL - {"COMPLETED"}
        if usable_stage:
            desired = {"class25t"}
            for node, job in smoke.items():
                status = states.get(job)
                if status == "COMPLETED" and retries.get(node, 0) < 2:
                    desired.add(node)
                elif status in TERMINAL or retries.get(node, 0) >= 2:
                    desired.update(FALLBACK[node])
            dependency = None if current["ready"] else stage
            for node in sorted(desired):
                job = gpu.get(node)
                if job is None:
                    launch(work, node, dependency)
                    continue
                phase = states.get(job)
                if not current["ready"] or phase not in TERMINAL:
                    continue
                if not current["pending_staged_blocks"] or retries.get(node, 0) >= 2:
                    continue
                if phase == "COMPLETED" and current["pending_staged_blocks"] < 24:
                    continue
                retries[node] = retries.get(node, 0) + 1
                override = "retry-mig" if node == "class25t" and phase != "COMPLETED" else None
                launch(work, node, override=override)
                atomic_text(attempts_file, json.dumps(retries, indent=2) + "\n")
        time.sleep(30)


if __name__ == "__main__":
    root, tail_run = (Path(arg) for arg in sys.argv[1:])
    with (root / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (root / "retry.complete").is_file():
            try:
                watch(root, tail_run)
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Monitor command failed; retrying after 30 seconds: {error}", flush=True)
                time.sleep(30)
