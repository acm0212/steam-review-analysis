"""Gate Qwen3-8B retries on the previous completion marker and supervise Slurm workers."""

from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from stronger_retry_data import stage
from transfer_local_validation import atomic_json
from watch_validation_retries import TERMINAL, command, scheduler, summarize


POOLS = {
    "class25t": ("gpu4090", 6, "84G", ("stronger-ada", "stronger-awq")),
    "class23t": ("gpu2h100", 4, "56G", ("stronger-mig", "stronger-mig")),
    "class24t": ("gpu2h100", 4, "56G", ("stronger-mig", "stronger-mig")),
}


def submit(work, node, phase, config):
    constraint, cpus, memory, profiles = POOLS[node]
    candidate = config["candidate"]
    trial = phase == "trial"
    slots = 1 if trial else 4
    mode = "trial" if trial else "run"
    name = f"steam-q8-{node}-{mode}-{candidate}-{config['starts']}"
    already = command("squeue", "-h", "-u", os.environ["USER"], "-n", name, "-o", "%A").splitlines()
    if len(already) > 1:
        raise RuntimeError(f"Multiple live jobs share {name}.")
    if already:
        return already[0]
    job = command(
        "sbatch", "--parsable", "-A", "csds438", "-p", "markov_gpu", "--nodelist", node,
        "--constraint", constraint, "--nodes=1", "--ntasks", str(slots), "--cpus-per-task", str(cpus),
        "--mem", "24G" if trial else memory, "--gres", f"gpu:{slots}", "--time", "01:30:00" if trial else "2-00:00:00",
        "--job-name", name, "--output", str(work / "logs/allocation-%j.log"),
        str(work / "production_gpu.slurm"), str(work), profiles[candidate], mode,
    ).split(";", 1)[0]
    print(f"Submitted {node} {phase} {job} ({profiles[candidate]}, {slots} GPU resources).", flush=True)
    return job


def state_for(work, pools, states, summary):
    return {
        "checked_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "stronger_retry": summary,
        "nodes": {node: {**config, "trial_state": states.get(config["trial"]), "worker_state": states.get(config["run"])}
                  for node, config in pools.items()},
        "source": json.loads((work / "inputs.complete").read_text()),
    }


def advance(config):
    config.update(candidate=config["candidate"] + 1, trial=None, run=None, starts=0)


def monitor(work):
    control = work / "scheduled-jobs.json"
    config = json.loads(control.read_text()) if control.exists() else {
        node: {"candidate": 0, "trial": None, "run": None, "starts": 0} for node in POOLS
    }
    cache = {}
    status = work / "progress.json"
    while True:
        active = [job for node in config.values() for key in ("trial", "run") if (job := node[key])]
        states = scheduler(active)
        result = summarize(work, cache)
        atomic_json(status, state_for(work, config, states, result))
        if result["total"] == result["rows"] and not result["pending_staged_blocks"]:
            atomic_json(work / "stronger.complete", result)
            print(json.dumps(result), flush=True)
            return
        if (work / "STOP").exists():
            print("Stronger-model queue stopped.", flush=True)
            return

        viable = False
        for node, entry in config.items():
            profiles = POOLS[node][3]
            if entry["candidate"] >= len(profiles):
                continue
            viable = True
            if not entry["trial"]:
                entry["trial"] = submit(work, node, "trial", entry)
            elif states.get(entry["trial"]) in TERMINAL:
                trial_result = work / "trials" / f"trial-{entry['trial']}.stats.json"
                if states[entry["trial"]] != "COMPLETED" or not trial_result.is_file():
                    print(f"Trial for {node} did not complete: {entry['trial']} ({states[entry['trial']]}).", flush=True)
                    advance(entry)
                else:
                    worker_state = states.get(entry["run"])
                    if entry["run"] and worker_state not in TERMINAL:
                        continue
                    if result["pending_staged_blocks"] < 12 and any(
                        states.get(other["run"]) in ("RUNNING", "COMPLETING") for other in config.values()
                    ):
                        continue
                    if entry["starts"] >= 3:
                        advance(entry)
                    else:
                        entry["run"] = submit(work, node, "run", entry)
                        entry["starts"] += 1
            atomic_json(control, config)
        if not viable:
            raise RuntimeError("All stronger-model GPU configurations exhausted their trials or restart attempts.")
        time.sleep(30)


if __name__ == "__main__":
    work, previous = map(Path, sys.argv[1:3])
    with (work / "monitor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (previous / "retry.complete").is_file():
            raise RuntimeError("The previous stage has no verified completion marker.")
        stage(previous, work)
        while not (work / "stronger.complete").is_file():
            try:
                monitor(work)
                break
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Temporary scheduling or storage error: {error}", flush=True)
                time.sleep(30)
