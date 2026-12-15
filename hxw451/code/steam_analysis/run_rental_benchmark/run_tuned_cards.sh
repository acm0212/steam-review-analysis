#!/usr/bin/env bash
set -euo pipefail

work=/root/autodl-tmp/steam-speed-benchmark-v1
run=$1
shift
python="$work/.venv-mirror/bin/python"

if ! nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1 > 100 || $2 > 0 {busy=1} END {exit busy || NR != 8}'; then
    echo 'Eight idle GPUs are required for this benchmark.'
    exit 2
fi

export PATH="/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
export HF_HOME="$work/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
export TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/cache" TRITON_CACHE_DIR="$work/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$work/cache/inductor" CUDA_CACHE_PATH="$work/cache/cuda"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=2

pids=()
trap 'for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done' EXIT
echo "Eight-card benchmark directory: $run"
for gpu in {0..7}; do
    folder="$run/gpu-$gpu"
    mkdir "$folder"
    CUDA_VISIBLE_DEVICES="$gpu" VLLM_CACHE_ROOT="$folder/vllm-cache" "$python" -u "$run/compare_configs.py" \
        --model "$work/model" --sample "$work/samples/gpu-$gpu.jsonl" \
        --warmup "$work/samples/speed.jsonl" --out "$folder" --start-file "$run/start" "$@" \
        > "$folder/worker.log" 2>&1 &
    pids+=("$!")
done

deadline=$((SECONDS + 300))
while true; do
    ready=0
    for gpu in {0..7}; do
        if ! kill -0 "${pids[$gpu]}" 2>/dev/null; then
            tail -n 30 "$run/gpu-$gpu/worker.log"
            exit 1
        fi
        if [[ -f "$run/gpu-$gpu/ready" ]]; then ready=$((ready + 1)); fi
    done
    if [[ $ready -eq 8 ]]; then break; fi
    if [[ $SECONDS -ge $deadline ]]; then
        echo 'Timed out waiting for eight workers to warm up.'
        exit 1
    fi
    sleep 1
done
"$python" -c 'import time; print(time.perf_counter() + 0.5)' > "$run/start.tmp"
mv "$run/start.tmp" "$run/start"
echo 'All eight GPUs warmed up. Timing the shared 49,152-review run.'

for gpu in {0..7}; do
    if ! wait "${pids[$gpu]}"; then
        tail -n 30 "$run/gpu-$gpu/worker.log"
        exit 1
    fi
    printf 'GPU %s finished\n' "$gpu"
done
trap - EXIT

"$python" - "$run" <<'PY'
from collections import Counter
import json
from pathlib import Path
import sys

folder = Path(sys.argv[1])
workers = [json.loads((folder / f"gpu-{gpu}" / "metrics.json").read_text()) for gpu in range(8)]
seconds = max(worker["finished_at"] for worker in workers) - float((folder / "start").read_text())
totals = {key: sum(worker[key] for worker in workers) for key in (
    "rows", "blanks", "validated", "failed", "input_tokens", "output_tokens", "retry_requests", "retry_passes",
)}
errors = Counter()
for worker in workers:
    errors.update(worker["errors"])
summary = {
    "config": workers[0]["config"],
    "seconds": seconds,
    **totals,
    "rows_per_minute": totals["rows"] * 60 / seconds,
    "validated_per_minute": totals["validated"] * 60 / seconds,
    "validated_fraction_nonblank": totals["validated"] / (totals["rows"] - totals["blanks"]),
    "errors": dict(errors),
    "workers": workers,
}
payload = json.dumps(summary, indent=2) + "\n"
(folder / "summary.json").write_text(payload)
print(json.dumps({key: value for key, value in summary.items() if key != "workers"}, indent=2))
PY
