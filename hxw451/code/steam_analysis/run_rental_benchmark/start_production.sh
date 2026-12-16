#!/usr/bin/env bash
set -euo pipefail

work=$1
bench=/root/autodl-tmp/steam-speed-benchmark-v1
mkdir -p "$work"/{inputs,results,logs,locks}
exec 9>"$work/job.lock"
flock -n 9 || { echo 'A supervisor already owns this queue.'; exit 1; }
[[ ! -e "$work/STOP" ]] || { echo 'STOP is set.'; exit 1; }
if ! nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1 > 100 || $2 > 0 {busy=1} END {exit busy || NR != 8}'; then
    echo 'Expected eight idle GPUs.'
    exit 1
fi

export PATH="/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"
export HF_HOME="$bench/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
export TMPDIR="$bench/tmp" XDG_CACHE_HOME="$bench/cache" TRITON_CACHE_DIR="$bench/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$bench/cache/inductor" CUDA_CACHE_PATH="$bench/cache/cuda"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2 MAX_JOBS=4 TORCHINDUCTOR_COMPILE_THREADS=2

date -Is >> "$work/starts.log"
pids=()
for gpu in {0..7}; do
    (
        export CUDA_VISIBLE_DEVICES="$gpu"
        export VLLM_CACHE_ROOT="${STEAM_CACHE_DIR:-$bench/cache}/gpu-$gpu/vllm-cache"
        mkdir -p "$VLLM_CACHE_ROOT"
        for attempt in {1..3}; do
            if "$bench/.venv-mirror/bin/python" -u "$work/production_worker.py" \
                --work "$work" --model "$bench/model" --gpu "$gpu"; then
                exit 0
            fi
            printf '%s GPU %s worker attempt %s failed\n' "$(date -Is)" "$gpu" "$attempt"
            [[ ! -e "$work/STOP" ]] || exit 0
            sleep 15
        done
        exit 1
    ) >> "$work/logs/gpu-$gpu.log" 2>&1 &
    pids+=("$!")
done

failed=0
for gpu in {0..7}; do
    wait "${pids[$gpu]}" || { printf 'GPU %s stopped after retries\n' "$gpu"; failed=1; }
done
exit "$failed"
