#!/usr/bin/env bash
set -euo pipefail
umask 077

work=$1
profile=${2:-modern}
mode=${3:-run}
module load Python/3.11.5-GCCcore-13.2.0
node=${SLURMD_NODENAME:-$HOSTNAME}
override="$work/deadline-profiles/$node"
if [[ "$profile" == stronger-mig && "$mode" == run && -f "$override" ]]; then
    if [[ $(<"$override") == compact-4b ]]; then profile=deadline-mig; fi
fi
local_work="/tmp/steam-prod-$USER"
mkdir -p "$local_work"
test -O "$local_work"
existing="${STEAM_RUNTIME:-$local_work}"
model_repo=Qwen/Qwen3-1.7B
case "$profile" in
    retry-ada) model_repo=Qwen/Qwen3-4B ;;
    retry-mig|retry-turing|deadline-mig) model_repo=Qwen/Qwen3-4B-AWQ ;;
    stronger-ada) model_repo=Qwen/Qwen3-8B ;;
    stronger-awq|stronger-mig) model_repo=Qwen/Qwen3-8B-AWQ ;;
esac

export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2 VLLM_USE_V1=1
export TMPDIR="$local_work/tmp-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
python_for() {
    local binary="$1/venv/bin/python"
    [ -x "$binary" ] && "$binary" -c 'from importlib.metadata import version; assert version("vllm") == "0.10.2"' 2>/dev/null
}
if python_for "$existing"; then
    runtime="$existing"
elif python_for "$local_work"; then
    runtime="$local_work"
else
    runtime="$local_work"
    df -h "$runtime"
    export XDG_CACHE_HOME="$runtime/setup-cache" PIP_NO_CACHE_DIR=1
    python -m venv "$runtime/venv"
    "$runtime/venv/bin/python" -m pip install --progress-bar off 'vllm==0.10.2' 'transformers>=4.55.2,<5'
fi

python_path="$runtime/venv/bin/python"
hf_home="$existing/hf"
if [[ ! -d "$hf_home" ]]; then hf_home="$local_work/hf"; fi
export HF_HOME="$hf_home"

local_model() {
    HF_HUB_OFFLINE=1 "$python_path" - "$model_repo" <<'PY'
import json
from pathlib import Path
import sys
from huggingface_hub import snapshot_download

model = Path(snapshot_download(sys.argv[1], local_files_only=True))
index = model / "model.safetensors.index.json"
weights = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {p.name for p in model.glob("*.safetensors")}
assert weights and all((model / file).stat().st_size > 0 for file in weights)
assert (model / "tokenizer.json").stat().st_size > 0
print(model)
PY
}
if ! model=$(local_model 2>/dev/null); then
    export HF_HOME="$local_work/hf"
    if ! model=$(local_model 2>/dev/null); then
        if [[ "$profile" == stronger-* ]]; then
            min_free_kib=8388608
            if [[ "$profile" == stronger-ada ]]; then min_free_kib=20971520; fi
            free_kib=$(df -Pk "$local_work" | awk 'NR == 2 {print $4}')
            if (( free_kib < min_free_kib )); then
                echo "Model cache needs $min_free_kib KiB available on $node; found $free_kib." >&2
                exit 1
            fi
        fi
        "$runtime/venv/bin/hf" download "$model_repo" --include '*.safetensors' '*.json' '*.jinja' '*.txt'
        model=$(local_model)
    fi
fi
export HF_HUB_OFFLINE=1
echo "Allocation $SLURM_JOB_ID on $node, runtime $runtime, model $model"

worker_options=(--eager --max-seqs 192 --max-batched-tokens 16384 --gpu-utilization 0.88 --check-one-gpu)
if [[ "$profile" == rtx2080 ]]; then
    export VLLM_USE_V1=0
    worker_options=(--eager --max-seqs 32 --max-batched-tokens 16384 --gpu-utilization 0.88
                    --check-one-gpu --dtype half --no-prefix-cache)
fi
if [[ "$profile" == retry-mig ]]; then
    worker_options=(--eager --max-seqs 80 --max-batched-tokens 8192 --gpu-utilization 0.88
                    --check-one-gpu --dtype half)
fi
if [[ "$profile" == retry-turing ]]; then
    export VLLM_USE_V1=0
    worker_options=(--eager --max-seqs 40 --max-batched-tokens 16384 --gpu-utilization 0.88
                    --check-one-gpu --dtype half --no-prefix-cache)
fi
if [[ "$profile" == stronger-* ]]; then
    worker_options=(--eager --max-seqs 96 --max-batched-tokens 16384 --gpu-utilization 0.91
                    --check-one-gpu --model-label "$model_repo")
fi
if [[ "$profile" == stronger-awq || "$profile" == stronger-mig ]]; then
    worker_options+=(--dtype half)
fi
if [[ "$profile" == stronger-mig ]]; then
    worker_options=(--eager --max-seqs 64 --max-batched-tokens 8192 --gpu-utilization 0.91
                    --check-one-gpu --dtype half --model-label "$model_repo")
fi
if [[ "$profile" == deadline-mig ]]; then
    worker_options=(--eager --max-seqs 80 --max-batched-tokens 8192 --gpu-utilization 0.88
                    --check-one-gpu --dtype half --compact-deadline --max-output 224
                    --model-label "$model_repo:compact-2")
fi
if [[ "$mode" == smoke ]]; then
    worker_options+=(--initialize-only)
fi
if [[ "$mode" == trial ]]; then
    worker_options+=(--trial-input "$work/trial-input.jsonl.gz")
fi

srun --ntasks="$SLURM_NTASKS" --gpus-per-task=1 --gpu-bind=single:1 \
    --output="$work/logs/gpu-%j-%t.log" --error="$work/logs/gpu-%j-%t.log" \
    bash -c '
set -euo pipefail
work=$1; python_path=$2; model=$3; local_work=$4
shift 4
cache="$local_work/cache-$SLURM_JOB_ID-$SLURM_LOCALID"
mkdir -p "$cache"
export XDG_CACHE_HOME="$cache" VLLM_CACHE_ROOT="$cache/vllm"
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" CUDA_CACHE_PATH="$cache/cuda"
if [[ "${CUDA_VISIBLE_DEVICES:-}" == MIG-* && -f "$work/mig_runtime/sitecustomize.py" ]]; then
    export PYTHONPATH="$work/mig_runtime${PYTHONPATH:+:$PYTHONPATH}"
fi
exec "$python_path" -u "$work/production_worker.py" --work "$work" --model "$model" \
    --gpu "$SLURM_LOCALID" "$@"
' _ "$work" "$python_path" "$model" "$local_work" "${worker_options[@]}"
