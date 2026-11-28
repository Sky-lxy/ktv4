#!/usr/bin/env bash
set -eo pipefail
root=$(cd "$(dirname "$0")" && pwd)
mode=${1:-smoke}
case "$mode" in build|smoke|formal) ;; *) echo "usage: bash run.sh {build|smoke|formal}" >&2; exit 2 ;; esac
source "${KTV4_VENV:-$HOME/qwen-campus/npu-venv}/bin/activate"
source "${KTV4_CANN_ENV:-$HOME/Ascend/ascend-toolkit/set_env.sh}"
export PYTHONPATH="$root/.deps${PYTHONPATH:+:$PYTHONPATH}"
if [[ $mode == build ]]; then exec python "$root/build.py"; fi
for lib in sink libmoe moe bridge; do
    [[ -s "$root/build/$lib.so" ]] || { echo "Missing $lib.so; run bash run.sh build first" >&2; exit 1; }
done
export KTV4_MODEL_PATH="${KTV4_MODEL_PATH:-/mnt/ktv4-data/linxy/DeepSeek-V4-Flash-w8a8-mtp}"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 R4_ROOT="$root/build" R6_GE_CONFIG=static
export R10_LAYERS=3 R10_POLICY=membind OMP_NUM_THREADS=44 OMP_WAIT_POLICY=PASSIVE
export GOMP_SPINCOUNT=INFINITE KTV4_M_BUCKET=0 OPENBLAS_NUM_THREADS=1 HCCL_DETERMINISTIC=true
export HCCL_EXEC_TIMEOUT=1200 KTV4_WARMUP_REPEATS=1 R12_MODE="$mode"
export ASCEND_CACHE_PATH="${R12_CACHE_PATH:-$root/cache}"
state=$(npu-smi info)
for card in 0 1 2 3; do
    grep -q "No running processes found in NPU $card " <<<"$state" || { echo "NPU $card is occupied" >&2; exit 1; }
done
mkdir -p "$root/runs" "$ASCEND_CACHE_PATH"
job=$(mktemp -d "$root/runs/job-XXXXXXXX")
mkdir -p "$job/candidate/run" "$job/candidate/cache" "$job/results"
cp -R "$root/app" "$job/candidate/"
cp "$root/build/"{bridge,moe,libmoe}.so "$job/candidate/app/"
cd "$job"
echo "Results and worker.log: $job"
exec python -u "$root/resident.py"
