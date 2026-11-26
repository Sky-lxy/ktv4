#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
variant=${1:?}
case "$variant" in baseline|hccl|gloo|profile) ;; *) exit 2;; esac
root=$PWD
work=$(mktemp -d "$root/${variant}-XXXXXX")
echo "$work" > "$root/latest-$variant"
mkdir -p "$work/candidate/"{run,cache}
if [[ $variant == baseline ]]; then src=base; else src=app; fi
cp -r "$root/$src" "$work/candidate/app"
cp "$root/"{request_once,resident_request}.py "$work/"
if [[ $variant == profile ]]; then python3 "$root/profile_compare.py" "$work"; fi
cd "$work"
source "$HOME/qwen-campus/npu-venv/bin/activate"
source "$HOME/Ascend/ascend-toolkit/set_env.sh"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 KTV4_MODEL_PATH=/mnt/ktv4-data/linxy/DeepSeek-V4-Flash-w8a8-mtp
export ASCEND_CACHE_PATH="$HOME/ds-v4-flash/experiments/request-slot-RgwxNE/candidate/cache"
export KTV4_M_BUCKET=0 KTV4_WARMUP_REPEATS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 HCCL_EXEC_TIMEOUT=1200
export KTV4_PCI_BUSES=0000:c1:00.0,0000:81:00.0,0000:41:00.0,0000:01:00.0
export KTV4_REDUCE=hccl
[[ $variant != gloo ]] || export KTV4_REDUCE=gloo
[[ $variant != profile ]] || export KTV4_TIMING=1
npu-smi info > devices-before.txt
for i in 0 1 2 3; do grep -q "No running processes found in NPU $i " devices-before.txt; done
trap 'npu-smi info > devices-after.txt' EXIT
python -u resident_request.py > benchmark.log 2>&1
