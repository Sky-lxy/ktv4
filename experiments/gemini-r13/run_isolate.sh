#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source ../gemini-r4/environment.sh
export PYTHONPATH="$PWD:$PWD/R12_BASE/app:$PWD/../gemini-r4/isolated_deps:${PYTHONPATH:-}"
export R4_ROOT="$(realpath ../gemini-r4)" R6_GE_CONFIG=static HCCL_DETERMINISTIC=true R10_POLICY=membind OMP_NUM_THREADS=44
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=INFINITE ASCEND_CACHE_PATH="$PWD/cache" KTV4_M_BUCKET=0
mkdir -p cache
npu-smi info > before_isolate.txt
for i in 0 1 2 3; do grep -q "No running processes found in NPU $i " before_isolate.txt; done
trap 'npu-smi info >after_isolate.txt' EXIT
python -m torch.distributed.run --standalone --nproc-per-node=4 ../gemini-r12/bound.py isolate13.py

