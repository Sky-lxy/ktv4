source "$HOME/qwen-campus/npu-venv/bin/activate"
source "$HOME/Ascend/ascend-toolkit/set_env.sh"
export KTV4_MODEL_PATH=/mnt/ktv4-data/linxy/DeepSeek-V4-Flash-w8a8-mtp ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export ASCEND_CACHE_PATH="$HOME/ds-v4-flash/experiments/request-slot-RgwxNE/candidate/cache"
export KTV4_WARMUP_REPEATS=1 KTV4_M_BUCKET=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 HCCL_EXEC_TIMEOUT=1200

