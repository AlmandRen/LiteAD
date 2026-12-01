#!/usr/bin/env bash
# 容量扫描并行调度：按 (配置, 种子) 启动独立进程，已完成的配置自动跳过。
set -u
cd "$(dirname "$0")/.."

DATASET="$1"
CONFIGS="$2"   # 逗号分隔，如 128 或 128x2（128=hidden128/layer1，128x2=锚点）
SEEDS="$3"     # 逗号分隔，如 2024,2025,2026

PY="/d/python/python"
export OMP_NUM_THREADS=1
export PYTHONPATH="D:/torch_new2"
mkdir -p logs_par

pids=""
IFS=',' read -ra cfg_arr <<< "$CONFIGS"
IFS=',' read -ra seed_arr <<< "$SEEDS"
for cfg in "${cfg_arr[@]}"; do
  for seed in "${seed_arr[@]}"; do
    echo "[启动] $DATASET config=$cfg seed=$seed"
    "$PY" tools/capacity_saturation_scan.py --dataset "$DATASET" --full \
      --configs "$cfg" --seeds "$seed" --threads 1 --quiet \
      > "logs_par/${DATASET}_${cfg}_s${seed}.log" 2>&1 &
    pids="$pids $!"
  done
done
echo "[等待] 进程: $pids"
wait $pids
echo "[完成] $DATASET 全部并行任务结束"
