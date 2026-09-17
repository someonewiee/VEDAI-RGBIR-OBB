#!/bin/bash
# 接力跑 A2 三个优化（修复版：bidir 用小 batch 避免 validate OOM + 显存碎片化优化）
cd /root/B1_ultralytics
export PYTHONPATH=/root/ultralytics-8.3.27
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128   # 减少显存碎片化，避免 validate NMS OOM
PY=/root/miniconda3/bin/python

echo "[relay] 开始 warp_bidir 训练（batch 16）"
rm -rf runs/vedai_mm_bidir
$PY train.py --use-obb --fs-mode hard --data data_vedai_mm_9cls.yaml --nc 9 --align-mode warp_bidir --name vedai_mm_bidir --epochs 100 --batch 16 --imgsz 640 --workers 4 > train_mm_bidir.log 2>&1
echo "[relay] warp_bidir 完成"

echo "[relay] 开始 warp_ms 训练（batch 24）"
rm -rf runs/vedai_mm_ms
$PY train.py --use-obb --fs-mode hard --data data_vedai_mm_9cls.yaml --nc 9 --align-mode warp_ms --name vedai_mm_ms --epochs 100 --batch 24 --imgsz 640 --workers 4 > train_mm_ms.log 2>&1
echo "[relay] warp_ms 完成"

echo "[relay] 开始 warp_sup 训练（batch 24）"
rm -rf runs/vedai_mm_sup
$PY train.py --use-obb --fs-mode hard --data data_vedai_mm_9cls.yaml --nc 9 --align-mode warp_sup --name vedai_mm_sup --epochs 100 --batch 24 --imgsz 640 --workers 4 > train_mm_sup.log 2>&1
echo "[relay] warp_sup 完成"

echo "[relay] 全部完成"
