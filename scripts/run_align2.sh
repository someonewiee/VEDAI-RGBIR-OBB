#!/bin/bash
# 接力跑 A2 三个优化：warp_bidir（双向）→ warp_ms（多尺度）→ warp_sup（对齐监督）
cd /root/B1_ultralytics
export PYTHONPATH=/root/ultralytics-8.3.27
PY=/root/miniconda3/bin/python

echo "[relay] 开始 warp_bidir 训练"
rm -rf runs/vedai_mm_bidir
$PY train.py --use-obb --fs-mode hard --data data_vedai_mm_9cls.yaml --nc 9 --align-mode warp_bidir --name vedai_mm_bidir --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_mm_bidir.log 2>&1
echo "[relay] warp_bidir 完成"

echo "[relay] 开始 warp_ms 训练"
rm -rf runs/vedai_mm_ms
$PY train.py --use-obb --fs-mode hard --data data_vedai_mm_9cls.yaml --nc 9 --align-mode warp_ms --name vedai_mm_ms --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_mm_ms.log 2>&1
echo "[relay] warp_ms 完成"

echo "[relay] 开始 warp_sup 训练"
rm -rf runs/vedai_mm_sup
$PY train.py --use-obb --fs-mode hard --data data_vedai_mm_9cls.yaml --nc 9 --align-mode warp_sup --name vedai_mm_sup --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_mm_sup.log 2>&1
echo "[relay] warp_sup 完成"

echo "[relay] 全部完成"
