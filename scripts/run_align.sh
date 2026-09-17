#!/bin/bash
# 接力跑 A1（deform）→ A2（warp），对比 baseline（none，78.6%）
cd /root/B1_ultralytics
export PYTHONPATH=/root/ultralytics-8.3.27
PY=/root/miniconda3/bin/python

echo "[relay] 开始 A1 deform 训练"
rm -rf runs/vedai_mm_deform
$PY train.py --use-obb --fs-mode hard --data data_vedai_mm_9cls.yaml --nc 9 --align-mode deform --name vedai_mm_deform --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_mm_deform.log 2>&1
echo "[relay] A1 deform 完成"

echo "[relay] 开始 A2 warp 训练"
rm -rf runs/vedai_mm_warp
$PY train.py --use-obb --fs-mode hard --data data_vedai_mm_9cls.yaml --nc 9 --align-mode warp --name vedai_mm_warp --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_mm_warp.log 2>&1
echo "[relay] A2 warp 完成"

echo "[relay] 全部完成"
