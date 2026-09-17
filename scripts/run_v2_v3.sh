#!/bin/bash
# 顺序跑 soft_v2（每通道阈值）和 soft_v3（门控网络）
cd /root/B1_ultralytics
export PYTHONPATH=/root/ultralytics-8.3.27
PY=/root/miniconda3/bin/python

echo "[$(date)] 开始 soft_v2"
rm -rf runs/soft_v2 train_soft_v2.log
$PY train.py --fs-mode soft_v2 --name soft_v2 --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_soft_v2.log 2>&1
echo "[$(date)] soft_v2 完成"

echo "[$(date)] 开始 soft_v3"
rm -rf runs/soft_v3 train_soft_v3.log
$PY train.py --fs-mode soft_v3 --name soft_v3 --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_soft_v3.log 2>&1
echo "[$(date)] soft_v3 完成"
