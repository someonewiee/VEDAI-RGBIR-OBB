#!/bin/bash
# VEDAI 单模态：先 HBB 后 OBB
cd /root/B1_ultralytics
export PYTHONPATH=/root/ultralytics-8.3.27
PY=/root/miniconda3/bin/python

echo "[$(date)] 开始 HBB"
rm -rf runs_vedai/vedai_hbb
$PY train_vedai_single.py --mode hbb --name vedai_hbb --epochs 100 > train_vedai_hbb.log 2>&1
echo "[$(date)] HBB 完成"

echo "[$(date)] 开始 OBB"
rm -rf runs_vedai/vedai_obb
$PY train_vedai_single.py --mode obb --name vedai_obb --epochs 100 > train_vedai_obb.log 2>&1
echo "[$(date)] OBB 完成"
