#!/bin/bash
# VEDAI RGB 单模态：HBB（水平框基线）vs OBB（旋转框改进）接力训练
cd /root/B1_ultralytics
export PYTHONPATH=/root/ultralytics-8.3.27

echo "[$(date '+%F %T')] 开始 HBB" >> relay_vedai.log
/root/miniconda3/bin/python train_vedai_single.py --mode hbb --name vedai_hbb --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_vedai_hbb.log 2>&1
echo "[$(date '+%F %T')] HBB 完成" >> relay_vedai.log

echo "[$(date '+%F %T')] 开始 OBB" >> relay_vedai.log
/root/miniconda3/bin/python train_vedai_single.py --mode obb --name vedai_obb --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_vedai_obb.log 2>&1
echo "[$(date '+%F %T')] OBB 完成" >> relay_vedai.log

echo "[$(date '+%F %T')] 全部完成" >> relay_vedai.log
