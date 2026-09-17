#!/bin/bash
# hard 基线完成后，自动接力 soft_v1 训练
cd /root/B1_ultralytics
export PYTHONPATH=/root/ultralytics-8.3.27
PY=/root/miniconda3/bin/python

echo "[$(date)] 接力脚本启动，等待 hard 训练完成..."
# 最多等 5 小时（300 * 60s）
for i in $(seq 1 300); do
    if ! pgrep -f "train.py --fs-mode hard --name hard_baseline" > /dev/null 2>&1; then
        echo "[$(date)] hard 训练已完成，开始 soft_v1"
        break
    fi
    sleep 60
done

# 启动 soft_v1
rm -rf runs/soft_v1 train_soft_v1.log
$PY train.py --fs-mode soft_v1 --name soft_v1 --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_soft_v1.log 2>&1
echo "[$(date)] soft_v1 训练完成"
