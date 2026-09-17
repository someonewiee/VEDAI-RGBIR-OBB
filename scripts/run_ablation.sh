#!/bin/bash
# CSIFF 消融实验接力：none（无融合）→ no_sfp → no_dfp（full 已有 0.707）
cd /root/B1_ultralytics
export PYTHONPATH=/root/ultralytics-8.3.27

for abl in none no_sfp no_dfp; do
    echo "[$(date '+%F %T')] 开始消融 $abl" >> relay_ablation.log
    /root/miniconda3/bin/python train.py --use-obb --fs-mode hard --ablation $abl \
        --data data_vedai_mm.yaml --nc 1 --name vedai_mm_${abl} \
        --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_mm_${abl}.log 2>&1
    echo "[$(date '+%F %T')] 消融 $abl 完成" >> relay_ablation.log
done

echo "[$(date '+%F %T')] 全部消融完成" >> relay_ablation.log
