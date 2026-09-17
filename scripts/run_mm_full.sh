#!/bin/bash
# VEDAI 官方 RGB+IR 下载完成后的自动接力：解压 -> 转换 -> 多模态 OBB 训练
cd /root/autodl-tmp/vedai_official

echo "[$(date '+%F %T')] 等待下载完成..." >> /root/B1_ultralytics/relay_mm.log

# 等待两个分卷都下载完成（wget 进程结束 + 文件大小达标）
while true; do
    if ! pgrep -f "wget.*Vehicules512" > /dev/null; then
        s1=$(stat -c %s Vehicules512.tar.001 2>/dev/null || echo 0)
        s2=$(stat -c %s Vehicules512.tar.002 2>/dev/null || echo 0)
        # 667MB=699400192, 566MB=593494016（留 1% 余量）
        if [ "$s1" -gt 690000000 ] && [ "$s2" -gt 587000000 ]; then
            echo "[$(date '+%F %T')] 下载完成 (tar.001=$s1, tar.002=$s2)" >> /root/B1_ultralytics/relay_mm.log
            break
        else
            echo "[$(date '+%F %T')] 下载未完整 (tar.001=$s1, tar.002=$s2)，继续等待" >> /root/B1_ultralytics/relay_mm.log
            sleep 60
        fi
    else
        sleep 30
    fi
done

# 解压（tar 分卷自动拼接）
echo "[$(date '+%F %T')] 解压 Vehicules512..." >> /root/B1_ultralytics/relay_mm.log
cat Vehicules512.tar.001 Vehicules512.tar.002 | tar -x 2>> /root/B1_ultralytics/relay_mm.log
echo "[$(date '+%F %T')] 解压完成，图像数: $(ls Vehicules512/*_co.png 2>/dev/null | wc -l)" >> /root/B1_ultralytics/relay_mm.log

# 转换数据
cd /root/B1_ultralytics
echo "[$(date '+%F %T')] 转换多模态数据..." >> relay_mm.log
/root/miniconda3/bin/python convert_vedai_mm.py --src /root/autodl-tmp/vedai_official --dst data/VEDAI_mm >> relay_mm.log 2>&1
echo "[$(date '+%F %T')] 转换完成" >> relay_mm.log

# 启动多模态 OBB 训练
echo "[$(date '+%F %T')] 启动多模态 OBB 训练" >> relay_mm.log
export PYTHONPATH=/root/ultralytics-8.3.27
/root/miniconda3/bin/python train.py --use-obb --fs-mode hard --data data_vedai_mm.yaml --nc 1 --name vedai_mm_obb --epochs 100 --batch 32 --imgsz 640 --workers 4 > train_vedai_mm.log 2>&1
echo "[$(date '+%F %T')] 多模态 OBB 训练完成" >> relay_mm.log
