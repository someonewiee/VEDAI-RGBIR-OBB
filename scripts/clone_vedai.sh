#!/bin/bash
# 反复重试 clone VEDAI，直到成功（网络不稳定时用）
cd /root/autodl-tmp
source /etc/network_turbo

for i in $(seq 1 30); do
    echo "[$(date)] 尝试 $i ..."
    rm -rf VEDAI_repo
    git clone --depth 1 https://github.com/liaoxuanzhi/VEDAI.git VEDAI_repo >> vedai_clone_retry.log 2>&1
    if [ -d "VEDAI_repo/image_512" ] && [ "$(ls VEDAI_repo/image_512 2>/dev/null | wc -l)" -gt 100 ]; then
        echo "[$(date)] clone 成功！"
        break
    fi
    echo "[$(date)] 失败，等待 10s 重试..."
    sleep 10
done
echo "[$(date)] 脚本结束"
