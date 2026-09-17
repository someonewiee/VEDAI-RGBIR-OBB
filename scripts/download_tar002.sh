#!/bin/bash
# VEDAI tar.002 分片并行下载（Range 支持，4 连接加速 + 自动重试）
cd /root/autodl-tmp/vedai_official

pkill -9 -f "wget.*Vehicules512" 2>/dev/null
sleep 2

URL="https://downloads.greyc.fr/vedai/Vehicules512.tar.002"
TOTAL=593733632
PARTS=4
CHUNK=$(( TOTAL / PARTS ))   # 593733632/4 = 148433408 整除

rm -f part_*

# 每个分片：curl 带自动重试，循环直到完整
for i in 0 1 2 3; do
    START=$(( i * CHUNK ))
    END=$(( START + CHUNK - 1 ))
    setsid nohup bash -c "
        while true; do
            curl -s --retry 100 --retry-delay 5 -r ${START}-${END} -o part_${i} '$URL'
            sz=\$(stat -c %s part_${i} 2>/dev/null || echo 0)
            if [ \"\$sz\" -ge $CHUNK ]; then
                break
            fi
            sleep 10
        done
        echo \"part_${i} done\" >> part_${i}.done
    " > /dev/null 2>&1 < /dev/null &
    echo "分片 $i 启动"
done

echo "等待 4 个分片完成..."
while true; do
    n=$(ls part_*.done 2>/dev/null | wc -l)
    if [ "$n" -ge 4 ]; then
        break
    fi
    sleep 30
done

cat part_0 part_1 part_2 part_3 > Vehicules512.tar.002
rm -f part_* 
echo "[$(date '+%F %T')] tar.002 分片下载完成" >> /root/B1_ultralytics/relay_mm.log
echo "tar.002 完成，大小 $(stat -c %s Vehicules512.tar.002) / $TOTAL"
