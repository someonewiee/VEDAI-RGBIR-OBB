# -*- coding: utf-8 -*-
"""把现有 FLIR 数据（train/{rgb,ir,labels}）重组织为 ultralytics 标准 YOLO 格式。

用法:
    python prepare_data.py --src /root/B1_soft_threshold_experiment/data/FLIR_aligned \
        --dst data/FLIR
"""
import os
import shutil
import argparse


def organize(src_root, dst_root):
    for split in ['train', 'val']:
        src_split = os.path.join(src_root, split)
        dst_img = os.path.join(dst_root, 'images', split)
        dst_ir = os.path.join(dst_root, 'ir', split)
        dst_lbl = os.path.join(dst_root, 'labels', split)
        for d in (dst_img, dst_ir, dst_lbl):
            os.makedirs(d, exist_ok=True)

        src_rgb = os.path.join(src_split, 'rgb')
        src_ir = os.path.join(src_split, 'ir')
        src_lbl = os.path.join(src_split, 'labels')

        n = 0
        for f in sorted(os.listdir(src_rgb)):
            shutil.copy2(os.path.join(src_rgb, f), os.path.join(dst_img, f))
            n += 1
        for f in sorted(os.listdir(src_ir)):
            shutil.copy2(os.path.join(src_ir, f), os.path.join(dst_ir, f))
        for f in sorted(os.listdir(src_lbl)):
            shutil.copy2(os.path.join(src_lbl, f), os.path.join(dst_lbl, f))
        print(f'[{split}] 完成 {n} 个样本')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True)
    parser.add_argument('--dst', default='data/FLIR')
    args = parser.parse_args()
    organize(args.src, args.dst)
    print('[完成] ultralytics 格式数据已生成到', os.path.abspath(args.dst))
