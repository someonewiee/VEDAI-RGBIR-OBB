# -*- coding: utf-8 -*-
"""VEDAI 官方数据（RGB+IR 配对 + 旋转框）-> ultralytics 6 通道 OBB 格式（9 类）。

类别映射（VEDAI 官方 class id -> 9 类）:
    1:car, 2:truck, 4:tractor, 5:camping car, 9:van, 10:other, 11:pickup, 23:boat, 31:plane
    motorcycle(7)、bus(8) 合并到 other（各仅 3~4 个）

输出:
    data/VEDAI_mm_9cls/
    ├── images/{train,val}/{id}.png
    ├── ir/{train,val}/{id}.png
    └── labels/{train,val}/{id}.txt   (class x1 y1 x2 y2 x3 y3 x4 y4 归一化)
"""
import os
import shutil
import argparse

# class id -> 9 类索引
CLASS_MAP = {
    1: 0,   # car
    2: 1,   # truck
    4: 2,   # tractor
    5: 3,   # camping car
    9: 4,   # van
    10: 5,  # other
    11: 6,  # pickup
    23: 7,  # boat
    31: 8,  # plane
    7: 5,   # motorcycle -> other
    8: 5,   # bus -> other
}

NAMES = ['car', 'truck', 'tractor', 'camping car', 'van', 'other', 'pickup', 'boat', 'plane']


def parse_annotation(txt_path):
    """解析每图标注（14 字段）-> [(cls_idx, x1,y1,x2,y2,x3,y3,x4,y4)]。"""
    boxes = []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 14:
                continue
            cls_id = int(float(parts[3]))
            if cls_id not in CLASS_MAP:
                continue
            cls_idx = CLASS_MAP[cls_id]
            xs = [float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])]
            ys = [float(parts[10]), float(parts[11]), float(parts[12]), float(parts[13])]
            boxes.append((cls_idx, xs[0], ys[0], xs[1], ys[1], xs[2], ys[2], xs[3], ys[3]))
    return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='官方 vedai_official 目录')
    parser.add_argument('--dst', default='data/VEDAI_mm_9cls')
    parser.add_argument('--fold', default='01', help='fold 编号（01~10）')
    args = parser.parse_args()

    img_dir = os.path.join(args.src, 'Vehicules512')
    ann_dir = os.path.join(args.src, 'Annotations512')
    fold_train = os.path.join(ann_dir, f'fold{args.fold}.txt')
    fold_test = os.path.join(ann_dir, f'fold{args.fold}test.txt')

    with open(fold_train) as f:
        train_ids = [line.strip() for line in f if line.strip()]
    with open(fold_test) as f:
        val_ids = [line.strip() for line in f if line.strip()]

    import collections
    dist = collections.Counter()

    for split, ids in [('train', train_ids), ('val', val_ids)]:
        out_img = os.path.join(args.dst, 'images', split)
        out_ir = os.path.join(args.dst, 'ir', split)
        out_lbl = os.path.join(args.dst, 'labels', split)
        for d in (out_img, out_ir, out_lbl):
            os.makedirs(d, exist_ok=True)

        n_img, n_lbl = 0, 0
        for iid in ids:
            rgb_src = os.path.join(img_dir, f'{iid}_co.png')
            ir_src = os.path.join(img_dir, f'{iid}_ir.png')
            ann_src = os.path.join(ann_dir, f'{iid}.txt')
            if not (os.path.exists(rgb_src) and os.path.exists(ir_src)):
                continue
            shutil.copy(rgb_src, os.path.join(out_img, f'{iid}.png'))
            shutil.copy(ir_src, os.path.join(out_ir, f'{iid}.png'))
            n_img += 1

            boxes = parse_annotation(ann_src) if os.path.exists(ann_src) else []
            with open(os.path.join(out_lbl, f'{iid}.txt'), 'w') as f:
                for b in boxes:
                    cls_idx = b[0]
                    coords = b[1:]
                    norm = [min(max(v / 512.0, 0.0), 1.0) for v in coords]
                    f.write(f'{cls_idx} ' + ' '.join(f'{v:.6f}' for v in norm) + '\n')
                    n_lbl += 1
                    dist[cls_idx] += 1
        print(f'[{split}] 图像 {n_img} 张，目标 {n_lbl} 个')

    print('\n类别分布（9 类）:')
    for i, name in enumerate(NAMES):
        print(f'  {i}: {name} = {dist[i]} 个')

    print(f'[完成] 9 类多模态数据 -> {os.path.abspath(args.dst)}')


if __name__ == '__main__':
    main()
