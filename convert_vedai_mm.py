# -*- coding: utf-8 -*-
"""VEDAI 官方数据（RGB+IR 配对 + 旋转框）-> ultralytics 6 通道 OBB 格式。

输入（官方目录结构）:
    vedai_official/
    ├── Vehicules512/{id}_co.png   (RGB)
    │              {id}_ir.png   (红外)
    └── Annotations512/{id}.txt   (旋转框标注，14 字段)
                         fold01.txt / fold01test.txt  (官方 train/test 划分)

输出:
    data/VEDAI_mm/
    ├── images/{train,val}/{id}.png   (RGB)
    ├── ir/{train,val}/{id}.png       (IR，与 RGB 同名)
    └── labels/{train,val}/{id}.txt   (OBB: class x1 y1 x2 y2 x3 y3 x4 y4 归一化)

单类 vehicle（与单模态实验保持一致，9 类全映射为 0）。
"""
import os
import shutil
import argparse

CLASS_IDS = {1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 23, 31}  # 有效车辆类 -> 单类 0


def parse_annotation(txt_path):
    """解析官方每图标注（14 字段）-> 四角点列表 [x1,y1,x2,y2,x3,y3,x4,y4]（像素坐标）。"""
    boxes = []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 14:
                continue
            cls_id = int(float(parts[3]))
            if cls_id not in CLASS_IDS:
                continue
            xs = [float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])]
            ys = [float(parts[10]), float(parts[11]), float(parts[12]), float(parts[13])]
            # 四角点按 (x1,y1,x2,y2,x3,y3,x4,y4) 顺序
            boxes.append([xs[0], ys[0], xs[1], ys[1], xs[2], ys[2], xs[3], ys[3]])
    return boxes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='官方 vedai_official 目录')
    parser.add_argument('--dst', default='data/VEDAI_mm')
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

    splits = [('train', train_ids), ('val', val_ids)]
    for split, ids in splits:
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
                    norm = [min(max(v / 512.0, 0.0), 1.0) for v in b]
                    f.write('0 ' + ' '.join(f'{v:.6f}' for v in norm) + '\n')
                    n_lbl += 1
        print(f'[{split}] 图像 {n_img} 张，目标 {n_lbl} 个')

    print(f'[完成] 多模态数据 -> {os.path.abspath(args.dst)}')


if __name__ == '__main__':
    main()
