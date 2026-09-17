# -*- coding: utf-8 -*-
"""VEDAI（GitHub 镜像）旋转框标注 -> 同时生成 HBB 和 OBB 两种 ultralytics 格式。

- OBB：class x1 y1 x2 y2 x3 y3 x4 y4（四角点，归一化）
- HBB：class cx cy w h（水平外接框，归一化）

输出：
    data/VEDAI_obb/{images,labels}/{train,val}/
    data/VEDAI_hbb/{images,labels}/{train,val}/
"""
import os
import random
import shutil
import argparse

CLASS_IDS = [1, 2, 4, 5, 7, 8, 9, 10, 11, 12, 23, 31]  # 全部车辆类 -> 单类 vehicle


def parse_annotation(txt_path):
    """返回 [ [x1,y1,x2,y2,x3,y3,x4,y4], ... ]（像素坐标，4 角点）。"""
    boxes = []
    with open(txt_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 14:
                continue
            cls_id = parts[3]
            if int(float(cls_id)) not in CLASS_IDS:
                continue
            cx = [float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])]
            cy = [float(parts[10]), float(parts[11]), float(parts[12]), float(parts[13])]
            boxes.append([cx[0], cy[0], cx[1], cy[1], cx[2], cy[2], cx[3], cy[3]])
    return boxes


def obb_to_hbb(box):
    """四角点 -> 水平外接框 (cx, cy, w, h)，像素坐标。"""
    xs = [box[0], box[2], box[4], box[6]]
    ys = [box[1], box[3], box[5], box[7]]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    return (xmin + xmax) / 2, (ymin + ymax) / 2, xmax - xmin, ymax - ymin


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='VEDAI 仓库根目录')
    parser.add_argument('--dst-obb', default='data/VEDAI_obb')
    parser.add_argument('--dst-hbb', default='data/VEDAI_hbb')
    parser.add_argument('--val-ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    img_dir = os.path.join(args.src, 'image_512')
    ann_dir = os.path.join(args.src, 'annotations512')

    ids = []
    for fn in sorted(os.listdir(ann_dir)):
        base = os.path.splitext(fn)[0]
        boxes = parse_annotation(os.path.join(ann_dir, fn))
        if boxes and os.path.exists(os.path.join(img_dir, base + '.jpg')):
            ids.append((base, boxes))

    random.seed(args.seed)
    random.shuffle(ids)
    n_val = int(len(ids) * args.val_ratio)
    splits = [('train', ids[n_val:]), ('val', ids[:n_val])]
    print(f'总样本 {len(ids)}，train {len(ids)-n_val}，val {n_val}')

    for split, split_ids in splits:
        for mode, dst in [('obb', args.dst_obb), ('hbb', args.dst_hbb)]:
            out_img = os.path.join(dst, 'images', split)
            out_lbl = os.path.join(dst, 'labels', split)
            os.makedirs(out_img, exist_ok=True)
            os.makedirs(out_lbl, exist_ok=True)
            for base, boxes in split_ids:
                shutil.copy(os.path.join(img_dir, base + '.jpg'), os.path.join(out_img, base + '.jpg'))
                with open(os.path.join(out_lbl, base + '.txt'), 'w') as f:
                    for b in boxes:
                        if mode == 'obb':
                            norm = [min(max(v / 512.0, 0.0), 1.0) for v in b]
                            f.write('0 ' + ' '.join(f'{v:.6f}' for v in norm) + '\n')
                        else:
                            cx, cy, w, h = obb_to_hbb(b)
                            # clamp 到 [0,1]，避免角点略超图像边界导致的 corrupt
                            cx = min(max(cx / 512.0, 0.0), 1.0)
                            cy = min(max(cy / 512.0, 0.0), 1.0)
                            w = min(w / 512.0, 1.0)
                            h = min(h / 512.0, 1.0)
                            f.write(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n')

    print(f'[完成] OBB -> {os.path.abspath(args.dst_obb)}')
    print(f'[完成] HBB -> {os.path.abspath(args.dst_hbb)}')


if __name__ == '__main__':
    main()
