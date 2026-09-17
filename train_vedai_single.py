# -*- coding: utf-8 -*-
"""VEDAI 单模态旋转框实验：HBB（水平框）vs OBB（旋转框）。

用法:
    python train_vedai_single.py --mode hbb --name vedai_hbb --epochs 100
    python train_vedai_single.py --mode obb --name vedai_obb --epochs 100
"""
import argparse
import torch
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['hbb', 'obb'], required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--name', required=True)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    if args.mode == 'hbb':
        cfg = 'yolov8s.yaml'
        data = 'data_vedai_hbb.yaml'
    else:
        cfg = 'yolov8s-obb.yaml'
        data = 'data_vedai_obb.yaml'

    # 从 yolov8s.pt 加载 backbone+neck 预训练（OBB head 随机初始化）
    model = YOLO(cfg)
    ckpt = torch.load('yolov8s.pt', map_location='cpu')
    model.model.load(ckpt)  # load() 会取 ckpt['model']，intersect 自动跳过 OBB 的 cv4

    model.train(
        data=data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        device=args.device,
        workers=args.workers,
        project='runs_vedai',
        pretrained=False,   # 预训练已手动加载
        seed=0,
        deterministic=True,
        optimizer='SGD',
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        mosaic=1.0,
        mixup=0.0,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        patience=50,
    )


if __name__ == '__main__':
    main()
