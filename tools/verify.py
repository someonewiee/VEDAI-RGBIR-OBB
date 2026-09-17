# -*- coding: utf-8 -*-
"""服务器端验证：模型前向/反向 + 预训练加载 + 6 通道数据加载。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from types import SimpleNamespace

from dual_model import build_model, DualStreamModel


def test_model_forward_backward():
    print('=== 1. 模型前向 + 反向 ===')
    for mode in ['hard', 'soft_v1', 'soft_v2', 'soft_v3']:
        m = build_model(nc=3, fs_mode=mode, pretrain=None, verbose=False)
        m.train()
        x = torch.randn(2, 6, 640, 640)
        preds = m(x)
        shapes = [tuple(p.shape) for p in preds]
        loss = sum(p.sum() for p in preds)
        loss.backward()
        # 检查梯度
        grad_norm = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
        n_param = sum(p.numel() for p in m.parameters())
        print(f'  [{mode}] preds={shapes} 参数={n_param/1e6:.2f}M 梯度范数={grad_norm:.1f}')
        # 检查软阈值参数
        if mode == 'soft_v1':
            assert hasattr(m.csiff['p3'].fs, 'theta'), 'soft_v1 缺少 theta'
            print(f'  [{mode}] theta(全局) =', m.csiff['p3'].fs.theta.item())
    print('  ✅ 前向/反向全通过')


def test_pretrain():
    print('=== 2. 预训练加载 ===')
    m = build_model(nc=3, fs_mode='hard', pretrain='yolov8s.pt', verbose=False)
    # 检查 backbone 权重一致性：IR backbone 和 RGB backbone 应加载相同的 COCO 权重
    w_rgb = m.model[0].conv.weight.data
    w_ir = m.backbone_ir[0].conv.weight.data
    print(f'  RGB/IR 首层权重是否一致: {torch.equal(w_rgb, w_ir)}')
    print('  ✅ 预训练加载完成')


def test_dataset():
    print('=== 3. 6 通道数据加载 ===')
    from dual_dataset import DualStreamDataset
    hyp = SimpleNamespace(
        mosaic=1.0, mixup=0.0, copy_paste=0.0, degrees=0.0, translate=0.1, scale=0.5,
        shear=0.0, perspective=0.0, fliplr=0.5, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        mask_ratio=4, overlap_mask=True, bgr=0.0, nbs=64,
    )
    data = {'nc': 3, 'names': {0: 'person', 1: 'bicycle', 2: 'car'}, 'flip_idx': []}
    ds = DualStreamDataset(
        img_path='data/FLIR/images/train',
        imgsz=640,
        batch_size=16,
        augment=True,
        hyp=hyp,
        rect=False,
        cache=None,
        single_cls=False,
        stride=32,
        pad=0.0,
        prefix='train: ',
        task='detect',
        classes=None,
        data=data,
        fraction=1.0,
    )
    print(f'  数据集大小: {len(ds)}')
    sample = ds[0]
    print(f'  样本 img shape: {sample["img"].shape}  (应为 [6, 640, 640])')
    print(f'  样本 cls: {sample["cls"].shape if hasattr(sample["cls"], "shape") else sample["cls"]}')
    assert sample['img'].shape[0] == 6, 'img 应为 6 通道'
    print('  ✅ 数据加载通过')


if __name__ == '__main__':
    test_model_forward_backward()
    test_pretrain()
    test_dataset()
    print('\n全部验证通过 ✅')
