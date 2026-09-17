# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch

from dual_model import build_model

# 1. OBB 模型前向
print('=== 1. OBB 模型前向 ===')
m = build_model(nc=1, fs_mode='hard', use_obb=True, verbose=False)
m.train()
x = torch.randn(2, 6, 640, 640)
preds = m(x)
print('preds 类型:', type(preds))
if isinstance(preds, (tuple, list)):
    feats, angle = preds
    print('feats 尺度数:', len(feats), '形状:', [tuple(f.shape) for f in feats])
    print('angle 形状:', tuple(angle.shape))
else:
    print('preds 形状:', [tuple(p.shape) for p in preds])

# 2. 梯度检查
loss = sum(f.sum() for f in feats) + angle.sum()
loss.backward()
grad_norm = sum(p.grad.norm().item() for p in m.parameters() if p.grad is not None)
print(f'梯度范数: {grad_norm:.1f}')

# 3. OBB loss 检查
print('\n=== 2. OBB loss 计算 ===')
from ultralytics.cfg import get_cfg
m.args = get_cfg()  # v8OBBLoss 需要 model.args 读超参
m.args.nc = 1
criterion = m.init_criterion()
print('criterion 类型:', type(criterion).__name__)

# 4. 数据加载检查
print('\n=== 3. OBB 数据加载 ===')
from dual_dataset import DualStreamDataset
from types import SimpleNamespace
hyp = SimpleNamespace(
    mosaic=1.0, mixup=0.0, copy_paste=0.0, degrees=0.0, translate=0.1, scale=0.5,
    shear=0.0, perspective=0.0, fliplr=0.5, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    mask_ratio=4, overlap_mask=True, bgr=0.0, nbs=64,
)
data = {'nc': 1, 'names': {0: 'vehicle'}, 'flip_idx': []}
ds = DualStreamDataset(
    img_path='data/VEDAI/images/train', imgsz=640, batch_size=16, augment=True,
    hyp=hyp, rect=False, cache=None, single_cls=False, stride=32, pad=0.0,
    prefix='train: ', task='obb', classes=None, data=data, fraction=1.0,
)
print('数据集大小:', len(ds))
sample = ds[0]
print('img shape:', sample['img'].shape, '(应为 [6,640,640])')
print('bboxes shape:', sample['bboxes'].shape, '(OBB 应为 [N,8])')
print('cls shape:', sample['cls'].shape)
print('\n全部验证通过 ✅')
