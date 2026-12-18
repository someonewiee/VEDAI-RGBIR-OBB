# -*- coding: utf-8 -*-
"""跑官方 OBB 验证 + 提取混淆矩阵，确认 van/other 的混淆对象。"""
import sys
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
import torch
import numpy as np
from ultralytics.utils.torch_utils import ModelEMA, EarlyStopping
from train import DualStreamOBBTrainer
from dual_model import build_model

overrides = {
    'model': 'yolov8s.yaml',
    'data': '/root/B1_ultralytics/data_vedai_mm_9cls.yaml',
    'imgsz': 640, 'batch': 16, 'device': '0', 'workers': 4,
    'project': 'runs', 'name': 'val_conf', 'exist_ok': True,
    'conf': None, 'iou': 0.7, 'max_det': 300, 'half': False, 'plots': True,
}

trainer = DualStreamOBBTrainer(overrides=overrides)
train_path, val_path = trainer.get_dataset()

model = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode='warp_bidir')
ckpt = torch.load('/root/B1_ultralytics/runs/vedai_mm_bidir/weights/best.pt', map_location='cpu')
model.load_state_dict(ckpt['model'].state_dict(), strict=False)
model.args = trainer.args
model.names = trainer.data['names']
trainer.model = model.cuda().eval()

trainer.testset = trainer.build_dataset(val_path, mode='val', batch=16)
trainer.test_loader = trainer.get_dataloader(val_path, batch_size=16, rank=-1, mode='val')
trainer.validator = trainer.get_validator()
trainer.ema = ModelEMA(model)
trainer.amp = True
trainer.loss_items = torch.zeros(3, device='cuda:0')
trainer.stopper = EarlyStopping(patience=100)
trainer.epoch = 0

try:
    trainer.validate()
except Exception as e:
    print(f'[info] validate 收尾报错(忽略): {e}')

names = trainer.data['names']
nc = 9

# 提取混淆矩阵
cm = None
val = trainer.validator
for attr in ['confusion_matrix', 'conf_matrix']:
    if hasattr(val, attr):
        obj = getattr(val, attr)
        if obj is not None and hasattr(obj, 'matrix'):
            cm = obj.matrix
            break

if cm is None:
    print('未找到混淆矩阵对象，尝试从 metrics 提取')
    if hasattr(val.metrics, 'confusion_matrix'):
        cm = val.metrics.confusion_matrix.matrix

if cm is None:
    print('ERROR: 无法提取混淆矩阵')
    sys.exit(1)

cm = np.array(cm)
print('混淆矩阵 shape:', cm.shape)  # 应为 (nc+1, nc+1)

# 去掉背景行/列（最后一行/列）
m = cm[:nc, :nc].astype(int)
gt_sum = m.sum(axis=1)  # 每个 GT 类的总数

print('\n=== 混淆矩阵（行=GT，列=预测）===')
hdr = 'GT\\Pred  ' + ''.join(f'{names[i][:6]:>7}' for i in range(nc))
print(hdr)
for i in range(nc):
    row = f'{names[i][:7]:8s} ' + ''.join(f'{m[i,j]:7d}' for j in range(nc)) + f'   GT={gt_sum[i]}'
    print(row)

# 每类的主要混淆对象（除对角线外，最大误判去向）
print('\n=== 每类的主要误判去向（除对角线外 top3）===')
for i in range(nc):
    row = m[i].copy()
    row[i] = -1  # 忽略对角线
    top = np.argsort(row)[::-1][:3]
    tops = [(names[j], int(m[i,j])) for j in top if m[i,j] > 0]
    if tops:
        s = ', '.join(f'{n}({c})' for n, c in tops)
    else:
        s = '（无混淆）'
    print(f'  {names[i]:12s} -> {s}')

# 保存
with open('/root/B1_ultralytics/confusion_matrix.txt', 'w') as f:
    f.write('row=GT, col=pred\n')
    f.write(','.join(['GT'] + [names[i] for i in range(nc)]) + '\n')
    for i in range(nc):
        f.write(names[i] + ',' + ','.join(str(m[i,j]) for j in range(nc)) + '\n')
print('\nSAVED confusion_matrix.txt')
