# -*- coding: utf-8 -*-
"""混淆矩阵：monkey-patch OBBValidator._process_batch，在匹配时记录 GT->pred 混淆。"""
import sys
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
import torch
import numpy as np
from ultralytics.utils.torch_utils import ModelEMA, EarlyStopping
from ultralytics.models.yolo.obb.val import OBBValidator
from ultralytics.utils.metrics import batch_probiou
from train import DualStreamOBBTrainer
from dual_model import build_model

NC = 9
conf_mat = np.zeros((NC, NC), dtype=int)   # [GT, pred]
fn_count = np.zeros(NC, dtype=int)         # 漏检（无预测 IoU>0.5）
used_total = 0

_orig = OBBValidator._process_batch


def patched(self, detections, gt_bboxes, gt_cls):
    global conf_mat, fn_count, used_total
    if len(gt_cls) and detections.shape[0]:
        iou = batch_probiou(gt_bboxes, torch.cat([detections[:, :4], detections[:, -1:]], dim=-1))
        iou_np = iou.detach().cpu().numpy()  # M x N
        used = set()
        for m in range(len(gt_cls)):
            row = iou_np[m].copy()
            for n in used:
                row[n] = -1.0
            n = int(row.argmax())
            if row[n] > 0.5:
                conf_mat[int(gt_cls[m]), int(detections[n, 5])] += 1
                used.add(n)
            else:
                fn_count[int(gt_cls[m])] += 1
        used_total += len(used)
    return _orig(self, detections, gt_bboxes, gt_cls)


OBBValidator._process_batch = patched

overrides = {
    'model': 'yolov8s.yaml',
    'data': '/root/B1_ultralytics/data_vedai_mm_9cls.yaml',
    'imgsz': 640, 'batch': 16, 'device': '0', 'workers': 4,
    'project': 'runs', 'name': 'val_conf2', 'exist_ok': True,
    'conf': None, 'iou': 0.7, 'max_det': 300, 'half': False, 'plots': False,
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

print('\n=== 混淆矩阵（行=GT，列=预测，对角线=正确）===')
hdr = 'GT\\Pred    ' + ''.join(f'{names[i][:7]:>8}' for i in range(NC))
print(hdr)
for i in range(NC):
    row = f'{names[i][:10]:10s} ' + ''.join(f'{conf_mat[i,j]:8d}' for j in range(NC))
    gt_total = conf_mat[i].sum() + fn_count[i]
    print(f'{row}  | GT={gt_total:3d}  FN={fn_count[i]}')
print(f'\nTP(正确匹配)总数 = {conf_mat.diagonal().sum()}')
print(f'FN(漏检)总数 = {int(fn_count.sum())}')

# 每类混淆去向（除对角线外）
print('\n=== 每类主要混淆去向（除对角线外 top3）===')
for i in range(NC):
    row = conf_mat[i].copy()
    row[i] = -1
    top = np.argsort(row)[::-1][:3]
    tops = [(names[j], int(conf_mat[i, j])) for j in top if conf_mat[i, j] > 0]
    print(f'  {names[i]:12s} -> ' + (', '.join(f'{n}({c})' for n, c in tops) if tops else '（无混淆）'))

# 保存
with open('/root/B1_ultralytics/confusion_matrix.txt', 'w') as f:
    f.write('row=GT, col=pred\n')
    f.write(','.join(['GT'] + [names[i] for i in range(NC)]) + ',FN\n')
    for i in range(NC):
        f.write(names[i] + ',' + ','.join(str(conf_mat[i, j]) for j in range(NC)) + f',{fn_count[i]}\n')
print('\nSAVED confusion_matrix.txt')
