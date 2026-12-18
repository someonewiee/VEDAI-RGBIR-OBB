# -*- coding: utf-8 -*-
"""官方验证 16 个模型（none/bidir 各 8 个种子 s0-s7 全部保留）。
种子口径：全部 8 种子 s0,s1,s2,s3,s4,s5,s6,s7（不剔除任何种子，
seed1 是否剔除由后续统计阶段根据完整分布决定）。
用官方 OBBValidator，与训练时 val 完全一致。
"""
import sys
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
import torch
from ultralytics.utils.torch_utils import ModelEMA, EarlyStopping
from train import DualStreamOBBTrainer
from dual_model import build_model

BASE = '/root/B1_ultralytics'
DATA_YAML = f'{BASE}/data_vedai_mm_9cls.yaml'

overrides = {
    'model': 'yolov8s.yaml', 'data': DATA_YAML,
    'imgsz': 640, 'batch': 16, 'device': '0', 'workers': 4,
    'project': 'runs', 'name': 'val_multiseed8', 'exist_ok': True,
    'conf': None, 'iou': 0.7, 'max_det': 300, 'half': False, 'plots': False,
}
trainer = DualStreamOBBTrainer(overrides=overrides)
train_path, val_path = trainer.get_dataset()

# 全部 8 个种子：s0,s1,s2,s3,s4,s5,s6,s7
all_seeds = ['s0', 's1', 's2', 's3', 's4', 's5', 's6', 's7']

models = []
for s in all_seeds:
    name_suffix = '' if s == 's0' else f'_{s}'
    models.append((f'none_{s}',  'none',       f'{BASE}/runs/vedai_mm_9cls{name_suffix}/weights/best.pt'))
    models.append((f'bidir_{s}', 'warp_bidir', f'{BASE}/runs/vedai_mm_bidir{name_suffix}/weights/best.pt'))

out_lines = []
for name, amode, mpath in models:
    ckpt = torch.load(mpath, map_location='cpu')
    model = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode=amode, verbose=False)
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
        print(f'[info] {e}')
    ap = trainer.validator.metrics.box.all_ap
    if hasattr(ap, 'cpu'):
        ap = ap.cpu().numpy()
    m50 = float(ap[:, 0].mean())
    m5095 = float(ap.mean())
    print(f'{name}  mAP50={m50:.4f}  mAP50-95={m5095:.4f}', flush=True)
    out_lines.append(f'{name},{m50:.4f},{m5095:.4f}')

with open(f'{BASE}/multiseed_val8.txt', 'w') as f:
    f.write('\n'.join(out_lines) + '\n')
print('SAVED multiseed_val8.txt', flush=True)
