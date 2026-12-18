# -*- coding: utf-8 -*-
"""实验1: 权重扰动敏感性（sharp/flat minima 直接证据）
对 none/bidir 的 best.pt 加 layer-wise 高斯扰动，测 mAP50 下降曲线。
sharp minima -> 对扰动更敏感 -> mAP 下降更快。
validate 逻辑对齐 run_val_multiseed8.py（已验证可用）。
"""
import sys
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
import torch
import numpy as np
from ultralytics.utils.torch_utils import ModelEMA, EarlyStopping
from train import DualStreamOBBTrainer
from dual_model import build_model

BASE = '/root/B1_ultralytics'
DATA_YAML = f'{BASE}/data_vedai_mm_9cls.yaml'

overrides = {
    'model': 'yolov8s.yaml', 'data': DATA_YAML,
    'imgsz': 640, 'batch': 16, 'device': '0', 'workers': 4,
    'project': 'runs', 'name': 'val_perturb', 'exist_ok': True,
    'conf': None, 'iou': 0.7, 'max_det': 300, 'half': False, 'plots': False,
}
trainer = DualStreamOBBTrainer(overrides=overrides)
train_path, val_path = trainer.get_dataset()


def build_from(amode, mpath):
    ckpt = torch.load(mpath, map_location='cpu')
    model = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode=amode, verbose=False)
    model.load_state_dict(ckpt['model'].state_dict(), strict=False)
    model.args = trainer.args
    model.names = trainer.data['names']
    return model


def validate_model(model):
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
        print(f'[info] {e}', flush=True)
    ap = trainer.validator.metrics.box.all_ap
    if ap is None:
        return 0.0, 0.0
    if hasattr(ap, 'cpu'):
        ap = ap.cpu().numpy()
    ap = np.asarray(ap, dtype=float)
    if ap.size == 0:
        return 0.0, 0.0
    return float(ap[:, 0].mean()), float(ap.mean())


alphas = [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]
torch.manual_seed(0)

results = []
for name, amode, mpath in [
    ('none',  'none',       f'{BASE}/runs/vedai_mm_9cls/weights/best.pt'),
    ('bidir', 'warp_bidir', f'{BASE}/runs/vedai_mm_bidir/weights/best.pt'),
]:
    base = build_from(amode, mpath)
    base_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
    for alpha in alphas:
        model = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode=amode, verbose=False)
        sd = {}
        for k, v in base_sd.items():
            if alpha == 0.0 or not v.is_floating_point():
                sd[k] = v
            else:
                s = v.std()
                if not torch.isfinite(s):  # 跳过 std 异常（含 inf/nan 的 head bias）
                    sd[k] = v
                else:
                    noise = torch.randn_like(v) * alpha * s
                    sd[k] = v + noise
        model.load_state_dict(sd, strict=False)
        model.args = trainer.args
        model.names = trainer.data['names']
        m50, m5095 = validate_model(model)
        print(f'{name}  alpha={alpha:.3f}  mAP50={m50:.4f}  mAP50-95={m5095:.4f}', flush=True)
        results.append((name, alpha, m50, m5095))

with open(f'{BASE}/perturb_results.txt', 'w') as f:
    f.write('model,alpha,mAP50,mAP50-95\n')
    for name, alpha, m50, m5095 in results:
        f.write(f'{name},{alpha:.3f},{m50:.4f},{m5095:.4f}\n')
print('SAVED perturb_results.txt', flush=True)
