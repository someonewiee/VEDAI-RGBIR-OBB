# -*- coding: utf-8 -*-
"""实验3: loss landscape 2D 可视化（sharp/flat minima 直观证据）
从 best 权重沿两个 filter-normalized 随机方向做 2D 插值，算 loss 曲面。
sharp minima -> 曲面更尖锐（中心曲率更大）。
"""
import sys, json
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
import torch
import numpy as np
from train import DualStreamOBBTrainer
from dual_model import build_model

BASE = '/root/B1_ultralytics'
DATA_YAML = f'{BASE}/data_vedai_mm_9cls.yaml'
BATCH = 4
GRID = 21
RANGE = 1.0

overrides = {
    'model': 'yolov8s.yaml', 'data': DATA_YAML,
    'imgsz': 640, 'batch': BATCH, 'device': '0', 'workers': 2,
    'project': 'runs', 'name': 'landscape', 'exist_ok': True,
}
trainer = DualStreamOBBTrainer(overrides=overrides)
train_path, val_path = trainer.get_dataset()


def load_model(amode, mpath):
    ckpt = torch.load(mpath, map_location='cpu')
    model = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode=amode, verbose=False)
    model.load_state_dict(ckpt['model'].state_dict(), strict=False)
    model.args = trainer.args
    model.names = trainer.data['names']
    model = model.cuda()
    model.criterion = model.init_criterion()  # cuda 之后初始化，proj 才在 cuda
    return model


_trainer_model = load_model('none', f'{BASE}/runs/vedai_mm_9cls/weights/best.pt')
trainer.model = _trainer_model
trainer.train_loader = trainer.get_dataloader(train_path, batch_size=BATCH, rank=-1, mode='train')
batch = next(iter(trainer.train_loader))
batch_cuda = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
batch_cuda['img'] = batch_cuda['img'].float() / 255.0
print('batch ready: img', batch_cuda['img'].shape, flush=True)


def filter_normalized_direction(model):
    """std-normalized 随机方向：每层按参数 std 归一化（与扰动敏感性实验尺度一致）。
    跳过 std 非有限（含 inf/nan）的参数（OBB head 的 angle bias）。"""
    d = {}
    for name, p in model.named_parameters():
        if not p.is_floating_point():
            d[name] = torch.zeros_like(p)
            continue
        s = p.std()
        if not torch.isfinite(s):
            d[name] = torch.zeros_like(p)
            continue
        g = torch.randn_like(p)
        d[name] = g / (g.norm() + 1e-12) * (s + 1e-12)
    return d


def landscape_2d(model, grid=GRID, rng=RANGE):
    model.eval()
    base = {name: p.data.clone() for name, p in model.named_parameters()}
    d1 = filter_normalized_direction(model)
    d2 = filter_normalized_direction(model)
    # 使 d2 与 d1 正交（可选，减小方向相关性）
    alphas = np.linspace(-rng, rng, grid)
    L = np.zeros((grid, grid))
    with torch.no_grad():
        for i, a1 in enumerate(alphas):
            for j, a2 in enumerate(alphas):
                for name, p in model.named_parameters():
                    p.data = base[name] + a1 * d1[name] + a2 * d2[name]
                L[i, j] = model.loss(batch_cuda)[0].item()
    # 恢复原始权重
    for name, p in model.named_parameters():
        p.data = base[name]
    return alphas.tolist(), L


results = {}
for name, amode, mpath in [
    ('none',  'none',       f'{BASE}/runs/vedai_mm_9cls/weights/best.pt'),
    ('bidir', 'warp_bidir', f'{BASE}/runs/vedai_mm_bidir/weights/best.pt'),
]:
    print(f'===== {name} =====', flush=True)
    model = load_model(amode, mpath)
    alphas, L = landscape_2d(model, grid=GRID, rng=RANGE)
    results[name] = {'alphas': alphas, 'L': L.tolist()}
    np.save(f'{BASE}/landscape_{name}.npy', L)
    print(f'{name} 中心 loss={L[GRID//2, GRID//2]:.4f}, 范围 [{L.min():.4f}, {L.max():.4f}]', flush=True)
    with open(f'{BASE}/landscape_results.json', 'w') as f:
        json.dump(results, f)

print('SAVED landscape_results.json', flush=True)
