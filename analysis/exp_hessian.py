# -*- coding: utf-8 -*-
"""实验2: Hessian top-K 特征值（sharp/flat minima 定量证据）
用 power iteration + deflation 估计训练 loss 对权重的 Hessian 矩阵 top-K 特征值。
sharp minima -> 更大的最大曲率（top 特征值）。
"""
import sys, json
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
import torch
import numpy as np
torch.backends.cudnn.enabled = False  # 禁用 cudnn：bidir 的 grid_sample 二阶导需 native 实现
from train import DualStreamOBBTrainer
from dual_model import build_model

BASE = '/root/B1_ultralytics'
DATA_YAML = f'{BASE}/data_vedai_mm_9cls.yaml'
BATCH = 2  # Hessian double-backward 内存大，用小 batch

overrides = {
    'model': 'yolov8s.yaml', 'data': DATA_YAML,
    'imgsz': 640, 'batch': BATCH, 'device': '0', 'workers': 2,
    'project': 'runs', 'name': 'hessian', 'exist_ok': True,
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


# 临时模型用于 build_dataset（需要 model.stride）
_trainer_model = load_model('none', f'{BASE}/runs/vedai_mm_9cls/weights/best.pt')
trainer.model = _trainer_model
trainer.train_loader = trainer.get_dataloader(train_path, batch_size=BATCH, rank=-1, mode='train')
batch = next(iter(trainer.train_loader))
batch_cuda = {k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
batch_cuda['img'] = batch_cuda['img'].float() / 255.0
print('batch ready: img', batch_cuda['img'].shape, flush=True)


def normalize(v):
    norm = sum(torch.sum(x ** 2) for x in v).sqrt()
    if norm < 1e-12:
        return [torch.zeros_like(x) for x in v]
    return [x / norm for x in v]


def dot(a, b):
    return sum(torch.sum(x * y) for x, y in zip(a, b))


def hessian_topk(model, k=5, n_iter=40):
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    print(f'  params: {n_params/1e6:.1f}M', flush=True)
    loss = model.loss(batch_cuda)[0]
    grads = torch.autograd.grad(loss, params, create_graph=True)
    eigs = []
    found = []
    for j in range(k):
        v = [torch.randn_like(p) for p in params]
        v = normalize(v)
        for fv in found:
            c = dot(v, fv)
            v = [x - c * y for x, y in zip(v, fv)]
        v = normalize(v)
        lam = 0.0
        for it in range(n_iter):
            Hv = torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)
            for fv in found:
                c = dot(Hv, fv)
                Hv = [x - c * y for x, y in zip(Hv, fv)]
            lam = dot(v, Hv)
            v = normalize(Hv)
            if it % 10 == 0:
                print(f'    eig[{j}] iter{it}: lam={lam.item():.4f}', flush=True)
        eigs.append(float(lam.item()))
        found.append(v)
        print(f'  eig[{j}] = {lam.item():.4f}', flush=True)
    return eigs


results = {}
for name, amode, mpath in [
    ('none',  'none',       f'{BASE}/runs/vedai_mm_9cls/weights/best.pt'),
    ('bidir', 'warp_bidir', f'{BASE}/runs/vedai_mm_bidir/weights/best.pt'),
]:
    print(f'===== {name} =====', flush=True)
    model = load_model(amode, mpath)
    eigs = hessian_topk(model, k=5, n_iter=40)
    results[name] = eigs
    print(f'{name} top-5 eigs: {eigs}', flush=True)
    # 每个模型算完就写一次，防止中断丢失
    with open(f'{BASE}/hessian_results.json', 'w') as f:
        json.dump(results, f)

print('FINAL:', json.dumps(results), flush=True)
print('SAVED hessian_results.json', flush=True)
