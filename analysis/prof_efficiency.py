# -*- coding: utf-8 -*-
"""统计各配置的参数量 / FLOPs / FPS，用于论文效率对比表。
在服务器运行：6 通道输入 640x640，OBB 9 类。
"""
import sys, time
import torch
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
from thop import profile, clever_format
from dual_model import build_model

CONFIGS = [
    ('none (baseline)', 'none'),
    ('deform',          'deform'),
    ('warp (unidir)',   'warp'),
    ('bidir (BMA)',     'warp_bidir'),
    ('ms',              'warp_ms'),
    ('sup',             'warp_sup'),
    ('bidir+ms',        'warp_bidir_ms'),
]

print('=' * 60)
print('参数量 + FLOPs (输入 [1,6,640,640])')
print('=' * 60)
for name, mode in CONFIGS:
    m = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode=mode, verbose=False)
    params = sum(p.numel() for p in m.parameters())
    x = torch.randn(1, 6, 640, 640)
    try:
        flops, _ = profile(m, inputs=(x,), verbose=False)
        flops_g = flops / 1e9
    except Exception as e:
        flops_g = float('nan')
        print(f'  [warn] {name} FLOPs 计算失败: {e}')
    print(f'{name:20s}  params={params/1e6:6.2f}M  FLOPs={flops_g:7.2f}G')

print()
print('=' * 60)
print('推理速度 FPS (GPU, batch=1, fp32, 640)')
print('=' * 60)
for name, mode in [('none (baseline)', 'none'), ('bidir (BMA)', 'warp_bidir')]:
    m = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode=mode, verbose=False).cuda().eval()
    x = torch.randn(1, 6, 640, 640).cuda()
    with torch.no_grad():
        for _ in range(10):  # warmup
            m(x)
        torch.cuda.synchronize()
        N = 100
        t0 = time.time()
        for _ in range(N):
            m(x)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / N
    print(f'{name:20s}  {dt*1000:6.1f} ms/img   FPS={1/dt:6.1f}')
