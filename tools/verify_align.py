# -*- coding: utf-8 -*-
"""验证模态对齐模块（deform/warp）的前向 + 反向 + half。"""
import torch
from dual_model import build_model

for mode in ['none', 'deform', 'warp']:
    print(f'=== align_mode = {mode} ===')
    model = build_model(nc=9, fs_mode='hard', use_obb=True, verbose=False, align_mode=mode).cuda()

    # 参数量对比
    n = sum(p.numel() for p in model.parameters())
    print(f'  参数量: {n / 1e6:.2f} M')

    # 前向
    model.train()
    x = torch.zeros(2, 6, 640, 640).cuda()
    feats, angle = model(x)
    print(f'  前向: feats {len(feats)} 尺度, angle {tuple(angle.shape)}')

    # 反向（用 feats 简单 sum 做 loss 反传）
    loss = sum(f.sum() for f in feats) + angle.sum()
    loss.backward()
    grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    print(f'  反向: 梯度正常 = {grad_ok}')

    # half
    model.half().eval()
    with torch.no_grad():
        feats, angle = model(torch.zeros(1, 6, 640, 640).half().cuda())
    print(f'  half 前向通过, dtype={feats[0].dtype}')

    del model
    torch.cuda.empty_cache()

print('\n=== 全部通过 ===')
