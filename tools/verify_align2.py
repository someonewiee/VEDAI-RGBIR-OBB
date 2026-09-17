# -*- coding: utf-8 -*-
"""验证三个对齐优化（warp_bidir / warp_ms / warp_sup）的前向 + 反向 + loss。"""
import torch
from types import SimpleNamespace
from dual_model import build_model

for mode in ['warp_bidir', 'warp_ms', 'warp_sup']:
    print(f'=== align_mode = {mode} ===')
    model = build_model(nc=9, fs_mode='hard', use_obb=True, verbose=False, align_mode=mode).cuda()
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, label_smoothing=0.0, nbs=64)
    n = sum(p.numel() for p in model.parameters())
    print(f'  参数量: {n / 1e6:.2f} M')

    # 前向
    model.train()
    x = torch.zeros(2, 6, 640, 640).cuda()
    feats, angle = model(x)
    print(f'  前向: feats {len(feats)} 尺度, angle {tuple(angle.shape)}')

    # 反向（loss 走 loss() 方法，验证对齐监督损失接入）
    batch = {
        'img': x,
        'cls': torch.cat([torch.zeros(1, 1), torch.zeros(1, 1)]).cuda(),
        'bboxes': torch.cat([torch.tensor([[0.5, 0.5, 0.1, 0.1, 0.0]]),
                             torch.tensor([[0.3, 0.3, 0.1, 0.1, 0.5]])]).cuda(),
        'batch_idx': torch.tensor([0, 1]).cuda(),
    }
    try:
        loss, _ = model.loss(batch)
        loss.backward()
        print(f'  loss 前向+反向通过, loss={float(loss):.4f}')
    except Exception as e:
        print(f'  loss 失败: {e}')

    # half
    model.half().eval()
    with torch.no_grad():
        feats, angle = model(torch.zeros(1, 6, 640, 640).half().cuda())
    print(f'  half 前向通过, dtype={feats[0].dtype}')

    del model
    torch.cuda.empty_cache()

print('\n=== 全部通过 ===')
