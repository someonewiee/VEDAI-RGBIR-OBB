# -*- coding: utf-8 -*-
"""验证早期融合 baseline：前向 + 预训练加载 + stem 6 通道权重。"""
import torch
from dual_model import build_early_fusion_model

print('=== 1. 构建早期融合 OBB 模型 ===')
model = build_early_fusion_model(nc=1, use_obb=True, verbose=True)

# 检查 stem conv 输入通道
stem = model.model[0]
print('stem conv 输入通道:', stem.conv.in_channels, '输出通道:', stem.conv.out_channels)

# 参数量
n = sum(p.numel() for p in model.parameters())
print('参数量: %.2f M' % (n / 1e6))

print('\n=== 2. 预训练加载 ===')
loaded = model.load_pretrained('yolov8s.pt', verbose=True)

# 验证 stem conv 前后 3 通道一致
w = model.model[0].conv.weight.data
print('stem weight shape:', tuple(w.shape))
print('前3通道 == 后3通道:', torch.equal(w[:, :3], w[:, 3:]))

print('\n=== 3. 前向（6 通道输入）===')
model.train()
x = torch.zeros(2, 6, 640, 640).cuda()
model = model.cuda()
feats, angle = model(x)
print('feats 尺度数:', len(feats), 'feats[0] shape:', tuple(feats[0].shape))
print('angle shape:', tuple(angle.shape))

print('\n=== 4. half 精度（validate 场景）===')
model.half().eval()
x = torch.zeros(1, 6, 640, 640).half().cuda()
with torch.no_grad():
    feats, angle = model(x)
print('half 前向通过, feats dtype:', feats[0].dtype)

print('\n=== 全部通过 ===')
