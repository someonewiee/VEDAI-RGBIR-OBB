# -*- coding: utf-8 -*-
"""只 hook bidir 模型的偏移场，打印并保存各尺度偏移幅度统计。
用于论文「偏移场可视化」的定量描述（证明模型学到了小幅、有结构的对齐）。"""
import os, sys
import cv2
import numpy as np
import torch
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
from dual_model import build_model

BASE = '/root/B1_ultralytics'
VAL_RGB = f'{BASE}/data/VEDAI_mm_9cls/images/val'
VAL_IR = f'{BASE}/data/VEDAI_mm_9cls/ir/val'
OUT = f'{BASE}/vis_offset_perclass'
os.makedirs(OUT, exist_ok=True)
TARGETS = ['00000025', '00000300']


def load_model(path):
    ckpt = torch.load(path, map_location='cpu')
    old = ckpt.get('model', ckpt)
    sd = old.state_dict() if hasattr(old, 'state_dict') else old
    m = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode='warp_bidir', verbose=False)
    m.load_state_dict(sd, strict=False)
    return m.cuda().eval()


def letterbox6(im, imgsz=640, rect_shape=672):
    h0, w0 = im.shape[:2]
    r = imgsz / max(h0, w0)
    w = min(int(np.ceil(w0 * r)), imgsz)
    h = min(int(np.ceil(h0 * r)), imgsz)
    if (w, h) != (w0, h0):
        im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    dw, dh = rect_shape - w, rect_shape - h
    top, bottom = dh // 2, dh - dh // 2
    left, right = dw // 2, dw - dw // 2
    if dw > 0 or dh > 0:
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114, 114))
    return im


lines = []
m = load_model(f'{BASE}/runs/vedai_mm_bidir/weights/best.pt')
for sid in TARGETS:
    rgb = cv2.imread(f'{VAL_RGB}/{sid}.png')
    ir = cv2.imread(f'{VAL_IR}/{sid}.png')
    im = np.concatenate([rgb, ir], axis=2).astype(np.float32)
    im6 = letterbox6(im, 640)
    x = torch.from_numpy(np.ascontiguousarray(im6.transpose(2, 0, 1)[None])).float().cuda() / 255.0

    caps = {}
    def make_hook(k):
        def h(mod, inp, out):
            caps[k] = out.detach().cpu()[0]
        return h
    handles = []
    for s in ['p3', 'p4', 'p5']:
        handles.append(m.align[s].offset_rgb.register_forward_hook(make_hook(f'{s}_rgb')))
        handles.append(m.align[s].offset_ir.register_forward_hook(make_hook(f'{s}_ir')))
    with torch.no_grad():
        m(x)
    for h in handles:
        h.remove()

    print(f'--- {sid} ---')
    lines.append(f'--- {sid} ---')
    # 偏移单位：模型内部 feature 网格坐标（1 单位 = 1 个 feature cell）
    for s in ['p3', 'p4', 'p5']:
        for mod in ['rgb', 'ir']:
            off = caps[f'{s}_{mod}']  # [2,H,W]
            mag = (off[0] ** 2 + off[1] ** 2).sqrt()
            # 换算到原图像素：p3 stride=8, p4=16, p5=32
            stride = {'p3': 8, 'p4': 16, 'p5': 32}[s]
            px = mag.mean().item() * stride
            print(f'  {s}_{mod}: |off| mean={mag.mean().item():.4f} (={px:.2f}px) '
                  f'max={mag.max().item():.4f} dx_std={off[0].std().item():.4f}')
            lines.append(f'  {s}_{mod}: |off| mean={mag.mean().item():.4f} (={px:.2f}px) '
                         f'max={mag.max().item():.4f} dx_std={off[0].std().item():.4f}')

with open(f'{OUT}/offset_stats.txt', 'w') as f:
    f.write('\n'.join(lines) + '\n')
print('saved offset_stats.txt')
