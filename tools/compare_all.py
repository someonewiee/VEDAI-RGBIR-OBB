# -*- coding: utf-8 -*-
"""提取四个实验（含早期融合）的最终对比。"""
import pandas as pd

configs = [
    ('vedai_hbb', '单模态RGB+HBB'),
    ('vedai_obb', '单模态RGB+OBB'),
    ('vedai_mm_early_fusion', '早期融合RGB+IR+OBB'),
    ('vedai_mm_obb', '双分支+CSIFF+OBB (Ours)'),
]

print('=' * 60)
print('横向对比表（VEDAI fold01，单类 vehicle）')
print('=' * 60)
for name, label in configs:
    try:
        df = pd.read_csv(f'runs_vedai/{name}/results.csv') if 'vedai_' in name and 'mm_' not in name else pd.read_csv(f'runs/{name}/results.csv')
    except Exception:
        df = pd.read_csv(f'runs/{name}/results.csv')
    df.columns = [c.strip() for c in df.columns]
    m50 = df['metrics/mAP50(B)'].max()
    m5095 = df['metrics/mAP50-95(B)'].max()
    ep50 = int(df.loc[df['metrics/mAP50(B)'].idxmax(), 'epoch'])
    ep5095 = int(df.loc[df['metrics/mAP50-95(B)'].idxmax(), 'epoch'])
    print(f'{label:24s} | mAP50={m50:.4f} (ep{ep50:3d}) | mAP50-95={m5095:.4f} (ep{ep5095:3d})')
