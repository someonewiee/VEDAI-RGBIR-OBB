# -*- coding: utf-8 -*-
import csv, numpy as np

configs = {
    'HBB (single-modal RGB)': ['runs_vedai/vedai_hbb', 'runs_vedai/vedai_hbb_s1', 'runs_vedai/vedai_hbb_s2'],
    'OBB (single-modal RGB)': ['runs_vedai/vedai_obb', 'runs_vedai/vedai_obb_s1', 'runs_vedai/vedai_obb_s2'],
    'Early fusion (RGB+IR concat + OBB)': ['runs/vedai_mm_early_fusion', 'runs/vedai_mm_early_fusion_s1', 'runs/vedai_mm_early_fusion_s2'],
    'Dual-branch + CSIFF + OBB': ['runs/vedai_mm_obb', 'runs/vedai_mm_obb_s1', 'runs/vedai_mm_obb_s2'],
}

def load(run):
    return list(csv.DictReader(open(run + '/results.csv')))

print('===== method 1: mAP50 & mAP50-95 each max over epochs (Table 2 protocol) =====')
for name, runs in configs.items():
    m50, m5095 = [], []
    for r in runs:
        rows = load(r)
        m50.append(max(float(x['metrics/mAP50(B)']) for x in rows))
        m5095.append(max(float(x['metrics/mAP50-95(B)']) for x in rows))
    print('%-34s mAP50   = %s  mean=%.4f std=%.4f' % (name, ['%.4f' % v for v in m50], np.mean(m50), np.std(m50)))
    print('%-34s mAP5095 = %s  mean=%.4f std=%.4f' % ('', ['%.4f' % v for v in m5095], np.mean(m5095), np.std(m5095)))

print()
print('===== method 2: best.pt (fitness=0.05*mAP50+0.95*mAP50-95) single model =====')
for name, runs in configs.items():
    m50, m5095 = [], []
    for r in runs:
        rows = load(r)
        b = max(rows, key=lambda x: 0.05 * float(x['metrics/mAP50(B)']) + 0.95 * float(x['metrics/mAP50-95(B)']))
        m50.append(float(b['metrics/mAP50(B)']))
        m5095.append(float(b['metrics/mAP50-95(B)']))
    print('%-34s mAP50   = %s  mean=%.4f std=%.4f' % (name, ['%.4f' % v for v in m50], np.mean(m50), np.std(m50)))
    print('%-34s mAP5095 = %s  mean=%.4f std=%.4f' % ('', ['%.4f' % v for v in m5095], np.mean(m5095), np.std(m5095)))
