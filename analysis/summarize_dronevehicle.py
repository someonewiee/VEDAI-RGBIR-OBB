# -*- coding: utf-8 -*-
"""DroneVehicle none vs BMA 6 次训练结果汇总：提取 mAP50/mAP50-95（各自跨 epoch 最大，
与 VEDAI 口径一致），报 3 种子 mean±std + 配对 t 检验。
"""
import csv
import numpy as np
from scipy import stats

RUNS = {
    'none': ['runs/dronevehicle_none_s0', 'runs/dronevehicle_none_s1', 'runs/dronevehicle_none_s2'],
    'bidir': ['runs/dronevehicle_bidir_s0', 'runs/dronevehicle_bidir_s1', 'runs/dronevehicle_bidir_s2'],
}


def load(run):
    return list(csv.DictReader(open(run + '/results.csv')))


def paired(a, b, label):
    d = np.array(b) - np.array(a)
    n = len(d); df = n - 1
    m = d.mean(); sd = d.std(ddof=1); sem = sd / np.sqrt(n)
    t = m / sem
    p = 2 * stats.t.sf(abs(t), df)
    tc = stats.t.ppf(0.975, df)
    lo, hi = m - tc * sem, m + tc * sem
    print('%-20s diff=%.4f (%.2f pts) std=%.4f t=%.2f p=%.4f 95%%CI=[%.3f, %.3f]pts'
          % (label, m, m * 100, sd, t, p, lo * 100, hi * 100))
    return m, sd, p


def main():
    out = []
    for name, runs in RUNS.items():
        m50, m5095 = [], []
        for r in runs:
            rows = load(r)
            m50.append(max(float(x['metrics/mAP50(B)']) for x in rows))
            m5095.append(max(float(x['metrics/mAP50-95(B)']) for x in rows))
        print('%-6s mAP50   = %s  mean=%.4f std=%.4f' % (name, ['%.4f' % v for v in m50], np.mean(m50), np.std(m50)))
        print('%-6s mAP50-95= %s  mean=%.4f std=%.4f' % ('', ['%.4f' % v for v in m5095], np.mean(m5095), np.std(m5095)))
        out.append((name, np.array(m50), np.array(m5095)))
    (n50, n5095) = out[0][1], out[0][2]
    (b50, b5095) = out[1][1], out[1][2]

    print('\n=== 配对 t 检验 (bidir - none) ===')
    paired(n50, b50, 'mAP50')
    paired(n5095, b5095, 'mAP50-95')


if __name__ == '__main__':
    main()
