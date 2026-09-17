# -*- coding: utf-8 -*-
"""对比 hard 和 soft_v1 的最终 mAP。"""
import pandas as pd

for name in ["hard_baseline", "soft_v1"]:
    df = pd.read_csv(f"runs/{name}/results.csv")
    df.columns = [c.strip() for c in df.columns]
    m50 = df["metrics/mAP50(B)"].max()
    m5095 = df["metrics/mAP50-95(B)"].max()
    best_epoch = int(df.loc[df["metrics/mAP50(B)"].idxmax(), "epoch"])
    last5 = [round(x, 4) for x in df["metrics/mAP50(B)"].tail(5).tolist()]
    print(f"{name}: 最佳 mAP50={m50:.4f} (epoch {best_epoch}), 最佳 mAP50-95={m5095:.4f}")
    print(f"  最后5epoch mAP50: {last5}")
    print()
