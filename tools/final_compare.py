import pandas as pd

df = pd.read_csv("runs/vedai_mm_obb/results.csv")
df.columns = [c.strip() for c in df.columns]
m50 = df["metrics/mAP50(B)"].max()
m5095 = df["metrics/mAP50-95(B)"].max()
best_ep50 = int(df.loc[df["metrics/mAP50(B)"].idxmax(), "epoch"])
best_ep5095 = int(df.loc[df["metrics/mAP50-95(B)"].idxmax(), "epoch"])
tail = [round(x, 4) for x in df["metrics/mAP50-95(B)"].tail(5).tolist()]
print(f"多模态OBB: best mAP50={m50:.4f} (ep{best_ep50}), best mAP50-95={m5095:.4f} (ep{best_ep5095})")
print(f"最后5epoch mAP50-95: {tail}")

# 汇总三个实验
print("\n=== B-2 完整对比 ===")
rows = {
    "单模态RGB+HBB": ("runs_vedai/vedai_hbb/results.csv",),
    "单模态RGB+OBB": ("runs_vedai/vedai_obb/results.csv",),
    "多模态RGB+IR+OBB": ("runs/vedai_mm_obb/results.csv",),
}
for name, (p,) in rows.items():
    try:
        d = pd.read_csv(p)
        d.columns = [c.strip() for c in d.columns]
        m50v = d["metrics/mAP50(B)"].max()
        m5095v = d["metrics/mAP50-95(B)"].max()
        print(f"{name}: mAP50={m50v:.4f}, mAP50-95={m5095v:.4f}")
    except Exception as e:
        print(f"{name}: 读取失败 {e}")
