import pandas as pd
for name in ["vedai_hbb", "vedai_obb"]:
    df = pd.read_csv(f"runs_vedai/{name}/results.csv")
    df.columns = [c.strip() for c in df.columns]
    m50 = df["metrics/mAP50(B)"].max()
    m5095 = df["metrics/mAP50-95(B)"].max()
    best_epoch = int(df.loc[df["metrics/mAP50(B)"].idxmax(), "epoch"])
    tail = [round(x, 4) for x in df["metrics/mAP50(B)"].tail(5).tolist()]
    print(f"{name}: best mAP50={m50:.4f} (ep{best_epoch}), mAP50-95={m5095:.4f}")
    print(f"  最后5epoch mAP50: {tail}")
