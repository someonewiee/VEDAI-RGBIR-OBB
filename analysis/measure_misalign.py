"""VEDAI RGB-IR 错位真值诊断。

方法：
1. 相位相关 (cv2.phaseCorrelate) 对每一对 RGB/IR 估计全局平移 (dx, dy)。
   返回的 (dx, dy) 表示把 IR 对齐到 RGB 所需的平移（IR 相对 RGB 的位移）。
2. 稠密光流 (cv2.calcOpticalFlowFarneback) 对抽样图像估计逐像素位移场，
   用于判断错位是均匀平移还是局部形变。

输出：misalign_stats.txt（逐图明细 + 汇总统计）。
"""
import cv2
import numpy as np
import glob
import os

BASE = "/root/B1_ultralytics/data/VEDAI_mm_9cls"
RGB_DIR = f"{BASE}/images"
IR_DIR = f"{BASE}/ir"
SPLITS = ["train", "val"]

# 光流抽样（均匀抽样 N 对，避免全部跑光流太慢）
FLOW_SAMPLE = 24


def phase_shift(rgb_gray, ir_gray):
    """返回 (dx, dy, response)。dx>0 表示 IR 相对 RGB 向右偏移。"""
    (dx, dy), response = cv2.phaseCorrelate(
        rgb_gray.astype(np.float32), ir_gray.astype(np.float32)
    )
    return dx, dy, response


def dense_flow(rgb_gray, ir_gray):
    """返回位移场的 (mean_mag, p90_mag, max_mag)。"""
    flow = cv2.calcOpticalFlowFarneback(
        ir_gray, rgb_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return float(mag.mean()), float(np.percentile(mag, 90)), float(mag.max())


def summarize(name, arr):
    a = np.array(arr)
    return {
        "name": name,
        "n": int(len(a)),
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
    }


def main():
    rows = []  # (name, split, dx, dy, response)
    for split in SPLITS:
        rgb_files = sorted(glob.glob(f"{RGB_DIR}/{split}/*.png"))
        for f in rgb_files:
            name = os.path.basename(f)
            ir_f = os.path.join(IR_DIR, split, name)
            if not os.path.exists(ir_f):
                continue
            rgb = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            ir = cv2.imread(ir_f, cv2.IMREAD_GRAYSCALE)
            if rgb is None or ir is None:
                continue
            if rgb.shape != ir.shape:
                continue
            dx, dy, resp = phase_shift(rgb, ir)
            rows.append((name, split, dx, dy, resp))

    dxs = [r[2] for r in rows]
    dys = [r[3] for r in rows]
    mags = [np.hypot(r[2], r[3]) for r in rows]
    resps = [r[4] for r in rows]

    lines = []
    lines.append("=== VEDAI RGB-IR 错位真值诊断（相位相关）===")
    lines.append(f"总样本对: {len(rows)}")
    lines.append("")
    for s in SPLITS:
        idx = [i for i, r in enumerate(rows) if r[1] == s]
        s_dx = [dxs[i] for i in idx]
        s_dy = [dys[i] for i in idx]
        s_mag = [mags[i] for i in idx]
        lines.append(f"--- split={s} (n={len(idx)}) ---")
        lines.append(f"  dx: {_fmt(s_dx)}")
        lines.append(f"  dy: {_fmt(s_dy)}")
        lines.append(f"  |shift|(总位移): {_fmt(s_mag)}")

    lines.append("")
    lines.append("=== 全部汇总 ===")
    lines.append(f"dx: {_fmt(dxs)}")
    lines.append(f"dy: {_fmt(dys)}")
    lines.append(f"|shift| 总位移: {_fmt(mags)}")
    lines.append(f"response(置信度): {_fmt(resps)}")

    # 系统性判断：dx/dy 的 std 相对 mean
    lines.append("")
    lines.append("=== 系统性判断 ===")
    lines.append(
        f"dx: mean={np.mean(dxs):.3f}px, std={np.std(dxs):.3f}px, "
        f"std/|mean|={abs(np.std(dxs)/max(abs(np.mean(dxs)),1e-6)):.2f}"
    )
    lines.append(
        f"dy: mean={np.mean(dys):.3f}px, std={np.std(dys):.3f}px, "
        f"std/|mean|={abs(np.std(dys)/max(abs(np.mean(dys)),1e-6)):.2f}"
    )
    # 位移方向一致性（矢量均值 vs 标量均值）
    vec_mean = np.hypot(np.mean(dxs), np.mean(dys))
    scalar_mean = np.mean(mags)
    lines.append(f"矢量均值 |mean(dx,dy)| = {vec_mean:.3f}px（系统性分量）")
    lines.append(f"标量均值 mean|shift|  = {scalar_mean:.3f}px（含随机分量）")
    lines.append(f"系统性占比 = {vec_mean/max(scalar_mean,1e-6)*100:.1f}%")

    # 光流抽样
    lines.append("")
    lines.append(f"=== 稠密光流抽样（{FLOW_SAMPLE} 对，train 均匀抽）===")
    train_files = sorted(glob.glob(f"{RGB_DIR}/train/*.png"))
    step = max(1, len(train_files) // FLOW_SAMPLE)
    flow_means = []
    flow_p90s = []
    flow_maxs = []
    for f in train_files[::step][:FLOW_SAMPLE]:
        name = os.path.basename(f)
        ir_f = os.path.join(IR_DIR, "train", name)
        rgb = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        ir = cv2.imread(ir_f, cv2.IMREAD_GRAYSCALE)
        m, p90, mx = dense_flow(rgb, ir)
        flow_means.append(m)
        flow_p90s.append(p90)
        flow_maxs.append(mx)
    lines.append(f"  光流 mean 位移: {_fmt(flow_means)}")
    lines.append(f"  光流 p90 位移:  {_fmt(flow_p90s)}")
    lines.append(f"  光流 max 位移:  {_fmt(flow_maxs)}")

    # 保存逐图明细
    with open(f"{BASE}/misalign_detail.txt", "w") as fp:
        fp.write("name,split,dx,dy,response\n")
        for r in rows:
            fp.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f},{r[4]:.4f}\n")

    out = "\n".join(lines)
    with open(f"{BASE}/misalign_stats.txt", "w") as fp:
        fp.write(out + "\n")
    print(out)


def _fmt(arr):
    a = np.array(arr)
    return (
        f"mean={a.mean():.3f} std={a.std(ddof=1):.3f} "
        f"median={np.median(a):.3f} p90={np.percentile(a,90):.3f} "
        f"p99={np.percentile(a,99):.3f} max={a.max():.3f}"
    )


if __name__ == "__main__":
    main()
