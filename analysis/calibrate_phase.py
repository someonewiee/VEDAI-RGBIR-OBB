"""相位相关标定实验：在 VEDAI 图像上人为施加已知平移，验证 cv2.phaseCorrelate
能否准确恢复该平移。这是对「错位≈0.1px」结论的交叉验证/标定。

原理：如果相位相关能在一个亚像素量级上准确恢复人为施加的已知平移（0.5/1/2/3/5px），
则其对 VEDAI 真实错位的测量（median 0.078px）是可信的；
反之若相位相关对亚像素平移不敏感，则 0.078px 可能是测量下限而非真实错位。

输出：phase_calibration.txt
"""
import cv2
import numpy as np
import glob
import os

BASE = "/root/B1_ultralytics/data/VEDAI_mm_9cls"
RGB_DIR = f"{BASE}/images"
IR_DIR = f"{BASE}/ir"

# 人为施加的已知平移（像素），含亚像素：0.5 通过 subpixel shift 用仿射变换实现
SHIFTS = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0]

# 抽样图像对数量
N_SAMPLE = 60


def shift_image(img, dx, dy):
    """对灰度图施加 (dx, dy) 平移（dx>0 向右，dy>0 向下），亚像素用双线性插值。"""
    h, w = img.shape
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def main():
    rgb_files = sorted(glob.glob(f"{RGB_DIR}/train/*.png"))[:N_SAMPLE]
    lines = []
    lines.append("=== 相位相关标定实验（合成已知错位）===")
    lines.append(f"抽样 {len(rgb_files)} 对，施加平移 {SHIFTS}px（x=y 方向各该值，对角平移）")
    lines.append("")

    all_rows = []  # (shift, err, dx_meas, dy_meas)
    for s in SHIFTS:
        errs = []
        dxs = []
        dys = []
        for f in rgb_files:
            name = os.path.basename(f)
            ir_f = os.path.join(IR_DIR, "train", name)
            rgb = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
            ir = cv2.imread(ir_f, cv2.IMREAD_GRAYSCALE)
            if rgb is None or ir is None or rgb.shape != ir.shape:
                continue
            # 先对齐 IR 到 RGB（用原始相位相关估计，抵消 VEDAI 固有的微小错位）
            (base_dx, base_dy), _ = cv2.phaseCorrelate(
                rgb.astype(np.float32), ir.astype(np.float32))
            # 在已对齐基础上施加已知平移 s
            ir_shifted = shift_image(ir, base_dx + s, base_dy + s)
            (dx_meas, dy_meas), resp = cv2.phaseCorrelate(
                rgb.astype(np.float32), ir_shifted.astype(np.float32))
            # 测量到的「额外」平移 = 施加后的测量 - 基线的固有平移估计
            true_mag = s * np.sqrt(2)  # 对角平移的总量级
            meas_mag = np.hypot(dx_meas, dy_meas)
            err = meas_mag - true_mag
            errs.append(err)
            dxs.append(dx_meas)
            dys.append(dy_meas)
            all_rows.append((s, err, dx_meas, dy_meas))
        errs = np.array(errs)
        lines.append(
            f"施加 {s}px（对角总量 {s*np.sqrt(2):.3f}px）："
            f"测得 |shift| mean={np.hypot(np.mean(dxs), np.mean(dys)):.3f}px, "
            f"误差 mean={errs.mean():+.3f}px, std={errs.std():.3f}px, "
            f"|误差|均值={np.abs(errs).mean():.3f}px, max误差={np.abs(errs).max():.3f}px"
        )

    lines.append("")
    lines.append("=== 结论判读 ===")
    # 关键：0.5px（亚像素）时的误差，反映方法对亚像素的灵敏度
    sub = np.array([abs(r[1]) for r in all_rows if r[0] == 0.5])
    one = np.array([abs(r[1]) for r in all_rows if r[0] == 1.0])
    lines.append(f"0.5px 亚像素标定 |误差| 均值 = {sub.mean():.3f}px（若此值接近 0.5，说明亚像素测量不可分辨）")
    lines.append(f"1.0px 标定 |误差| 均值 = {one.mean():.3f}px")
    lines.append(
        "若 0.5px 施加量的测量误差 < 0.2px，则相位相关能分辨亚像素，"
        "0.078px 的中位数错位是可信的真实测量而非测量下限。"
    )

    out = "\n".join(lines)
    with open(f"{BASE}/phase_calibration.txt", "w") as fp:
        fp.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
