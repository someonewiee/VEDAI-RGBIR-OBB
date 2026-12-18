"""VEDAI 数据画像：类别分布 + 目标尺度分布（纯标签分析，不依赖模型）。

标签为 YOLO OBB 格式：class x1 y1 x2 y2 x3 y3 x4 y4（归一化 4 顶点）。
尺度按 COCO 标准：small <32^2, medium <96^2, large >=96^2（像素面积）。
"""
import glob
import os
import numpy as np

BASE = "/root/B1_ultralytics/data/VEDAI_mm_9cls"
NAMES = ["car", "truck", "tractor", "camping car", "van", "other", "pickup", "boat", "plane"]


def read_gt(txt_path):
    """返回 [(cls, area_px, w_px, h_px, aspect_ratio)]，坐标归一化，需乘图像尺寸得像素。"""
    out = []
    for line in open(txt_path):
        v = line.strip().split()
        if len(v) < 9:
            continue
        cls = int(float(v[0]))
        xs = [float(x) for x in v[1::2]]
        ys = [float(y) for y in v[2::2]]
        w = (max(xs) - min(xs)) * 512.0
        h = (max(ys) - min(ys)) * 512.0
        area = w * h
        ar = max(w, h) / (min(w, h) + 1e-6)
        out.append((cls, area, w, h, ar))
    return out


def main():
    lines = []
    for split in ["train", "val"]:
        files = sorted(glob.glob(f"{BASE}/labels/{split}/*.txt"))
        cls_count = {i: 0 for i in range(len(NAMES))}
        all_areas = []
        per_cls_area = {i: [] for i in range(len(NAMES))}
        per_cls_ar = {i: [] for i in range(len(NAMES))}
        for f in files:
            for cls, area, w, h, ar in read_gt(f):
                cls_count[cls] += 1
                all_areas.append(area)
                per_cls_area[cls].append(area)
                per_cls_ar[cls].append(ar)

        total = sum(cls_count.values())
        lines.append(f"\n=== split={split} (n_imgs={len(files)}, n_objs={total}) ===")
        lines.append("类别分布:")
        for i, name in enumerate(NAMES):
            c = cls_count[i]
            lines.append(f"  {name:12s}: {c:4d}  ({c/max(total,1)*100:5.1f}%)")
        # 尺度分布
        a = np.array(all_areas)
        small = (a < 32**2).sum()
        med = ((a >= 32**2) & (a < 96**2)).sum()
        large = (a >= 96**2).sum()
        lines.append(f"尺度分布: small(<32²)={small}({small/total*100:.1f}%)  "
                     f"medium(32²-96²)={med}({med/total*100:.1f}%)  "
                     f"large(>96²)={large}({large/total*100:.1f}%)")
        lines.append(f"面积统计: mean={a.mean():.0f}px²  median={np.median(a):.0f}px²  "
                     f"p10={np.percentile(a,10):.0f}  p90={np.percentile(a,90):.0f}")
        # 每类尺度 + 纵横比
        lines.append("每类尺度(中位面积px²) 与 纵横比(中位):")
        for i, name in enumerate(NAMES):
            if per_cls_area[i]:
                la = np.array(per_cls_area[i])
                lar = np.array(per_cls_ar[i])
                n_small = (la < 32**2).sum()
                lines.append(f"  {name:12s}: n={len(la):4d}  area_med={np.median(la):5.0f}  "
                             f"small占比={n_small/len(la)*100:4.1f}%  AR_med={np.median(lar):.2f}")

    out = "\n".join(lines)
    with open(f"{BASE}/vedai_profile.txt", "w") as fp:
        fp.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
