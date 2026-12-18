# -*- coding: utf-8 -*-
"""car/pickup 判别分析 —— 正确版：验证集 + image-grouped LOOCV。

背景：论文 §4.5 声称用「验证集 134 car + 95 pickup + 1-NN leave-one-out」，
但旧脚本 verify_geom_stats.py 实际用的是「训练集 1215 car + 846 pickup + 80/20 留出」。
本脚本按论文声称的口径（验证集）+ 审稿人 R3-C3 要求（image-grouped LOOCV）重做。

方法：
  1. 数据：验证集（VEDAI_mm_9cls val），car(0) + pickup(6)
  2. 分组：以源图像为分组单位（VEDAI 文件名即图号，可提取 image id）
  3. image-grouped LOOCV：留一图出，用其余图的全部对象做 1-NN（余弦）
  4. 特征：几何6维 / RGB灰度576 / IR灰度576 / RGB+IR
  5. 统计：图级 cluster bootstrap 95% CI + 配对置换检验（按图分组）
"""
import cv2
import numpy as np
import glob
import os

# 验证集数据根目录（RGB 图 / IR 图 / OBB 标注分别位于 images/val、ir/val、labels/val 下）。
# 复现时可用环境变量覆盖，例如：VEDAI_VAL_ROOT=/path/to/VEDAI_mm_9cls python analyze_car_pickup_grouped.py
DATA_ROOT = os.environ.get("VEDAI_VAL_ROOT", "/root/B1_ultralytics/data/VEDAI_mm_9cls")
RGB_VAL = os.path.join(DATA_ROOT, "images", "val")
IR_VAL = os.path.join(DATA_ROOT, "ir", "val")
LBL_VAL = os.path.join(DATA_ROOT, "labels", "val")
CAR, PICKUP = 0, 6
CROP = 24


def crop_center(img, cx, cy):
    x0 = int(round(cx - CROP / 2)); y0 = int(round(cy - CROP / 2))
    patch = np.zeros((CROP, CROP), dtype=np.float32)
    h_, w_ = img.shape
    x1 = min(x0 + CROP, w_); y1 = min(y0 + CROP, h_)
    xx0 = max(0, x0); yy0 = max(0, y0)
    sx = xx0 - x0; sy = yy0 - y0
    patch[sy:sy + (y1 - yy0), sx:sx + (x1 - xx0)] = img[yy0:y1, xx0:x1]
    return patch


def extract():
    """返回按图分组的对象特征。groups: {image_id: {cls, G, R, I}}"""
    groups = {}
    for txt in sorted(glob.glob(f"{LBL_VAL}/*.txt")):
        img_id = os.path.basename(txt)[:-4]
        rgb = cv2.imread(f"{RGB_VAL}/{img_id}.png", cv2.IMREAD_GRAYSCALE)
        ir = cv2.imread(f"{IR_VAL}/{img_id}.png", cv2.IMREAD_GRAYSCALE)
        if rgb is None or ir is None:
            continue
        Gs, Rs, Is, ys = [], [], [], []
        for line in open(txt):
            v = line.strip().split()
            if len(v) < 9:
                continue
            cls = int(float(v[0]))
            if cls not in (CAR, PICKUP):
                continue
            xs = [float(v[1]), float(v[3]), float(v[5]), float(v[7])]
            ys_ = [float(v[2]), float(v[4]), float(v[6]), float(v[8])]
            cx = sum(xs) / 4 * 512; cy = sum(ys_) / 4 * 512
            w = (max(xs) - min(xs)) * 512; h = (max(ys_) - min(ys_)) * 512
            diag = np.hypot(w, h)
            bbox_area = w * h
            compact = bbox_area / (diag ** 2 + 1e-6)
            Gs.append([bbox_area, w, h, max(w, h) / (min(w, h) + 1e-6), diag, compact])
            Rs.append(crop_center(rgb, cx, cy).flatten())
            Is.append(crop_center(ir, cx, cy).flatten())
            ys.append(cls)
        if Gs:
            groups[img_id] = {
                "G": np.array(Gs), "R": np.array(Rs),
                "I": np.array(Is), "y": np.array(ys),
            }
    return groups


def norm(X):
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def feature_matrix(groups, key):
    """把指定特征拼成 [N, d]，并返回每个对象所属图 id 列表。"""
    X, y, gids = [], [], []
    for gid, g in groups.items():
        X.append(g[key]); y.append(g["y"]); gids.extend([gid] * len(g["y"]))
    return np.vstack(X), np.concatenate(y), gids


def image_grouped_loocv(X, y, gids):
    """留一图出：每次留出一张图的全部对象，用其余对象 1-NN 预测。返回总体准确率。"""
    X = norm(X)
    uniq = sorted(set(gids))
    correct = 0; total = 0
    for gid in uniq:
        te_idx = [i for i, g in enumerate(gids) if g == gid]
        tr_idx = [i for i, g in enumerate(gids) if g != gid]
        sim = X[te_idx] @ X[tr_idx].T
        pred = y[tr_idx][sim.argmax(1)]
        correct += (pred == y[te_idx]).sum()
        total += len(te_idx)
    return correct / total


def per_image_acc(X, y, gids):
    """返回每张图的准确率列表（用于图级 bootstrap）。"""
    X = norm(X)
    uniq = sorted(set(gids))
    accs, weights = [], []
    for gid in uniq:
        te_idx = [i for i, g in enumerate(gids) if g == gid]
        tr_idx = [i for i, g in enumerate(gids) if g != gid]
        sim = X[te_idx] @ X[tr_idx].T
        pred = y[tr_idx][sim.argmax(1)]
        accs.append((pred == y[te_idx]).mean())
        weights.append(len(te_idx))
    return np.array(accs), np.array(weights)


def cluster_bootstrap_ci(accs, weights, n_boot=5000, seed=0):
    """图级 cluster bootstrap：重采样图，算加权准确率，取 95% CI。"""
    rng = np.random.RandomState(seed)
    n = len(accs)
    means = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        a = accs[idx]; w = weights[idx]
        means.append((a * w).sum() / w.sum())
    return np.percentile(means, [2.5, 97.5]), np.mean(means), np.std(means)


def paired_permutation_image(Xa, Xb, y, gids, n_perm=5000, seed=42):
    """配对置换检验（按图分组）：检验 A 与 B 的 image-grouped LOOCV 准确率差异。

    H0: A 与 B 无差异。对每个对象，其「A预测对 / B预测对」是配对的；
    按图分组做符号置换（对每张图，整体交换 A/B 标签），重算差异，构造零分布。
    """
    rng = np.random.RandomState(seed)
    Xa = norm(Xa); Xb = norm(Xb)
    uniq = sorted(set(gids))

    # 每个对象的配对结果：a_correct, b_correct
    a_correct = np.zeros(len(y), dtype=bool)
    b_correct = np.zeros(len(y), dtype=bool)
    for gid in uniq:
        te_idx = np.array([i for i, g in enumerate(gids) if g == gid])
        tr_idx = np.array([i for i, g in enumerate(gids) if g != gid])
        pa = y[tr_idx][(Xa[te_idx] @ Xa[tr_idx].T).argmax(1)]
        pb = y[tr_idx][(Xb[te_idx] @ Xb[tr_idx].T).argmax(1)]
        a_correct[te_idx] = pa == y[te_idx]
        b_correct[te_idx] = pb == y[te_idx]

    diff_obs = a_correct.mean() - b_correct.mean()
    # 按图分组，每图一组 (该图内 a_correct, b_correct)
    groups_ab = {}
    for i, g in enumerate(gids):
        groups_ab.setdefault(g, []).append((a_correct[i], b_correct[i]))

    count = 0
    for _ in range(n_perm):
        # 对每张图，随机决定是否交换 a/b
        da = []; db = []
        for g, pairs in groups_ab.items():
            swap = rng.rand() < 0.5
            for (ac, bc) in pairs:
                if swap:
                    da.append(bc); db.append(ac)
                else:
                    da.append(ac); db.append(bc)
        da = np.array(da); db = np.array(db)
        if abs(da.mean() - db.mean()) >= abs(diff_obs):
            count += 1
    return (count + 1) / (n_perm + 1), diff_obs


def main():
    groups = extract()
    n_obj = sum(len(g["y"]) for g in groups.values())
    n_car = sum((g["y"] == CAR).sum() for g in groups.values())
    n_pickup = sum((g["y"] == PICKUP).sum() for g in groups.values())
    n_img = len(groups)

    print("=== 验证集 car/pickup 数据概况 ===")
    print(f"含 car/pickup 的验证图数: {n_img}")
    print(f"对象总数: {n_obj}  (car={n_car}, pickup={n_pickup})")
    print(f"随机猜 baseline (weighted) ≈ {max(n_car, n_pickup)/n_obj*100:.1f}%")
    print()

    keys = {"几何(6维)": "G", "RGB灰度": "R", "IR灰度": "I", "RGB+IR": "RI"}
    # 预构建 RGB+IR
    for gid, g in groups.items():
        g["RI"] = np.hstack([g["R"], g["I"]])

    results = {}
    print("=== image-grouped LOOCV 准确率（留一图出） ===")
    for name, k in keys.items():
        X, y, gids = feature_matrix(groups, k)
        acc = image_grouped_loocv(X, y, gids)
        accs, weights = per_image_acc(X, y, gids)
        ci, mean_boot, std_boot = cluster_bootstrap_ci(accs, weights)
        results[k] = (X, y, gids, acc, ci, accs, weights)
        print(f"{name:12s}: acc={acc*100:.2f}%  (bootstrap 95%CI=[{ci[0]*100:.2f}, {ci[1]*100:.2f}]%)")

    print()
    print("=== 配对置换检验（按图分组，5000 次） ===")
    # 几何 vs RGB
    Xg, y, gids, _, _, _, _ = results["G"]
    Xr, _, _, _, _, _, _ = results["R"]
    p_GR, d_GR = paired_permutation_image(Xg, Xr, y, gids)
    print(f"几何 vs RGB: 差异={d_GR*100:+.2f} 点, p={p_GR:.4f}")

    Xi, _, _, _, _, _, _ = results["I"]
    p_IR, d_IR = paired_permutation_image(Xi, Xr, y, gids)
    print(f"IR vs RGB: 差异={d_IR*100:+.2f} 点, p={p_IR:.4f}")

    Xri, _, _, _, _, _, _ = results["RI"]
    p_RI, d_RI = paired_permutation_image(Xr, Xri, y, gids)
    print(f"RGB vs RGB+IR (IR增量): 差异={d_RI*100:+.2f} 点 (RGB-(RGB+IR)), p={p_RI:.4f}")


if __name__ == "__main__":
    main()
