# -*- coding: utf-8 -*-
"""
R2 实验：错位尾部分布 vs 检测表现（逐图分析）

回应 DA-C1 挑战：错位「非瓶颈」用中位数 0.078px，但 p99=0.477/max=0.726，
合成实验表明 2px 即损失 2.8 mAP50-95。本脚本检验：
  「高错位尾部图像是否正是检测失败的那批？」

方法：
1. 加载 none（未对齐基线，seed=0）模型
2. 逐图推理验证集 121 张，用 ultralytics OBB 后处理得到检测框
3. 逐图与 GT（OBB 8 顶点）做 IoU 匹配，计算逐图召回率（IoU>0.5 命中 GT 比例）
4. 读 misalign_detail.txt 得到每图 |shift| 与 response
5. 分组/相关性分析：
   - 按 |shift| 分位数分组（低/中/高），对比各组平均召回率
   - 按 response 分组（高置信 vs 低置信），看「大错位」是否只是低置信噪声
   - 计算 |shift| 与逐图召回率的 Spearman 相关
6. 输出结论文本

关键洞察预判：大错位样本几乎都伴随低 response（如 val 00000110 dx=-0.556 resp=0.380），
说明「大错位」多为测量噪声。若高错位组的召回率不显著更低，则 DA 的尾部担忧不成立。
"""
import sys, os
import numpy as np
import torch
import cv2

sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')

from ultralytics.utils.torch_utils import ModelEMA
from ultralytics.utils.ops import non_max_suppression
from train import DualStreamOBBTrainer
from dual_model import build_model

# ---------- 配置 ----------
CKPT = '/root/B1_ultralytics/runs/vedai_mm_9cls/weights/best.pt'  # none 基线 seed=0, 9 类
DATA_YAML = '/root/B1_ultralytics/data_vedai_mm_9cls.yaml'
MISALIGN = '/root/B1_ultralytics/data/VEDAI_mm_9cls/misalign_detail.txt'
LABEL_DIR = '/root/B1_ultralytics/data/VEDAI_mm_9cls/labels/val'
IMG_DIR = '/root/B1_ultralytics/data/VEDAI_mm_9cls/images/val'
IR_DIR = '/root/B1_ultralytics/data/VEDAI_mm_9cls/ir/val'
CONF = 0.25
IOU_NMS = 0.7

# ---------- 加载模型 ----------
overrides = {
    'model': 'yolov8s.yaml',
    'data': DATA_YAML,
    'imgsz': 640, 'batch': 1, 'device': '0', 'workers': 0,
    'project': 'runs', 'name': 'val_tail', 'exist_ok': True,
    'conf': CONF, 'iou': IOU_NMS, 'max_det': 300, 'half': False,
}
trainer = DualStreamOBBTrainer(overrides=overrides)
train_path, val_path = trainer.get_dataset()

model = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode='none')
ckpt = torch.load(CKPT, map_location='cpu')
model.load_state_dict(ckpt['model'].state_dict(), strict=False)
model.args = trainer.args
model.names = trainer.data['names']
model = model.cuda().eval()


def xywhr2poly(cx, cy, w, h, r):
    """OBB (cx,cy,w,h,angle_rad) -> 4 顶点多边形 (N,4,2)。angle 为 rad。"""
    cos, sin = np.cos(r), np.sin(r)
    dx = np.array([-w / 2, w / 2, w / 2, -w / 2])
    dy = np.array([-h / 2, -h / 2, h / 2, h / 2])
    x = cx + dx * cos - dy * sin
    y = cy + dx * sin + dy * cos
    return np.stack([x, y], axis=1)


def poly_iou(poly1, poly2):
    """两个凸四边形 IoU，用 shapely 或 cv2。这里用 cv2.fillPoly 近似（640 尺度网格）。"""
    # 用 1024x1024 网格光栅化求 IoU（精度足够）
    S = 1024
    m1 = np.zeros((S, S), dtype=np.uint8)
    m2 = np.zeros((S, S), dtype=np.uint8)
    cv2.fillPoly(m1, [np.round(poly1 * S).astype(np.int32)], 1)
    cv2.fillPoly(m2, [np.round(poly2 * S).astype(np.int32)], 1)
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return inter / max(union, 1)


def load_gt(img_name):
    """读 OBB 标注，返回 [(poly4x2, cls)] 归一化坐标。"""
    p = os.path.join(LABEL_DIR, img_name.replace('.png', '.txt'))
    gts = []
    if not os.path.exists(p):
        return gts
    with open(p) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 9:
                continue
            cls = int(parts[0])
            coords = np.array(list(map(float, parts[1:9]))).reshape(4, 2)
            gts.append((coords, cls))
    return gts


def predict_image(img_name):
    """对单图推理，返回检测框列表 [(poly4x2, cls, conf)] 归一化坐标。"""
    rgb = cv2.imread(os.path.join(IMG_DIR, img_name), cv2.IMREAD_COLOR)
    ir = cv2.imread(os.path.join(IR_DIR, img_name), cv2.IMREAD_COLOR)
    if rgb is None or ir is None:
        return []
    H, W = rgb.shape[:2]
    # Letterbox 到 640
    r = 640 / max(H, W)
    nh, nw = round(H * r), round(W * r)
    rgb_l = cv2.resize(rgb, (nw, nh))
    ir_l = cv2.resize(ir, (nw, nh))
    # pad 到 640
    dh, dw = 640 - nh, 640 - nw
    rgb_l = cv2.copyMakeBorder(rgb_l, 0, dh, 0, dw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    ir_l = cv2.copyMakeBorder(ir_l, 0, dh, 0, dw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    im = np.concatenate([rgb_l, ir_l], axis=2)  # [640,640,6]
    x = torch.from_numpy(im).permute(2, 0, 1).float().div(255.0).unsqueeze(0).cuda()
    with torch.no_grad():
        preds = model(x)  # (cat[dbox+cls+angle], (...))
    # preds[0] shape (1, 4+nc+1, anchors) = (1,14,8400)，已解码
    # 用 ultralytics non_max_suppression(rotated=True)
    pred = preds[0]
    nms_out = non_max_suppression(pred, conf_thres=CONF, iou_thres=IOU_NMS, rotated=True, max_det=300, nc=9)
    dets = []
    # 归一化到原图（pred 是 640 尺度坐标）
    scale = 640 / max(H, W)  # 注意 resize 比例
    # 实际上 pred 坐标是 640 尺度，需除以 640 再乘回原图（这里统一归一化到 [0,1]）
    for det in nms_out:
        if det is None or len(det) == 0:
            continue
        det = det.cpu().numpy()
        for d in det:
            # d: [cx, cy, w, h, conf, cls, angle]
            cx, cy, w, h = d[0], d[1], d[2], d[3]
            conf = d[4]
            cls = int(d[5])
            ang = d[6]
            # 640 尺度 -> 归一化 [0,1]（除以 640）
            cx_n, cy_n = cx / 640.0, cy / 640.0
            w_n, h_n = w / 640.0, h / 640.0
            poly = xywhr2poly(cx_n, cy_n, w_n, h_n, ang)
            dets.append((poly, cls, conf))
    return dets


# ---------- 读错位明细 ----------
mis = {}
with open(MISALIGN) as f:
    header = f.readline()
    for line in f:
        parts = line.strip().split(',')
        if len(parts) < 5:
            continue
        name, split, dx, dy, resp = parts[0], parts[1], float(parts[2]), float(parts[3]), float(parts[4])
        if split == 'val':
            mis[name] = {'dx': dx, 'dy': dy, 'shift': np.hypot(dx, dy), 'resp': resp}

# ---------- 逐图推理 + 评估 ----------
val_names = sorted([f for f in os.listdir(IMG_DIR) if f.endswith('.png')])
rows = []  # (name, shift, resp, n_gt, n_hit, recall)
for name in val_names:
    if name not in mis:
        continue
    gts = load_gt(name)
    dets = predict_image(name)
    n_gt = len(gts)
    # 匹配：贪心，每 GT 找最高 IoU 的检测（同类，IoU>0.5）
    matched_gt = set()
    used_det = set()
    for gi, (gpoly, gcls) in enumerate(gts):
        best_iou = 0.0
        best_di = -1
        for di, (dpoly, dcls, dconf) in enumerate(dets):
            if di in used_det or dcls != gcls:
                continue
            iou = poly_iou(gpoly, dpoly)
            if iou > best_iou:
                best_iou = iou
                best_di = di
        if best_iou > 0.5:
            matched_gt.add(gi)
            used_det.add(best_di)
    n_hit = len(matched_gt)
    recall = n_hit / n_gt if n_gt > 0 else float('nan')
    rows.append((name, mis[name]['shift'], mis[name]['resp'], n_gt, n_hit, recall))

# ---------- 分析 ----------
rows = [r for r in rows if not np.isnan(r[5])]  # 去掉无 GT 的图
names = [r[0] for r in rows]
shifts = np.array([r[1] for r in rows])
resps = np.array([r[2] for r in rows])
n_gts = np.array([r[3] for r in rows])
recalls = np.array([r[5] for r in rows])

# Spearman 相关（错位 vs 召回）
def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]

corr_shift = spearman(shifts, recalls)
corr_resp = spearman(resps, recalls)

# 按 |shift| 三分位分组
q1, q2 = np.percentile(shifts, 33.3), np.percentile(shifts, 66.7)
def group_by_shift():
    low = recalls[shifts <= q1]
    mid = recalls[(shifts > q1) & (shifts <= q2)]
    high = recalls[shifts > q2]
    return low, mid, high

low, mid, high = group_by_shift()

# 高错位组里，按 response 再拆（区分真实错位 vs 噪声）
high_idx = shifts > q2
high_resp_high = recalls[high_idx & (resps > 0.6)]
high_resp_low = recalls[high_idx & (resps <= 0.6)]

# GT 加权的总体召回（更稳健：总命中 GT / 总 GT，避免 gt=1 图噪声主导）
n_hits = np.array([r[4] for r in rows])
def weighted_recall(idx):
    return n_hits[idx].sum() / n_gts[idx].sum() if n_gts[idx].sum() > 0 else float('nan')

w_low_idx = shifts <= q1
w_mid_idx = (shifts > q1) & (shifts <= q2)
w_high_idx = shifts > q2
w_low = weighted_recall(w_low_idx)
w_mid = weighted_recall(w_mid_idx)
w_high = weighted_recall(w_high_idx)
# 高错位组内按 response 拆的加权召回
w_high_resp_high = weighted_recall(high_idx & (resps > 0.6))
w_high_resp_low = weighted_recall(high_idx & (resps <= 0.6))

out = []
out.append("=== R2 实验：错位尾部分布 vs 逐图检测召回（none seed=0）===")
out.append(f"有效图像数: {len(rows)}（共 {n_gts.sum()} 个 GT）")
out.append(f"错位 |shift| 范围: {shifts.min():.3f} ~ {shifts.max():.3f} px, 中位 {np.median(shifts):.3f}")
out.append("")
out.append(f"Spearman 相关 |shift| vs 召回率: {corr_shift:.3f}")
out.append(f"Spearman 相关 response vs 召回率: {corr_resp:.3f}")
out.append("")
out.append(f"按 |shift| 三分位分组（阈值 {q1:.3f} / {q2:.3f} px）：")
out.append(f"  低错位组 (n={len(low)}): 平均召回 {np.nanmean(low):.4f} ± {np.nanstd(low):.4f}")
out.append(f"  中错位组 (n={len(mid)}): 平均召回 {np.nanmean(mid):.4f} ± {np.nanstd(mid):.4f}")
out.append(f"  高错位组 (n={len(high)}): 平均召回 {np.nanmean(high):.4f} ± {np.nanstd(high):.4f}")
out.append("")
out.append("GT 加权总体召回（总命中/总GT，更稳健）：")
out.append(f"  低错位组: {w_low:.4f}  (GT={n_gts[w_low_idx].sum()})")
out.append(f"  中错位组: {w_mid:.4f}  (GT={n_gts[w_mid_idx].sum()})")
out.append(f"  高错位组: {w_high:.4f}  (GT={n_gts[w_high_idx].sum()})")
out.append("")
out.append("高错位组内按 response 拆（区分真实错位 vs 测量噪声）：")
out.append(f"  高错位+高置信 response>0.6 (n={len(high_resp_high)}): 逐图平均 {np.nanmean(high_resp_high):.4f}, 加权 {w_high_resp_high:.4f}" if len(high_resp_high) else "  高错位+高置信: 无样本")
out.append(f"  高错位+低置信 response<=0.6 (n={len(high_resp_low)}): 逐图平均 {np.nanmean(high_resp_low):.4f}, 加权 {w_high_resp_low:.4f}" if len(high_resp_low) else "  高错位+低置信: 无样本")
out.append("")
# 高错位组具体样本
out.append("高错位组样本明细（name | shift | resp | recall）：")
for i in np.where(high_idx)[0]:
    out.append(f"  {names[i]}  shift={shifts[i]:.3f}  resp={resps[i]:.3f}  recall={recalls[i]:.3f}  (gt={n_gts[i]})")

text = "\n".join(out)
print(text)
with open('/root/B1_ultralytics/runs/val_tail_result.txt', 'w') as f:
    f.write(text + "\n")
print("\n[保存] /root/B1_ultralytics/runs/val_tail_result.txt")
