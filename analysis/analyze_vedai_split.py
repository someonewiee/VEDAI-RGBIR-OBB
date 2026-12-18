# -*- coding: utf-8 -*-
"""精确核算 VEDAI 图数与 fold01 划分的 36 张去向。"""
import os

BASE = "/root/autodl-tmp/vedai_official"
VEH = os.path.join(BASE, "Vehicules512")
ANN = os.path.join(BASE, "Annotations512")

def ids_from_dir(pattern):
    out = set()
    for f in os.listdir(VEH):
        if pattern in f:
            out.add(f.split("_")[0])
    return out

co = ids_from_dir("_co.png")
ir = ids_from_dir("_ir.png")

ann = set()
for f in os.listdir(ANN):
    if f.endswith(".txt") and not f.startswith("fold"):
        ann.add(f[:-4])

fold01 = set(open(os.path.join(ANN, "fold01.txt")).read().split())
fold01t = set(open(os.path.join(ANN, "fold01test.txt")).read().split())
fold01_union = fold01 | fold01t

# 所有 fold 文件
all_fold = set()
for f in sorted(os.listdir(ANN)):
    if f.startswith("fold") and f.endswith(".txt"):
        all_fold |= set(open(os.path.join(ANN, f)).read().split())

print("=== VEDAI 目录核算 ===")
print("_co (RGB) 图数:", len(co), "编号范围:", min(co), "~", max(co))
print("_ir (IR) 图数:", len(ir), "编号范围:", min(ir), "~", max(ir))
print("标注 txt 数:", len(ann), "编号范围:", min(ann), "~", max(ann))
print()
print("co 但无标注的图数:", len(co - ann), "样例:", sorted(co - ann)[:10])
print("标注但无 co 图的:", len(ann - co), "样例:", sorted(ann - co)[:20])
print("ir 但无 co 图的数:", len(ir - co))
print()
print("=== fold01 划分 ===")
print("fold01(train):", len(fold01), " fold01test(val):", len(fold01t), " 并集:", len(fold01_union))
print()
print("=== 36 张去向 ===")
print("co 全集 - fold01并集 =", len(co - fold01_union), "张")
print("这些图号:", sorted(co - fold01_union))
missing36 = co - fold01_union
print("这 36 张在其它 fold(train/test) 文件里出现的:", len(missing36 & all_fold))
print("这 36 张完全不在任何 fold 文件的:", len(missing36 - all_fold), "->", sorted(missing36 - all_fold))
print()
print("=== 全 fold 覆盖核算 ===")
print("所有 fold 文件并集图数:", len(all_fold))
print("co 全集 - 全fold并集 =", len(co - all_fold), "->", sorted(co - all_fold))
print("fold 里但无 co 图的:", len(all_fold - co), "->", sorted(all_fold - co)[:20])
print()
print("=== 这36张是否有标注/IR ===")
print("36张里有标注的:", len(missing36 & ann), "->", sorted(missing36 & ann))
print("36张里有IR图的:", len(missing36 & ir))
print("36张标注内容(前3个):")
for gid in sorted(missing36)[:3]:
    p = os.path.join(ANN, gid + ".txt")
    if os.path.exists(p):
        lines = open(p).read().strip().splitlines()
        print(f"  {gid}.txt: {len(lines)} 个目标, 首行={lines[0] if lines else '(空)'}")
    else:
        print(f"  {gid}.txt: 无标注文件")
