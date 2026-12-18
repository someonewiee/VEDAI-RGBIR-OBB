# -*- coding: utf-8 -*-
"""DroneVehicle 转换脚本 v2：840x712(含四周100px白边) -> 640x512，XML -> YOLO OBB。

标注格式混合处理：
  - polygon (OBB 8点) -> 直接用
  - bndbox  (水平框)   -> 转成角度0的 OBB 4顶点
  - point / 其他       -> 丢弃
类别映射：car=0 truck=1 bus=2 van=3 freight_car=4（含拼写变体）
坏文件编号仅对 train split 生效（train/val/test 各自独立编号）。
"""
import os
import glob
import collections
from concurrent.futures import ProcessPoolExecutor
from xml.etree import ElementTree as ET
from PIL import Image

SRC = '/root/autodl-tmp/dronevehicle_raw/extracted'
DST = '/root/B1_ultralytics/data/DroneVehicle'
CROP = (100, 100, 740, 612)   # left, top, right, bottom -> 640 x 512
W, H = 640, 512

CATMAP = {
    'car': 0, 'truck': 1, 'bus': 2, 'van': 3,
    'freight_car': 4, 'freight car': 4,
    'feright_car': 4, 'feright car': 4, 'feright': 4,
    'truvk': 1,  # truck 拼写错误
}

# train.zip 下载损坏的编号（仅对 train split）
BAD_IDS = set("""
02220 02221 02222 02223
04895 04896 04897 04898
05598 05599
09012 09013 09014
12900 12901 12902
04991 04992 04993 04994
05001 05002 05003
06463 06464 06465 06466 06467
14035 14036 14037 14038
14048 14049 14050
16009 16010 16011 16012
""".split())

SPLIT_MAP = {
    'train': ('trainimg', 'trainimgr', 'trainlabel'),
    'val':   ('valimg',   'valimgr',   'vallabel'),
    'test':  ('testimg',  'testimgr',  'testlabel'),
}


def clip01(v):
    return max(0.0, min(1.0, v))


def convert_one(args):
    split, imgdir, irdir, xml_path = args
    name = os.path.splitext(os.path.basename(xml_path))[0]
    out_img = os.path.join(DST, 'images', split, name + '.jpg')
    out_ir = os.path.join(DST, 'ir', split, name + '.jpg')
    out_lbl = os.path.join(DST, 'labels', split, name + '.txt')

    try:
        root = ET.parse(xml_path).getroot()
    except Exception as e:
        return ('xml_err', name, str(e))

    lines = []
    skipped = collections.Counter()
    for o in root.findall('object'):
        nm = o.find('name').text.strip()
        cid = CATMAP.get(nm)
        if cid is None:
            skipped[nm] += 1
            continue
        poly = o.find('polygon')
        if poly is not None:
            try:
                xs = [int(poly.find(f'x{i}').text) - CROP[0] for i in (1, 2, 3, 4)]
                ys = [int(poly.find(f'y{i}').text) - CROP[1] for i in (1, 2, 3, 4)]
            except Exception:
                skipped['bad_poly'] += 1
                continue
        else:
            bb = o.find('bndbox')
            if bb is not None:
                try:
                    xmin = int(bb.find('xmin').text) - CROP[0]
                    ymin = int(bb.find('ymin').text) - CROP[1]
                    xmax = int(bb.find('xmax').text) - CROP[0]
                    ymax = int(bb.find('ymax').text) - CROP[1]
                except Exception:
                    skipped['bad_bndbox'] += 1
                    continue
                xs = [xmin, xmax, xmax, xmin]
                ys = [ymin, ymin, ymax, ymax]
            else:
                skipped['point_or_other'] += 1
                continue
        vals = []
        for i in range(4):
            vals.append(f'{clip01(xs[i] / W):.6f}')
            vals.append(f'{clip01(ys[i] / H):.6f}')
        lines.append(f'{cid} ' + ' '.join(vals))

    # 读取并裁剪 RGB / IR 图
    rgb_src = os.path.join(SRC, split, imgdir, name + '.jpg')
    ir_src = os.path.join(SRC, split, irdir, name + '.jpg')
    try:
        im = Image.open(rgb_src)
        im = im.crop(CROP)
        im.save(out_img)
    except Exception as e:
        return ('rgb_err', name, str(e))
    try:
        im = Image.open(ir_src)
        im = im.crop(CROP)
        im.save(out_ir)
    except Exception as e:
        return ('ir_err', name, str(e))

    with open(out_lbl, 'w') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))

    return ('ok', name, f'{len(lines)}' + (f' skip={dict(skipped)}' if skipped else ''))


def main():
    for sub in ('images', 'ir', 'labels'):
        for split in ('train', 'val', 'test'):
            os.makedirs(os.path.join(DST, sub, split), exist_ok=True)

    tasks = []
    total_bad = 0
    for split, (imgdir, irdir, lbldir) in SPLIT_MAP.items():
        xmls = sorted(glob.glob(os.path.join(SRC, split, lbldir, '*.xml')))
        for xp in xmls:
            name = os.path.splitext(os.path.basename(xp))[0]
            if split == 'train' and name in BAD_IDS:
                total_bad += 1
                continue
            tasks.append((split, imgdir, irdir, xp))

    print(f'待转换 {len(tasks)}（剔除 train 坏编号 {total_bad}）', flush=True)

    errs = collections.Counter()
    skip_tot = collections.Counter()
    n_ok = 0
    n_empty = 0
    with ProcessPoolExecutor(max_workers=16) as ex:
        for status, name, info in ex.map(convert_one, tasks, chunksize=64):
            if status == 'ok':
                n_ok += 1
                if info.startswith('0'):
                    n_empty += 1
                if 'skip=' in info:
                    # 解析 skip 统计（粗略）
                    pass
            else:
                errs[status] += 1
                if errs[status] <= 8:
                    print(f'  [{status}] {name}: {info}', flush=True)

    print(f'\n转换完成: ok={n_ok}（空标注 {n_empty}），错误={dict(errs)}', flush=True)

    print('\n=== 各 split 样本数 ===', flush=True)
    for split in ('train', 'val', 'test'):
        ni = len(os.listdir(os.path.join(DST, 'images', split)))
        nr = len(os.listdir(os.path.join(DST, 'ir', split)))
        nl = len(os.listdir(os.path.join(DST, 'labels', split)))
        print(f'  {split}: images={ni} ir={nr} labels={nl}', flush=True)


if __name__ == '__main__':
    main()
