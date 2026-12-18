# -*- coding: utf-8 -*-
"""R1 合成错位受控实验：证明「错位损害检测」+「BMA 补偿错位」。

做法：在 VEDAI val 集上，给 IR 图像人为施加对角线平移错位（k 像素），
对比 none（未对齐基线）与 bidir（BMA）两个模型的 mAP 随错位量的变化。
- 若 none 的 mAP 随错位量显著下降 → 证明错位确实损害检测；
- 若 bidir 的 mAP 下降更缓 → 证明 BMA 在做对齐补偿（而非仅容量增益）。

用官方 OBBValidator 流程（复用 val_official.py 的成功经验），保证 mAP 可靠。
"""
import sys, math
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
import cv2
import numpy as np
import torch
from ultralytics.utils.torch_utils import ModelEMA, EarlyStopping
from train import DualStreamOBBTrainer
from dual_model import build_model
from dual_dataset import DualStreamDataset

BASE = '/root/B1_ultralytics'
DATA_YAML = f'{BASE}/data_vedai_mm_9cls.yaml'

# 当前错位量（对角线平移 k 像素），由 monkey-patch 的 load_image 读取
SHIFT = (0, 0)


def misaligned_load_image(self, i, rect_mode=True):
    """在原始 IR 图像上施加 SHIFT 平移后，再走父类逻辑。"""
    f = self.im_files[i]
    rgb = cv2.imread(f, cv2.IMREAD_COLOR)
    if rgb is None:
        raise FileNotFoundError(f"Image Not Found {f}")
    ir = cv2.imread(self._ir_path(f), cv2.IMREAD_COLOR)
    if ir is None:
        raise FileNotFoundError(f"IR Image Not Found {self._ir_path(f)}")
    dx, dy = SHIFT
    if dx or dy:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        ir = cv2.warpAffine(ir, M, (ir.shape[1], ir.shape[0]), borderValue=(114, 114, 114))
    im = np.concatenate([rgb, ir], axis=2)   # [H, W, 6]

    h0, w0 = im.shape[:2]
    if rect_mode:
        r = self.imgsz / max(h0, w0)
        if r != 1:
            w, h = min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz)
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    elif not (h0 == w0 == self.imgsz):
        im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

    if self.augment:
        self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
        self.buffer.append(i)
        if 1 < len(self.buffer) >= self.max_buffer_length:
            j = self.buffer.pop(0)
            if self.cache != "ram":
                self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None
    return im, (h0, w0), im.shape[:2]


DualStreamDataset.load_image = misaligned_load_image


def build_trainer(name):
    overrides = {
        'model': 'yolov8s.yaml', 'data': DATA_YAML,
        'imgsz': 640, 'batch': 16, 'device': '0', 'workers': 4,
        'project': 'runs', 'name': name, 'exist_ok': True,
        'conf': None, 'iou': 0.7, 'max_det': 300, 'half': False, 'plots': False,
    }
    return DualStreamOBBTrainer(overrides=overrides)


def load_model(path, align_mode):
    ckpt = torch.load(path, map_location='cpu')
    model = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode=align_mode, verbose=False)
    model.load_state_dict(ckpt['model'].state_dict(), strict=False)
    return model


def run_val(trainer, model, val_path):
    """对一个 (model, SHIFT) 组合跑官方 val，返回 (mAP50, mAP50-95)。"""
    model.args = trainer.args
    model.names = trainer.data['names']
    trainer.model = model.cuda().eval()
    trainer.testset = trainer.build_dataset(val_path, mode='val', batch=16)
    trainer.test_loader = trainer.get_dataloader(val_path, batch_size=16, rank=-1, mode='val')
    trainer.validator = trainer.get_validator()
    trainer.ema = ModelEMA(model)
    trainer.amp = True
    trainer.loss_items = torch.zeros(3, device='cuda:0')
    trainer.stopper = EarlyStopping(patience=100)
    trainer.epoch = 0
    try:
        trainer.validate()
    except Exception as e:
        print(f'    [info] validate 收尾报错(忽略): {e}')
    ap = trainer.validator.metrics.box.all_ap
    if hasattr(ap, 'cpu'):
        ap = ap.cpu().numpy()
    return float(ap[:, 0].mean()), float(ap.mean())


def main():
    global SHIFT
    models = [
        ('none',  'none',       f'{BASE}/runs/vedai_mm_9cls/weights/best.pt'),
        ('bidir', 'warp_bidir', f'{BASE}/runs/vedai_mm_bidir/weights/best.pt'),
    ]
    shifts = [0, 2, 4, 6, 8]

    trainer = build_trainer('val_misalign')
    train_path, val_path = trainer.get_dataset()

    loaded = {}
    results = {}   # (model, k) -> (mAP50, mAP50-95)
    for mname, amode, mpath in models:
        if mname not in loaded:
            loaded[mname] = load_model(mpath, amode)
        for k in shifts:
            SHIFT = (k, k)
            map50, map5095 = run_val(trainer, loaded[mname], val_path)
            results[(mname, k)] = (map50, map5095)
            print(f'{mname:6s} shift=({k},{k})  mAP50={map50:.4f}  mAP50-95={map5095:.4f}')

    # 汇总输出
    print('\n===== 汇总（错位量 vs mAP50）=====')
    print('shift(k,k)  none       bidir      Δ(bidir-none)')
    for k in shifts:
        n = results[('none', k)][0]
        b = results[('bidir', k)][0]
        print(f'  ({k},{k})    {n:.4f}    {b:.4f}    {b-n:+.4f}')

    # 保存结果
    with open(f'{BASE}/misalign_results.txt', 'w') as f:
        f.write('shift_k,none_map50,none_map5095,bidir_map50,bidir_map5095\n')
        for k in shifts:
            n50, n5095 = results[('none', k)]
            b50, b5095 = results[('bidir', k)]
            f.write(f'{k},{n50:.4f},{n5095:.4f},{b50:.4f},{b5095:.4f}\n')
    print('saved misalign_results.txt')


if __name__ == '__main__':
    main()
