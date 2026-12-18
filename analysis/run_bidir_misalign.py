import sys, math
sys.path.insert(0, '/root/ultralytics-8.3.27')
sys.path.insert(0, '/root/B1_ultralytics')
import cv2, numpy as np, torch
from ultralytics.utils.torch_utils import ModelEMA, EarlyStopping
from train import DualStreamOBBTrainer
from dual_model import build_model
from dual_dataset import DualStreamDataset

BASE = '/root/B1_ultralytics'
DATA_YAML = f'{BASE}/data_vedai_mm_9cls.yaml'
SHIFT = (0, 0)


def misaligned_load_image(self, i, rect_mode=True):
    f = self.im_files[i]
    rgb = cv2.imread(f, cv2.IMREAD_COLOR)
    ir = cv2.imread(self._ir_path(f), cv2.IMREAD_COLOR)
    dx, dy = SHIFT
    if dx or dy:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        ir = cv2.warpAffine(ir, M, (ir.shape[1], ir.shape[0]), borderValue=(114, 114, 114))
    im = np.concatenate([rgb, ir], axis=2)
    h0, w0 = im.shape[:2]
    if rect_mode:
        r = self.imgsz / max(h0, w0)
        if r != 1:
            w, h = min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz)
            im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    elif not (h0 == w0 == self.imgsz):
        im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
    return im, (h0, w0), im.shape[:2]


DualStreamDataset.load_image = misaligned_load_image

overrides = {'model': 'yolov8s.yaml', 'data': DATA_YAML, 'imgsz': 640, 'batch': 16,
             'device': '0', 'workers': 4, 'project': 'runs', 'name': 'val_bidir_mis',
             'exist_ok': True, 'conf': None, 'iou': 0.7, 'max_det': 300, 'half': False, 'plots': False}
trainer = DualStreamOBBTrainer(overrides=overrides)
train_path, val_path = trainer.get_dataset()
ckpt = torch.load(f'{BASE}/runs/vedai_mm_bidir/weights/best.pt', map_location='cpu')
model = build_model(nc=9, fs_mode='hard', use_obb=True, align_mode='warp_bidir', verbose=False)
model.load_state_dict(ckpt['model'].state_dict(), strict=False)
model.args = trainer.args
model.names = trainer.data['names']

res = []
for k in [0, 2, 4, 6, 8]:
    SHIFT = (k, k)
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
        print(f'[info] {e}')
    ap = trainer.validator.metrics.box.all_ap
    if hasattr(ap, 'cpu'):
        ap = ap.cpu().numpy()
    m50 = float(ap[:, 0].mean())
    m5095 = float(ap.mean())
    res.append((k, m50, m5095))
    print(f'bidir shift=({k},{k}) mAP50={m50:.4f} mAP50-95={m5095:.4f}', flush=True)

with open(f'{BASE}/bidir_misalign.txt', 'w') as f:
    for k, m50, m5095 in res:
        f.write(f'{k},{m50:.4f},{m5095:.4f}\n')
print('SAVED bidir_misalign.txt', flush=True)
