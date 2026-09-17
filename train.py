# -*- coding: utf-8 -*-
"""ultralytics 原生框架训练 MMYFNet 双分支（含 B-1 软阈值 + B-2 旋转框改进）。

用法:
    # HBB（水平框）
    python train.py --fs-mode hard --name baseline_hard
    # OBB（旋转框，B-2）
    python train.py --use-obb --fs-mode hard --name obb_hard --data data_obb.yaml
"""
import argparse
import torch

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.models.yolo.obb import OBBTrainer

from dual_model import build_model, build_early_fusion_model
from dual_dataset import DualStreamDataset


class _DualStreamMixin:
    """公共逻辑：6 通道数据加载 + 跳过 6 通道不兼容的可视化/最终验证。"""

    def build_dataset(self, img_path, mode="train", batch=None):
        gs = max(int(self.model.stride.max() if self.model else 32), 32)
        return DualStreamDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=self.args.rect or (mode == "val"),
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            stride=int(gs),
            pad=0.0 if mode == "train" else 0.5,
            prefix=f"{mode}: ",
            task=self.args.task,
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
        )

    def plot_training_samples(self, batch, ni):
        pass

    def plot_training_labels(self):
        pass

    def final_eval(self):
        from ultralytics.utils.torch_utils import strip_optimizer
        for f in self.last, self.best:
            if f.exists():
                try:
                    strip_optimizer(f)
                except Exception:
                    pass


class DualStreamTrainer(_DualStreamMixin, DetectionTrainer):
    """HBB（水平框）版本。"""

    def get_model(self, cfg=None, weights=None, verbose=True):
        return build_model(nc=self.data['nc'], fs_mode=self.args.fs_mode, use_obb=False, verbose=verbose)


class DualStreamOBBTrainer(_DualStreamMixin, OBBTrainer):
    """OBB（旋转框，B-2）版本。"""

    def get_model(self, cfg=None, weights=None, verbose=True):
        return build_model(nc=self.data['nc'], fs_mode=self.args.fs_mode, use_obb=True, verbose=verbose)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fs-mode', default='hard', choices=['hard', 'soft_v1', 'soft_v2', 'soft_v3'])
    parser.add_argument('--ablation', default='full', choices=['full', 'no_dfp', 'no_sfp', 'none'], help='CSIFF 消融控制')
    parser.add_argument('--use-obb', action='store_true', help='使用旋转框（OBB）head')
    parser.add_argument('--early-fusion', action='store_true', help='早期融合基线（RGB+IR 6 通道 concat 单分支，无 CSIFF，固定 OBB）')
    parser.add_argument('--align-mode', default='none', choices=['none', 'deform', 'warp', 'warp_bidir', 'warp_ms', 'warp_sup', 'warp_bidir_ms'], help='模态对齐模式（B-2 方向 A：none/deform/warp/warp_bidir双向/warp_ms多尺度/warp_sup对齐监督/warp_bidir_ms双向+多尺度）')
    parser.add_argument('--align-weight', type=float, default=0.1, help='对齐监督损失权重（仅 warp_sup 模式生效）')
    parser.add_argument('--data', default='data.yaml')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--pretrain', default='yolov8s.pt')
    parser.add_argument('--name', default='exp')
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--patience', type=int, default=50)
    parser.add_argument('--project', default='runs')
    parser.add_argument('--nc', type=int, default=3)
    args = parser.parse_args()

    # 构建模型（已加载 COCO 预训练 backbone + neck）
    if args.early_fusion:
        # 早期融合基线：RGB+IR 6 通道拼接单分支，固定 OBB（与「双分支+CSIFF+OBB」横向对比）
        model = build_early_fusion_model(nc=args.nc, pretrain=args.pretrain, use_obb=True)
        args.use_obb = True
    else:
        model = build_model(nc=args.nc, fs_mode=args.fs_mode, pretrain=args.pretrain, use_obb=args.use_obb, ablation=args.ablation, align_mode=args.align_mode, align_weight=args.align_weight)

    overrides = {
        'model': 'yolov8s.yaml',   # 占位字符串，实际模型在下方手动注入
        'data': args.data,
        'epochs': args.epochs,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'device': args.device,
        'workers': args.workers,
        'patience': args.patience,
        'project': args.project,
        'name': args.name,
        'pretrained': False,       # 预训练已在 build_model 里加载
        'seed': 0,
        'deterministic': True,
        # 优化器/调度（ultralytics 默认 SGD 方案）
        'optimizer': 'SGD',
        'lr0': 0.01,
        'lrf': 0.01,
        'momentum': 0.937,
        'weight_decay': 0.0005,
        'warmup_epochs': 3.0,
        'warmup_momentum': 0.8,
        'warmup_bias_lr': 0.1,
        'box': 7.5,
        'cls': 0.5,
        'dfl': 1.5,
        # 增强：关闭 HSV（红外无颜色），保留几何增强
        'hsv_h': 0.0,
        'hsv_s': 0.0,
        'hsv_v': 0.0,
        'mosaic': 1.0,
        'mixup': 0.0,
        'copy_paste': 0.0,
        'degrees': 0.0,
        'translate': 0.1,
        'scale': 0.5,
        'fliplr': 0.5,
        'flipud': 0.0,
    }

    trainer_cls = DualStreamOBBTrainer if args.use_obb else DualStreamTrainer
    trainer = trainer_cls(overrides=overrides)
    trainer.model = model          # 关键：注入自定义 DualStreamModel
    trainer.train()


if __name__ == '__main__':
    main()
