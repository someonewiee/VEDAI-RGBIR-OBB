# -*- coding: utf-8 -*-
"""6 通道（RGB + IR）数据加载 + 增强适配，接入 ultralytics 原生数据管线。

核心思路：
- 6 通道输入 = RGB(前 3 通道) + IR(后 3 通道，灰度复制)，模型内部再拆成双分支。
- ultralytics 的几何增强（Mosaic/MixUp/RandomFlip）内部用 img.shape[2] 动态取通道数，
  天然兼容 6 通道；只有 RandomPerspective 的 borderValue 和 LetterBox 的 value
  写死了 (114,114,114)，这里用两个子类适配为动态通道数。
- RandomHSV（红外无颜色）与 Albumentations（3 通道假设）直接关闭。
"""
import math
import random
from pathlib import Path

import cv2
import numpy as np

from ultralytics.data.augment import (
    Compose,
    Format,
    LetterBox,
    Mosaic,
    MixUp,
    RandomFlip,
    RandomPerspective,
)
from ultralytics.data.dataset import YOLODataset


class LetterBox6ch(LetterBox):
    """6 通道版 LetterBox：padding 颜色按图像通道数动态生成。"""

    def __call__(self, labels=None, image=None):
        if labels is None:
            labels = {}
        img = labels.get("img") if image is None else image
        shape = img.shape[:2]
        new_shape = labels.pop("rect_shape", self.new_shape)
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not self.scaleup:
            r = min(r, 1.0)

        ratio = r, r
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        if self.auto:
            dw, dh = np.mod(dw, self.stride), np.mod(dh, self.stride)
        elif self.scaleFill:
            dw, dh = 0.0, 0.0
            new_unpad = (new_shape[1], new_shape[0])
            ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]

        if self.center:
            dw /= 2
            dh /= 2

        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)) if self.center else 0, int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)) if self.center else 0, int(round(dw + 0.1))
        # OpenCV Scalar 最多 4 元素，4 元组对任意通道数（3 或 6）都会正确填充
        pad_value = (114, 114, 114, 114)
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)

        if labels.get("ratio_pad"):
            labels["ratio_pad"] = (labels["ratio_pad"], (left, top))

        if len(labels):
            labels = self._update_labels(labels, ratio, dw, dh)
            labels["img"] = img
            labels["resized_shape"] = new_shape
            return labels
        return img


class RandomPerspective6ch(RandomPerspective):
    """6 通道版 RandomPerspective：仅重写 affine_transform 的 borderValue 为动态通道数。"""

    def affine_transform(self, img, border):
        C = np.eye(3, dtype=np.float32)
        C[0, 2] = -img.shape[1] / 2
        C[1, 2] = -img.shape[0] / 2

        P = np.eye(3, dtype=np.float32)
        P[2, 0] = random.uniform(-self.perspective, self.perspective)
        P[2, 1] = random.uniform(-self.perspective, self.perspective)

        R = np.eye(3, dtype=np.float32)
        a = random.uniform(-self.degrees, self.degrees)
        s = random.uniform(1 - self.scale, 1 + self.scale)
        R[:2] = cv2.getRotationMatrix2D(angle=a, center=(0, 0), scale=s)

        S = np.eye(3, dtype=np.float32)
        S[0, 1] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)
        S[1, 0] = math.tan(random.uniform(-self.shear, self.shear) * math.pi / 180)

        T = np.eye(3, dtype=np.float32)
        T[0, 2] = random.uniform(0.5 - self.translate, 0.5 + self.translate) * self.size[0]
        T[1, 2] = random.uniform(0.5 - self.translate, 0.5 + self.translate) * self.size[1]

        M = T @ S @ R @ P @ C
        border_value = (114, 114, 114, 114)   # 4 元组对任意通道数（3 或 6）都正确
        if (border[0] != 0) or (border[1] != 0) or (M != np.eye(3)).any():
            if self.perspective:
                img = cv2.warpPerspective(img, M, dsize=self.size, borderValue=border_value)
            else:
                img = cv2.warpAffine(img, M[:2], dsize=self.size, borderValue=border_value)
        return img, M, s


def v8_transforms_6ch(dataset, imgsz, hyp, stretch=False):
    """6 通道版训练增强管线（去掉 RandomHSV / Albumentations，其余用原生）。"""
    mosaic = Mosaic(dataset, imgsz=imgsz, p=hyp.mosaic)
    affine = RandomPerspective6ch(
        degrees=hyp.degrees,
        translate=hyp.translate,
        scale=hyp.scale,
        shear=hyp.shear,
        perspective=hyp.perspective,
        pre_transform=None if stretch else LetterBox6ch(new_shape=(imgsz, imgsz)),
    )
    pre_transform = Compose([mosaic, affine])
    flip_idx = dataset.data.get("flip_idx", [])
    return Compose(
        [
            pre_transform,
            MixUp(dataset, pre_transform=pre_transform, p=hyp.mixup),
            RandomFlip(direction="vertical", p=hyp.flipud),
            RandomFlip(direction="horizontal", p=hyp.fliplr, flip_idx=flip_idx),
        ]
    )


class DualStreamDataset(YOLODataset):
    """双模态（RGB + IR）数据集：load_image 返回 6 通道，IR 按路径规则配对。

    数据目录结构（由 prepare_data.py 生成）：
        data/FLIR/
        ├── images/{train,val}/FLIR_xxx.jpeg   (RGB)
        ├── labels/{train,val}/FLIR_xxx.txt    (YOLO 标注)
        └── ir/{train,val}/FLIR_xxx.jpeg       (IR，与 RGB 同名)
    """

    def __init__(self, *args, ir_root=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.ir_root = ir_root
        if self.ir_root is None:
            # 自动推导：images 的上一级目录下的 ir
            self.ir_root = str(Path(self.im_files[0]).parents[2] / "ir")

    def _ir_path(self, img_file):
        """images/{split}/{name} -> ir/{split}/{name}"""
        p = Path(img_file)
        return str(Path(self.ir_root) / p.parent.name / p.name)

    def load_image(self, i, rect_mode=True):
        """加载 RGB + IR，concat 为 6 通道。返回 (im, hw_orig, hw_resized)。"""
        f = self.im_files[i]
        rgb = cv2.imread(f, cv2.IMREAD_COLOR)
        if rgb is None:
            raise FileNotFoundError(f"Image Not Found {f}")
        ir = cv2.imread(self._ir_path(f), cv2.IMREAD_COLOR)
        if ir is None:
            raise FileNotFoundError(f"IR Image Not Found {self._ir_path(f)}")
        im = np.concatenate([rgb, ir], axis=2)   # [H, W, 6]

        h0, w0 = im.shape[:2]
        if rect_mode:
            r = self.imgsz / max(h0, w0)
            if r != 1:
                w, h = min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz)
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
        elif not (h0 == w0 == self.imgsz):
            im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)

        # 填充 buffer（Mosaic 增强需要从 buffer 中随机选图）
        if self.augment:
            self.ims[i], self.im_hw0[i], self.im_hw[i] = im, (h0, w0), im.shape[:2]
            self.buffer.append(i)
            if 1 < len(self.buffer) >= self.max_buffer_length:
                j = self.buffer.pop(0)
                if self.cache != "ram":
                    self.ims[j], self.im_hw0[j], self.im_hw[j] = None, None, None

        return im, (h0, w0), im.shape[:2]

    def build_transforms(self, hyp=None):
        """6 通道版增强管线。"""
        if self.augment:
            hyp.mosaic = hyp.mosaic if not self.rect else 0.0
            hyp.mixup = hyp.mixup if not self.rect else 0.0
            transforms = v8_transforms_6ch(self, self.imgsz, hyp)
        else:
            transforms = Compose([LetterBox6ch(new_shape=(self.imgsz, self.imgsz), scaleup=False)])
        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=0.0,  # 6 通道禁用 BGR 反转
            )
        )
        return transforms


if __name__ == '__main__':
    import sys
    ds = DualStreamDataset(sys.argv[1] if len(sys.argv) > 1 else 'data/FLIR/images/train',
                           imgsz=640, augment=True, ir_root='data/FLIR/ir')
    sample = ds[0]
    print('img shape:', sample['img'].shape, 'cls:', sample['cls'].shape)
