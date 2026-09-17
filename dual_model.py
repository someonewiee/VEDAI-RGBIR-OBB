# -*- coding: utf-8 -*-
"""ultralytics 原生框架下的 MMYFNet 双分支复现 + B-1 软阈值改进。

核心设计：
- 用 ultralytics 的 parse_model 从 yolov8s.yaml 构建完整单分支模型（self.model），
  保证 neck/head/Detect 与官方实现 100% 一致。
- deepcopy backbone（self.model[0:10]）得到 IR 分支（self.backbone_ir），
  两个分支结构完全对称，均可加载 COCO 预训练。
- CSIFF（含 B-1 软阈值）对 P3/P4/P5 三个尺度分别融合 RGB 与 IR 特征。
- 输入为 6 通道 [B, 6, H, W]（RGB 前 3 通道 + IR 后 3 通道），
  在 _predict_once 中拆成 3+3 送入两个 backbone。

训练/评估/损失全部复用 ultralytics 原生：BaseModel.forward -> loss() ->
v8DetectionLoss(self)，后者只依赖 self.model[-1]（Detect）的 stride/nc/reg_max。
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.ops import DeformConv2d

from ultralytics.nn.tasks import BaseModel, parse_model, yaml_model_load
from ultralytics.utils.loss import v8DetectionLoss, v8OBBLoss
from ultralytics.nn.modules import Conv


# ======================================================================
# CSIFF（Cosine Similarity-based Image Feature Fusion）+ B-1 软阈值
# ======================================================================
class FeatureSplitting(nn.Module):
    """按余弦相似度把可见光/红外特征拆成共性/特性。B-1 改动点在此类。

    fs_mode:
        hard    原版：cos > 0 硬二值化
        soft_v1 B-1：全局可学习阈值 theta + 固定温度 tau
        soft_v2 B-1：每通道可学习阈值 theta_c
        soft_v3 B-1：轻量门控网络直接学每通道共性概率
    """

    def __init__(self, c, fs_mode='hard', soft_temp=10.0):
        super().__init__()
        self.c = c
        self.fs_mode = fs_mode
        self.tau = soft_temp
        self.eps = 1e-8

        if fs_mode == 'soft_v1':
            self.theta = nn.Parameter(torch.tensor(0.0))
        elif fs_mode == 'soft_v2':
            self.theta = nn.Parameter(torch.zeros(c))
        elif fs_mode == 'soft_v3':
            hidden = max(c // 4, 8)
            self.gate = nn.Sequential(
                nn.Linear(c, hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(0.1),
                nn.Linear(hidden, c),
            )

    def _cosine_sim(self, rgb, ir):
        B, C, H, W = rgb.shape
        a = rgb.flatten(2)                       # [B, C, H*W]
        b = ir.flatten(2)
        dot = (a * b).sum(-1)                    # [B, C]
        na = a.norm(2, dim=-1) + self.eps
        nb = b.norm(2, dim=-1) + self.eps
        return dot / (na * nb)                   # [B, C]

    def forward(self, rgb, ir):
        cos = self._cosine_sim(rgb, ir)          # [B, C]

        if self.fs_mode == 'hard':
            com = (cos > 0).to(rgb.dtype)    # 保持输入 dtype，避免与 half 权重 dtype 不匹配
            dif = 1.0 - com
        elif self.fs_mode == 'soft_v1':
            com = torch.sigmoid(self.tau * (cos - self.theta))
            dif = 1.0 - com
        elif self.fs_mode == 'soft_v2':
            com = torch.sigmoid(self.tau * (cos - self.theta.view(1, -1)))
            dif = 1.0 - com
        elif self.fs_mode == 'soft_v3':
            com = torch.sigmoid(self.gate(cos))
            dif = 1.0 - com
        else:
            raise ValueError(f'unknown fs_mode: {self.fs_mode}')

        w = com.view(rgb.shape[0], self.c, 1, 1)
        d = dif.view(rgb.shape[0], self.c, 1, 1)
        return rgb * w, rgb * d, ir * w, ir * d   # (共性, 特性) x (rgb, ir)


class SFP(nn.Module):
    """共性特征去冗余：通道注意力自适应保留有用共性。"""

    def __init__(self, c, r=4):
        super().__init__()
        hidden = max(c // r, 8)
        self.att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, c),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.att(x).view(x.shape[0], -1, 1, 1)


class DFP(nn.Module):
    """特性特征增强：多分支（x/y 池化 / 3x3 / 1x1）空间-通道注意力。"""

    def __init__(self, c):
        super().__init__()
        self.b1 = nn.Sequential(nn.AdaptiveAvgPool2d((1, None)), Conv(c, c, 3, p=1))
        self.b2 = nn.Sequential(nn.AdaptiveAvgPool2d((None, 1)), Conv(c, c, 3, p=1))
        self.b3 = Conv(c, c, 3)
        self.b4 = Conv(c, c, 1)
        self.fuse = Conv(c * 4, c, 1)

    def forward(self, x):
        _, _, H, W = x.shape
        b1 = F.interpolate(self.b1(x), size=(H, W), mode='nearest')
        b2 = F.interpolate(self.b2(x), size=(H, W), mode='nearest')
        b3 = self.b3(x)
        b4 = self.b4(x)
        return self.fuse(torch.cat([b1, b2, b3, b4], dim=1))


class CSIFF(nn.Module):
    """完整 CSIFF 融合：FS 拆分 -> SFP/DFP 分别处理 -> 相加融合。

    ablation 消融控制：
        full     FS + SFP + DFP（完整）
        no_dfp   FS + SFP（去掉 DFP，特性分量直接相加）
        no_sfp   FS + DFP（去掉 SFP，共性分量直接相加）
        none     无 CSIFF（rgb + ir 直接相加，作为融合基线）
    注：FS 拆分本身不改变输出（w_com + w_dif = 1），其价值体现在拆分后分别处理。
    """

    def __init__(self, c, fs_mode='hard', soft_temp=10.0, ablation='full'):
        super().__init__()
        self.ablation = ablation
        self.use_fs = ablation != 'none'
        self.use_sfp = ablation in ('full', 'no_dfp')
        self.use_dfp = ablation in ('full', 'no_sfp')

        if self.use_fs:
            self.fs = FeatureSplitting(c, fs_mode, soft_temp)
        if self.use_sfp:
            self.sfp = SFP(c)
        if self.use_dfp:
            self.dfp = DFP(c)

    def forward(self, rgb, ir):
        if not self.use_fs:
            return rgb + ir
        rgb_com, rgb_dif, ir_com, ir_dif = self.fs(rgb, ir)
        com = self.sfp(rgb_com + ir_com) if self.use_sfp else (rgb_com + ir_com)
        dif = self.dfp(rgb_dif + ir_dif) if self.use_dfp else (rgb_dif + ir_dif)
        return com + dif


# ======================================================================
# 模态对齐模块（B-2 方向 A：补偿 RGB/IR 错位）
# ======================================================================
class AlignModule(nn.Module):
    """模态对齐：补偿 RGB/IR 因硬件/标注误差导致的错位。

    mode:
        none       无对齐（baseline）
        deform     可变形卷积对齐（A1）：由 RGB+IR 联合预测 offset，用 DeformConv 对齐 IR
        warp       跨模态配准 warp（A2）：预测逐像素偏移场，用 grid_sample 显式 warp IR
        warp_bidir 双向对齐（A2 优化1）：rgb<->ir 两个方向分别预测偏移场互对齐
        warp_ms    多尺度偏移场（A2 优化2）：offset 头用空洞卷积扩大感受野
        warp_sup   对齐监督（A2 优化3）：warp + 特征一致性损失（对齐后 IR 应接近 RGB）
    offset 均从 0 初始化（从"无对齐"开始学习），保证训练稳定。
    forward 统一返回 (rgb, ir) 对齐后的两个特征。
    """

    def __init__(self, c, mode='none'):
        super().__init__()
        self.mode = mode
        self.align_loss = None                                     # 仅 warp_sup 模式记录

        if mode == 'deform':
            self.offset_conv = nn.Conv2d(c * 2, 18, 3, padding=1)   # 18 = 2 * 3x3
            self.deform = DeformConv2d(c, c, 3, padding=1)
            nn.init.zeros_(self.offset_conv.weight)
            nn.init.zeros_(self.offset_conv.bias)
        elif mode in ('warp', 'warp_sup'):
            self.offset_ir = self._make_head(c, ms=False)
        elif mode == 'warp_bidir':
            self.offset_ir = self._make_head(c, ms=False)          # ir -> rgb
            self.offset_rgb = self._make_head(c, ms=False)         # rgb -> ir
        elif mode == 'warp_ms':
            self.offset_ir = self._make_head(c, ms=True)
        elif mode == 'warp_bidir_ms':
            self.offset_ir = self._make_head(c, ms=True)           # ir -> rgb，多尺度
            self.offset_rgb = self._make_head(c, ms=True)          # rgb -> ir，多尺度

    def _make_head(self, c, ms=False):
        """偏移场预测头。ms=True 时用空洞卷积扩大感受野（多尺度偏移）。"""
        if ms:
            return nn.Sequential(
                nn.Conv2d(c * 2, c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=2, dilation=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(c, 2, 3, padding=1),
            )
        return nn.Sequential(
            nn.Conv2d(c * 2, c, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, 2, 3, padding=1),
        )

    def _warp(self, src, off):
        """用偏移场 off（像素单位）对 src 做 grid_sample warp。"""
        B, _, H, W = src.shape
        yy, xx = torch.meshgrid(torch.arange(H, device=src.device),
                                torch.arange(W, device=src.device), indexing='ij')
        base = torch.stack([xx, yy], dim=0).float().unsqueeze(0).repeat(B, 1, 1, 1)  # [B,2,H,W]
        norm = torch.tensor([W - 1, H - 1], device=src.device).float().view(1, 2, 1, 1)
        grid = (base / norm) * 2 - 1
        grid = grid + (off.float() / norm) * 2
        grid = grid.permute(0, 2, 3, 1).to(src.dtype)
        return F.grid_sample(src, grid, align_corners=True)

    def forward(self, rgb, ir):
        if self.mode == 'none':
            return rgb, ir
        if self.mode == 'deform':
            offset = self.offset_conv(torch.cat([rgb, ir], dim=1))
            return rgb, self.deform(ir, offset)
        if self.mode in ('warp', 'warp_ms'):
            off = self.offset_ir(torch.cat([rgb, ir], dim=1))
            return rgb, self._warp(ir, off)
        if self.mode == 'warp_sup':
            off = self.offset_ir(torch.cat([rgb, ir], dim=1))
            ir_a = self._warp(ir, off)
            self.align_loss = F.l1_loss(ir_a, rgb)                 # 对齐后应更接近 rgb
            return rgb, ir_a
        if self.mode in ('warp_bidir', 'warp_bidir_ms'):
            off_ir = self.offset_ir(torch.cat([rgb, ir], dim=1))
            off_rgb = self.offset_rgb(torch.cat([rgb, ir], dim=1))
            return self._warp(rgb, off_rgb), self._warp(ir, off_ir)
        return rgb, ir


# ======================================================================
# DualStreamModel
# ======================================================================
class DualStreamModel(BaseModel):
    """双分支（RGB + IR）+ CSIFF 融合的目标检测模型，接入 ultralytics 原生训练流程。"""

    # yolov8 backbone 输出层索引 -> 特征名（P3/P4/P5 通道数在 __init__ 里动态获取）
    _OUT_LAYERS = {4: 'p3', 6: 'p4', 9: 'p5'}

    def __init__(self, nc=3, fs_mode='hard', soft_temp=10.0, use_obb=False, verbose=False, ablation='full', align_mode='none', align_weight=0.1):
        super().__init__()
        self.nc = nc
        self.fs_mode = fs_mode
        self.soft_temp = soft_temp
        self.use_obb = use_obb
        self.ablation = ablation
        self.align_mode = align_mode
        self.align_weight = align_weight

        # 1. 构建完整 yolov8s 单分支模型（作为 RGB 主分支 + 共享 neck/head 的结构模板）
        cfg_name = 'yolov8-obb.yaml' if use_obb else 'yolov8s.yaml'
        cfg = yaml_model_load(cfg_name)
        if use_obb:
            cfg['scale'] = 's'   # yolov8-obb.yaml 无尺度后缀，手动指定 s（通道对齐 yolov8s.pt 预训练）
        cfg['nc'] = nc
        self.yaml = cfg
        full_model, self.save = parse_model(copy.deepcopy(cfg), ch=3, verbose=verbose)
        self.model = full_model                      # nn.ModuleList，层 0~22

        # 2. IR backbone：deepcopy backbone（层 0~9）
        self.backbone_ir = nn.ModuleList([copy.deepcopy(m) for m in self.model[:10]])

        # 3. 动态获取 P3/P4/P5 通道数（跑一次 backbone dummy forward）
        with torch.no_grad():
            p3, p4, p5 = self._run_backbone(self.model[:10], torch.zeros(1, 3, 64, 64))
        c3, c4, c5 = p3.shape[1], p4.shape[1], p5.shape[1]

        # 4. CSIFF 融合（P3/P4/P5 三个尺度，通道数动态）
        self.csiff = nn.ModuleDict({
            'p3': CSIFF(c3, fs_mode, soft_temp, ablation),
            'p4': CSIFF(c4, fs_mode, soft_temp, ablation),
            'p5': CSIFF(c5, fs_mode, soft_temp, ablation),
        })

        # 4.5 模态对齐（B-2 方向 A：在 CSIFF 融合前对齐 IR 到 RGB）
        self.align = nn.ModuleDict({
            'p3': AlignModule(c3, align_mode),
            'p4': AlignModule(c4, align_mode),
            'p5': AlignModule(c5, align_mode),
        })

        # 5. 元信息
        self.names = {i: str(i) for i in range(nc)}
        self.inplace = cfg.get('inplace', True)
        self.end2end = getattr(self.model[-1], 'end2end', False)

        # 6. 计算 stride（用 6 通道 dummy 输入走一次 forward）
        m = self.model[-1]                          # Detect / OBB
        m.inplace = self.inplace
        try:
            out = self.forward(torch.zeros(1, 6, 256, 256))
            feats = out[0] if self.use_obb else out  # OBB 训练时返回 (feats, angle)
            m.stride = torch.tensor([256 / x.shape[-2] for x in feats])
        except Exception as e:                       # 容错：尺寸问题时不阻塞构建，便于调试
            print(f'[warn] stride 计算失败: {e}')
            m.stride = torch.tensor([8.0, 16.0, 32.0])
        self.stride = m.stride
        m.bias_init()
        self._clear_align_loss()   # stride 计算触发的 forward 可能设置 align_loss，清零避免 ModelEMA deepcopy 报错

    def _run_backbone(self, backbone, x):
        """遍历 backbone 的 ModuleList，返回 (P3, P4, P5) 三尺度特征。"""
        y = []
        for m in backbone:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x)
        return y[4], y[6], y[9]

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        """双分支前向：6 通道输入 -> 拆 RGB/IR -> 双 backbone -> CSIFF -> neck -> head。"""
        rgb = x[:, :3]
        ir = x[:, 3:]

        # RGB backbone（self.model[0:10]）
        y = []
        xi = rgb
        for m in self.model[:10]:
            if m.f != -1:
                xi = y[m.f] if isinstance(m.f, int) else [xi if j == -1 else y[j] for j in m.f]
            xi = m(xi)
            y.append(xi if m.i in self.save else None)

        # IR backbone（self.backbone_ir[0:10]）
        p3i, p4i, p5i = self._run_backbone(self.backbone_ir, ir)

        # 模态对齐（B-2 方向 A）：补偿 RGB/IR 错位，返回对齐后的 (rgb, ir)
        p3r, p3i = self.align['p3'](y[4], p3i)
        p4r, p4i = self.align['p4'](y[6], p4i)
        p5r, p5i = self.align['p5'](y[9], p5i)

        # CSIFF 融合，替换 y 中的 P3/P4/P5
        y[4] = self.csiff['p3'](p3r, p3i)
        y[6] = self.csiff['p4'](p4r, p4i)
        y[9] = self.csiff['p5'](p5r, p5i)

        # neck + head（self.model[10:23]）
        for m in self.model[10:]:
            if m.f != -1:
                xi = y[m.f] if isinstance(m.f, int) else [xi if j == -1 else y[j] for j in m.f]
            xi = m(xi)
            y.append(xi if m.i in self.save else None)

        return xi

    def init_criterion(self):
        """接入 ultralytics 原生 loss（OBB 模式用 v8OBBLoss，否则 v8DetectionLoss）。"""
        return v8OBBLoss(self) if self.use_obb else v8DetectionLoss(self)

    def loss(self, batch, preds=None):
        """重写 BaseModel.loss，加入对齐监督损失（warp_sup 模式）。"""
        if getattr(self, 'criterion', None) is None:
            self.criterion = self.init_criterion()
        preds = self.forward(batch['img']) if preds is None else preds
        loss, loss_items = self.criterion(preds, batch)
        # 对齐监督：汇总各尺度 AlignModule 记录的特征一致性损失
        als = [m.align_loss for m in self.align.values() if getattr(m, 'align_loss', None) is not None]
        if als:
            align_loss = sum(als) / len(als)
            loss = loss + self.align_weight * align_loss
        self._clear_align_loss()
        return loss, loss_items

    def _clear_align_loss(self):
        """清空对齐监督损失（避免非叶子 tensor 被 ModelEMA 的 deepcopy 捕获）。"""
        for m in self.align.values():
            m.align_loss = None

    def load_pretrained(self, ckpt_path, verbose=True):
        """从 yolov8s.pt 加载 backbone（RGB/IR 双份）+ neck 权重，head 因 nc 不同跳过。"""
        ckpt = torch.load(ckpt_path, map_location='cpu')
        model_obj = ckpt.get('model', ckpt)
        sd = model_obj.state_dict() if hasattr(model_obj, 'state_dict') else model_obj
        sd = {k: v.float() for k, v in sd.items()}

        my_sd = self.state_dict()
        loaded, skipped = 0, 0
        for k, v in sd.items():
            parts = k.split('.')
            if parts[0] != 'model':
                skipped += 1
                continue
            idx = int(parts[1])
            suffix = '.'.join(parts[2:])
            if idx <= 9:                              # backbone -> RGB + IR 双份
                targets = [f'model.{idx}.{suffix}', f'backbone_ir.{idx}.{suffix}']
            elif 10 <= idx <= 21:                     # neck -> 单份
                targets = [f'model.{idx}.{suffix}']
            else:                                     # head（idx==22），nc 不同，跳过
                skipped += 1
                continue
            for nk in targets:
                if nk in my_sd and my_sd[nk].shape == v.shape:
                    my_sd[nk] = v
                    loaded += 1
                else:
                    skipped += 1

        self.load_state_dict(my_sd, strict=False)
        if verbose:
            print(f'[预训练] 加载 {loaded} 个张量，跳过 {skipped} 个')
        return loaded


def build_model(nc=3, fs_mode='hard', soft_temp=10.0, pretrain=None, use_obb=False, verbose=True, ablation='full', align_mode='none', align_weight=0.1):
    model = DualStreamModel(nc=nc, fs_mode=fs_mode, soft_temp=soft_temp, use_obb=use_obb, verbose=verbose, ablation=ablation, align_mode=align_mode, align_weight=align_weight)
    if pretrain:
        model.load_pretrained(pretrain, verbose=verbose)
    return model


class EarlyFusionModel(BaseModel):
    """早期融合基线：RGB+IR 6 通道直接 concat 输入单分支 YOLOv8s(-OBB)，无 CSIFF。

    用于横向对比：证明「双分支 + CSIFF」比「最简单的早期融合（6 通道拼接）」更好。
    复用 ultralytics 原生单分支前向（BaseModel 默认 _predict_once），无需重写。
    """

    def __init__(self, nc=1, use_obb=True, verbose=False):
        super().__init__()
        self.nc = nc
        self.use_obb = use_obb

        cfg_name = 'yolov8-obb.yaml' if use_obb else 'yolov8s.yaml'
        cfg = yaml_model_load(cfg_name)
        if use_obb:
            cfg['scale'] = 's'   # 通道对齐 yolov8s.pt 预训练
        cfg['nc'] = nc
        self.yaml = cfg
        # ch=6：第一层 stem conv 输入 6 通道（RGB+IR 拼接）
        self.model, self.save = parse_model(copy.deepcopy(cfg), ch=6, verbose=verbose)

        self.names = {i: str(i) for i in range(nc)}
        self.inplace = cfg.get('inplace', True)
        self.end2end = getattr(self.model[-1], 'end2end', False)

        m = self.model[-1]
        m.inplace = self.inplace
        try:
            out = self.forward(torch.zeros(1, 6, 256, 256))
            feats = out[0] if self.use_obb else out
            m.stride = torch.tensor([256 / x.shape[-2] for x in feats])
        except Exception as e:
            print(f'[warn] stride 计算失败: {e}')
            m.stride = torch.tensor([8.0, 16.0, 32.0])
        self.stride = m.stride
        m.bias_init()

    def init_criterion(self):
        return v8OBBLoss(self) if self.use_obb else v8DetectionLoss(self)

    def load_pretrained(self, ckpt_path, verbose=True):
        """加载 yolov8s.pt；stem conv 从 3 通道扩到 6 通道：前 3 通道用预训练，后 3 通道复制前 3 通道。"""
        ckpt = torch.load(ckpt_path, map_location='cpu')
        model_obj = ckpt.get('model', ckpt)
        sd = model_obj.state_dict() if hasattr(model_obj, 'state_dict') else model_obj
        sd = {k: v.float() for k, v in sd.items()}

        my_sd = self.state_dict()
        loaded, skipped = 0, 0
        for k, v in sd.items():
            if k not in my_sd:
                skipped += 1
                continue
            if my_sd[k].shape == v.shape:
                my_sd[k] = v
                loaded += 1
            elif k == 'model.0.conv.weight' and len(v.shape) == 4 and v.shape[1] == 3 and my_sd[k].shape[1] == 6:
                w = my_sd[k].clone()
                w[:, :3] = v
                w[:, 3:] = v
                my_sd[k] = w
                loaded += 1
            else:
                skipped += 1

        self.load_state_dict(my_sd, strict=False)
        if verbose:
            print(f'[预训练] 加载 {loaded} 个张量，跳过 {skipped} 个')
        return loaded


def build_early_fusion_model(nc=1, pretrain=None, use_obb=True, verbose=True):
    model = EarlyFusionModel(nc=nc, use_obb=use_obb, verbose=verbose)
    if pretrain:
        model.load_pretrained(pretrain, verbose=verbose)
    return model


if __name__ == '__main__':
    import sys
    m = build_model(nc=3, fs_mode=sys.argv[1] if len(sys.argv) > 1 else 'hard')
    x = torch.zeros(2, 6, 640, 640)
    m.train()
    preds = m(x)
    print('fs_mode =', m.fs_mode)
    print('preds 尺度数:', len(preds), '形状:', [tuple(p.shape) for p in preds])
    n_param = sum(p.numel() for p in m.parameters())
    print('参数量: %.2f M' % (n_param / 1e6))
    print('stride:', m.stride.tolist())
