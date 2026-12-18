# Rotated-Box Multi-Modal Vehicle Detection in Aerial Imagery

Official implementation of the paper:

> **Rotated-Box Multi-Modal Aerial Vehicle Detection with a Re-examination of Modality Misalignment**
>
> *Yi Wu* — Jiangxi Institute of Applied Science and Technology, Nanchang, China

This repository provides the training code, model definitions, and data-preparation scripts for a **symmetric dual-stream (RGB + IR) rotated-box object detector** built natively on top of [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics). It accompanies a **systematic empirical study** on the VEDAI benchmark that (i) confirms stable gains from the rotated-box + multi-modal framework, and (ii) **re-examines two under-verified assumptions** in the field — that modality misalignment is the main obstacle to fusion, and that IR assists fine-grained discrimination. The headline finding is a carefully quantified **negative result**: an explicit cross-modal alignment module (BMA) does *not* yield statistically significant gains on VEDAI.

---

## Method Overview

The detector (`dual_model.py`) consists of four stages:

1. **Symmetric dual backbones** — two structurally identical YOLOv8s backbones (RGB and IR), both initialized from COCO-pretrained `yolov8s.pt`. Input is a 6-channel image `[RGB | IR]` split into two 3-channel streams inside `_predict_once`.
2. **BMA (Bi-directional Modality Alignment)** — an *optional* per-scale alignment module that compensates for RGB/IR misalignment via a learned pixel-wise offset field (`grid_sample` warp). Seven modes are supported: `none`, `deform`, `warp`, `warp_bidir`, `warp_ms`, `warp_sup`, `warp_bidir_ms`. All offset heads are **zero-initialized** so training starts from "no alignment" for stability.
3. **CSIFF (Cosine-Similarity Image Feature Fusion)** — decomposes the aligned features into common / differential parts via cosine similarity (hard threshold or learnable soft threshold), then refines them with **SFP** (common-feature channel attention) and **DFP** (differential-feature multi-branch spatial attention) before fusing.
4. **Rotated-box (OBB) head** — Ultralytics-native oriented-box detection head (or HBB head).

An **early-fusion baseline** (`EarlyFusionModel`, 6-channel concatenation into a single YOLOv8s-OBB) is also provided for controlled comparison.

```
6-ch [RGB | IR]
      │
      ├──────────────┐
   RGB backbone   IR backbone     (symmetric, COCO-pretrained)
      │              │
      └── BMA (optional alignment, per P3/P4/P5) ──┘
      │              │
      └── CSIFF (FS split → SFP / DFP → fuse) ──┘
                     │
              neck + OBB head
                     │
             rotated boxes
```

---

## Key Results (VEDAI, fold 01, 9 classes)

The rotated-box + multi-modal framework brings stable improvements, while the explicit alignment module (BMA) adds measurable but **statistically non-significant** gains on VEDAI (mean over 8 random seeds):

| Setting (VEDAI, 8 seeds) | mAP50 | mAP50-95 |
|---|---|---|
| Multi-modal OBB, no alignment (`none`) | 0.7974 ± 0.0085 | 0.6021 ± 0.0124 |
| Multi-modal OBB + BMA (`warp_bidir`) | 0.8017 ± 0.0183 | 0.6066 ± 0.0135 |
| **Gain (BMA − none)** | **+0.44 pts (p = 0.563, n.s.)** | **+0.0045 (n.s.)** |

The negative result is reproduced cross-dataset on **DroneVehicle** (n = 3 seeds): `+0.20 mAP50` / `+0.21 mAP50-95` points, paired *t*-test p = 0.095 / 0.143 — not significant. Full quantitative results, statistics (paired *t*-test, TOST equivalence, power analysis), and discussion are in the paper.

> **Note.** This is an honest negative-result study. We report the alignment module as *optional/exploratory* rather than claiming it as a contribution, and we document the statistical power limits of the VEDAI/DroneVehicle sample sizes. See the manuscript for details.

---

## Installation

```bash
# Python 3.8+ (tested with 3.9/3.10)
pip install -r requirements.txt
```

The code is written against **Ultralytics 8.3.27** and reuses its native training loop, losses (`v8DetectionLoss` / `v8OBBLoss`), and augmentations. Core dependencies: `torch`, `torchvision` (for `DeformConv2d`), `opencv-python`, `numpy`, `matplotlib`.

> The training scripts assume the Ultralytics source is on `PYTHONPATH` (e.g. `export PYTHONPATH=/path/to/ultralytics-8.3.27`). Adjust the hard-coded paths in `scripts/*.sh` to your environment.

---

## Data Preparation

### VEDAI (RGB + IR, rotated boxes, 9 classes) — main benchmark

1. Download the official VEDAI dataset (the `Vehicules512` RGB/IR image pairs and `Annotations512`).
2. Convert to the 6-channel 9-class OBB format:

```bash
python convert_vedai_multiclass.py \
    --src /path/to/vedai_official \
    --dst data/VEDAI_mm_9cls \
    --fold 01
```

This produces `images/{train,val}`, `ir/{train,val}`, and `labels/{train,val}` in Ultralytics YOLO format (8-point rotated boxes, normalized). The 9-class mapping merges `motorcycle`/`bus` into `other` (each has only 3–4 instances).

### DroneVehicle (cross-dataset reproduction)

Standard DroneVehicle → Ultralytics conversion (RGB + IR paired images with oriented boxes). Used to reproduce the negative result across datasets.

### FLIR aligned (auxiliary, 3 classes)

```bash
python prepare_data.py --src /path/to/FLIR_aligned --dst data/FLIR
```

---

## Training

All hyper-parameters follow Ultralytics defaults (SGD, `lr0=0.01`, `lrf=0.01`), with HSV augmentation disabled (IR has no color) and geometric augmentation retained.

```bash
export PYTHONPATH=/path/to/ultralytics-8.3.27

# Main dual-stream + CSIFF + OBB, with the strongest alignment variant
python train.py --use-obb --fs-mode hard \
    --data configs/data_vedai_mm_9cls.yaml --nc 9 \
    --align-mode warp_bidir_ms --name vedai_mm_bidir_ms \
    --epochs 100 --batch 16 --imgsz 640 --workers 4

# Baseline: no alignment
python train.py --use-obb --fs-mode hard \
    --data configs/data_vedai_mm_9cls.yaml --nc 9 \
    --align-mode none --name vedai_mm_none \
    --epochs 100 --batch 16 --imgsz 640 --workers 4

# Early-fusion baseline (6-ch concat, single stream)
python train.py --early-fusion \
    --data configs/data_vedai_mm_9cls.yaml --nc 9 \
    --name vedai_early_fusion --epochs 100 --batch 16 --imgsz 640

# Single-modality OBB baseline
python train_vedai_single.py --mode obb --name vedai_obb --epochs 100
```

The `--align-mode` choices are: `none`, `deform`, `warp`, `warp_bidir`, `warp_ms`, `warp_sup`, `warp_bidir_ms`. `--fs-mode` choices: `hard`, `soft_v1`, `soft_v2`, `soft_v3`. `--ablation` choices: `full`, `no_dfp`, `no_sfp`, `none`.

Reference relay scripts are under `scripts/` (e.g. `run_align2b.sh` chains `warp_bidir → warp_ms → warp_sup`).

---

## Statistical Reproducibility (`analysis/`)

The `analysis/` directory contains the bespoke statistical and diagnostic scripts that produce every table and figure in the paper. Each script is self-contained (pure NumPy/SciPy where possible) so the numbers can be independently verified:

| Script | Paper | What it computes |
|---|---|---|
| `tost_power.py` | §4.9 | Paired bootstrap (50k) + permutation test + **TOST equivalence test** + **power analysis** over 8 seeds |
| `multiseed_bootstrap7.py` | §4.9 | Paired bootstrap / permutation / leave-one-seed-out sensitivity |
| `run_val_multiseed8.py` | §4.9 | Official validation of the 8-seed none/BMA models → `multiseed_val8.txt` |
| `analyze_car_pickup_grouped.py` | §4.5, Table 7 | car–pickup discriminability: **image-grouped leave-one-image-out 1-NN** + image-cluster bootstrap + image-grouped permutation test |
| `measure_misalign.py` | §4.4 | Phase-correlation measurement of global RGB–IR translational misalignment |
| `calibrate_phase.py` | §4.4 | Phase-correlation cross-validation via synthetic calibration |
| `analyze_misalign_tail.py` | §4.4 | Misalignment distribution / tail analysis |
| `run_misalign_exp.py`, `run_bidir_misalign.py` | §4.8 | Synthetic-translation misalignment experiments |
| `exp_perturb_sensitivity.py` | §4.9 | Weight-perturbation sharpness (Keskar-style layer-wise Gaussian noise) |
| `exp_landscape.py`, `exp_hessian.py` | §4.9 | Loss-landscape interpolation / Hessian-spectrum attempt |
| `run_confusion.py`, `run_confusion2.py` | §4.6 | Per-class confusion matrix |
| `summarize_stepwise.py` | Table 2 | Stepwise-gain summary (HBB → OBB → early fusion → dual-branch) |
| `convert_dronevehicle.py`, `summarize_dronevehicle.py` | §4.10, Table 12 | DroneVehicle conversion + 3-seed none/BMA summary |
| `prof_efficiency.py` | Table 9 | Parameters / FLOPs / FPS (RTX 4090, batch 1, fp32, forward-only) |
| `prof_offset_stats.py`, `profile_vedai.py` | analysis | Offset-field statistics / dataset profile |
| `analyze_vedai_split.py` | §4.1 | VEDAI 1246-vs-1210 split accounting (36 images absent from all ten official folds) |
| `plot_*.py` | Figures 1–12 | Figure generation scripts |

> **Path convention.** These scripts were executed on the authors' server under `/root/B1_ultralytics/`. Pure-analysis scripts take their inputs via a top-level constant or environment variable (e.g. `VEDAI_VAL_ROOT` in `analyze_car_pickup_grouped.py`); training/validation scripts additionally require the Ultralytics source on `PYTHONPATH` and the downloaded datasets. Adjust the paths at the top of each script for your own environment.

---

## Repository Layout

```
├── dual_model.py               # DualStreamModel, AlignModule (BMA), CSIFF, SFP, DFP, EarlyFusionModel
├── dual_dataset.py             # 6-channel RGB+IR data loader + 6-ch augmentation
├── train.py                    # main training entry (HBB / OBB / early-fusion)
├── train_vedai_single.py       # single-modality HBB/OBB baseline
├── prepare_data.py             # FLIR data reorganization
├── convert_vedai*.py           # VEDAI → Ultralytics format converters
├── configs/                    # dataset YAML configs (9-class multi-modal is the main one)
├── scripts/                    # download + relay training shell scripts
├── tools/                      # smoke-test (verify_*.py) and result-comparison scripts
├── analysis/                   # statistical/diagnostic reproducibility scripts (see above)
├── requirements.txt
└── LICENSE
```

---

## Citation

If you use this code, please cite:

```bibtex
@article{wu2026rotated,
  title   = {Rotated-Box Multi-Modal Aerial Vehicle Detection with a
             Re-examination of Modality Misalignment},
  author  = {Wu, Yi},
  journal = {Scientific Reports},
  year    = {2026},
  note    = {under review}
}
```

---

## License

This project is released under the [MIT License](LICENSE).

The VEDAI, DroneVehicle, and FLIR datasets are the property of their respective owners and are **not** redistributed here. Please download them from their official sources.
