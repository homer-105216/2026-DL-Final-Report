# Does Recurrent Depth Help Under Distribution Shift? Convergence-Based Halting for Weight-Shared CNNs

Official PyTorch implementation and reproducible evaluation suite for the MIS583 Deep Learning Final Project (Team 9, National Sun Yat-sen University).

**Authors:** Hong-Ruei Tseng, Jian-Hong Lin, Yu-En Lai

---

## Overview

We investigate whether a weight-shared recurrent CNN trained solely on clean CIFAR-10 ($T_{\max} = 8$) adapts its test-time compute and recovers accuracy under unseen **CIFAR-10-C** corruptions without test-time adaptation. We introduce **state convergence halting (H4)**, a training-free stopping rule that monitors the two-step sum of normalized state changes ($\delta_{t-1} + \delta_t < \varepsilon$) on the GroupNorm-standardized latent representation $\tilde{z}_t$, paired with a stop-gradient contractive margin regularizer during training.

### Key Empirical Findings (Seed 0, $T_{\text{cap}} = 8$, Matched Clean Budget $B \approx 3.05$)

| Method | Params | Clean (%) | C-10-C (%) | Sev. 5 (%) | Steps (Clean) | Steps (C-10-C) | ECE (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unrolled CNN (8 blocks) | 15.1M | 94.48 | 82.99 | 73.97 | 8.00 | 8.00 | 12.56 |
| Shared + H1 ($T=1$) | 2.74M | 92.97 | 79.72 | 69.51 | 1.00 | 1.00 | 6.91 |
| Shared + H1 ($T=8$) | 2.74M | 94.05 | 82.41 | 73.13 | 8.00 | 8.00 | 13.75 |
| Shared + H2 Confidence | 2.74M | 94.05 | **82.41** | **73.13** | 2.97 | 4.39 | 13.70 |
| Shared + H3 ACT | 2.76M | 94.02 | 81.73 | 72.33 | 3.05 | 3.18 | 13.59 |
| Shared + H5 PABEE ($k=3$) | 2.74M | **94.26** | 82.36 | 72.95 | 3.04 | **3.11** | 12.61 |
| **Shared + H4 Convergence (Ours)** | 2.74M | 94.23 | 82.36 | 72.95 | 3.05 | **3.11** | **11.82** |
| Stable Oracle | 2.74M | 95.20 | 84.71 | 76.12 | 1.79 | 3.46 | -- |

- **3-seed Shared model ($T=8$):** $94.36 \pm 0.31\%$ (Clean), $82.59 \pm 0.30\%$ (CIFAR-10-C).
- **Paired Bootstrap 95% CIs (750,000 C-10-C images, 1,000 resamples):**
  - $\text{H4} - \text{H2}: -0.05\%$ $[-0.09, -0.02]$ (H4 uses 29.2% fewer steps on corrupted images)
  - $\text{H4} - \text{H3 (ACT)}: +0.64\%$ $[+0.57, +0.71]$
  - $\text{H4} - \text{H5 (PABEE)}: 0.00\%$ $[-0.01, +0.01]$
  - $\text{H4} - \text{fixed } T{=}3: +0.01\%$ $[+0.01, +0.02]$

---

## Repository Structure

```text
.
├── models.py                  # Pre-Act ResNet + GroupNorm SharedBlock, Unrolled & ACT models
├── fp_data.py                 # Leakage-free CIFAR-10 / CIFAR-10-C data loader
├── data_meta.json             # Dataset normalization stats, corruption IDs & MD5 checksums
├── train.py                   # Training, G1–G3 gate checks, and 16-step .npz exporter
├── evaluate.py                # Unified script for Tables 2–4, RQ1–RQ5, ECE, and paired bootstrap
├── make_figures.py            # Generates all 6 vector PDF figures directly from .npz tensors
├── 01_data_download.ipynb     # Colab dataset download, MD5 verification, and 45k/5k split
├── 02_colab_runner.ipynb      # Colab training & diagnostic workflow
├── requirements.txt
└── LICENSE
```

---

## Installation

Python 3.10+ and PyTorch 2.1+ with CUDA are recommended.

```bash
git clone https://github.com/homer-105216/2026-DL-Final-Report.git
cd 2026-DL-Final-Report
pip install -r requirements.txt
```

### Quick Smoke Test (No Dataset Download Required)

Verify that model construction, contractive regularizer training, G1–G3 gate checks, and checkpointing run cleanly on your machine:

```bash
python train.py --exp shared --smoke_test
```

---

## Reproducing All Experiments

`train.py` automatically downloads CIFAR-10 and CIFAR-10-C (verified against MD5 checksums in `data_meta.json`), caches archives under `./data_cache`, and creates the deterministic 45k/5k train/val split (`splits/cifar10_train45k_val5k_seed0.npz`).

> **Note:** On a local machine, pass `--data_root ./data` (the default `/content/data` targets Google Colab). Training one 200-epoch shared model takes ~2.6 hours on an NVIDIA T4 GPU; `--export_npz` runs one 16-step pass over all 965,000 evaluation images (~10 min, ~309 MB `.npz`).

### 1. Pilot Run (20 epochs + Gate Checks G1–G3)

```bash
python train.py --exp pilot --seed 0 --data_root ./data
```

### 2. Main Models & Learned ACT Baseline

```bash
# Weight-shared recurrent CNN (seeds 0, 1, 2)
python train.py --exp shared --seed 0 --data_root ./data --export_npz
python train.py --exp shared --seed 1 --data_root ./data --export_npz
python train.py --exp shared --seed 2 --data_root ./data --export_npz

# Unrolled 8-block CNN baseline (seeds 0, 1, 2)
python train.py --exp unrolled --seed 0 --data_root ./data --export_npz
python train.py --exp unrolled --seed 1 --data_root ./data --export_npz
python train.py --exp unrolled --seed 2 --data_root ./data --export_npz

# Shared CNN + Learned ACT halting head (H3)
python train.py --exp act --seed 0 --data_root ./data --export_npz
```

### 3. Architectural & Training Ablations (Table 4)

```bash
python train.py --exp A1 --seed 0 --data_root ./data --export_npz          # No contractive regularizer (lambda=0)
python train.py --exp A3a --seed 0 --data_root ./data --export_npz         # Per-step BatchNorm in Stage 3 (also seeds 1, 2)
python train.py --exp A3b --seed 0 --data_root ./data --export_npz         # BatchNorm in Stages 0-2
python train.py --exp A4 --seed 0 --data_root ./data --export_npz          # No x0 recall skip-connection
python train.py --exp A5_uniform --seed 0 --data_root ./data --export_npz  # Uniform per-step CE loss weights
python train.py --exp A5_last --seed 0 --data_root ./data --export_npz     # Last-step-only CE loss
python train.py --exp A6_t4 --seed 0 --data_root ./data --export_npz       # Recurrent horizon T_max = 4
python train.py --exp A6_t12 --seed 0 --data_root ./data --export_npz      # Recurrent horizon T_max = 12
```

> If a checkpoint (`best.pt`) already exists without its `.npz` tensor, append `--eval_only --export_npz` to export without retraining. Interrupted runs resume automatically from `last.pt`.

### 4. Evaluation & Figures

Once `.npz` files are exported under `./checkpoints/`:

```bash
# Reproduce Tables 2, 3, 4, RQ1–RQ5, ECE (10 bins), and paired bootstrap CIs
python evaluate.py --ckpt_dir ./checkpoints --n_bins 10 --n_boot 1000

# Generate all vector PDF figures (fig_rq1.pdf .. fig_rq5.pdf, fig_7b.pdf)
python make_figures.py --ckpt_dir ./checkpoints --out_dir ./figures --n_bins 10
```

---

## Leakage-Free Protocol

Enforced in `fp_data.py`:
1. Training uses only the 45,000 clean CIFAR-10 training images with standard random crop (`padding=4`) and horizontal flip.
2. Hyperparameters and halting thresholds ($\theta^*$, $\varepsilon^*$, $\epsilon_{\text{act}}$) are tuned strictly on the 5,000 clean validation images and 4 held-out validation corruptions (`speckle_noise`, `gaussian_blur`, `spatter`, `saturate`).
3. The 15 standard CIFAR-10-C test corruptions require `allow_test=True` and are accessed only during final `.npz` evaluation.

---

## Google Colab Usage

For running on Google Colab + Google Drive:
1. Open `01_data_download.ipynb` to cache CIFAR-10 and CIFAR-10-C on Google Drive.
2. Open `02_colab_runner.ipynb` for one-click training, resume monitoring, and diagnostics.

---

## License

This project is released under the [MIT License](LICENSE).
