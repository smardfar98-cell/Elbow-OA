# Deep-Learning Classification of Osteoarthritis Using Convolutional Neural Networks on Multiview Elbow Radiography

Reproducible PyTorch codebase accompanying the manuscript:

> **Deep-Learning Classification of Osteoarthritis Using Convolutional Neural Networks on Multiview Elbow Radiography**
> Davood Khezerloo, Seyed HamidReza Hasani, Melika Rahimiyan, Sina Mardfar*
> *Corresponding author: Sina Mardfar (S.Mardfar98@gmail.com)*

## Overview

This repository evaluates eight DenseNet-121 configurations for binary classification of elbow osteoarthritis (OA) versus normal radiographs using paired anteroposterior (AP) and lateral projections:
- **Single-view baselines:** AP-Only and Lateral-Only
- **Dual-view integration:** Shared-encoder Siamese Feature Fusion vs. Parameter-free Probability-Level Late Fusion
- **Initialization:** Standard ImageNet pretraining vs. Two-stage domain-specific pretraining on Stanford MURA (`XR_ELBOW`, *n* = 4,931)

Evaluation includes strict patient-level 5-fold `StratifiedGroupKFold` (zero patient overlap), nested Youden's *J* thresholds, patient-clustered bootstrap 95% confidence intervals (2,000 resamples), exploratory two-sided DeLong tests, a homogeneous-acquisition confounder sensitivity analysis (2020–2021, 0.148 × 0.148 mm), and held-out specificity testing on Stanford MURA normal elbows.

## Repository Structure

```text
elbow-oa-multiview-cnn/
├── src/
│   ├── 01_dicom_audit_and_curation.py      # DICOM audit, MD5 dedup, StudyUID pairing, 5-fold split, PNG export
│   ├── 02_train_and_evaluate.py            # MURA pretraining, 5-fold CV, DeLong, bootstrap CIs, confounder analysis
│   ├── 03_eval_mura_specificity.py         # All-8-model ensemble inference on held-out MURA normal elbows
│   └── 04_generate_figures_and_tables.py   # Manuscript Figures 1–4 (300 DPI) and Supplementary Table S1
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. DICOM Auditing, Curation, and Patient-Level 5-Fold Split
```bash
python src/01_dicom_audit_and_curation.py --dicom-dir /path/to/dicoms --out-dir /path/to/curated
```

### 2. Model Training and Statistical Evaluation
Download [Stanford MURA v1.1](https://stanfordmlgroup.github.io/competitions/mura/) for two-stage pretraining:
```bash
python src/02_train_and_evaluate.py --data-csv /path/to/curated/master_paired_dataset.csv --mura-dir /path/to/MURA-v1.1 --out-dir /path/to/results
```

### 3. Held-Out Specificity on Stanford MURA Normal Elbows (All 8 Models)
```bash
python src/03_eval_mura_specificity.py --ckpt-dir /path/to/results/checkpoints --mura-valid-csv /path/to/MURA-v1.1/valid_image_paths.csv --summary-xlsx /path/to/results/results_summary.xlsx --out-dir /path/to/results
```

### 4. Publication Figures and Supplementary Table S1
```bash
python src/04_generate_figures_and_tables.py --results-dir /path/to/results --external-csv /path/to/results/External_MURA_Specificity_ALL8.csv --out-dir /path/to/results/figures
```

## Data Availability

- **Institutional Elbow OA Dataset:** Not publicly available due to patient privacy and institutional ethical restrictions (Tabriz University of Medical Sciences IRB: `IR.TBZMED.VCR.REC.1403.227`). Available from the corresponding author upon reasonable request and subject to ethics approval.
- **Stanford MURA v1.1:** Publicly accessible via the [Stanford ML Group](https://stanfordmlgroup.github.io/competitions/mura/).

## License

MIT License (see `LICENSE`).
