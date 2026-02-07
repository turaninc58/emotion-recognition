# Emotion Recognition (Valence–Arousal) — 4-Class Classification (macro-F1)

This repository contains a reproducible ML pipeline for a 4-class emotion recognition task using a **1793-dimensional feature vector** per sample.  
The main goal is **generalization to unseen subjects**, so evaluation includes both **StratifiedKFold** and **GroupKFold (person_id)**.

## Problem
Predict one of four emotion regions derived from the valence–arousal plane:
- Class 0: LVLA
- Class 1: HVLA
- Class 2: LVHA
- Class 3: HVHA

## Approach
**Preprocessing**
- NaN/Inf handling + clipping extreme values
- StandardScaler (fit on train / fold-train)

**Validation**
- 5-fold StratifiedKFold (label-balanced)
- 5-fold GroupKFold using `person_id` (subject-level generalization)

**Models**
- Two MLP architectures:
  - MLP_FRIEND: LayerNorm + GELU + residual block
  - MLP_YOUR: BatchNorm + ReLU
- Seed ensembling over multiple random seeds
- (Optional) LightGBM blending

**Training recipe**
- AdamW + OneCycleLR
- WeightedRandomSampler + class-weighted CrossEntropy + label smoothing
- Gradient clipping
- EMA (Exponential Moving Average) weights for inference stability

**Post-processing**
- Probability renormalization
- Optional class-bias calibration (multiplicative scaling + renorm)

## Results
- 5-fold StratifiedKFold macro-F1: **[FILL]**
- 5-fold GroupKFold macro-F1: **[FILL]**
- Final submission generated with seed-ensemble (and optional LGBM blend)

## How to Run
1) Place `train.csv` and `test.csv` next to `main.py`
2) Install dependencies and run:

```bash
pip install -r requirements.txt
python main.py
