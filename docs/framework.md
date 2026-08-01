# DR Grading Framework — Complete Technical Reference

## Project Identity

**Full Name:** A SMOTEENN-Powered Stacked Ensemble with Transformer-Based 
Meta-Learner for Balanced Diabetic Retinopathy Grading

**Dataset:** APTOS 2019 Blindness Detection (Kaggle)

**Task:** Five-class ordinal grading of diabetic retinopathy severity 
from fundus photographs

**Classes:**
- Class 0: No DR
- Class 1: Mild DR
- Class 2: Moderate DR
- Class 3: Severe DR
- Class 4: Proliferative DR

## The Core Problem This Framework Solves

The APTOS 2019 dataset is severely imbalanced. Class 0 contains 
approximately 1,805 images while Class 3 contains only 193 images. 
This is a 9.4 to 1 ratio. Any model trained on this data without 
correction will learn to predict the majority class and will fail 
on advanced DR stages that are the most clinically dangerous.

Standard solutions like class weights or focal loss adjust the 
training loss but do not change the underlying data distribution. 
This framework addresses the imbalance at the data level using 
SMOTEENN, applied to CNN-extracted feature vectors rather than 
raw images.

## The Unique Selling Point

SMOTEENN is applied to the 3,072-dimensional feature space produced 
by ResNet50 and DenseNet121 after the Global Average Pooling layer. 
This work investigates the application of feature-space SMOTEENN within 
a stacked ensemble framework for diabetic retinopathy grading.
SMOTEENN has two steps:
1. SMOTE generates synthetic minority class samples by interpolating 
   between existing minority samples in feature space
2. ENN (Edited Nearest Neighbors) removes samples whose three nearest 
   neighbors disagree with their label, cleaning noisy boundaries

This produces a balanced, denoised feature set for training the 
meta-learners without touching validation or test data.

## What SMOTEENN Is NOT Doing Here

SMOTEENN does not generate synthetic fundus images.
SMOTEENN is not applied to raw pixel data.
SMOTEENN is not applied to validation data.
SMOTEENN is not applied to test data.
SMOTEENN is only applied within each cross-validation training fold.

## Non-Negotiable Rules

1. The test set is fixed before any training begins. It is never 
   modified, resampled, or used for any optimization decision.

2. SMOTEENN is fit and applied only on the training partition of 
   each fold. Never on the validation or test partition.

3. Every random seed is fixed and logged. Results must be identical 
   on every run with the same seed.

4. No early stopping on the base CNN models. Fixed 30 epochs.

5. Every result reported must be computable directly from the 
   released code and dataset.

6. No metric is fabricated or selected post-hoc.

## Primary Evaluation Metrics

**Weighted F1-score:** Primary metric. Accounts for class imbalance 
by weighting each class F1 by its support. This is the correct 
primary metric for an imbalanced five-class problem.

**G-Mean:** Geometric mean of per-class recalls across all five 
classes. Formula: (R0 × R1 × R2 × R3 × R4) raised to the power 
of one fifth. Measures balanced sensitivity. A high G-Mean confirms 
no class recall was sacrificed.

**Per-class Precision, Recall, and F1:** Reported for every class 
individually. Class 3 and Class 4 performance must be reported 
explicitly because these are the clinically dangerous stages.

**Quadratic Weighted Kappa:** Reported to connect with APTOS 2019 
Kaggle competition literature.

## Folder Structure Meaning

- configs/ — All experiment parameters in YAML. Change behavior 
  here, never inside Python files.
- dataset/raw/ — Original APTOS 2019 images, never modified.
- outputs/EXP03/ — Complete preprocessing experiment containing all
intermediate preprocessing stages, reports, and publication-quality
visualizations.
- dataset/metadata/ — CSV files for splits and labels.
- experiments/EXP01 through EXP04 — One folder per experiment phase.
- outputs/EXP01 through EXP04 — All generated plots, logs, metrics.
- src/ — All source code, organized by function.
- docs/ — This documentation.

## Compute Requirements

- Minimum: 8 GB RAM, CPU only
- Recommended: GPU with 8+ GB VRAM, or Google Colab T4
- Estimated CPU runtime: 48 to 72 hours for full pipeline
- Estimated GPU runtime: 6 to 10 hours for full pipeline