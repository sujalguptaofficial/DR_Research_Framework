# SMOTEENN-Powered Stacked Ensemble for Diabetic Retinopathy Grading

A publication-quality diabetic retinopathy grading pipeline using the 
APTOS 2019 Blindness Detection dataset.

## The Core Contribution

This project applies SMOTEENN hybrid resampling to CNN-extracted 
feature vectors for five-class DR grading. SMOTEENN corrects severe 
class imbalance (9.4:1 ratio between No DR and Severe DR) at the 
feature level, inside each cross-validation fold, with no data leakage.

This work investigates the application of feature-space
SMOTEENN within a stacked ensemble framework for diabetic
retinopathy grading.

## Architecture Summary

ResNet50 (2,048-dim) + DenseNet121 (1,024-dim)
→ 3,072-dim concatenated GAP features
→ L2 normalization
→ SMOTEENN balancing (training fold only)
→ Transformer meta-learner + LightGBM meta-learner (parallel)
→ Averaged probability output
→ Five-class DR grade prediction

## Reported Results

| Metric | Value |
|--------|-------|
| Weighted F1-score | reported after experiment |
| G-Mean | reported after experiment |
| Test Set Size | 366 images |

## Quick Start

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

For EXP04, create the environment with Python 3.10, 3.11, 3.12, or 3.13.
TensorFlow does not currently publish a Python 3.14 wheel.

### Step 2: Download dataset

Follow instructions in docs/dataset.md

### Step 3: Run experiments in order

```bash
python experiments/EXP01/run.py   # Dataset verification
python experiments/EXP02/run.py   # EDA
python experiments/EXP03/run.py   # Preprocessing
python experiments/EXP04/run.py   # Training and evaluation
```

EXP04 Milestone 2 validates all CSV-to-NPY
mappings, validates array integrity, applies training-only augmentation, and
constructs the TensorFlow datasets for the later CNN-training milestone.
See `docs/exp04_milestone2.md` for beginner-friendly setup and verification.

EXP04 Milestone 3 trains the ResNet50 baseline in two phases. EXP04 Milestone 4
uses the identical validated data and trainer workflow for DenseNet121, writing
the best DenseNet121 checkpoint and its 1,024-dimensional GAP feature
extractor. See `docs/exp04_milestone4.md` before starting the full run.

EXP05 loads the two saved CNN feature extractors without retraining and creates
aligned 3,072-dimensional fused feature matrices for the next meta-learning
milestone. See `docs/exp05_milestone5.md`.

EXP06 balances only the EXP05 training feature matrix with deterministic
SMOTEENN; validation and test features remain canonical EXP05 artifacts. See
`docs/exp06_milestone6.md`.

### Step 4: Find results

All outputs saved to outputs/ folder organized by experiment.

## Reproducibility

All random seeds fixed in configs/. Results identical on every run 
with the same seed. Full experiment log saved to outputs/.

## Citation

[To be added after publication]

## License

MIT License — see LICENSE file.
