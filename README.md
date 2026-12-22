# Feature-Space SMOTEENN with LightGBM Meta-Learning for Diabetic Retinopathy Grading

This repository implements a five-class diabetic retinopathy (DR) severity grading pipeline evaluated under a duplicate-screened, fold-isolated protocol on the APTOS 2019 Blindness Detection dataset. It covers SHA-256 dataset integrity verification, five-stage retinal fundus preprocessing, two-phase `ResNet50` and `DenseNet121` fine-tuning, 3,072-dimensional L2-normalized feature fusion, training-only feature-space `SMOTEENN` resampling, cost-sensitive `LightGBM` meta-learning, two-view horizontal-flip Test-Time Augmentation (TTA), controlled factorial ablations, multi-seed Transformer comparative diagnostics, and non-parametric paired bootstrap statistical validation.

## Holdout test performance (clean test split, N = 339)

On the SHA-256 deduplicated holdout test split (`N = 339`, zero raw-train or raw-validation overlap), the final pipeline (`ResNet50 + DenseNet121 + Training-Only SMOTEENN + Cost-Sensitive LightGBM + Horizontal-Flip TTA`) attains:

- **Accuracy**: `83.48%` (`283 / 339`, 95% bootstrap CI `[79.06%, 87.02%]`)
- **Weighted F1**: `0.8363` (95% bootstrap CI `[0.7928, 0.8739]`)
- **Quadratic Weighted Kappa (QWK)**: `0.8701` (95% bootstrap CI `[0.8188, 0.9127]`)
- **Macro F1**: `0.6364` (95% bootstrap CI `[0.5500, 0.7127]`)
- **Balanced Accuracy**: `64.34%` (95% bootstrap CI `[55.83%, 72.51%]`)
- **Multiclass G-Mean**: `0.6115` (95% bootstrap CI `[0.4693, 0.7079]`)
- **Macro One-vs-Rest ROC-AUC**: `0.9249` (95% bootstrap CI `[0.8973, 0.9483]`)

Under strictly matched weighting and TTA inference conditions (`W = 1, TTA = 1`), adding feature-space `SMOTEENN` raises Macro F1 from `0.6038` to `0.6364` (`+3.26` percentage points), Balanced Accuracy from `59.19%` to `64.34%` (`+5.15` percentage points), and G-Mean from `0.5281` to `0.6115` (`+0.0835`), increasing Grade 3 (Severe NPDR) sensitivity from `33.3%` to `41.7%` and Grade 4 (Proliferative DR) sensitivity from `29.6%` to `44.4%` at a net cost of one correctly classified test image (`83.78%` vs `83.48%`). In end-to-end fold-isolated 3-fold cross-validation on the 2,804 clean training images, `SMOTEENN` raises G-Mean from `0.4821` to `0.5520` and lowers pooled out-of-fold accuracy from `80.35%` to `78.03%`.

## Sequential experiment stages (`EXP01` to `EXP12`)

| Stage | Configuration | Entry point | Purpose |
|---|---|---|---|
| `EXP01` | `configs/exp01_dataset_integrity.yaml` | `experiments/EXP01/run.py` | Raw APTOS 2019 verification and SHA-256 duplicate/label-conflict audit. |
| `EXP02` | `configs/exp02_dataset_intelligence.yaml` | `experiments/EXP02/run.py` | Class-imbalance profiling and image resolution statistics. |
| `EXP03` | `configs/exp03_preprocessing.yaml` | `experiments/EXP03/run.py` | Five-stage preprocessing: border crop, Ben Graham, CLAHE, 224x224 resize, ImageNet normalization. |
| `EXP04` | `configs/exp04_training.yaml` | `experiments/EXP04/run.py` | Two-phase `ResNet50` and `DenseNet121` fine-tuning and GAP feature extractor export. |
| `EXP05` | `configs/exp05_feature_extraction.yaml` | `experiments/EXP05/run.py` | Extraction and L2 normalization of 3,072-D concatenated dual-CNN embeddings. |
| `EXP06` | `configs/exp06_smoteenn.yaml` | `experiments/EXP06/run.py` | Training-only feature-space `SMOTEENN` resampling and distribution diagnostics. |
| `EXP07` | `configs/exp07_transformer.yaml` | `experiments/EXP07/run.py` | Tokenized 2-block Transformer meta-learner with post-SMOTEENN mini-batch shuffling control. |
| `EXP08` | `configs/exp08_lightgbm.yaml` | `experiments/EXP08/run.py` | Single-split `LightGBM` meta-learner baseline and split-gain feature importance. |
| `EXP09` | `configs/exp09_ensemble.yaml` | `experiments/EXP09/run.py` | Fold-local 3-fold stratified cross-validation and meta-learner ensemble comparison. |
| `EXP10` | `configs/exp10_evaluation.yaml` | `experiments/EXP10/run.py` | Holdout evaluation, reliability calibration (ECE, MCE, Brier), and summary figures. |
| `EXP11` | `configs/exp11_package.yaml` | `experiments/EXP11/run.py` | Read-only SHA-256 artifact inventory, validation report, and reproducibility archive. |
| `EXP12` | `configs/exp12_revision2_validation.yaml` | `experiments/EXP12/run.py` | Controlled 2x2x2 factorial ablation, exact SMOTEENN stage counts, hypersphere geometry, and paired bootstrap tests. |

## Sequential production scripts (`scripts/01_...` to `scripts/06_...`)

For direct verification and reproduction on extracted clean splits (`dataset/splits/`):

1. `python scripts/01_verify_clean_splits.py` - Audits raw PNG SHA-256 digests and verifies zero cross-split overlap across `dataset/splits/{train_ids.csv,validation_ids.csv,test_ids.csv}`.
2. `python scripts/02_train_final_model.py` - Applies training-only `SMOTEENN` (`2,804 -> 7,135 -> 6,678`) and trains the deterministic cost-sensitive `LightGBM` classifier.
3. `python scripts/03_run_final_inference.py` - Runs two-view horizontal-flip TTA on the 339-image clean test set and computes metrics with 1,000-iteration 95% bootstrap confidence intervals.
4. `python scripts/04_run_controlled_ablations.py` - Executes the `EXP12` 2x2x2 controlled factorial ablation and 10,000-iteration paired bootstrap hypothesis tests.
5. `python scripts/05_generate_publication_figures.py` - Renders 300 DPI confusion matrix, ROC, and precision-recall figures from persisted test probabilities.
6. `python scripts/06_collect_machine_info.py` - Records sanitized OS, CPU, Python, and package metadata under `docs/machine_info/`.

## Repository layout

- `configs/` - Sequential YAML configurations (`exp01` through `exp12`).
- `dataset/splits/` - Deduplicated `id_code,diagnosis,sha256` manifests (`2,804` train, `361` validation, `339` test) and `split_provenance.json`. Raw APTOS 2019 PNGs are placed locally under `dataset/raw/` (gitignored; see `docs/dataset.md`).
- `docs/` - Technical architecture, dataset provenance, experiment specifications, and sanitized runtime metadata.
- `experiments/` - Modular runners `EXP01` through `EXP12`.
- `scripts/` - Numbered end-to-end execution scripts `01` through `06`.
- `src/` - Reusable Python packages for integrity checks, preprocessing, CNN training, feature extraction, feature balancing, Transformer/LightGBM meta-learners, evaluation, and statistical testing.
- `tests/` - Automated `pytest` / `unittest` regression suite.

## Installation and testing

```bash
git clone https://github.com/sujalguptaofficial/DR_Research_Framework.git
cd DR_Research_Framework
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest tests/ -v
```

Supported Python versions: `3.10` to `3.13` (validated on Python `3.13.14`, TensorFlow `2.21.0` CPU, LightGBM `4.7.0`, scikit-learn `1.9.0`, imbalanced-learn `0.14.2`).

## Citation

If you use this software or the clean split manifests, please cite the software archive and the accompanying manuscript (metadata in `CITATION.cff`):

- Zenodo software archive DOI: https://doi.org/10.5281/zenodo.25560556

## License

Licensed under the Apache License, Version 2.0 (`Apache-2.0`). See `LICENSE` and `NOTICE` for terms and attribution requirements.

## Author

Sujal Gupta (ORCID: https://orcid.org/0009-0000-6128-7488)
