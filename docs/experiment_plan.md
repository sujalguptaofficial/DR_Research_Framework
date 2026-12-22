# Sequential Experiment Plan (`EXP01` to `EXP12`)

Each stage reads configuration from `configs/exp##_*.yaml` and writes isolated outputs under `outputs/EXP##/`.

## `EXP01` - Dataset integrity and SHA-256 deduplication
- **Config**: `configs/exp01_dataset_integrity.yaml`
- **Runner**: `python experiments/EXP01/run.py` (or `python scripts/01_verify_clean_splits.py`)
- **Action**: Verifies raw APTOS 2019 files, computes byte-level and RGB pixel-level SHA-256 digests, logs duplicate and conflicting-label groups (`158` purged records), and verifies `0` cross-split SHA-256 overlaps across `dataset/splits/`.

## `EXP02` - Dataset intelligence and imbalance profiling
- **Config**: `configs/exp02_dataset_intelligence.yaml`
- **Runner**: `python experiments/EXP02/run.py`
- **Action**: Computes five-grade frequency distributions (`9.35 : 1` raw majority-to-minority imbalance), native image resolution ranges, and representative per-grade fundus panels.

## `EXP03` - Five-stage retinal image preprocessing
- **Config**: `configs/exp03_preprocessing.yaml`
- **Runner**: `python experiments/EXP03/run.py`
- **Action**: Executes circular border cropping, Ben Graham illumination normalization, LAB L-channel CLAHE (`clip_limit=2.0`, `8x8` grid), resizing to `224 x 224`, and ImageNet normalization (`float32` `.npy` tensors).

## `EXP04` - Two-phase CNN fine-tuning
- **Config**: `configs/exp04_training.yaml`
- **Runner**: `python experiments/EXP04/run.py --architecture resnet50` and `--architecture densenet121`
- **Action**: Trains ImageNet-pretrained `ResNet50` and `DenseNet121` classifiers using a 5-epoch frozen-backbone warm-up (`lr = 1e-3`) followed by a 25-epoch fine-tuning phase (`lr = 1e-4`, trailing 10 layers unfrozen, `BatchNormalization` frozen) and exports headless GAP `feature_extractor.keras` models.

## `EXP05` - Dual-CNN feature extraction and L2 normalization
- **Config**: `configs/exp05_feature_extraction.yaml`
- **Runner**: `python experiments/EXP05/run.py`
- **Action**: Streams deterministic GAP embeddings from `ResNet50` (`2,048`-D) and `DenseNet121` (`1,024`-D), concatenates them into `3,072`-D vectors, and applies row-wise L2 normalization.

## `EXP06` - Training-only feature-space `SMOTEENN`
- **Config**: `configs/exp06_smoteenn.yaml`
- **Runner**: `python experiments/EXP06/run.py`
- **Action**: Applies `SMOTE` (`k = 5`, `not majority`) followed by `EditedNearestNeighbours` (`k = 3`, `kind_sel="all"`) exclusively to training embeddings, logging exact pre-SMOTE, post-SMOTE, and post-ENN class counts.

## `EXP07` - Tokenized Transformer meta-learner
- **Config**: `configs/exp07_transformer.yaml`
- **Runner**: `python experiments/EXP07/run.py`
- **Action**: Trains the 2-block, 4-head tokenized Transformer encoder (`24` tokens of `128`-D) with post-SMOTEENN mini-batch shuffling enabled by default (`--no-shuffle` reproduces the unshuffled class-ordered batch collapse).

## `EXP08` - `LightGBM` meta-learner baseline
- **Config**: `configs/exp08_lightgbm.yaml`
- **Runner**: `python experiments/EXP08/run.py`
- **Action**: Fits a 5-class gradient-boosted decision tree classifier (`300` trees, `num_leaves=31`, `learning_rate=0.03`) on balanced 3,072-D embeddings and exports feature-importance rankings.

## `EXP09` - Cross-validated meta-learner and ensemble evaluation
- **Config**: `configs/exp09_ensemble.yaml`
- **Runner**: `python experiments/EXP09/run.py`
- **Action**: Runs 3-fold stratified cross-validation with fold-local `SMOTEENN` to compare `LightGBM`, `Transformer`, and probability-averaged ensembles.

## `EXP10` - Holdout evaluation and calibration diagnostics
- **Config**: `configs/exp10_evaluation.yaml`
- **Runner**: `python experiments/EXP10/run.py`
- **Action**: Computes holdout classification metrics, one-vs-rest ROC and precision-recall curves, Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Brier score, and non-parametric bootstrap confidence intervals.

## `EXP11` - Read-only artifact inventory and archival packaging
- **Config**: `configs/exp11_package.yaml`
- **Runner**: `python experiments/EXP11/run.py`
- **Action**: Verifies artifact presence, records SHA-256 checksums in `artifact_inventory.csv`, generates `final_report.pdf`, and bundles configurations and reports into a ZIP archive.

## `EXP12` - Controlled factorial ablation and paired bootstrap validation
- **Config**: `configs/exp12_revision2_validation.yaml`
- **Runner**: `python experiments/EXP12/run.py` (or `python scripts/04_run_controlled_ablations.py`)
- **Action**: Executes the controlled `2 x 2 x 2` factorial ablation (`SMOTEENN x Cost-Sensitive Weighting x Horizontal-Flip TTA`) on the clean 339-image holdout test set, records exact full-train and fold-level `SMOTEENN` counts, measures off-hypersphere L2-norm shrinkage, and computes 1,000-iteration 95% bootstrap CIs plus 10,000-iteration paired bootstrap hypothesis tests.
