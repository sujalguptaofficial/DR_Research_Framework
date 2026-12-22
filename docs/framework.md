# DR Research Framework: Methodological Reference

## 1. Problem statement

In the APTOS 2019 Blindness Detection dataset (`3,662` raw fundus photographs; `3,504` deduplicated non-conflicting records), Grade 0 (No DR) outnumbers Grade 3 (Severe NPDR) by nearly `10 : 1` (`1,427` vs `145` in the clean training split; `197` vs `12` in the clean test split). Classifiers optimized solely for unweighted empirical risk favor majority grades (Grades 0 and 2) while under-detecting Severe NPDR (Grade 3) and Proliferative DR (Grade 4).

## 2. Core methodological principles

1. **Duplicate-screened split isolation**: SHA-256 hashing of raw file bytes and decoded RGB pixel arrays purges all `47` cross-split duplicate pairs and all conflicting-label duplicate groups (`158` instances removed) before downstream evaluation (`dataset/splits/`).
2. **Feature-space resampling strictly within training partitions**: `SMOTEENN` operates on 3,072-D L2-normalized dual-CNN GAP embeddings (`ResNet50` 2,048-D + `DenseNet121` 1,024-D) strictly inside the training split (or strictly inside each cross-validation training fold). Validation and test embeddings are never resampled.
3. **Controlled separation of imbalance and inference mechanisms**: Because `EditedNearestNeighbours` (`k = 3`, `kind_sel="all"`) prunes noisy boundary vectors unevenly across grades (`6,678` retained vectors: `{0: 1427, 1: 1408, 2: 1037, 3: 1399, 4: 1407}`), inverse-frequency sample weights (`sample_weight`) and two-view horizontal-flip Test-Time Augmentation (TTA) are evaluated orthogonally in a `2 x 2 x 2` factorial design (`EXP12`).
4. **Tree-based vs attention-based meta-learning**: Axis-aligned tree ensembles (`LightGBM`) are invariant to row ordering and tolerate chordal Euclidean interpolation inside the unit hypersphere, whereas mini-batch gradient optimization of a tokenized Transformer collapses if `SMOTEENN`'s class-sorted output is not shuffled and loses accuracy under synthetic feature interpolation even after shuffling is restored.

## 3. Evaluation metrics

- **Overall discrimination and ordinal agreement**: Accuracy, Weighted F1, Macro F1, Quadratic Weighted Kappa (QWK), Macro One-vs-Rest ROC-AUC, and Weighted ROC-AUC.
- **Imbalance-sensitive sensitivity metrics**: Balanced Accuracy (macro recall) and Multiclass Geometric Mean (`G-Mean = (R_0 * R_1 * R_2 * R_3 * R_4)^(1/5)`), alongside per-class Precision, Recall (Sensitivity), Specificity, and F1 for all five ICDR grades.
- **Calibration and uncertainty**: 10-bin Expected Calibration Error (ECE), multiclass Brier score, 1,000-iteration percentile bootstrap 95% confidence intervals, fold-level mean +/- standard deviation, and 10,000-iteration paired bootstrap differences (`delta`, 95% CI, two-sided `p`-value).

## 4. Hardware and runtime profile

All reference experiments in this repository were executed deterministically on an Apple M5 10-core CPU (`16 GB` unified memory, macOS, Python `3.13.14`, TensorFlow `2.21.0` CPU backend, LightGBM `4.7.0`). On the 339-image clean test set, end-to-end two-view TTA inference from raw PNGs takes `70.13 s` (`206.9 ms` per image): `142.0 ms/image` for five-stage OpenCV preprocessing, `64.8 ms/image` across the two dual-CNN forward passes, and `0.032 ms/image` (`10.9 ms` total across all 339 images) for two-view `LightGBM` probability prediction and averaging.
