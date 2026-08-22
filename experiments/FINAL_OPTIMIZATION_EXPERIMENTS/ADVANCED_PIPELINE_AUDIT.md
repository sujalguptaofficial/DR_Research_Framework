# Advanced Pipeline Audit Report

**Date:** 2026-08-18  
**Baseline:** ResNet50 + DenseNet121 + SMOTEENN + LightGBM + TTA  
**Baseline Performance:** Accuracy 82.89%, Macro F1 0.6301, QWK 0.8658

---

## 1. Dataset Limitations

| Split | n | Grade 0 | Grade 1 | Grade 2 | Grade 3 | Grade 4 |
|---|---|---|---|---|---|---|
| Train | 2804 | 1427 (50.9%) | 271 (9.7%) | 745 (26.6%) | 145 (5.2%) | 216 (7.7%) |
| Validation | 361 | 172 (47.6%) | 39 (10.8%) | 102 (28.3%) | 20 (5.5%) | 28 (7.8%) |
| Test | 339 | 197 (58.1%) | 28 (8.3%) | 75 (22.1%) | 12 (3.5%) | 27 (8.0%) |

> [!WARNING]
> The test set contains only **12 Grade 3** and **27 Grade 4** samples. Any single additional correct/incorrect prediction changes recall by ~8% (Grade 3) or ~4% (Grade 4). Metrics on these classes have extremely high variance.

**Imbalance ratio (minority/majority):** 0.1016 — Grade 3 is 10× rarer than Grade 0.

---

## 2. Feature Space — Critical Findings

**Dimension:** 3072 (ResNet50: 2048, DenseNet121: 1024), L2-normalized.

> [!CAUTION]
> **86.7% of feature dimensions (2664/3072) have variance < 1e-4.** 955 dimensions have near-zero variance (< 1e-6).  
> This means SMOTEENN is performing geometric interpolation across a mostly-dead feature space. The synthetic samples are dominated by noise dimensions, which likely degrades minority-class decision boundaries.

**Inter-class centroid distances (L2):**
- Grade 1 ↔ Grade 2: **0.1497** (extremely close)
- Grade 2 ↔ Grade 3: **0.1863**
- Grade 3 ↔ Grade 4: **0.1628**
- Grade 0 ↔ Grade 1: **0.3270** (well-separated)

Adjacent DR grades are barely separable in feature space. This is the fundamental bottleneck.

---

## 3. LightGBM — Critical Findings

> [!IMPORTANT]
> **LightGBM is running with completely default hyperparameters.** No optimization has ever been performed.
> - `n_estimators: 300`, `learning_rate: 0.03`, `num_leaves: 31`
> - `subsample: 1.0`, `colsample_bytree: 1.0` (no regularization)
> - `reg_alpha: 0.0`, `reg_lambda: 0.0` (no L1/L2 penalty)
> - No class weights, no cost-sensitive objective

210 features have zero importance. The model uses 2862 active features, but without regularization, it may be fitting noise dimensions.

---

## 4. Error Analysis — Key Patterns

### Per-Class Failure Modes
| Grade | Test n | Recall | Primary Confusion | Confidence (Correct) | Confidence (Incorrect) |
|---|---|---|---|---|---|
| 0 (No DR) | 197 | 97.5% | → Grade 2 (1.5%) | 0.995 | 0.719 |
| 1 (Mild) | 28 | 64.3% | → Grade 2 (28.6%) | 0.895 | 0.790 |
| 2 (Moderate) | 75 | 72.0% | → Grade 1 (14.7%) | 0.871 | 0.846 |
| 3 (Severe) | 12 | 41.7% | → Grade 2 (41.7%) | 0.839 | 0.830 |
| 4 (Proliferative) | 27 | 44.4% | → Grade 3 (22.2%) | 0.778 | **0.880** |

> [!CAUTION]
> **Grade 4 misclassifications are made with HIGHER confidence (0.880) than correct predictions (0.778).** The model is systematically confident in its errors for the most clinically dangerous class.

### Ordinal Error Distribution
- Adjacent errors (±1 grade): **11.8%** of all predictions
- Far errors (>±1 grade): **5.3%** of all predictions
- The model does not respect ordinal structure — 5.3% of predictions are off by 2+ grades.

### Calibration
The model is severely miscalibrated. Grade 0 predicted probability averages 0.974 but true frequency is 0.581.

---

## 5. Identified Improvement Directions

### Direction 1: Feature Dimensionality Reduction (HIGH IMPACT)
- **Problem:** 86.7% of features have near-zero variance. SMOTEENN interpolates across dead dimensions, creating noise-dominated synthetic samples.
- **Approach:** Apply variance-based filtering or PCA to retain only informative dimensions before SMOTEENN.
- **Expected impact:** Cleaner synthetic feature space → better minority class boundaries.
- **Risk:** Low — removing near-zero variance dimensions cannot harm discriminative power.

### Direction 2: LightGBM Hyperparameter Optimization (HIGH IMPACT)
- **Problem:** The model uses completely default parameters with zero regularization on 3072 features.
- **Approach:** Optuna-based Bayesian optimization using OOF cross-validation on the training set.
- **Expected impact:** Substantial — moving from defaults to optimized parameters typically yields 2-5% improvement.
- **Risk:** Low — proper CV prevents overfitting. Must NOT use test set.

### Direction 3: Cost-Sensitive Ordinal Learning (MEDIUM IMPACT)
- **Problem:** 5.3% of predictions are off by 2+ grades. No ordinal penalty is applied. Grade 4 confident errors are clinically dangerous.
- **Approach:** Custom LightGBM objective with ordinal distance penalty, or class weights emphasizing minority classes.
- **Expected impact:** Better Macro F1 and QWK through reduced far-off errors.
- **Risk:** Medium — must validate that Grade 0 accuracy doesn't collapse.

### Direction 4: SMOTEENN Parameter Optimization (MEDIUM IMPACT)
- **Problem:** SMOTEENN uses default k_neighbors (adapted, likely small) and ENN with n_neighbors=3. No investigation of whether these parameters are optimal for the 3072-d feature space.
- **Approach:** Grid search over k_neighbors and ENN settings within CV folds.
- **Expected impact:** Moderate — better synthetic sample generation for minority classes.
- **Risk:** Low — contained within training pipeline.

### Direction 5: Probability Calibration (LOW-MEDIUM IMPACT)
- **Problem:** Severely miscalibrated probabilities. Grade 4 errors are overconfident.
- **Approach:** Platt scaling or isotonic regression trained on validation set.
- **Expected impact:** Better probability estimates → improved TTA averaging and potential threshold optimization.
- **Risk:** Very low — post-hoc calibration is well-established.

---

## 6. Experiment Priority

| Priority | Experiment | Expected QWK Gain | Expected Macro F1 Gain |
|---|---|---|---|
| 1 | Feature Reduction + SMOTEENN | +0.01–0.03 | +0.02–0.05 |
| 2 | LightGBM Optimization | +0.01–0.03 | +0.02–0.04 |
| 3 | Cost-Sensitive Ordinal Learning | +0.01–0.02 | +0.02–0.05 |
| 4 | SMOTEENN Parameter Tuning | +0.005–0.015 | +0.01–0.03 |
| 5 | Calibration + Combined Pipeline | +0.005–0.01 | +0.01–0.02 |
