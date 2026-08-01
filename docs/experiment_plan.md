# Experiment Plan — Four Phases

## Phase Overview

This project runs four sequential experiment phases. Each phase 
produces outputs that feed into the next. Do not run a later phase 
before the earlier phase is complete and verified.

EXP01: Dataset Integrity and Verification
EXP02: Exploratory Data Analysis
EXP03: Preprocessing and Augmentation
EXP04: Model Training, SMOTEENN, and Evaluation

## EXP01 — Dataset Integrity

**Purpose:** Confirm the raw dataset is exactly what it claims 
to be before any processing begins.

**What it does:**
- Counts all images and checks against expected 3,662
- Verifies every CSV entry has a matching image file
- Checks for duplicate image IDs
- Validates all labels are in range 0 to 4
- Computes image sharpness scores (Laplacian variance)
- Logs MD5 checksums for reproducibility

**Pass criteria:** All 3,662 images present, no duplicates, 
no missing labels, all labels valid.

**Output files (in outputs/EXP01/):**
- integrity_report.json — Full verification log
- sharpness_distribution.png — Histogram of image quality
- class_distribution.png — Bar chart of class counts
- summary.txt — Human-readable summary

**Config file:** configs/exp01_dataset_integrity.yaml

## EXP02 — Exploratory Data Analysis

**Purpose:** Understand the dataset deeply before making any 
architectural or preprocessing decisions.

**What it does:**
- Plots class distribution with absolute counts and percentages
- Analyzes image resolution distribution (width, height)
- Identifies potentially blurry images (bottom 1% sharpness)
- Computes per-channel pixel statistics
- Displays sample images for all five classes
- Generates comprehensive EDA report

**Key finding to document:** Class 0 (49.3%) vs Class 3 (5.3%) 
represents a 9.4:1 imbalance ratio. This quantifies exactly 
why SMOTEENN is necessary.

**Output files (in outputs/EXP02/):**
- class_distribution.png
- resolution_histogram.png
- sample_images_per_class.png
- channel_statistics.json
- low_quality_images.csv
- eda_report.pdf

**Config file:** configs/exp02_dataset_intelligence.yaml

## EXP03 — Preprocessing

**Purpose:** Standardize all images to maximize diagnostic signal 
for the CNNs.

**Pipeline (applied in this exact order):**

Step 1 — Circular crop and black border removal
Retinal images have large black regions outside the circular 
fundus boundary. These carry no diagnostic information. Detect 
and crop to the bounding square of the retinal circle.

Step 2 — Ben Graham preprocessing
Illumination normalization technique. Subtract a Gaussian-blurred 
version of the image from itself, then add neutral grey. This 
removes low-frequency illumination variation between cameras and 
sessions, revealing the high-frequency pathological features 
(microaneurysms, hemorrhages, exudates).

Step 3 — CLAHE (Contrast Limited Adaptive Histogram Equalization)
Applied in LAB color space on the L channel only. Enhances 
local contrast adaptively. Improves visibility of subtle lesions 
in Grade 1 and Grade 2 images. Clip limit: 2.0.

Step 4 — Resize to 224 × 224
Using Lanczos resampling for quality downscaling.

Step 5 — ImageNet normalization
Mean: [0.485, 0.456, 0.406] per channel
Std: [0.229, 0.224, 0.225] per channel
This is mandatory because ResNet50 and DenseNet121 use 
ImageNet pretrained weights.

**What is NOT used and why:**
- Grayscale conversion: color information is clinically 
  meaningful (hemorrhages red, exudates yellow)
- Denoising filters: risk removing fine microaneurysm detail
- Color normalization (Reinhard/Macenko): designed for 
  histopathology staining, not fundus photography

**Output:**

- All preprocessing outputs are saved in outputs/EXP03/.

- Each preprocessing stage is preserved independently for
reproducibility, visualization, quality control, and publication
purposes.

**Output files (outputs/EXP03/)**

train/
    border_crop/
    ben_graham/
    clahe/
    resize/
    normalize/

val/
    border_crop/
    ben_graham/
    clahe/
    resize/
    normalize/

test/
    border_crop/
    ben_graham/
    clahe/
    resize/
    normalize/

report/
    preprocessing_report.txt
    image_statistics.csv
    preprocessing_summary.csv
    class_distribution.csv

visualization/
    preprocessing_pipeline.png
    preprocessing_grid.png
    grade0_comparison.png
    grade1_comparison.png
    grade2_comparison.png
    grade3_comparison.png
    grade4_comparison.png
    class_distribution.png
    image_resolution_distribution.png

**Config file:** configs/exp03_preprocessing.yaml

## EXP04 — Model Training and Evaluation

**Purpose:** Run the complete stacked ensemble pipeline and 
produce final results.

**Sub-phases in order:**

### Sub-phase 4.1: Fixed Train/Test Split

Split: 3,662 → 3,296 training, 366 test
Method: Stratified on class label
Random seed: set in config, fixed

Log and save the split indices. Verify class proportions 
are preserved in both partitions.

### Sub-phase 4.2: Optuna Hyperparameter Optimization

Run on Fold 1 only (to avoid tripling compute).
Minimum 50 trials. Target metric: Weighted F1 on validation.

Search spaces:
- CNN learning rate: 1e-5 to 1e-3 (log uniform)
- Dense head units: 128, 256, or 512
- Dropout rate: 0.1 to 0.5
- Transformer d_model: 256, 512, or 768
- Transformer num_heads: 4 or 8
- Transformer num_layers: 2 to 8
- Transformer ffn_dim: 512, 1024, or 2048
- LightGBM n_estimators: 100 to 1000
- LightGBM max_depth: 4 to 16
- LightGBM learning_rate: 0.01 to 0.3

Save: optuna_study.json with all trials and best parameters.

### Sub-phase 4.3: 3-Fold Cross-Validation

For each fold (repeat 3 times):

Step A: Split training set into ~2,197 training-fold 
        and ~1,099 validation-fold images.

Step B: Train ResNet50 on training-fold images
        - 30 epochs, no early stopping
        - Two-phase: frozen head warmup (epochs 1-5), 
          then unfreeze last 10 layers (epochs 6-30)
        - Save training loss and accuracy per epoch

Step C: Train DenseNet121 on training-fold images
        - Same procedure as ResNet50

Step D: Extract 3,072-dim GAP features from both models 
        for training-fold images only.
        Apply L2 normalization.

Step E: Apply SMOTEENN to training-fold features.
        Log class distribution before and after.
        Never apply to validation-fold features.

Step F: Train Transformer meta-learner on balanced features.

Step G: Train LightGBM meta-learner on balanced features.

Step H: Extract features from validation-fold images (no SMOTEENN).
        Get Transformer predictions and LightGBM predictions.
        Average the two probability vectors.
        Store as out-of-fold (OOF) predictions.

After all 3 folds: 3,296 OOF prediction records covering 
the complete training set.

### Sub-phase 4.4: Final Model Training

Retrain ResNet50 on all 3,296 training images. 30 epochs.
Retrain DenseNet121 on all 3,296 training images. 30 epochs.
Extract 3,072-dim features for all 3,296 training images.
Apply SMOTEENN to produce balanced training features.
Train final Transformer on balanced features.
Train final LightGBM on balanced features.

### Sub-phase 4.5: Test Set Evaluation (One Time Only)

Extract 3,072-dim features from test images (366 images).
No SMOTEENN. No augmentation (except TTA at inference).

TTA (Test Time Augmentation):
- Apply 5 augmented versions of each test image
- Average the 5 feature vectors
- Pass averaged features to meta-learners

Final prediction: average of Transformer and LightGBM 
probability vectors, argmax gives predicted class.

## Metrics to Compute and Report

Per-class metrics (for all 5 classes):
- Precision, Recall, F1-score, Support

Overall metrics:
- Weighted F1-score (PRIMARY)
- G-Mean (PRIMARY): (R0 × R1 × R2 × R3 × R4)^(1/5)
- Macro F1
- Balanced Accuracy
- Quadratic Weighted Kappa

Statistical validation:
- Bootstrap 95% confidence intervals (1,000 resamples)
- Per-fold weighted F1 mean and standard deviation

Visualizations:
- 5×5 confusion matrix heatmap
- Per-class precision-recall-F1 bar chart
- Training loss and accuracy curves per model per fold
- t-SNE of test features colored by true class
- t-SNE before and after SMOTEENN
- Grad-CAM for two representative images per class

## Output Files (outputs/EXP04/)

- metrics_per_class.json
- metrics_overall.json
- bootstrap_confidence_intervals.json
- confusion_matrix.png
- confusion_matrix_normalized.png
- per_class_bar_chart.png
- training_curves_fold1.png through fold3.png
- training_curves_final.png
- tsne_test_features.png
- tsne_before_after_smoteenn.png
- gradcam_samples.png
- optuna_study.json
- smoteenn_log.json (per-fold class distributions)
- experiment_log.json (complete run log with timestamps)