# Pipeline Architecture — Complete Technical Specification

## Overview Diagra
APTOS 2019 Dataset (3,662 images)
           │
           ▼
    [Stratified 90/10 Split]
           │
    ┌──────┴──────┐
    │             │
Training Set   Test Set
(3,296 images) (366 images)
                    │
                    └── LOCKED. Never touched until final evaluation.
           │
           ▼
[3-Fold Stratified Cross-Validation]
           │
      For each fold (3 total)
           │
    ├──────────────────────────────────────────────────────────┐
    │                                                          │
    ▼                                                          ▼
Training Fold (~2,197 images)                      Validation Fold (~1,099 images)
    │                                                          │
    ▼                                                          │
[Ben Graham + CLAHE Preprocessing]                             │
    │                                                          │
    ▼                                                          │
[Albumentations Augmentation]                                  │
    │                                                          │
    ▼                                                          │
┌───────────────────────┐                           No SMOTEENN
│                       │                                  │
▼                       ▼                                  ▼
ResNet50           DenseNet121                 Feature Extraction
30 epochs          30 epochs                          │
No EarlyStopping   No EarlyStopping                   ▼
│                       │                    Meta-Learner Prediction
▼                       ▼                             │
2048-D GAP         1024-D GAP                         ▼
│                       │                 Store OOF Predictions
└───────────┬───────────┘                             │
            ▼                                         │
     Concatenate Features                             │
       (3,072-D Vector)                               │
            │                                         │
            ▼                                         │
       L2 Normalization                               │
            │                                         │
            ▼                                         │
 SMOTEENN (Training Features Only)                    │
 Balanced Feature Space (~6,320 samples)              │
            │                                         │
      ┌─────┴─────┐                                   │
      │           │                                   │
      ▼           ▼                                   │
 Transformer   LightGBM                               │
 Meta-Learner Meta-Learner                            │
      │           │                                   │
      └─────┬─────┘                                   │
            ▼                                         │
 Average Class Probabilities                          │
            │                                         │
            └─────────────────────────────────────────┘
                          │
                          ▼
          Stack All OOF Predictions
              (3,296 OOF Records)
                          │
                          ▼
 Retrain Final CNNs on All 3,296 Training Images
                          │
                          ▼
      Extract 3,072-D Feature Vectors
                          │
                          ▼
     Apply SMOTEENN to Development Features
                          │
                          ▼
 Train Final Transformer + Final LightGBM
                          │
                          ▼
 Average Class Probabilities
                          │
                          ▼
 Final Evaluation on Locked Test Set
         (366 Images — One Time Only)

## Component 1: Base CNN Feature Extractors

The final base CNN architectures are selected after systematic benchmarking
under a fixed evaluation protocol. The configurations described below
correspond to the architectures retained for the final framework.

### ResNet50

- Pretrained weights: ImageNet
- Original classification head removed
- Added classification head:
  - GlobalAveragePooling2D
  - Dense(256, ReLU)
  - Dense(5, Softmax)
- Fine-tuning: Last 10 backbone layers unfrozen
- Feature representation: 2,048-dimensional Global Average Pooling (GAP) vector
- Optimizer: Adam
- Loss: Categorical Cross-Entropy
- Input size: 224 × 224 × 3
- Training schedule: Fixed 30 epochs (no early stopping)

### DenseNet121

- Pretrained weights: ImageNet
- Original classification head removed
- Added classification head:
  - GlobalAveragePooling2D
  - Dense(256, ReLU)
  - Dense(5, Softmax)
- Fine-tuning: Last 10 backbone layers unfrozen
- Feature representation: 1,024-dimensional Global Average Pooling (GAP) vector
- Optimizer: Adam
- Loss: Categorical Cross-Entropy
- Input size: 224 × 224 × 3
- Training schedule: Fixed 30 epochs (no early stopping)

## Component 2: Feature Extraction

After CNN training, the temporary classification heads are discarded.
Feature extraction is performed using the output of each backbone's
Global Average Pooling (GAP) layer.

## Preprocessing Outputs

Before CNN feature extraction, every image undergoes the complete
preprocessing pipeline. Rather than retaining only the final processed
images, the framework preserves every intermediate preprocessing stage
to support quality assurance, reproducibility, debugging, and
publication-quality visualization.

All preprocessing outputs are organized as follows:

outputs/
└── EXP03/
    ├── train/
    │   ├── border_crop/
    │   ├── ben_graham/
    │   ├── clahe/
    │   ├── resize/
    │   └── normalize/
    │
    ├── val/
    │   ├── border_crop/
    │   ├── ben_graham/
    │   ├── clahe/
    │   ├── resize/
    │   └── normalize/
    │
    ├── test/
    │   ├── border_crop/
    │   ├── ben_graham/
    │   ├── clahe/
    │   ├── resize/
    │   └── normalize/
    │
    ├── report/
    │   ├── preprocessing_report.txt
    │   ├── image_statistics.csv
    │   ├── preprocessing_summary.csv
    │   └── class_distribution.csv
    │
    └── visualization/
        ├── preprocessing_pipeline.png
        ├── preprocessing_grid.png
        ├── grade0_comparison.png
        ├── grade1_comparison.png
        ├── grade2_comparison.png
        ├── grade3_comparison.png
        ├── grade4_comparison.png
        ├── class_distribution.png
        └── image_resolution_distribution.png

This design preserves every preprocessing stage, allowing complete
experiment reproducibility, visual verification of each preprocessing
operation, quality assurance, debugging, and generation of
publication-ready figures.

Feature dimensions:

- ResNet50 GAP features: **2,048**
- DenseNet121 GAP features: **1,024**

The two feature vectors are concatenated to form a unified
**3,072-dimensional feature representation**.

Each concatenated feature vector is then L2-normalized before any
downstream learning step. This normalization ensures that both CNNs
contribute proportionally to the final representation.

## Component 3: Feature-Space SMOTEENN

SMOTEENN is applied **only** to the 3,072-dimensional feature vectors
from the **training partition of each cross-validation fold**.

It is **never applied** to:

- Validation features
- Test features
- Raw retinal images

### Scientific Rationale

Applying oversampling directly to retinal images would generate synthetic
pixel-level images that may not preserve clinically meaningful retinal
structures.

Instead, each retinal image is first transformed into a high-level semantic
representation by the CNN feature extractors. SMOTEENN is then applied in
this learned feature space, where interpolation occurs between meaningful
feature representations rather than image pixels.

This approach addresses class imbalance while preserving the integrity of
the original validation and test datasets and maintaining a leakage-free
evaluation protocol.

### SMOTEENN Configuration

- SMOTE neighbors:
  `min(5, minority_class_count − 1)`
- Edited Nearest Neighbors (ENN): 3 neighbors
- Random seed: Fixed and recorded from the experiment configuration

For every experiment, the framework records:

- Class distribution before SMOTEENN
- Class distribution after SMOTEENN
- Number of synthetic samples generated
- Number of samples removed by ENN
- Random seed used

## Component 4: Transformer Meta-Learner

The Transformer receives one **3,072-dimensional feature vector**
per retinal image.

### Default Architecture

- Linear projection layer
- Transformer encoder
- Multi-head self-attention
- Feed-forward network
- Residual connections
- Layer normalization
- Classification head
- Softmax output

The Transformer learns high-level interactions among the fused CNN
features that may not be captured by conventional machine learning
models.

The architectural hyperparameters—including the projection dimension,
number of encoder layers, attention heads, feed-forward width, dropout,
batch size, and learning rate—are configurable and may be optimized
during the hyperparameter optimization stage using Optuna.

Output:

- Five-class probability vector

## Component 5: LightGBM Meta-Learner

LightGBM receives the same **3,072-dimensional feature vector**
used by the Transformer.

It provides a complementary tree-based decision model capable of
capturing complex non-linear feature interactions.

The final LightGBM hyperparameters are determined through Optuna-based
hyperparameter optimization.

The values reported in the manuscript correspond to the best-performing
configuration identified during the optimization process.

Output:

- Five-class probability vector

## Component 6: Probability-Level Ensemble Fusion

The final prediction is obtained by averaging the class-probability
vectors generated independently by:

- Transformer
- LightGBM

The final predicted class is obtained using the maximum averaged
probability (argmax).

This probability-level fusion reduces prediction variance and improves
overall robustness by combining two complementary decision-making
strategies.

## Two-Phase CNN Training Strategy

### Phase A — Warm-up

Epochs: **1–5**

- Backbone frozen
- Train only the newly added classifier head
- Learning rate: 1 × 10⁻³

Purpose:

Adapt the new classifier head without disturbing pretrained ImageNet
representations.

### Phase B — Fine-Tuning

Epochs: **6–30**

- Unfreeze the last 10 backbone layers
- Continue training both the classifier head and the unfrozen backbone
- Learning rate: 1 × 10⁻⁴

Purpose:

Adapt high-level visual representations to retinal lesion patterns while
preserving the general visual knowledge learned during ImageNet
pretraining.

## Scientific Rationale of the Complete Framework

The proposed framework integrates complementary deep feature extraction,
feature-space imbalance correction, and hybrid meta-learning into a single
reproducible pipeline.

The workflow consists of:

1. Two complementary CNNs learn diverse retinal feature representations.
2. GAP features are concatenated into a unified 3,072-dimensional feature vector.
3. Feature-space SMOTEENN balances the minority classes without generating synthetic retinal images.
4. Transformer learns global feature interactions.
5. LightGBM learns complementary non-linear decision boundaries.
6. Probability-level fusion combines both meta-learners to improve robustness and generalization.

Each component is evaluated under a fixed experimental protocol, allowing
its contribution to be measured independently through controlled
experiments and ablation studies.

## Learning Hierarchy

### Level 1 — Base CNNs

ResNet50 and DenseNet121 learn complementary retinal representations.

- ResNet50 emphasizes discriminative lesion characteristics through
  residual learning.
- DenseNet121 promotes feature reuse and captures fine-grained retinal
  texture information.

### Level 2 — Feature-Space SMOTEENN

Balances the learned feature representation while preserving the original
retinal images and maintaining a leakage-free evaluation protocol.

### Level 3 — Transformer

Learns high-level interactions among the fused CNN features using
self-attention.

### Level 4 — LightGBM

Learns complementary non-linear decision boundaries directly from the
balanced feature representation.

### Level 5 — Probability Fusion

Combines the strengths of Transformer and LightGBM by averaging their
probability predictions, reducing prediction variance and improving
overall robustness.