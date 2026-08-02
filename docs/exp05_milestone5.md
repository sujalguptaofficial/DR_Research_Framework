# EXP05 Milestone 5: Dual CNN Feature Extraction

## Overview

EXP05 loads the saved ResNet50 and DenseNet121 GAP feature extractors from
EXP04. It does not build or train CNNs.

## Architecture

Each normalized image produces a 2,048-dimensional ResNet50 vector and a
1,024-dimensional DenseNet121 vector. EXP05 concatenates them into 3,072
features and applies L2 normalization only after concatenation.

## Execution

```bash
python experiments/EXP05/run.py --validate-only
python experiments/EXP05/run.py
```

The validation command verifies configuration, source models, dataset contract,
and output location without loading weights or writing files.

## Outputs and validation

All generated data is below `outputs/EXP05`; EXP04 remains untouched. Reports
record shapes, numerical validity, model provenance, statistics, and SHA256
checksums. IDs, labels, and feature rows are emitted in validated manifest order.

## Dependencies and reproducibility

Use the project requirements in a TensorFlow-supported Python environment. The
shared runtime fixes Python, NumPy, and TensorFlow seeds and inference datasets
disable training shuffle and augmentation.

## Milestone 6 integration

Milestone 6 should consume `features/fused/*_features_l2.npy` with the matching
files under `labels` and `ids`.
