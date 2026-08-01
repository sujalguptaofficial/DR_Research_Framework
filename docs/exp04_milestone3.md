# EXP04 Milestone 3 — ResNet50 Baseline

## Goal

Milestone 3 trains the first reproducible CNN baseline for diabetic retinopathy
grading. It uses the exact TensorFlow datasets already built in Milestone 2:
no CSV is read twice, no raw image is reopened, and no validation or test image
is augmented during training.

```text
Validated EXP03 normalized arrays
        ↓
Milestone 2 tf.data.Dataset
        ↓
Frozen ImageNet ResNet50 + GAP + Dense classifier
        ↓
Best checkpoint from warm-up
        ↓
Reload checkpoint + unfreeze last configured layers
        ↓
Best ResNet50 model, validation metrics, figures, and GAP extractor
```

## Model architecture

`src/training/model_factory.py` builds the architecture from the YAML config:

```text
(224, 224, 3) normalized RGB image
        ↓
ImageNet-pretrained ResNet50 (include_top=False)
        ↓
GlobalAveragePooling2D
        ↓
Dense(256, ReLU)
        ↓
Dropout(0.30)
        ↓
Dense(5, Softmax)
```

The factory is architecture-independent: it owns the classifier head,
compilation, fine-tuning controls, and feature-extractor construction. Adding
the next supported backbone requires registering only its Keras application
constructor rather than copying the trainer.

## Training workflow

### Warm-up

For the configured five epochs, every ResNet50 backbone layer is frozen. Adam
updates only the GAP-connected classification head at learning rate `0.001`.
This protects ImageNet features while the new five-class head learns retinal
labels.

### Fine-tuning

The trainer reloads `best_resnet50.keras` from warm-up before fine-tuning. It
then exposes the final ten ResNet layers and trains at `0.0001`. Batch
normalization layers stay frozen by default because the small APTOS split does
not provide stable new moving statistics.

When newly exposed layers require additional Adam optimizer variables, Keras
must use a fresh optimizer; this is logged in `metrics.json`. If zero layers
are configured for unfreezing, the saved optimizer state is retained.

## Callbacks and reproducibility

Every callback is configured in `configs/exp04_training.yaml`:

- `ModelCheckpoint` saves only the best full model by validation accuracy.
- `CSVLogger` writes `metrics/training_log.csv` across both phases.
- `TensorBoard` writes `tensorboard/` within the ResNet50 artifact directory.
- `EarlyStopping` and `ReduceLROnPlateau` are implemented but disabled by
  default. This preserves the existing architecture document's fixed 30-epoch
  baseline; enable them only for a separately documented ablation.

The runner fixes Python, NumPy, and TensorFlow seeds and enables TensorFlow
deterministic operations. It records device, Python, TensorFlow, GPU, CPU, and
mixed-precision details in `metrics/metrics.json`.

## Outputs

```text
outputs/EXP04/
└── resnet50/
    ├── checkpoints/best_resnet50.keras
    ├── models/feature_extractor.keras
    ├── metrics/
│   ├── history.json
│   ├── metrics.json
│   ├── validation_metrics.json
│   ├── training_log.csv
│   └── classification_report.csv
    ├── predictions/validation_predictions.csv
    ├── visualizations/loss.png
    ├── visualizations/accuracy.png
    ├── visualizations/confusion_matrix.png
    ├── tensorboard/
    ├── cache/
    ├── reports/
    │   ├── dataset_validation.json
    │   └── experiment_summary.txt
    └── config.yaml
```

The feature extractor ends at the trained global-average-pooling layer and is
the artifact intended for the later feature-space SMOTEENN milestone.

## How to run

TensorFlow 2.21 needs Python 3.10–3.13. From the project root, first create a
supported environment if you have not already done so:

```bash
cd /Users/sujalgupta/Downloads/DR_Research_Framework
python3.13 -m venv .venv-exp04
source .venv-exp04/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the complete baseline with no manual edits:

```bash
python experiments/EXP04/run.py
```

For a dependency-free verification of the CSV/NPY contract only:

```bash
python experiments/EXP04/run.py --validate-only
```

## Expected results

The exact scores depend on hardware and the first training run, but a
successful run creates every path above and ends with this kind of log message:

```text
EXP04 Milestone 3 finished successfully.
```

`validation_metrics.json` contains accuracy, balanced accuracy, macro and
weighted precision/recall/F1, Cohen's kappa, and quadratic weighted kappa.
Never use the locked test split in this milestone to choose a model or tune a
setting.
