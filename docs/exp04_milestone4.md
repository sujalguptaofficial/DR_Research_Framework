# EXP04 Milestone 4: DenseNet121 Baseline

Milestone 4 adds DenseNet121 as the second CNN feature extractor for the DR
ensemble. It deliberately reuses the Milestone 3 two-phase trainer, callbacks,
TensorFlow datasets, evaluation, plots, and reproducibility setup. The only
model-specific component is the ImageNet-pretrained DenseNet121 backbone.

## What runs

The configuration in `configs/exp04_training.yaml` selects `densenet121` with
`include_top=False` and ImageNet weights. The shared model factory attaches the
same GlobalAveragePooling2D, dense classification head, dropout, and softmax
output used by the ResNet50 baseline. DenseNet121's pooled vector has 1,024
features, which is exported for Milestone 5.

Training has the same two stages as Milestone 3:

1. Warm-up freezes the complete backbone and trains only the classifier head.
2. Fine-tuning reloads the best validation checkpoint, unfreezes the configured
   final DenseNet121 layers, and continues at the configured lower learning rate.

All epoch counts, learning rates, callbacks, and layer-unfreezing choices stay
in the existing YAML configuration. No CSVs are reloaded and no `tf.data`
pipeline is recreated: the trainer consumes the Milestone 2 datasets directly.

## Run it

Use a Python environment supported by TensorFlow, install the project
requirements, then run:

```bash
python experiments/EXP04/run.py
```

To verify the CSV-to-NPY dataset contract before TensorFlow is installed:

```bash
python experiments/EXP04/run.py --validate-only
```

## Generated artifacts

The best DenseNet121 model is saved as
`outputs/EXP04/densenet121/checkpoints/best_densenet121.keras`. Its isolated
output root also contains `metrics/history.json`, `metrics/metrics.json`,
`metrics/validation_metrics.json`, `metrics/classification_report.csv`,
`predictions/validation_predictions.csv`, the training CSV log, publication
plots, and `models/feature_extractor.keras` at
`outputs/EXP04/densenet121/models/feature_extractor.keras`.

`feature_extractor.keras` returns the tensor immediately after global average
pooling, so each image produces a 1,024-dimensional DenseNet121 feature vector
for Milestone 5. The ResNet50 and DenseNet121 artifact directories are isolated,
so both serialized feature extractors coexist without overwriting each other.
