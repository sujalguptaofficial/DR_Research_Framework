# EXP05 Repository Review

## Architecture summary

EXP01 to EXP03 produce validated CSV manifests and normalized image arrays. EXP04
validates those same manifests, constructs `tf.data` batches, trains the two
CNNs, and exports their GAP feature extractors. EXP05 is inference-only: it
reads the already exported ResNet50 and DenseNet121 models and writes new
artifacts exclusively below `outputs/EXP05`.

## Reused modules and utilities

- `src/training/config.py`: the complete CSV, normalized-array, batch-size, and
  reproducibility contract remains the single source of truth.
- `src/training/project_structure.py`: leakage-safe split validation and the
  ordered image paths, labels, and IDs.
- `src/training/tf_dataset.py`: NPY loading, batching, prefetching, and cache;
  extended with an inference flag so EXP05 never shuffles or augments.
- `src/training/runtime.py`: Python, NumPy, and TensorFlow seed handling.

## Dependency graph

```text
EXP05 runner -> EXP05 config -> EXP04 config -> validated split report
            -> shared tf.data inference datasets -> saved .keras extractors
            -> streaming matrices -> fused L2 features -> reports/checksums
```

## Files created

- `configs/exp05_feature_extraction.yaml`
- `experiments/EXP05/run.py`
- `src/feature_extraction/{__init__,config,artifacts,pipeline}.py`
- `docs/exp05_repository_review.md`, `docs/exp05_design.md`, and
  `docs/exp05_milestone5.md`
- `tests/test_exp05_feature_pipeline.py`

## Files modified

`src/training/tf_dataset.py` adds an optional inference mode. Its default is
unchanged, so EXP04 retains training shuffle, augmentation, and batching.

## Rationale

The new EXP05 module owns only its configuration, output paths, and feature
serialization. It does not instantiate, train, or modify CNNs and it never
writes into `outputs/EXP04`.
