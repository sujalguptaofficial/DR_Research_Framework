# EXP05 Design

## Execution flow

1. Load EXP05 configuration and the existing EXP04 configuration.
2. Validate required extractor files and the existing CSV/NPY split contract.
3. Build the shared TensorFlow datasets with `inference=True`.
4. Load the two exported `.keras` feature extractors.
5. Stream each split through both models into float32 memory-mapped `.npy` files.
6. Concatenate 2048 and 1024 features in chunks, then L2-normalize the combined
   3072-dimensional vector.
7. Save labels and IDs from the same validated manifest order.
8. Write metadata, statistics, validation, documentation, and checksums.

## Function call graph

```text
run.main
  -> validate_exp04_dataset
  -> build_exp04_datasets(inference=True)
  -> extract_all_features
       -> _stream_model_features
       -> _write_fused_features
       -> _save_labels_and_ids
       -> _matrix_validation / _statistics
  -> write_checksums
```

## Artifact locations

All writes are under `outputs/EXP05`: backbone matrices under `features`, fused
raw/L2 matrices under `features/fused`, aligned labels and IDs in their own
directories, and machine-readable reports in `reports`.
