# EXP06 Design

## Execution flow

1. Validate the six canonical EXP05 `.npy` input artifacts.
2. Record validation/test SHA256 hashes before processing.
3. Load only training features and labels as float32/int32 arrays.
4. Select a valid SMOTE neighbor count from the smallest class.
5. Run deterministic SMOTE followed by Edited Nearest Neighbours.
6. Validate and save balanced training features and labels.
7. Confirm validation/test hashes are unchanged, then write reports and figures.

## Module interaction

```text
EXP06 runner -> config + artifacts -> pipeline
pipeline -> imbalanced-learn SMOTE/ENN -> reports
pipeline -> visualization -> publication-quality figures
```

## Validation strategy

Inputs and outputs must be two-dimensional float32 feature matrices with the
same 3,072 feature columns, finite values, and matching feature/label rows.
The resampler receives only training data. Validation and test files are not
opened for mutation and their SHA256 hashes are compared before and after.

## Expected outputs

`outputs/EXP06` contains only balanced training arrays, reports, figures, a
run log, and the exact configuration copy. EXP07 reads these balanced training
arrays while continuing to read validation/test arrays directly from EXP05.
