# EXP04 Milestone 2 — Dataset Loader and Augmentation

## Goal

Milestone 2 turns the normalized `.npy` files created by EXP03 into safe,
fast TensorFlow batches for the future ResNet50 and DenseNet121 training code.
It does not train a CNN yet. Its job is to prove that each image and diagnosis
label is correct before a costly training experiment begins.

This implementation deliberately keeps the raw APTOS images unchanged. EXP04
reads only these final EXP03 files:

```text
outputs/EXP03/train/normalize/*.npy
outputs/EXP03/val/normalize/*.npy
outputs/EXP03/test/normalize/*.npy
```

## Important project findings and safe resolution

The architecture documentation specifies TensorFlow/Keras CNNs, but the old
`src/data_loader/aptos_dataset.py` is a PyTorch `Dataset` and the original
dependency file did not include TensorFlow or Albumentations. It remains
untouched for backward compatibility. The official EXP04 implementation lives
in `src/training/`, uses TensorFlow, and is invoked only by
`experiments/EXP04/run.py`.

The documentation also describes a fixed 90/10 train/test split followed by
cross-validation, whereas the supplied working files contain separate
`train.csv` (2,930), `valid.csv` (366), and `test.csv` (366) files. Milestone 2
uses the supplied split files exactly as they exist. It neither creates nor
changes any split. The validator rejects any image ID present in two splits.

Finally, the current virtual environment uses Python 3.14. TensorFlow 2.21 is
pinned in `requirements.txt` and supplies wheels for Python 3.10 through 3.13,
not Python 3.14. Validation can run in the current environment, but TensorFlow
batch construction needs a fresh supported environment.

## Data flow

```text
train.csv / valid.csv / test.csv
              |
              v
Validate columns, unique IDs, labels, and split isolation
              |
              v
Match each id_code to its EXP03 normalized .npy file
              |
              v
Load float32 (224, 224, 3) RGB tensor
              |
              +--> train only: disk cache -> shuffle -> Albumentations
              |
              +--> validation/test: disk cache only (no augmentation, no shuffle)
              |
              v
One-hot labels -> batch -> prefetch(AUTOTUNE)
              |
              v
Future TensorFlow/Keras CNN training
```

The cache is deliberately placed **before** augmentation. This avoids repeated
disk reads while still creating a fresh randomized training view in each epoch.
Caching after augmentation would freeze the first augmented view and weaken
training.

## Files and responsibilities

### `configs/exp04_training.yaml`

This is the control panel. It stores every path, image contract, seed, batch
size, cache location, shuffle setting, and augmentation magnitude. Change this
file—not Python source—when you need a different batch size or want to disable
an augmentation. Paths are relative to the repository, so the project remains
portable after copying it to another computer.

### `src/training/config.py`

This module reads the YAML file with `yaml.safe_load`, validates every required
setting, converts relative paths to absolute `pathlib.Path` objects, and returns
an immutable `EXP04Config` object. The immutable object prevents one part of a
training run from quietly changing another part's settings.

Key functions:

- `load_exp04_config(config_path, project_root)` reads YAML, checks types and
  values, resolves safe project-local paths, and returns `EXP04Config`.
- `_resolve_project_path(...)` stops a configuration mistake from pointing
  outside the project directory.
- `_as_probability(...)` ensures every augmentation probability is between
  `0` and `1`.

### `src/training/project_structure.py`

This is the integrity gate and intentionally does not import TensorFlow.
`validate_exp04_dataset(config)` checks that every CSV exists, has `id_code`
and `diagnosis` columns, has no missing or duplicate IDs, has integer labels
from 0 through 4, and maps one-to-one to normalized `.npy` files. It checks
each array's shape `(224, 224, 3)`, `float32` type, and absence of NaN or
infinite values. It then checks every pair of splits for overlapping IDs.

The returned `DatasetValidationReport` is saved as
`outputs/EXP04/dataset_validation.json`. This is a compact research artifact:
it records counts, class distributions, input locations, and a fingerprint of
the inputs used to build caches.

### `src/training/augmentation.py`

`FundusAugmenter` owns only training augmentation. The saved EXP03 arrays have
already been ImageNet-normalized. The class briefly reverses that normalization
to the normal image range, applies Albumentations, then applies the same
ImageNet normalization again. This is important: the future ImageNet-pretrained
CNNs must still receive the numeric format they expect.

The default transformations are intentionally conservative:

- horizontal flip with probability 0.50;
- small rotation, at most 15 degrees, with probability 0.50;
- small brightness and contrast changes with probability 0.20.

There is no augmentation for validation or test data. That prevents a model
selection or final-evaluation image from being altered. Each training record
uses a seed derived from the fixed experiment seed and its post-shuffle
position, avoiding unsafe shared random state when TensorFlow loads in parallel.

### `src/training/tf_dataset.py`

This module builds the actual TensorFlow `tf.data.Dataset` objects. It accepts
only a completed validation report, so a caller cannot choose a new CSV or
image directory after integrity checks have passed.

`build_exp04_datasets(config, report)` returns `DatasetBundle` with:

- `train`: loaded arrays, disk cache, seeded shuffle, augmentation, one-hot
  labels, batches, and `prefetch(AUTOTUNE)`;
- `valid`: loaded arrays, disk cache, one-hot labels, batches, and prefetch;
- `test`: exactly the same non-augmenting path as validation.

`load_normalized_array(...)` repeats the essential shape, dtype, and finite
value checks while an epoch runs. This protects a long experiment if a file is
changed after preflight validation.

### `experiments/EXP04/run.py`

This is the only command-line entry point. It loads the configuration, writes
logs to `outputs/EXP04/logs/dataset_loader.log`, validates data, writes the
JSON validation artifact, sets the TensorFlow seed, builds all datasets, and
reads exactly one batch from each split as a final proof.

Use `--skip-batch-check` when you want to run the complete data-integrity check
without importing TensorFlow. This is useful before dependencies are installed.

### `tests/test_exp04_dataset_loader.py`

These quick regression tests confirm that supplied split counts remain correct,
that no IDs overlap across splits, and that an EXP03 array has the declared
CNN tensor contract. They are safe to run repeatedly and do not require
TensorFlow.

## Setup and how to run

Open a terminal and enter the project folder exactly:

```bash
cd /Users/sujalgupta/Downloads/DR_Research_Framework
```

The existing `.venv` uses Python 3.14, which cannot install the pinned
TensorFlow package. Make a new environment with Python 3.13 (or any Python
version from 3.10 to 3.13). For example, if `python3.13` is installed:

```bash
python3.13 -m venv .venv-exp04
source .venv-exp04/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

First, run the integrity check without TensorFlow batches:

```bash
python experiments/EXP04/run.py --skip-batch-check
```

Then run the complete Milestone 2 batch check:

```bash
python experiments/EXP04/run.py
```

Finally, run the regression tests:

```bash
python -m unittest discover -s tests -v
```

## Expected output

The exact timestamps vary, but the data counts must match this shape:

```text
Dataset validation passed
Train      2930 images | classes: {0: 1434, 1: 300, 2: 808, 3: 154, 4: 234}
Valid       366 images | classes: {0: 172, 1: 40, 2: 104, 3: 22, 4: 28}
Test        366 images | classes: {0: 199, 1: 30, 2: 87, 3: 17, 4: 33}
Split overlaps: {'train_valid': 0, 'train_test': 0, 'valid_test': 0}
```

With TensorFlow installed, the second command also prints batches similar to:

```text
Train      images=(16, 224, 224, 3) dtype=float32 | labels=(16, 5) dtype=float32
Valid      images=(16, 224, 224, 3) dtype=float32 | labels=(16, 5) dtype=float32
Test       images=(16, 224, 224, 3) dtype=float32 | labels=(16, 5) dtype=float32
Milestone 2 completed: datasets are ready for future CNN training.
```

## Common errors

| Error | Reason | Solution |
|---|---|---|
| `TensorFlow is not installed` | The active environment has not installed the new dependency. | Activate `.venv-exp04` and run `python -m pip install -r requirements.txt`. |
| `No matching distribution found for tensorflow` | The Python version is unsupported. | Recreate the environment with Python 3.10–3.13. |
| `Data leakage` | An `id_code` appears in more than one CSV. | Stop; regenerate the split files before training. Never delete only one CSV row to hide the issue. |
| `missing normalized arrays` | EXP03 did not finish or its output no longer matches a CSV. | Re-run and verify EXP03, then rerun the validation command. |
| `contains NaN or infinity` | A preprocessing output is invalid. | Inspect and regenerate the named EXP03 image; do not train around it. |
| Disk cache consumes space | Caching stores decoded float32 tensors for speed. | Set `pipeline.cache.enabled: false` in the YAML, or delete `outputs/EXP04/cache/` only when no experiment is running. |

## Integration with the next milestone

The future CNN trainer will import `load_exp04_config`, call
`validate_exp04_dataset`, and then call `build_exp04_datasets`. It can pass the
returned `datasets.train` and `datasets.valid` directly to `model.fit(...)`.
Use `datasets.test` only once the final CNN and stacked ensemble are locked for
final evaluation. No SMOTEENN is applied here: according to the architecture,
that method belongs later on CNN-extracted training-fold feature vectors only.
