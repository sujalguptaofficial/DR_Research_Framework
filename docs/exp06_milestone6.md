# EXP06 Milestone 6: SMOTEENN Feature Balancing

EXP06 reads only EXP05's L2-normalized fused training features and integer
labels. It dynamically selects valid SMOTE neighbors, safely bootstraps a
singleton class when necessary, then applies ENN. Validation and test arrays
remain in EXP05 and are verified with SHA256 hashes.

Run validation without resampling:

```bash
python experiments/EXP06/run.py --validate-only
```

Run balancing:

```bash
python experiments/EXP06/run.py
```

Outputs are isolated under `outputs/EXP06`. EXP07 should load
`features/balanced_train_features.npy` and `features/balanced_train_labels.npy`,
while continuing to use validation/test feature matrices directly from EXP05.
