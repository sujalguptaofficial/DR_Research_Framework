# EXP06 Repository Review

## Repository structure and reuse

EXP05 produces canonical, L2-normalized fused feature matrices and integer
labels. EXP06 consumes only those matrices. It reuses `write_json` for stable
reports, the publication plotting style, and the existing dependency versions
already pinned in `requirements.txt`. No image, TensorFlow dataset, CNN, or
EXP05 module participates in the EXP06 data path.

## Dependency graph

```text
EXP05 fused train features + train labels
  -> EXP06 input validation -> adaptive-k SMOTE -> ENN -> balanced training set
  -> EXP06 reports, figures, and checksums

EXP05 validation/test features -> SHA256 integrity verification only
```

## Files created

- `configs/exp06_smoteenn.yaml`
- `experiments/EXP06/run.py`
- `src/feature_balancing/{__init__,config,artifacts,pipeline,visualization}.py`
- `tests/test_exp06_feature_balancing.py`
- `docs/exp06_repository_review.md`, `docs/exp06_design.md`, and
  `docs/exp06_milestone6.md`

## Rationale

EXP06 owns an isolated output root and never mutates its inputs. A focused
feature-balancing module avoids coupling SMOTEENN to image loading or EXP05
feature extraction while still reusing the framework's persistence and visual
style utilities.
