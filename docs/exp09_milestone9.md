# EXP09 Milestone 9

EXP09 performs deterministic three-fold stratified LightGBM cross-validation, true OOF probability generation, isolated final retraining, and final inference under `outputs/EXP09`. The implementation consumes the established EXP06 training and EXP05 evaluation feature contracts. Image-level TTA is disabled by default because EXP09 receives feature arrays rather than images; enabling unsupported image transforms fails explicitly instead of fabricating feature perturbations.
