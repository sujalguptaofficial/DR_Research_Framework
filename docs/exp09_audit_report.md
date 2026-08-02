# EXP09 Forensic Audit

## Confirmed issue

The original EXP09 implementation cross-validated the already-balanced EXP06 matrix. SMOTEENN had been run before `StratifiedKFold`, so synthetic and duplicated rows could be distributed between a fold's training and validation partitions. Audit measurements found 127 exact duplicate rows within the balanced matrix and 165 OOF validation rows (52, 59, and 54 by fold) with an exact duplicate in that fold's training partition. Consequently, the reported 98.13% OOF score is optimistic and is not an unbiased estimate of generalization.

## Correction

EXP09 now loads the original EXP05 training features and labels. Each fold applies SMOTEENN only to that fold's training indices, fits LightGBM on the resampled fold, and predicts untouched original validation indices. Final retraining applies SMOTEENN once to all original training rows only after CV completes. Validation and test arrays are never passed to a resampler.

## Dataset finding

The upstream split files also contain exact embedding overlaps: 22 train/validation pairs, 23 train/test pairs, and 2 validation/test pairs. These are pre-existing dataset contamination and cannot be repaired by EXP09 without changing prior artifacts. They should be removed by regenerating a group-/duplicate-aware split before publication; this issue can inflate independent test estimates and makes the current test result not fully independent.

## Other checks

`StratifiedKFold(shuffle=True, random_state=42)` produces disjoint indices, OOF assignment uses original row indices, probability shape/finite/non-negative/row-sum checks pass, and final inference loads the EXP05 test feature and label files. The original implementation did not compute macro precision/recall or weighted F1 despite the requested metric set; that reporting gap remains a low-severity limitation and does not explain the CV/test gap.
