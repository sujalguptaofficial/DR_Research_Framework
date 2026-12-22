# Dataset Documentation: APTOS 2019 Blindness Detection

## 1. Source and clinical grading scale

- **Dataset**: APTOS 2019 Blindness Detection (`train.csv` and `train_images.zip` public labeled release, `3,662` fundus photographs).
- **Source**: Kaggle competition organized with Aravind Eye Hospital, India (`https://www.kaggle.com/c/aptos2019-blindness-detection`).
- **Severity scale**: International Clinical Diabetic Retinopathy (ICDR) five-grade ordinal scale:
  - **Grade 0 (No DR)**: No visible retinal vascular lesions.
  - **Grade 1 (Mild NPDR)**: Microaneurysms only.
  - **Grade 2 (Moderate NPDR)**: Microaneurysms plus intraretinal hemorrhages or exudates below Severe NPDR criteria.
  - **Grade 3 (Severe NPDR)**: Extensive intraretinal hemorrhages, venous beading, or intraretinal microvascular abnormalities without neovascularization.
  - **Grade 4 (Proliferative DR)**: Neovascularization or vitreous/preretinal hemorrhage.

## 2. Raw corpus and SHA-256 deduplication (`EXP01`)

The `3,662` raw PNG images exhibit a `9.35 : 1` majority-to-minority imbalance between Grade 0 (`1,805`, `49.3%`) and Grade 3 (`193`, `5.3%`), with variable native resolutions (`474 x 358` to `4288 x 2848` pixels).

Forensic SHA-256 hashing of both raw file bytes and decoded RGB pixel arrays identifies `3,534` unique images across the `3,662` records, uncovering cross-split duplicates and multi-copy groups with inconsistent clinical labels:

| Audit finding | Count | Resolution |
|---|---:|---|
| Cross-split byte/pixel-identical duplicate pairs | 47 | Removed from evaluation split |
| Within-train duplicate pairs | 79 (75 groups) | Deduplicated |
| Cross-split duplicate pairs with conflicting grades | 12 | All conflicting copies purged |
| Within-train duplicate pairs with conflicting grades | 19 | All conflicting copies purged |
| **Total instances purged** | **158** | **126 train, 5 validation, 27 test** |

## 3. Clean disjoint partitions (`dataset/splits/`)

After purging the `158` duplicate and label-conflicted records, `3,504` unique images remain across three SHA-256-disjoint partitions (`0` cross-split byte or RGB pixel overlaps):

| Grade | Description | Raw total | Clean train | Clean validation | Clean test |
|---:|---|---:|---:|---:|---:|
| 0 | No DR | 1,805 | 1,427 | 172 | 197 |
| 1 | Mild NPDR | 370 | 271 | 39 | 28 |
| 2 | Moderate NPDR | 999 | 745 | 102 | 75 |
| 3 | Severe NPDR | 193 | 145 | 20 | 12 |
| 4 | Proliferative DR | 295 | 216 | 28 | 27 |
| **Total** | **All grades** | **3,662** | **2,804** | **361** | **339** |

Note: Sum of clean partitions is `3,504` (`3,662 - 158`); removing all copies across the `30` conflicting-label SHA-256 groups (`31` conflicting duplicate pairs: `12` cross-split and `19` within-train) accounts for the exact difference between `3,534` unique SHA-256 digests and `3,504` retained single-label records (`3,534 - 30 = 3,504`).

The deduplicated split manifests (`id_code,diagnosis,sha256`) and SHA-256 provenance summary are tracked in:

- `dataset/splits/train_ids.csv` (`2,804` rows)
- `dataset/splits/validation_ids.csv` (`361` rows)
- `dataset/splits/test_ids.csv` (`339` rows)
- `dataset/splits/split_provenance.json`

## 4. Known dataset limitations

1. **Absence of patient and eye identifiers**: The public APTOS 2019 metadata provides only `id_code` and `diagnosis` without patient IDs or left/right eye tags. SHA-256 hashing eliminates exact byte and RGB pixel duplicates, and inscribed-square perceptual hashing (`dHash`, `pHash`, normalized cross-correlation) plus deep embedding cosine screening audit near-duplicate similarity, yet distinct photographs of contralateral eyes or repeat visits from the same patient cannot be ruled out without clinical metadata.
2. **Single-network acquisition**: Images originate from Aravind Eye Hospital screening clinics in India; external multi-center validation (such as EyePACS, Messidor-2, DDR, or IDRiD) is required before clinical deployment.
3. **Small minority test support**: Deduplication leaves `N = 12` Severe NPDR and `N = 27` Proliferative DR samples in the clean holdout test set, resulting in wide per-class 95% confidence intervals that must be interpreted alongside paired bootstrap tests and cross-validation variability.

## 5. Local setup instructions

1. Download the public APTOS 2019 dataset from `https://www.kaggle.com/c/aptos2019-blindness-detection`.
2. Place the raw CSV manifests and PNG directories under `dataset/raw/` (which is excluded from Git).
3. Run `python scripts/01_verify_clean_splits.py --verify-rgb-pixels` to verify all `3,662` raw files and confirm `0` cross-split SHA-256 overlaps across `dataset/splits/`.
