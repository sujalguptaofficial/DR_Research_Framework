# Dataset Documentation — APTOS 2019

## Source

Dataset: APTOS 2019 Blindness Detection
Source: Kaggle competition
URL: https://www.kaggle.com/c/aptos2019-blindness-detection
Collection: Aravind Eye Hospital, India
Images: Fundus photographs of the retina

## Clinical Background

Diabetic retinopathy is a complication of diabetes that damages 
blood vessels in the retina. It is the leading cause of preventable 
blindness in working-age adults worldwide. Early detection is 
critical because treatment is most effective in early stages.

The five severity grades used in this dataset follow the 
International Clinical Diabetic Retinopathy Severity Scale:

Grade 0 — No DR: No visible retinal pathology
Grade 1 — Mild: Microaneurysms only
Grade 2 — Moderate: More than just microaneurysms but less severe 
           than Grade 3
Grade 3 — Severe: More than 20 intraretinal hemorrhages, 
           venous beading, or intraretinal microvascular abnormalities
Grade 4 — Proliferative: Neovascularization or vitreous hemorrhage

## Dataset Statistics

Total images: 3,662
File format: PNG
Resolution: Variable (640×480 to 3456×2304)

Class distribution:
| Class | Description     | Count | Percentage |
|-------|-----------------|-------|------------|
| 0     | No DR           | 1,805 | 49.3%      |
| 1     | Mild DR         | 370   | 10.1%      |
| 2     | Moderate DR     | 999   | 27.3%      |
| 3     | Severe DR       | 193   | 5.3%       |
| 4     | Proliferative DR| 295   | 8.1%       |

Imbalance ratio: 9.4 to 1 (Class 0 to Class 3)

## Dataset Split

Split strategy: Stratified 90/10 fixed hold-out split

Training set: 3,296 images (90%)
Test set: 366 images (10%)

The stratified split preserves the class distribution proportionally 
in both partitions. The test set is fixed once and never modified.

After the split, the training set is used for 3-fold stratified 
cross-validation to generate meta-learner training features.

Test set class distribution (approximate):
| Class | Count |
|-------|-------|
| 0     | 199   |
| 1     | 30    |
| 2     | 87    |
| 3     | 17    |
| 4     | 33    |
| Total | 366   |

## Preprocessing Storage

The original APTOS 2019 dataset is preserved throughout the project and
is never modified. All preprocessing operations are performed on copies
of the raw images, ensuring the original dataset remains unchanged.

All preprocessing outputs are written to:

outputs/
└── EXP03/

This directory contains the processed training, validation, and test
images at every preprocessing stage, along with automatically generated
reports and publication-quality visualizations.

Maintaining the raw dataset in its original form ensures data integrity,
supports experiment reproducibility, and allows every preprocessing step
to be repeated from the unmodified source images.

## Why This Dataset

1. Publicly available and widely benchmarked, allowing comparison 
   with published methods.
2. Large enough for deep learning with proper cross-validation.
3. Severe class imbalance makes it an ideal benchmark for evaluating 
   the SMOTEENN contribution.
4. Collected in a real clinical setting (Aravind Eye Hospital), so 
   it reflects realistic imaging conditions.

## Dataset Limitations (Must Be Acknowledged in Paper)

1. Single institution: Images collected at one hospital in India. 
   Performance on images from different cameras, lighting conditions, 
   or patient demographics may differ.

2. No patient demographics: Age, sex, diabetes duration, and other 
   clinical variables are not provided. These factors affect DR 
   presentation.

3. No external validation: Results are reported only on the APTOS 
   2019 test split. Generalization to EyePACS or Messidor datasets 
   has not been verified.

## How to Download

1. Create a free account at kaggle.com
2. Go to: kaggle.com/c/aptos2019-blindness-detection
3. Accept the competition rules
4. Download: train_images.zip and train.csv
5. Extract train_images.zip to dataset/raw/images/
6. Copy train.csv to dataset/raw/train.csv
7. Run: python src/dataset_integrity/verify_dataset.py

## Dataset Verification Checks

verify_dataset.py performs these checks in order:
1. Count total images on disk matches expected 3,662
2. Every id_code in train.csv has a corresponding image file
3. No duplicate id_codes in train.csv
4. All label values are within range 0 to 4
5. No missing label values
6. MD5 checksums logged for all images

If any check fails, the script halts with an error message. 
Do not proceed to preprocessing until verification passes.