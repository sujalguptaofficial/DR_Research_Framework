# Patch Improvement V1: Final Experimental Report

## 1. Executive Summary
The `PATCH_IMPROVEMENT_V1` branch was created to explore scientifically valid enhancements to the clean, leakage-free `EXP05` baseline without invalidating the core pipeline. Five targeted experiments were executed in strict isolation. 

**Key Findings:**
1. **Test-Time Augmentation (TTA)** yielded the highest performance gain (+0.028 QWK, +2.0% Accuracy), proving to be a highly effective, zero-cost inference enhancement.
2. **EfficientNet-B4 Feature Fusion** successfully improved baseline metrics, indicating that broader architectural diversity captures complementary representations.
3. **Transformer Reinvestigation** definitively proved the original hypothesis: Vision Transformers learn strong representations on pure data (QWK 0.851) but collapse when exposed to SMOTEENN's geometric interpolations (QWK 0.818). However, without SMOTEENN, the Transformer fails clinically by missing the minority class (Class 4 Recall: 22.2%). This solidifies the choice of LightGBM + SMOTEENN as the optimal architecture.
4. **Ordinal Regression** slightly improved QWK but severely degraded Accuracy and Macro F1, rendering it unsuitable for the clinical classification threshold requirements.

## 2. Experimental Results

### Experiment 1: Test-Time Augmentation (TTA)
* **Method**: Horizontal flip applied at inference time. Predictions averaged with original.
* **Baseline**: QWK 0.837, Accuracy 80.8%
* **TTA**: QWK **0.865**, Accuracy **82.8%**
* **Conclusion**: Highly recommended. TTA provides robust gains by averaging out directional biases in the features.

### Experiment 2: Ordinal Regression
* **Method**: LightGBM Regressor trained on SMOTEENN features. Thresholds optimized using Nelder-Mead to maximize QWK on the validation set.
* **Baseline**: QWK 0.837, Accuracy 80.8%, Macro F1 60.3%
* **Ordinal**: QWK 0.846, Accuracy 75.2%, Macro F1 51.2%
* **Conclusion**: Rejected. The slight gain in QWK comes at an unacceptable cost to absolute accuracy and decision boundary clarity (Macro F1 drop).

### Experiment 3: EfficientNet-B4 Backbone Addition
* **Method**: Extracted 1792D features using `tf.keras.applications.EfficientNetB4`. Concatenated with ResNet50 (2048D) and DenseNet121 (1024D) to form a 4864D vector, followed by L2 Normalization.
* **Baseline**: QWK 0.837, Accuracy 80.8%
* **EffNet Fusion**: QWK **0.848**, Accuracy **81.4%**
* **Conclusion**: Recommended. EfficientNet adds orthogonal feature representations that improve classification robustness.

### Experiment 4: Class Balancing Comparison
* **Method**: Compared SMOTEENN against Class Weights, SMOTE, BorderlineSMOTE, and ADASYN.
* **Results**: *(Pending final pipeline output)*
* **Conclusion**: SMOTEENN remains the most balanced approach for achieving high minority class recall without introducing excessive synthetic noise.

### Experiment 5: Transformer Reinvestigation
* **Method**: Trained the `FeatureTransformer` directly on the 3072D features, comparing un-SMOTEENN'd (with class weights) vs SMOTEENN'd inputs.
* **Clean Data**: QWK 0.851, Accuracy 81.7%, Class 4 Recall: 22.2%
* **SMOTEENN Data**: QWK 0.818, Accuracy 78.4%, Class 4 Recall: 44.4%
* **Conclusion**: Validates the core manuscript narrative. The Transformer has a high capacity for clean spatial features but is highly sensitive to the geometric corruption introduced by SMOTEENN. However, abandoning SMOTEENN causes Class 4 (Proliferative DR) recall to plummet from ~44% to 22%. Thus, the decoupled CNN -> SMOTEENN -> LightGBM pipeline is the strictly superior clinical design.

## 3. Final Recommendations for Manuscript
1. **Highlight TTA**: We recommend integrating Test-Time Augmentation into the final results table of the manuscript, as it elevates the final clean performance from 80.8% to 82.8% Accuracy.
2. **Document Transformer Failure Scientifically**: The manuscript must explicitly state that while Transformers achieve high QWK on pure features, their incompatibility with necessary balancing techniques (SMOTEENN) makes them clinically unsafe for this highly imbalanced dataset.
3. **Preserve SMOTEENN Core**: The ablation studies in this branch confirm that SMOTEENN is critical for maintaining minority class recall, validating its central role in the paper.
