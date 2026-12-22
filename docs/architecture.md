# Pipeline Architecture and Technical Specification

## 1. End-to-end data flow

1. **Raw APTOS 2019 ingestion and SHA-256 deduplication (`EXP01`, `dataset/splits/`)**:
   - Raw corpus: `3,662` fundus PNGs (`2,930` raw train, `366` raw validation, `366` raw test across `3,534` unique SHA-256 file and decoded-RGB digests).
   - Duplicate and label-conflict purge: `158` instances removed (`126` train, `5` validation, `27` test), leaving `3,504` unique, non-conflicting images (`2,804` clean train, `361` clean validation, `339` clean test) with `0` cross-split SHA-256 overlaps.

2. **Five-stage retinal image preprocessing (`EXP03`, `src/preprocessing/`)**:
   - Grayscale threshold (`> 7`) circular fundus bounding-box crop.
   - Ben Graham local illumination subtraction (`4 * I - 4 * GaussianBlur(I, sigma=30) + 128`).
   - LAB luminance-channel CLAHE (`clip_limit = 2.0`, `tile_grid_size = 8x8`).
   - Area-interpolated resize to `224 x 224 x 3`.
   - Channel-wise ImageNet normalization (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`), persisted as `float32` `.npy` tensors.

3. **Two-phase dual-CNN fine-tuning (`EXP04`, `src/training/`, `src/models/`)**:
   - Backbones: ImageNet-initialized `ResNet50` (`24,113,541` total parameters; `2,048`-D Global Average Pooling) and `DenseNet121` (`7,301,189` total parameters; `1,024`-D Global Average Pooling), each topped with `Dense(256, ReLU) -> Dropout(0.30) -> Dense(5, Softmax)`.
   - Phase 1 (Warm-up): `5` epochs with frozen backbone, Adam `lr = 1e-3`, batch size `16`.
   - Phase 2 (Fine-tuning): `25` epochs (`30` total epochs) with trailing `10` backbone layers unfrozen and `BatchNormalization` layers kept frozen (`7` trainable non-BN backbone layers; `4,985,349` trainable parameters in `ResNet50`, `427,525` in `DenseNet121`), Adam `lr = 1e-4`, checkpointing best validation accuracy.

4. **Feature concatenation and L2 normalization (`EXP05`, `src/feature_extraction/`)**:
   - Temporary CNN classification heads are removed, exposing the `2,048`-D `ResNet50` GAP vector and `1,024`-D `DenseNet121` GAP vector.
   - Vectors are concatenated into a `3,072`-D embedding `f_concat = [f_resnet50 ; f_densenet121]` and projected onto the unit hypersphere via row-wise L2 normalization (`f = f_concat / ||f_concat||_2`).

5. **Training-only feature-space `SMOTEENN` (`EXP06`, `scripts/02_train_final_model.py`)**:
   - Applied strictly inside the training set (or strictly inside each cross-validation training fold; never on validation or test embeddings).
   - Step A (`SMOTE`, `sampling_strategy="not majority"`, `k_neighbors=5`, `seed=42`): Upsamples Grades `1..4` to match Grade `0` (`2,804 -> 7,135`; `1,427` per class on full clean train).
   - Step B (`EditedNearestNeighbours`, `n_neighbors=3`, `kind_sel="all"`, `sampling_strategy="auto"`): Removes non-minority samples whose 3 nearest neighbors do not unanimously share their class label (`7,135 -> 6,678` on full clean train: `{0: 1427, 1: 1408, 2: 1037, 3: 1399, 4: 1407}`).
   - Geometric note: Chordal Euclidean interpolation between unit-norm vectors shrinks synthetic vectors inside the unit hypersphere (`37.45%` of balanced vectors have `||x||_2 < 0.99`) and does not guarantee membership on a curved nonlinear feature manifold.

6. **Cost-sensitive `LightGBM` meta-learner and two-view TTA (`EXP08`, `scripts/02_train_final_model.py`, `scripts/03_run_final_inference.py`)**:
   - Post-ENN class counts remain unequal (`1,037` in Grade 2 vs `1,427` in Grade 0), so inverse-frequency balanced sample weights `w_c = N / (5 * N_c)` are passed via `sample_weight`.
   - `LGBMClassifier`: `objective="multiclass"`, `num_class=5`, `n_estimators=300`, `learning_rate=0.03`, `num_leaves=31`, `max_depth=-1`, `min_child_samples=20`, `deterministic=True`, `force_col_wise=True`, `random_state=42`.
   - Inference-time TTA averages predicted class probabilities over original and horizontally flipped test images: `P_final = 0.5 * (P(x) + P(flip(x)))`.

## 2. Comparative Transformer meta-learner (`EXP07`, `src/meta_learning/`)

`EXP07` implements a 2-block tokenized Transformer encoder (`token_count=24`, `embedding_dim=128`, `encoder_blocks=2`, `attention_heads=4` with `key_dim=32`, GELU FFN `256 -> 128`, `dropout_rate=0.20`, `GlobalAveragePooling1D`, `Dense(5, softmax)`):

- `tokenization="global_linear"` (default `EXP07`): `Dense(3072 -> 3072)` followed by `Reshape(24, 128)` (`9,705,861` parameters).
- `tokenization="contiguous_chunks"` (ablation control): `Reshape(24, 128)` followed by shared `Dense(128 -> 128)` (`282,117` parameters).

Because `SMOTEENN` outputs samples sorted monotonically by class label (`0..4`, ending with `1,407` consecutive Grade 4 vectors), training a mini-batch neural network without post-resampling dataset shuffling causes late-epoch gradient updates to be dominated by pure Grade 4 batches (`7.96%` test collapse). `experiments/EXP07/run.py` enables `tf.data.Dataset.shuffle` by default (`shuffle: true` in `configs/exp07_transformer.yaml`) and retains `--no-shuffle` for reproducing the historical collapse analysis. Even with shuffling restored across multiple random seeds, `SMOTEENN` reduces Transformer test accuracy and Macro F1 under both tokenizations, whereas tree-based `LightGBM` improves minority-class sensitivity, Macro F1, Balanced Accuracy, and G-Mean.

## 3. Cross-validation leakage governance (`EXP09`, `EXP12`)

Two cross-validation regimes must be distinguished when interpreting out-of-fold (OOF) metrics:

1. **Stage-2 meta-learner CV on fixed full-train CNN embeddings**: Isolates `SMOTEENN` within each fold (`86.02%` cost-sensitive OOF accuracy; `86.31%` unweighted `imblearn.combine.SMOTEENN` OOF accuracy vs `98.13%` under pre-split global `SMOTEENN`), quantifying the `-12.70` percentage-point synthetic nearest-neighbor leakage effect. Because Stage-1 CNN backbones were fine-tuned on the training split prior to 3-fold partitioning, Stage-2 OOF metrics still carry representation-level optimism relative to unseen holdout test images (`83.48%`).
2. **End-to-end fold-isolated CV (`Stage D1` frozen ImageNet features and `Stage D2` fold-isolated CNN fine-tuning)**: Restricts both feature learning and `SMOTEENN` strictly to each fold's training partition so quarantined validation folds have zero supervised influence on CNN weights, checkpoint selection, or resampling.
