# EXP08 Design

EXP08 trains a deterministic LightGBM multiclass meta-learner on the balanced 3072-dimensional EXP06 training matrix. The untouched EXP05 validation fused-feature matrix is the configured evaluation split. Early stopping is intentionally disabled; every configured boosting round runs. Evaluation probabilities are validated before metrics and real ROC, Precision-Recall, confusion-matrix, normalized-confusion-matrix, and native LightGBM feature-importance figures are generated. All artifacts are isolated under `outputs/EXP08`.
