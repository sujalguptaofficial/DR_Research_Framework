# EXP07 Visualization Fix

## Root cause

The learning-rate plot read a missing `lr` history key and therefore plotted an empty series. ROC and Precision–Recall plots contained only placeholder/reference lines and did not consume prediction probabilities.

## Files modified

- `src/meta_learning/visualization.py`: added validation, learning-rate fallback, multiclass One-vs-Rest ROC, and multiclass One-vs-Rest Precision–Recall plotting.
- `experiments/EXP07/run.py`: passes the already-generated test probabilities and labels to the visualization utility.

## Why retraining was unnecessary

The saved checkpoint and evaluation stage already produce class probabilities. The fix uses those existing probabilities and the saved Keras history; it does not rebuild the model, rerun inference, change weights, or touch upstream datasets.

## Regenerated figures

Only `learning_rate_schedule.png`, `roc_curve.png`, and `precision_recall_curve.png` are overwritten. Learning-rate history is preferred when present; otherwise the configured constant optimizer rate is plotted for every recorded epoch. ROC and Precision–Recall curves are computed from validated probability rows, with macro AUC/AP reported in the titles.
