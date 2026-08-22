# SMOTEENN-Powered Stacked Ensemble for Diabetic Retinopathy Grading

This repository provides a reproducible five-class diabetic-retinopathy grading framework based on the APTOS 2019 Blindness Detection dataset. It covers preprocessing, dual-CNN feature extraction, feature-space balancing, Transformer and LightGBM meta-learning, leakage-aware cross-validation, evaluation, visualization, statistics, and archival packaging.

## Final Performance
The final optimized model (**ResNet50 + DenseNet121 + Fold-Local SMOTEENN + LightGBM (Cost-sensitive) + TTA**) achieves:
- **Test Accuracy**: 83.48%
- **QWK**: 0.8701
- **Macro F1**: 0.6364

## Experimental pipeline

| Experiment | Purpose |
|---|---|
| EXP01 | Dataset integrity and metadata validation. |
| EXP02 | Dataset intelligence and image-quality analysis. |
| EXP03 | Reproducible image preprocessing and normalized arrays. |
| EXP04 | ResNet50 and DenseNet121 baselines and GAP extractors. |
| EXP05 | Aligned 3,072-dimensional fused CNN features. |
| EXP06 | Training-only deterministic SMOTEENN balancing. |
| EXP07 | Transformer meta-learner and probability evaluation. |
| EXP08 | Multiclass LightGBM meta-learner and feature importance. |
| EXP09 | Fold-local OOF evaluation, final inference, and calibration. |
| EXP10 | Read-only publication metrics, figures, and statistics. |
| EXP11 | Artifact validation, hashing, PDF reporting, and archive. |

## Repository structure

`configs/` contains YAML configurations; `dataset/` contains dataset metadata and inputs; `docs/` contains design documentation; `experiments/` contains EXP01–EXP11 entry points; `src/` contains reusable modules; `outputs/` contains milestone artifacts; `tests/` contains regression tests; and `notebooks/` contains research notebooks when present.

## Installation and execution

```bash
git clone https://github.com/sujalguptaofficial-create/DR_Research_Framework.git
cd DR_Research_Framework
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The declared environment supports Python 3.10–3.13 and includes TensorFlow 2.21, NumPy, pandas, SciPy, OpenCV, Pillow, Albumentations, scikit-learn, imbalanced-learn, LightGBM, Optuna, Matplotlib, Seaborn, PyYAML, joblib, and TensorBoard.

Run experiments in order with `python experiments/EXP01/run.py` through `python experiments/EXP11/run.py`.

## Outputs and reproducibility

Each `outputs/EXP##/` directory is isolated and contains models, features, probabilities, metrics, figures, logs, calibration/statistical reports, publication tables, manifests, hashes, and the EXP11 PDF/ZIP package. Configurations define paths and seeds; runtime reports record software, hardware, and deterministic settings.

## Workflow

raw dataset → integrity/EDA → preprocessing → CNN features → feature fusion → training-fold balancing → meta-learning → cross-validation/inference → evaluation → visualization/statistics → reproducibility package

Download the dataset according to `docs/dataset.md`. EXP09 and EXP10 validate probabilities and produce statistical reports. EXP11 inventories, hashes, and packages all available artifacts.

## Citation

Please cite the accompanying manuscript and this repository.

Zenodo DOI:
https://doi.org/10.5281/zenodo.21762690

See CITATION.cff for citation metadata.

## License

MIT License — see `LICENSE`.

## Contact

Sujal Gupta

## Acknowledgements

We acknowledge the APTOS 2019 Blindness Detection dataset contributors and the open-source scientific Python ecosystem.
