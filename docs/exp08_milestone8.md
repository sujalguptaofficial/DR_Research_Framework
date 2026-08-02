# EXP08 Milestone 8

Run `python experiments/EXP08/run.py --validate-only` to verify upstream artifacts and configuration without training. Run without the flag to train and serialize `outputs/EXP08/models/lightgbm.pkl`. The saved joblib model is reloadable without retraining and the evaluation artifacts are generated exclusively from its probabilities.
