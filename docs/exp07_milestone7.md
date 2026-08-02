# EXP07 Milestone 7

Run `python experiments/EXP07/run.py --validate-only` to validate the six upstream arrays and configuration without training. Run without the flag to train the Transformer and write checkpoints, metrics, predictions, reports, TensorBoard events, and publication figures exclusively beneath `outputs/EXP07/`. EXP08 can consume `models/transformer.keras` and the saved predictions/metrics without rerunning prior milestones.
