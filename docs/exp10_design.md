# EXP10 Design

EXP10 is strictly read-only evaluation. It validates the saved EXP09 test probabilities and labels, computes publication metrics, calibration, confidence/error tables, and reproducibility manifests under `outputs/EXP10`. No model is trained, reloaded for inference, or modified. Grad-CAM and Transformer attention are skipped and recorded when the upstream artifacts do not expose the required image/attention contracts.
