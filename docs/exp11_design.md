# EXP11 Design

EXP11 is strictly read-only. It inventories EXP01 to EXP10 outputs, hashes artifacts, validates milestone presence, copies verified artifacts into `outputs/EXP11/package`, creates a PDF report, and writes a ZIP archive. Missing upstream artifacts are recorded in `validation_report.json`; no experiment is rerun.
