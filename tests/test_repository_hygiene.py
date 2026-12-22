"""Repository hygiene tests enforcing zero empty files, sequential layout, and clean prose."""
from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class RepositoryHygieneTests(unittest.TestCase):
    """Ensure every git-tracked file is non-empty, clean of forbidden markers, and syntactically valid."""

    def _tracked_files(self) -> list[Path]:
        raw = subprocess.check_output(
            ["git", "ls-files"],
            cwd=PROJECT_ROOT,
            text=True,
        ).splitlines()
        return [PROJECT_ROOT / rel for rel in raw if rel]

    def test_zero_empty_or_forbidden_binary_files_tracked(self) -> None:
        forbidden_suffixes = {".pkl", ".keras", ".h5", ".npy", ".docx", ".pdf", ".pages"}
        for path in self._tracked_files():
            self.assertTrue(path.is_file(), f"Tracked file missing on disk: {path}")
            self.assertGreater(path.stat().st_size, 0, f"Tracked file is 0 bytes: {path}")
            self.assertNotIn(
                path.suffix.lower(),
                forbidden_suffixes,
                f"Forbidden binary/manuscript artifact tracked in git: {path}",
            )

    def test_no_personal_paths_emojis_or_typographic_dashes_in_tracked_files(self) -> None:
        forbidden_substrings = [
            "/" + "Users/" + "sujal" + "gupta",
            "Mac." + "bbrouter",
            "Sujals-" + "MacBook",
            "sujalguptaofficial-" + "create",
            "\u2014",  # em dash
            "\u2013",  # en dash
            "\u2705",  # check mark emoji
            "\u274c",  # cross mark emoji
            "\u2713",  # check glyph
        ]
        text_suffixes = {".py", ".md", ".yaml", ".yml", ".cff", ".txt", ".json", ".csv", ""}
        for path in self._tracked_files():
            if path.suffix.lower() not in text_suffixes:
                continue
            content = path.read_text(encoding="utf-8")
            for bad in forbidden_substrings:
                self.assertNotIn(
                    bad,
                    content,
                    f"Forbidden token {bad!r} found in tracked file {path.relative_to(PROJECT_ROOT)}",
                )

    def test_sequential_configs_experiments_and_scripts_exist_and_parse(self) -> None:
        for idx in range(1, 13):
            exp_runner = PROJECT_ROOT / "experiments" / f"EXP{idx:02d}" / "run.py"
            self.assertTrue(exp_runner.is_file(), f"Missing runner: {exp_runner}")
            matches = list((PROJECT_ROOT / "configs").glob(f"exp{idx:02d}_*.yaml"))
            self.assertEqual(len(matches), 1, f"Expected 1 config for EXP{idx:02d}, got {matches}")
            parsed = yaml.safe_load(matches[0].read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict)

        script_prefixes = [f"{i:02d}_" for i in range(1, 7)]
        scripts = sorted((PROJECT_ROOT / "scripts").glob("*.py"))
        self.assertEqual(len(scripts), 6)
        for script_path, prefix in zip(scripts, script_prefixes):
            self.assertTrue(script_path.name.startswith(prefix), f"Unexpected script order: {script_path.name}")

        for path in self._tracked_files():
            if path.suffix == ".py":
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_apache_2_license_notice_and_citation_metadata(self) -> None:
        license_text = (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)

        notice_text = (PROJECT_ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("Copyright 2026 Sujal Gupta", notice_text)

        cff = yaml.safe_load((PROJECT_ROOT / "CITATION.cff").read_text(encoding="utf-8"))
        self.assertEqual(cff["license"], "Apache-2.0")
        self.assertEqual(
            cff["repository-code"],
            "https://github.com/sujalguptaofficial/DR_Research_Framework",
        )

    def test_no_ai_writing_tells_in_tracked_documentation(self) -> None:
        banned_re = re.compile(
            r"\b("
            r"delve|delves|delving|underscore|underscores|underscored|underscoring|"
            r"pivotal|crucial|vital|tapestry|testament|realm|landscape|paradigm|catalyst|synergy|"
            r"cornerstone|beacon|interplay|foster|fostering|cultivate|cultivating|"
            r"leverage|leveraging|harness|harnessing|embark|navigate|navigating|"
            r"showcase|showcases|showcasing|illuminate|resonate|resonating|"
            r"spearhead|bolster|multifaceted|nuanced|comprehensive|intricate|seamless|"
            r"robust|dynamic|transformative|paramount|commendable|"
            r"moreover|furthermore|additionally|consequently|nonetheless|"
            r"groundbreaking|renowned|breathtaking|stunning|vibrant|profound|boasts|exemplifies"
            r")\b",
            re.IGNORECASE,
        )
        for path in self._tracked_files():
            if path.suffix.lower() != ".md":
                continue
            hits = sorted({m.group(0).lower() for m in banned_re.finditer(path.read_text(encoding="utf-8"))})
            self.assertEqual(hits, [], f"Banned vocabulary in {path.relative_to(PROJECT_ROOT)}: {hits}")

    def test_exp04_architecture_cli_override_parses(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "experiments/EXP04/run.py"), "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--architecture", proc.stdout)
        self.assertIn("resnet50", proc.stdout)
        self.assertIn("densenet121", proc.stdout)

    def test_numbered_scripts_01_to_06_support_cli_help_and_output_dir(self) -> None:
        scripts = sorted((PROJECT_ROOT / "scripts").glob("0[1-6]_*.py"))
        self.assertEqual(len(scripts), 6)
        for script_path in scripts:
            proc = subprocess.run(
                [sys.executable, str(script_path), "--help"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"{script_path.name} --help failed (exit {proc.returncode}): {proc.stderr}",
            )
            self.assertIn("usage:", proc.stdout.lower(), f"Missing usage output in {script_path.name}")
            self.assertIn("--output-dir", proc.stdout, f"Missing --output-dir option in {script_path.name}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            tmp_out = tmp_root / "isolated_machine_info"
            proc_info = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/06_collect_machine_info.py"),
                    "--output-dir",
                    str(tmp_out),
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc_info.returncode, 0)
            self.assertTrue((tmp_out / "machine_info.json").is_file())
            self.assertTrue((tmp_out / "pip_freeze.txt").is_file())
            self.assertTrue((tmp_out / "README.txt").is_file())

            proc_val = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/04_run_controlled_ablations.py"),
                    "--validate-only",
                    "--output-dir",
                    str(tmp_root / "isolated_exp12"),
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc_val.returncode, 0)

            import numpy as np

            synth_res = tmp_root / "synth_results"
            synth_res.mkdir(parents=True, exist_ok=True)
            rng = np.random.RandomState(42)
            probs = rng.dirichlet(np.ones(5), size=25).astype(np.float32)
            labels = np.tile(np.arange(5, dtype=np.int32), 5)
            np.save(synth_res / "test_probabilities.npy", probs)
            np.save(synth_res / "test_labels.npy", labels)
            fig_out = tmp_root / "isolated_figs"
            proc_figs = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts/05_generate_publication_figures.py"),
                    "--results-dir",
                    str(synth_res),
                    "--output-dir",
                    str(fig_out),
                ],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc_figs.returncode, 0)
            for fname in ("confusion_matrix.png", "roc_curve.png", "precision_recall_curve.png"):
                self.assertTrue((fig_out / "figures" / fname).is_file())
                self.assertGreater((fig_out / "figures" / fname).stat().st_size, 1024)

    def test_machine_info_pip_freeze_is_populated(self) -> None:
        freeze_text = (PROJECT_ROOT / "docs/machine_info/pip_freeze.txt").read_text(encoding="utf-8").strip()
        self.assertNotEqual(freeze_text, "Unavailable")
        lines = [line for line in freeze_text.splitlines() if "==" in line]
        self.assertGreaterEqual(len(lines), 20)
        for required_pkg in ("tensorflow==", "lightgbm==", "scikit-learn==", "imbalanced-learn=="):
            self.assertIn(required_pkg, freeze_text)


if __name__ == "__main__":
    unittest.main()
