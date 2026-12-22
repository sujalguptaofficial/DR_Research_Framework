"""Step 06: Collect sanitized hardware and software runtime metadata."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "machine_info"


def sanitize_paths(text: str) -> str:
    if not text:
        return text
    cleaned = text.replace(str(ROOT), "<repo_root>")
    home = str(Path.home())
    if home:
        cleaned = cleaned.replace(home, "<home>")
    return cleaned


def run_cmd(args: list[str]) -> str:
    try:
        out = subprocess.check_output(
            args,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return sanitize_paths(out) if out else "Unavailable"
    except Exception:
        return "Unavailable"


def collect_installed_packages() -> str:
    pip_out = run_cmd([sys.executable, "-m", "pip", "freeze"])
    if pip_out != "Unavailable":
        return pip_out
    uv_out = run_cmd(["uv", "pip", "freeze", "--python", sys.executable])
    if uv_out != "Unavailable":
        return uv_out
    seen: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name and dist.version:
            seen[name] = f"{name}=={dist.version}"
    return "\n".join(seen[k] for k in sorted(seen, key=str.lower))


def detect_package_manager() -> str:
    pip_ver = run_cmd([sys.executable, "-m", "pip", "--version"])
    if pip_ver != "Unavailable":
        return pip_ver
    uv_ver = run_cmd(["uv", "--version"])
    if uv_ver != "Unavailable":
        return f"{uv_ver} ({sanitize_paths(sys.executable)})"
    return f"importlib.metadata ({sanitize_paths(sys.executable)})"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect sanitized OS, CPU, Python, and package metadata."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT,
        help="Directory where machine_info.json, pip_freeze.txt, and README.txt are written.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tf_devices = run_cmd(
        [
            sys.executable,
            "-c",
            "import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'; "
            "import tensorflow as tf; "
            "print([d.device_type for d in tf.config.list_physical_devices()])",
        ]
    )
    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": "<redacted>",
        "username": "<redacted>",
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "architecture": platform.architecture()[0],
        },
        "python": {
            "version": sys.version,
            "executable": sanitize_paths(sys.executable),
        },
        "hardware": {
            "cpu_brand": run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]),
            "physical_cores": run_cmd(["sysctl", "-n", "hw.physicalcpu"]),
            "logical_cores": run_cmd(["sysctl", "-n", "hw.logicalcpu"]),
            "memory_bytes": run_cmd(["sysctl", "-n", "hw.memsize"]),
            "model": run_cmd(["sysctl", "-n", "hw.model"]),
        },
        "accelerators": {
            "tensorflow_physical_devices": tf_devices,
            "execution_backend": "CPU",
        },
        "software": {
            "package_manager": detect_package_manager(),
            "git": run_cmd(["git", "--version"]),
        },
        "git": {
            "branch": run_cmd(["git", "branch", "--show-current"]),
            "base_commit": run_cmd(["git", "rev-parse", "HEAD"]),
        },
    }

    (out_dir / "machine_info.json").write_text(
        json.dumps(info, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "pip_freeze.txt").write_text(
        collect_installed_packages() + "\n",
        encoding="utf-8",
    )
    summary = (
        "==========================\n"
        "Machine Information\n"
        "==========================\n\n"
        f"Generated UTC: {info['timestamp_utc']}\n"
        f"OS: {platform.platform()}\n"
        f"CPU: {info['hardware']['cpu_brand']}\n"
        f"Machine: {info['hardware']['model']}\n"
        f"Architecture: {info['platform']['architecture']}\n"
        f"Physical Cores: {info['hardware']['physical_cores']}\n"
        f"Logical Cores: {info['hardware']['logical_cores']}\n"
        f"RAM (bytes): {info['hardware']['memory_bytes']}\n"
        f"Python: {sys.version.splitlines()[0]}\n"
        f"TensorFlow Physical Devices: {tf_devices}\n"
        f"Execution Backend: CPU\n"
        "==========================\n"
    )
    (out_dir / "README.txt").write_text(summary, encoding="utf-8")
    print(f"Sanitized machine information written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
