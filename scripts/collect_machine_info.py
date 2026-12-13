import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "machine_info"
OUT.mkdir(parents=True, exist_ok=True)


def sanitize_paths(text: str) -> str:
    if not text:
        return text
    cleaned = text.replace(str(ROOT), "<repo_root>")
    home = str(Path.home())
    if home:
        cleaned = cleaned.replace(home, "<home>")
    return cleaned


def run(args: list[str]) -> str:
    try:
        out = subprocess.check_output(
            args,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return sanitize_paths(out)
    except Exception:
        return "Unavailable"


info = {
    "timestamp": datetime.now().isoformat(),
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
        "cpu_brand": run(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "physical_cores": run(["sysctl", "-n", "hw.physicalcpu"]),
        "logical_cores": run(["sysctl", "-n", "hw.logicalcpu"]),
        "memory_bytes": run(["sysctl", "-n", "hw.memsize"]),
        "model": run(["sysctl", "-n", "hw.model"]),
    },
    "gpu": {
        "cuda": run([sys.executable, "-c", "import torch; print(torch.cuda.is_available())"]),
        "mps": run([sys.executable, "-c", "import torch; print(torch.backends.mps.is_available())"]),
    },
    "software": {
        "pip": run([sys.executable, "-m", "pip", "--version"]),
        "git": run(["git", "--version"]),
        "timezone": run(["date"]),
    },
    "git": {
        "branch": run(["git", "branch", "--show-current"]),
        "commit": run(["git", "rev-parse", "HEAD"]),
        "status": "",
    },
}

(OUT / "machine_info.json").write_text(
    json.dumps(info, indent=4) + "\n",
    encoding="utf-8",
)

(OUT / "pip_freeze.txt").write_text(
    run([sys.executable, "-m", "pip", "freeze"]) + "\n",
    encoding="utf-8",
)

summary = f"""==========================
Machine Information
==========================

Generated:
{info["timestamp"]}

Hostname:
{info["hostname"]}

User:
{info["username"]}

OS:
{platform.platform()}

CPU:
{info["hardware"]["cpu_brand"]}

Machine:
{info["hardware"]["model"]}

Architecture:
{info["platform"]["architecture"]}

Physical Cores:
{info["hardware"]["physical_cores"]}

Logical Cores:
{info["hardware"]["logical_cores"]}

RAM (bytes):
{info["hardware"]["memory_bytes"]}

Python:
{sys.version}

Executable:
{info["python"]["executable"]}

Git:
{info["git"]["commit"]}

Branch:
{info["git"]["branch"]}

Pip:
{info["software"]["pip"]}

Git Version:
{info["software"]["git"]}

CUDA:
{info["gpu"]["cuda"]}

Apple Metal (MPS):
{info["gpu"]["mps"]}

==========================
"""

(OUT / "README.txt").write_text(summary, encoding="utf-8")
print(f"Sanitized machine information written to {OUT}")
