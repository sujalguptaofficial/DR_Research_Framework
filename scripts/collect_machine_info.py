import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "machine_info"
OUT.mkdir(parents=True, exist_ok=True)


def run(cmd):
    try:
        return subprocess.check_output(
            cmd,
            shell=True,
            text=True,
            stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "Unavailable"


info = {}

info["timestamp"] = datetime.now().isoformat()
info["hostname"] = socket.gethostname()
info["username"] = os.getenv("USER")

info["platform"] = {
    "system": platform.system(),
    "release": platform.release(),
    "version": platform.version(),
    "machine": platform.machine(),
    "processor": platform.processor(),
    "architecture": platform.architecture()[0],
}

info["python"] = {
    "version": sys.version,
    "executable": sys.executable,
}

info["hardware"] = {
    "cpu_brand": run("sysctl -n machdep.cpu.brand_string"),
    "physical_cores": run("sysctl -n hw.physicalcpu"),
    "logical_cores": run("sysctl -n hw.logicalcpu"),
    "memory_bytes": run("sysctl -n hw.memsize"),
    "model": run("sysctl -n hw.model"),
}

info["disk"] = run("df -h")

info["gpu"] = {
    "metal": run("system_profiler SPDisplaysDataType"),
    "cuda": run("python -c \"import torch;print(torch.cuda.is_available())\""),
    "mps": run("python -c \"import torch;print(torch.backends.mps.is_available())\""),
}

info["software"] = {
    "pip": run("pip --version"),
    "git": run("git --version"),
    "timezone": run("date"),
    "locale": run("locale"),
}

info["git"] = {
    "branch": run("git branch --show-current"),
    "commit": run("git rev-parse HEAD"),
    "status": run("git status --short"),
}

(OUT / "machine_info.json").write_text(
    json.dumps(info, indent=4),
    encoding="utf-8"
)

(OUT / "pip_freeze.txt").write_text(
    run("pip freeze"),
    encoding="utf-8"
)

(OUT / "environment_variables.txt").write_text(
    "\n".join(f"{k}={v}" for k, v in sorted(os.environ.items())),
    encoding="utf-8"
)

summary = f"""
==========================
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
{sys.executable}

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

print(f"Machine information written to {OUT}")