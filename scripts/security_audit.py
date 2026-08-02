from pathlib import Path
import re
import hashlib

ROOT = Path.cwd()

SKIP_DIRS = {
    ".git",
    ".venv",
    ".venv-1",
    ".venv-2",
    ".venv-exp04",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
}

SECRET_PATTERNS = {
    "GitHub Token": r"gh[pousr]_[A-Za-z0-9]{30,}",
    "OpenAI Key": r"sk-[A-Za-z0-9]{20,}",
    "AWS Access Key": r"AKIA[0-9A-Z]{16}",
    "Private Key": r"-----BEGIN .*PRIVATE KEY-----",
    "Bearer Token": r"Bearer\s+[A-Za-z0-9\-_\.]+",
    "Password Assignment": r"password\s*=\s*['\"].+?['\"]",
    "API Key": r"api[_-]?key\s*=\s*['\"].+?['\"]",
}

SUSPICIOUS_FILES = {
    ".env",
    ".env.local",
    "id_rsa",
    "id_ed25519",
    "known_hosts",
    "credentials.json",
    "client_secret.json",
}

REPORT = []

print("=" * 70)
print("Repository Security Audit")
print("=" * 70)

for path in ROOT.rglob("*"):

    if any(part in SKIP_DIRS for part in path.parts):
        continue

    if path.is_dir():
        continue

    if path.name in SUSPICIOUS_FILES:
        REPORT.append(f"[WARNING] Suspicious file: {path}")

    try:
        text = path.read_text(errors="ignore")
    except Exception:
        continue

    for name, pattern in SECRET_PATTERNS.items():
        if re.search(pattern, text):
            REPORT.append(f"[WARNING] Possible {name}: {path}")

print("\nSearching for large files (>100 MB)...")

for path in ROOT.rglob("*"):

    if any(part in SKIP_DIRS for part in path.parts):
        continue

    if path.is_file():
        size = path.stat().st_size / (1024 * 1024)
        if size > 100:
            REPORT.append(f"[WARNING] Large file ({size:.1f} MB): {path}")

print("\nSearching for SSH keys...")

for path in ROOT.rglob("*"):

    if any(part in SKIP_DIRS for part in path.parts):
        continue

    if path.name.endswith(".pem") or path.name.endswith(".key"):
        REPORT.append(f"[WARNING] Key file: {path}")

print("\nSearching for machine information...")

machine_info = ROOT / "docs" / "machine_info"

if machine_info.exists():
    REPORT.append("[INFO] Machine information directory exists.")
    REPORT.append("       Review docs/machine_info before publishing.")

print("\nRepository fingerprint:")

sha = hashlib.sha256()

for path in sorted(ROOT.rglob("*")):

    if path.is_file():

        if any(part in SKIP_DIRS for part in path.parts):
            continue

        try:
            sha.update(path.read_bytes())
        except Exception:
            pass

print(sha.hexdigest())

print("\nAudit Results")
print("-" * 70)

if REPORT:
    for item in REPORT:
        print(item)
else:
    print("No obvious security issues detected.")

print("\nReview complete.")