"""Source checkout provenance; outside data contracts."""
from __future__ import annotations
import re
import subprocess
from pathlib import Path

def git_source_commit(module_file: str | None) -> str | None:
    """Best-effort source identity for editable/dev installations."""

    if module_file is None:
        return None
    try:
        completed = subprocess.run(
            ["git", "-C", str(Path(module_file).resolve().parent), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    candidate = completed.stdout.strip()
    return candidate.lower() if completed.returncode == 0 and re.fullmatch(r"[0-9a-fA-F]{40}", candidate) else None
