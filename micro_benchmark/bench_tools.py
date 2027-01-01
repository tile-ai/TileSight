"""Helpers shared by run_nvidia.py, run_amd.py, and run_p2p.py."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess

HERE = Path(__file__).resolve().parent


class Unavailable(RuntimeError):
    """An optional dependency or supported device arrangement is unavailable."""


def positive(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def block_counts(value: str) -> list[int]:
    try:
        counts = list(dict.fromkeys(int(item) for item in value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated positive block counts") from exc
    if not counts or any(n <= 0 or n > 2147483647 for n in counts):
        raise argparse.ArgumentTypeError("block counts must be positive CUDA grid sizes")
    return counts


def execute(command: list[str], log: Path, timeout: int, env: dict | None = None) -> str:
    """Keep raw output and terminate a launcher's whole process group on timeout."""
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, env=env, cwd=HERE, start_new_session=True)
    try:
        output, _ = proc.communicate(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        output, _ = proc.communicate()
        log.write_text(output)
        if isinstance(exc, KeyboardInterrupt):
            raise
        raise RuntimeError(f"Timeout after {timeout}s; see {log}") from exc
    log.write_text(output)
    if proc.returncode:
        if "error while loading shared libraries" in output:
            raise Unavailable(f"Required shared library unavailable; see {log}")
        raise RuntimeError(f"Exit {proc.returncode}; see {log}")
    return output


def write_report(report: dict, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
