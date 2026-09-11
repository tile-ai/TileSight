"""Read-only pytest collection inventory; never invokes a test/kernel."""
from __future__ import annotations

import argparse
import dataclasses
import json
import hashlib
import inspect
import math
import subprocess
from pathlib import Path

import pytest


def encode(value):
    if type(value) is float and not math.isfinite(value):
        return {'type': 'nonfinite_float', 'value': repr(value)}
    if value is None or type(value) in (str, int, float, bool):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {"type": type(value).__qualname__, **encode(dataclasses.asdict(value))}
    if isinstance(value, dict):
        return {str(k): encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    if callable(value) and hasattr(value, '__qualname__'):
        return {'type': type(value).__qualname__, 'module': value.__module__, 'qualname': value.__qualname__}
    return {"type": type(value).__qualname__, "repr": repr(value)}


class Collector:
    def __init__(self, output):
        self.output = output
        self.errors = []

    def pytest_collectreport(self, report):
        if report.failed:
            self.errors.append({"nodeid": report.nodeid, "error": str(report.longrepr)})

    def pytest_collection_finish(self, session):
        from tileops_fixture_source import describe_fixture, canonical_test_id
        from run_large_tileops_scan import source_hash

        rows = []
        for item in session.items:
            path = Path(item.path)
            source = describe_fixture(path, tileops_root=Path.cwd(), adapter_root=Path(__file__).resolve().parents[1])
            rows.append({"nodeid": canonical_test_id(source, item.nodeid), 'pytest_nodeid': item.nodeid,
                         "parameters": encode(getattr(getattr(item, "callspec", None), "params", {})),
                         "test_source": source,
                         "markers": [m.name for m in item.iter_markers()]})
        self.output.parent.mkdir(parents=True, exist_ok=True)
        revision = subprocess.check_output(['git', '-C', str(Path.cwd()), 'rev-parse', 'HEAD'], text=True).strip()
        if subprocess.check_output(['git', '-C', str(Path.cwd()), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
            raise ValueError('cannot collect a modified TileOps checkout')
        self.output.write_text(json.dumps({"tests": rows, "collection_errors": self.errors,
                                          'tileops_revision': revision,
                                          'tileops_test_sources_sha256': source_hash(Path.cwd() / 'tests')},
                                         ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    raise SystemExit(pytest.main(["--collect-only", "-q", *remaining], plugins=[Collector(args.output)]))
