"""Bounded tool relocation gates: identities, startup and frozen inputs."""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAPPING = {
    "tileops_cupti_validation": "compare.cupti",
    "collect_large_tileops_cases": "cases.collect",
    "select_large_tileops_cases": "cases.select",
    "tileops_fixture_source": "cases.fixtures",
    "run_large_tileops_scan": "scan.run",
    "large_tileops_scan_worker": "scan.worker",
    "run_large_tileops_cupti": "capture.run",
    "large_tileops_cupti_worker": "capture.worker",
    "summarize_large_tileops_scan": "compare.scan_summary",
}


@pytest.mark.parametrize("old,new", MAPPING.items())
def test_repository_alias_identity(old, new):
    sys.path.insert(0, str(ROOT / "tools"))
    canonical = importlib.import_module("tools." + new)
    assert importlib.import_module(old) is canonical
    assert importlib.import_module("tools." + old) is canonical


def test_capture_plugin_state_matches_pytest_bare_plugin_name():
    sys.path.insert(0, str(ROOT / "tools"))
    worker = importlib.import_module("tools.capture.worker")
    assert worker.capture is importlib.import_module("tileops_cupti_pytest_plugin")


@pytest.mark.parametrize("script", ["run_large_tileops_scan", "run_large_tileops_cupti", "collect_large_tileops_cases", "select_large_tileops_cases", "large_tileops_scan_worker", "large_tileops_cupti_worker"])
def test_stable_cli_help_never_starts_work(script, tmp_path):
    result = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "tools" / (script + ".py")), "--help"], cwd=tmp_path, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout
    assert not list(tmp_path.iterdir())


def test_identity_comparison_and_statistics_definitions_unchanged():
    old = subprocess.check_output(["git", "show", "f033ff09586b2b01c5604d3ed73a97f374ecd86b:tools/tileops_cupti_validation.py"], cwd=ROOT).decode("utf-8")
    prior = {node.name: node for node in ast.parse(old).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    count = 0
    for relative in ("contracts/identity/workload.py", "contracts/runtime/cupti.py", "contracts/comparison.py", "report/comparison.py"):
        module = ast.parse((ROOT / "src/tilesight_for_tilelang" / relative).read_text(encoding="utf-8"))
        for node in module.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                assert ast.dump(node) == ast.dump(prior[node.name]), node.name
                count += 1
    assert count == 19


def test_current_producer_paths_exist_and_include_real_definitions():
    from tilesight_for_tilelang.coverage_stagef import STAGEF_REQUIRED_PRODUCER_PATHS
    from tools.h200_direct_store_v4_1_inventory import DEPENDENCY_PATHS

    for path in (*STAGEF_REQUIRED_PRODUCER_PATHS, *DEPENDENCY_PATHS.values()):
        assert (ROOT / path).is_file(), path
    assert "src/tilesight_for_tilelang/model/semantics/extract.py" in STAGEF_REQUIRED_PRODUCER_PATHS
    assert "src/tilesight_for_tilelang/contracts/schema/semantic.py" in STAGEF_REQUIRED_PRODUCER_PATHS
    assert DEPENDENCY_PATHS["work_cost_oracle"].as_posix() == "src/tilesight_for_tilelang/model/lowering/costs.py"
    assert DEPENDENCY_PATHS["work_contract_facts"].as_posix() == "src/tilesight_for_tilelang/contracts/work/facts.py"


def test_fixed_ncu_files_keep_frozen_canonical_bytes():
    paths = ("README.md", "preflight.py", "prepared-files.json", "run_comparison.py")
    for name in paths:
        relative = "tools/ncu_gqa_fa3_20260911/" + name
        old = subprocess.check_output(["git", "show", "2357b769:" + relative], cwd=ROOT)
        current = (ROOT / relative).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(current).digest() == hashlib.sha256(old).digest(), name
