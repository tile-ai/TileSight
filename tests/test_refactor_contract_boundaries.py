"""Structural relocation gates, independent of model numerical expectations."""
import ast
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "src" / "tilesight_for_tilelang" / "contracts"


def test_contracts_only_import_stdlib_and_contracts():
    violations = []
    for path in CONTRACTS.rglob("*.py"):
        module = "tilesight_for_tilelang." + ".".join(path.relative_to(CONTRACTS.parent).with_suffix("").parts)
        package = module.removesuffix(".__init__") if path.name == "__init__.py" else module.rpartition(".")[0]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                target = "." * node.level + (node.module or "")
                targets = [importlib.util.resolve_name(target, package) if node.level else target]
            else:
                continue
            for target in targets:
                if target.split(".")[0] in sys.stdlib_module_names or target == "__future__":
                    continue
                if target == "tilesight_for_tilelang.contracts" or target.startswith("tilesight_for_tilelang.contracts."):
                    continue
                violations.append(f"{path.relative_to(ROOT)}:{node.lineno}: {target}")
    assert violations == []


def test_all_contract_modules_import_without_model_or_optional_dependencies():
    code = """
import importlib, pkgutil, sys
import tilesight_for_tilelang.contracts as contracts
for entry in pkgutil.walk_packages(contracts.__path__, contracts.__name__ + '.'):
    importlib.import_module(entry.name)
unexpected = [n for n in sys.modules if n.startswith(('tilelang', 'tvm', 'torch', 'tilesight.')) or (n.startswith('tilesight_for_tilelang.') and not n.startswith('tilesight_for_tilelang.contracts'))]
assert not unexpected, unexpected
"""
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("old,new,names", [
    ("models", "contracts.core", ["Diagnostic", "FactSource"]),
    ("public_contracts", "contracts.results.profile", ["AdapterProfileReport"]),
    ("report_view", "contracts.report", ["ReportTable", "ReportViewModel"]),
    ("lowering.contracts", "contracts.work", ["InterpretedWork", "LoweringRequest"]),
    ("source_work", "contracts.source.work", ["SourceWorkProjection"]),
    ("source_dag", "contracts.source.assessment", ["SourceDAGAssessment"]),
    ("source_pipeline_periodic", "contracts.source.periodic", ["SourcePeriodicPipeline"]),
    ("source_synchronization", "contracts.source.synchronization", ["SourceSynchronizationPlan"]),
    ("backends.tilesight_h200.operation_costs", "contracts.results.operation", ["PhaseOperationTimingEvidence"]),
    ("backends.tilesight_h200.memory_costs", "contracts.results.source_memory", ["PhaseMemoryTimingEvidence"]),
])
def test_compatibility_imports_reference_authoritative_objects(old, new, names):
    before = importlib.import_module("tilesight_for_tilelang." + old)
    after = importlib.import_module("tilesight_for_tilelang." + new)
    for name in names:
        assert getattr(before, name) is getattr(after, name)
