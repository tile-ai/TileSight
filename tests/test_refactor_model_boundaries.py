"""M3 module identity, resource lookup and model-layer ownership gates."""
import ast
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("old,new", [
    ("source_profile", "model.api"),
    ("source_dag", "model.analysis"),
    ("source_work", "model.work.source"),
    ("source_pipeline", "model.graph.pipeline"),
    ("workload_values", "model.values.resolver"),
    ("lowering.work", "model.lowering.work"),
    ("compute_expression_graph", "model.work.expressions"),
    ("lowering.cache", "model.lowering.cache"),
    ("backends.tilesight_h200.native", "model.backends.tilesight.native"),
    ("backends.tilesight_h200.operation_costs", "model.backends.tilesight.operation_costs"),
])
def test_old_and_canonical_children_share_one_module_in_both_orders(old, new):
    code = """
import importlib, sys
sys.path.insert(0, sys.argv[1])
a = importlib.import_module('tilesight_for_tilelang.' + sys.argv[2])
b = importlib.import_module('tilesight_for_tilelang.' + sys.argv[3])
assert a is b
"""
    for first, second in ((old, new), (new, old)):
        result = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT / "src"), first, second], capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, result.stderr


def test_expression_graph_has_one_contract_definition():
    from tilesight_for_tilelang.contracts.work.expressions import ComputeExpressionGraph
    from tilesight_for_tilelang.model.work import expressions
    assert expressions.ComputeExpressionGraph is ComputeExpressionGraph
    assert ComputeExpressionGraph.__module__ == "tilesight_for_tilelang.contracts.work.expressions"


def test_calibration_paths_still_locate_checkout_resources():
    from tilesight_for_tilelang.model.lowering.costs import default_work_cost_profile_path
    from tilesight_for_tilelang.model.lowering.direct_access_cost import default_direct_store_v4_pack_path
    assert default_work_cost_profile_path() == ROOT / "calibration_packs/h200-sm90a-1500mhz-work-v1/manifest.json"
    assert default_direct_store_v4_pack_path() == ROOT / "calibration_packs/h200-sm90a-1500mhz-direct-store-v4/manifest.json"


def test_model_does_not_import_renderers_or_cli():
    forbidden = {"report", "report_view", "source_report_view", "report_html", "report_renderers", "cli", "source_cli", "cli_render", "cli_worker"}
    violations = []
    for path in (ROOT / "src/tilesight_for_tilelang/model").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                if module.startswith("tilesight_for_tilelang.") and module.split(".")[1] in forbidden:
                    violations.append(f"{path}:{node.lineno}: {module}")
    assert violations == []
