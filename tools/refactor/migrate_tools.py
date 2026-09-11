"""One-time mechanical M5 relocation from the independently reviewed M4 tree."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/tilesight_for_tilelang"


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def definitions(text, names):
    lines = text.splitlines(keepends=True)
    selected = []
    spans = []
    for node in ast.parse(text).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)]) - 1
            selected.append("".join(lines[start:node.end_lineno]).rstrip())
            spans.append((start, node.end_lineno))
    if len(selected) != len(names):
        raise ValueError("definition inventory mismatch")
    for start, end in reversed(spans):
        del lines[start:end]
    return "\n\n\n".join(selected), "".join(lines)


def main():
    original = (ROOT / "tools/tileops_cupti_validation.py").read_text(encoding="utf-8")
    identity_names = {
        "stable_json_digest", "seal_identity_payload", "canonical_call_arguments",
        "canonical_semantic_entry_identity", "_is_prefixed_sha256",
        "build_stable_workload_identity", "build_prediction_identity",
        "build_measurement_evidence_identity", "_validated_identity_payload",
        "validate_stable_workload_identity", "validate_prediction_identity",
        "validate_measurement_evidence_identity", "validation_case_identity",
    }
    body, remaining = definitions(original, identity_names)
    write(SRC / "contracts/identity/workload.py", '"""Canonical existing workload v2/v3, prediction and measurement identities."""\nfrom __future__ import annotations\nimport hashlib\nimport json\nfrom collections.abc import Mapping, Sequence\nfrom typing import Any\n\n' + body)
    body, remaining = definitions(remaining, {"CuptiKernelStatistics"})
    write(SRC / "contracts/runtime/cupti.py", '"""Canonical trace-derived CUPTI statistics; no capture behavior."""\nfrom __future__ import annotations\nfrom dataclasses import dataclass\n\n' + body)
    body, remaining = definitions(remaining, {"ModelCuptiComparison"})
    write(SRC / "contracts/comparison.py", '"""Existing full-kernel comparison record shared by reports and tools."""\nfrom __future__ import annotations\nfrom dataclasses import dataclass\n\n' + body)
    comparison_names = {"compare_model_to_cupti", "duration_band", "comparison_payload", "full_native_model_time"}
    body, remaining = definitions(remaining, comparison_names)
    write(SRC / "report/comparison.py", '"""Single implementation of the existing model/CUPTI comparison arithmetic."""\nfrom __future__ import annotations\nimport math\nfrom dataclasses import asdict\nfrom collections.abc import Mapping\nfrom typing import Any\nfrom tilesight_for_tilelang.contracts.comparison import ModelCuptiComparison\nfrom tilesight_for_tilelang.contracts.runtime.cupti import CuptiKernelStatistics\nfrom tilesight_for_tilelang.contracts.identity.workload import stable_json_digest\n\n' + body)
    imports = ('\nfrom tilesight_for_tilelang.contracts.runtime.cupti import CuptiKernelStatistics\n'
               'from tilesight_for_tilelang.contracts.comparison import ModelCuptiComparison\n'
               'from tilesight_for_tilelang.contracts.identity.workload import ' + ', '.join(sorted(identity_names)) + '\n'
               'from tilesight_for_tilelang.report.comparison import ' + ', '.join(sorted(comparison_names)) + '\n')
    marker = 'from typing import Any\n'
    remaining = remaining.replace(marker, marker + imports, 1)
    modules = {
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
    for package in {name.split('.')[0] for name in modules.values()}:
        write(ROOT / f"tools/{package}/__init__.py", f'"""Repository {package} tooling; not a runtime execution product."""')
    for old, new in modules.items():
        text = remaining if old == "tileops_cupti_validation" else (ROOT / f"tools/{old}.py").read_text(encoding="utf-8")
        text = text.replace('Path(__file__).resolve().parents[1]', 'Path(__file__).resolve().parents[2]')
        text = text.replace("Path(__file__).with_name('large_tileops_cupti_worker.py')", "Path(__file__).resolve().parents[2] / 'tools/large_tileops_cupti_worker.py'")
        for old_import, canonical in modules.items():
            text = text.replace(f"from {old_import} import ", f"from tools.{canonical} import ")
        # Existing pytest -p uses bare plugin names: preserve that module state.
        write(ROOT / ("tools/" + new.replace('.', '/') + '.py'), text)
        wrapper = f'''"""Stable repository entry; implementation is tools.{new}."""
import sys
from pathlib import Path
_root = Path(__file__).resolve().parents[1]
for _path in (_root / "tools", _root / "src", _root):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
if __name__ == "__main__":
    import runpy
    runpy.run_module("tools.{new}", run_name="__main__")
else:
    from importlib import import_module
    _module = import_module("tools.{new}")
    sys.modules[__name__] = _module
'''
        write(ROOT / f"tools/{old}.py", wrapper)


if __name__ == "__main__":
    main()
