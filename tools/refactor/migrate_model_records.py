"""M3 relocation of serializable input/evidence records; leave live wrappers."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "tilesight_for_tilelang"


def move(source, target, names, header):
    old, new = ROOT / source, ROOT / target
    if new.exists():
        raise SystemExit(f"refuse overwrite {new}")
    text = old.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    nodes = []
    for node in ast.parse(text).body:
        bound = {node.name} if isinstance(node, (ast.ClassDef, ast.FunctionDef)) else {t.id for t in getattr(node, "targets", ()) if isinstance(t, ast.Name)}
        if bound.intersection(names):
            nodes.append(node)
    assert len(nodes) == len(names), (source, len(nodes), names)
    pieces = []
    for node in nodes:
        start = min([node.lineno, *[d.lineno for d in getattr(node, "decorator_list", ())]]) - 1
        pieces.append("".join(lines[start:node.end_lineno]))
    new.parent.mkdir(parents=True, exist_ok=True)
    init = new.parent / "__init__.py"
    if not init.exists():
        init.write_text('"""Canonical data contracts."""\n', encoding="utf-8")
    new.write_text(header + "\n\n" + "\n\n".join(pieces) + "\n", encoding="utf-8")
    for node in reversed(nodes):
        start = min([node.lineno, *[d.lineno for d in getattr(node, "decorator_list", ())]]) - 1
        del lines[start:node.end_lineno]
    first = next(n for n in ast.parse(text).body if isinstance(n, (ast.Import, ast.ImportFrom)) and not (isinstance(n, ast.ImportFrom) and n.module == "__future__"))
    module = "tilesight_for_tilelang." + target[:-3].replace("/", ".")
    lines.insert(first.lineno - 1, f"from {module} import ({', '.join(names)})\n")
    old.write_text("".join(lines), encoding="utf-8")


BASE = 'from __future__ import annotations\nfrom dataclasses import dataclass, field\nfrom typing import Any, Literal\n'
move("model/values/resolver.py", "contracts/source/inputs.py", ["SourceValueError", "QuantityValue", "ConcreteTensorValue"], '"""Concrete entry values, bounded quantities and their serializable failures."""\n' + BASE)
move("model/lowering/cache.py", "contracts/cache/common.py", ["_text", "_positive_int", "_nonnegative_float", "_positive_float", "_digest", "_unique"], '"""Pure cache record validation helpers."""\nfrom math import isfinite\n')
CACHE = BASE + 'from .. import content_digest\nfrom ..core import Diagnostic\nfrom .common import _text, _positive_int, _nonnegative_float, _positive_float, _digest, _unique\n'
inputs = ["CacheArchitectureSnapshot", "MemoryServiceCapacitySnapshot", "CacheModelConfigSnapshot", "CacheModelAssumptionSnapshot", "CacheProjectionPolicy", "CacheTraversalSnapshot", "CachePhaseAccessWork"]
move("model/lowering/cache.py", "contracts/cache/inputs.py", inputs, '"""Serializable TileSight cache input and policy snapshots."""\n' + CACHE)
move("model/lowering/cache.py", "contracts/cache/evidence.py", ["CacheAccessBinding", "AccessCostOwnership", "MemoryResourceCostOwnership", "CacheProjectionReport", "MemoryTrafficEvidence", "AccessCacheEvidence", "MemoryHierarchyEvidence"], '"""Serializable cache projection and traffic evidence."""\n' + CACHE + 'from .inputs import ' + ', '.join(inputs) + '\n')
move("model/backends/tilesight/native.py", "contracts/results/native.py", ["NATIVE_PROJECTION_SCHEMA_VERSION", "NativeProjectionStatus", "AxisMultiplicityEvidence", "SourceRegionEvidence", "PhaseTimingBinding", "SourceRegionProjection", "ScenarioLatencyResult", "PersistentAssignmentEvidence", "GuardedAlternativeEvidence", "PersistentCompositionEvidence", "PersistentAssignmentProjection", "PersistentClassTiming"], '"""Serializable native-model evidence, without official execution objects."""\n' + BASE)
move("model/backends/tilesight/periodic.py", "contracts/results/periodic.py", ["PERIODIC_PROJECTION_SCHEMA_VERSION", "PeriodicProjectionStatus", "CombinedResourceTimingEvidence", "CombinedPhaseTimingEvidence", "PeriodicDependencyEvidence", "PeriodicTokenBufferEvidence", "PeriodicResourceOrderEvidence"], '"""Serializable periodic timing/dependency evidence, without live DAGs."""\n' + BASE)
move("model/backends/tilesight/composite.py", "contracts/results/composite.py", ["COMPOSITE_PROJECTION_SCHEMA_VERSION", "CompositeStatus", "CompositeContractEvidence"], '"""Composite matching evidence; live result wrappers belong to the model."""\n' + BASE)
move("model/backends/tilesight/source_pipeline.py", "contracts/results/finite_pipeline.py", ["FinitePipelineSchedule"], '"""Finite constructive schedule records."""\nfrom dataclasses import dataclass\n')
