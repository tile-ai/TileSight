"""One-time mechanical relocation of serializable source/result records."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "tilesight_for_tilelang"


def move(source, target, names, header):
    old = ROOT / source
    new = ROOT / target
    if new.exists():
        raise SystemExit(f"refuse overwrite: {new}")
    text = old.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    tree = ast.parse(text)
    nodes = []
    for node in tree.body:
        bound = {node.name} if isinstance(node, (ast.ClassDef, ast.FunctionDef)) else {
            t.id for t in getattr(node, "targets", ()) if isinstance(t, ast.Name)
        }
        if bound.intersection(names):
            nodes.append(node)
    assert len(nodes) == len(names), (source, len(nodes), names)
    pieces = []
    for node in nodes:
        start = min([node.lineno, *[d.lineno for d in getattr(node, "decorator_list", ())]]) - 1
        pieces.append("".join(lines[start:node.end_lineno]))
    new.parent.mkdir(parents=True, exist_ok=True)
    new.write_text(header + "\n\n" + "\n\n".join(pieces) + "\n", encoding="utf-8")
    for node in reversed(nodes):
        start = min([node.lineno, *[d.lineno for d in getattr(node, "decorator_list", ())]]) - 1
        del lines[start:node.end_lineno]
    # Place imports after the future import (if any), before normal imports.
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    first = next(n for n in imports if not (isinstance(n, ast.ImportFrom) and n.module == "__future__"))
    assert first.lineno < min(n.lineno for n in nodes)
    module = "tilesight_for_tilelang." + target[:-3].replace("/", ".")
    lines.insert(first.lineno - 1, f"from {module} import ({', '.join(names)})\n")
    old.write_text("".join(lines), encoding="utf-8")


move("source_work.py", "contracts/source/work.py", ["SourceWorkPhase", "WorkAccountingDisposition", "SourceWorkProjection"],
     '"""Architecture-independent source Work records; no interpreter."""\nfrom __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Literal\nfrom ..work import InterpretedWork, WorkDomainOwnership, MultiplicityLedger')
move("source_dag.py", "contracts/source/assessment.py", ["SourceDAGStatus", "PeriodicReadinessStatus", "SourceDAGAssessment", "PeriodicReadiness"],
     '"""Serializable source closure assessment, separate from live SourceDAG."""\nfrom __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Literal')
move("source_value_analysis.py", "contracts/source/values.py", ["QuantityResolution", "WorkloadValueAnalysis"],
     '"""Input-value selection evidence; no value evaluator."""\nfrom dataclasses import asdict, dataclass\nfrom typing import Any')
move("source_pipeline_periodic.py", "contracts/source/periodic.py", ["PipelineCoordinate", "FoldedPipelineNode", "FoldedPipelineEdge", "SourcePeriodicPipeline"],
     '"""Finite-pipeline folding evidence; no schedule construction."""\nfrom dataclasses import dataclass')
move("backends/tilesight_h200/operation_costs.py", "contracts/results/operation.py", ["OperationCostStatus", "OPERATION_COST_SCHEMA_VERSION", "DTypeNormalizationEvidence", "ThroughputBindingEvidence", "ResourceServiceEvidence", "OperationProjectionEvidence", "PhaseOperationTimingEvidence"],
     '"""Serializable operation cost evidence, without live TileSight Timing."""\nfrom __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Any, Literal')
move("backends/tilesight_h200/memory_costs.py", "contracts/results/source_memory.py", ["MemoryCostStatus", "MEMORY_COST_SCHEMA_VERSION", "CacheAccessTimingEvidence", "MemoryResourceServiceEvidence", "PhaseMemoryTimingEvidence", "MemoryAccessDisposition"],
     '"""Serializable source memory cost evidence; no cache model execution."""\nfrom __future__ import annotations\nfrom dataclasses import dataclass\nfrom typing import Any, Literal')
