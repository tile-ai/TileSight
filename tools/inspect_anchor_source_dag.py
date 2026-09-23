"""Inspect the source DAG for one checked-in anchor-manifest case."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
    _primfunc,
    _resolve_symbol,
)
from tilesight_for_tilelang.backends.tilesight_h200 import (
    bind_source_memory_costs,
    bind_source_operation_costs,
    model_source_native_latency,
)
from tilesight_for_tilelang.source_dag import build_source_dag


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case_id")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("tests/fixtures/historical-baselines/dag-lowering-anchor-manifest-v2.json"),
    )
    parser.add_argument("--costs", action="store_true")
    parser.add_argument("--bindings", type=Path)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    case = next(item for item in manifest["cases"] if item["case_id"] == args.case_id)
    builder = _resolve_symbol(case["factory_symbol"])(
        *case["factory_args"], **case["factory_kwargs"]
    )
    prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
    source = build_source_dag(
        prim_func,
        kernel_id=case["case_id"],
        target_arch=manifest["environment"]["target_arch"],
        specialization=case["get_tir_kwargs"],
    )
    graph = source.graph
    semantic = source.bundle.semantic
    result = {
        "assessment": asdict(source.assessment),
        "launch": None if semantic.launch is None else asdict(semantic.launch),
        "loops": [asdict(item) for item in semantic.loops],
        "axes": [asdict(item) for item in semantic.axes],
        "expressions": [asdict(item) for item in semantic.expressions],
        "periodic_annotations": [asdict(item) for item in graph.periodic_annotations],
        "actors": [asdict(item) for item in graph.actors],
        "phases": [asdict(item) for item in graph.phases],
        "execution_regions": [asdict(item) for item in graph.execution_regions],
    }
    if args.costs:
        bindings = dict(case["get_tir_kwargs"])
        if args.bindings is not None:
            bindings.update(json.loads(args.bindings.read_text(encoding="utf-8")))
        operation = bind_source_operation_costs(
            source,
            parameter_bindings=bindings,
        )
        memory = bind_source_memory_costs(source, parameter_bindings=bindings)
        result["operation_costs"] = operation.payload()
        result["memory_costs"] = memory.payload()
    if args.native:
        result["native"] = model_source_native_latency(
            source,
            parameter_bindings=case["get_tir_kwargs"],
        ).payload()
    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=lambda value: dict(value) if isinstance(value, Mapping) else str(value),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
