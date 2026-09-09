"""Inspect the source-only DAG for one explicit Python kernel entry."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from tilesight_for_tilelang.entry import resolve_kernel_entry
from tilesight_for_tilelang.models import KernelEntry
from tilesight_for_tilelang.phase_facts import PhaseFactIndex
from tilesight_for_tilelang.source_dag import build_source_dag


def _mapping(value: str) -> dict[str, object]:
    loaded = json.loads(value)
    if type(loaded) is not dict:
        raise argparse.ArgumentTypeError("expected one JSON object")
    return loaded


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("function")
    parser.add_argument("--factory-args", type=_mapping, default={})
    parser.add_argument("--specialization", type=_mapping, default={})
    parser.add_argument("--prim-func-name")
    parser.add_argument("--kernel-id", default="kernel")
    args = parser.parse_args()
    resolved = resolve_kernel_entry(
        KernelEntry(
            file=args.file,
            function=args.function,
            factory_args=args.factory_args,
            specialization=args.specialization,
            prim_func_name=args.prim_func_name,
        )
    )
    source_dag = build_source_dag(
        resolved.prim_func,
        kernel_id=args.kernel_id,
        specialization=args.specialization,
        source_ref=resolved.artifact.canonical_file,
    )
    graph = source_dag.graph
    phase_index = PhaseFactIndex.build(source_dag.bundle)
    result = {
        "entry": asdict(resolved.artifact),
        "assessment": asdict(source_dag.assessment),
        "phases": [
            {
                "id": view.phase_id,
                "actor": view.actor.role,
                "completion": [
                    item.requested_completion_semantics
                    for item in view.candidate_actions
                ],
                "direct_operation_ids": [
                    item.id
                    for item in view.semantic_operations
                    if item.id in view.direct_semantic_fact_ids
                ],
                "relevant_operations": [
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "call": item.call_identity,
                    }
                    for item in view.semantic_operations
                ],
            }
            for view in phase_index.views()
        ],
        "dependencies": [
            {
                "source": item.source_phase_id,
                "target": item.target_phase_id,
                "kind": item.kind,
                "iteration_distance": item.iteration_distance,
            }
            for item in graph.dependencies
        ],
        "periodic_regions": [
            {
                "id": item.id,
                "resolved_region_id": item.resolved_region_id,
                "iterations": item.iterations,
                "stages": item.stages,
                "semantic_loop_ids": item.semantic_loop_ids,
                "phase_ids": next(
                    region.phase_ids
                    for region in graph.execution_regions
                    if region.id == item.resolved_region_id
                ),
            }
            for item in graph.periodic_annotations
        ],
        "pipeline_buffers": [
            {
                "id": item.id,
                "buffers": item.semantic_buffer_ids,
                "producers": item.producer_phase_ids,
                "consumers": item.consumer_phase_ids,
                "capacity": item.capacity,
            }
            for item in graph.pipeline_buffers
        ],
        "resource_orders": [
            {
                "id": item.id,
                "resource": item.resource,
                "phases": item.phase_ids,
                "policy": item.policy,
            }
            for item in graph.resource_orders
        ],
        "diagnostic_codes": [item.code for item in graph.diagnostics],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if source_dag.assessment.status == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
