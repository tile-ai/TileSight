"""Print compact semantic signatures for the Stage-7 TileOps kernel fixtures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.reproducers.inspect_tileops_kernel_enumeration import (
    build_discovered_ops,
)
from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle-output", type=Path)
    arguments = parser.parse_args()
    rows = []
    for op in build_discovered_ops():
        op_id = f"{type(op).__module__}.{type(op).__qualname__}"
        if arguments.op and op_id not in arguments.op:
            continue
        for ordinal, kernel in enumerate(op.iter_kernels()):
            builder = kernel.kernel
            specialization = dict(kernel.config)
            value = builder.get_tir(**specialization)
            functions = getattr(value, "functions", None)
            if functions is not None:
                candidates = [
                    item
                    for item in functions.values()
                    if type(item).__name__ == "PrimFunc"
                ]
                if len(candidates) != 1:
                    raise RuntimeError("fixture did not produce one PrimFunc")
                value = candidates[0]
            kernel_id = (
                f"{op_id}::"
                f"{type(kernel).__module__}.{type(kernel).__qualname__}::{ordinal}"
            )
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                value,
                kernel_id=kernel_id,
                target_arch="sm_90a",
                specialization=specialization,
            )
            semantic = bundle.semantic
            if arguments.bundle_output is not None:
                if rows:
                    raise RuntimeError("--bundle-output requires exactly one kernel")
                arguments.bundle_output.parent.mkdir(parents=True, exist_ok=True)
                arguments.bundle_output.write_text(
                    json.dumps(
                        encode_analysis_plan_bundle(bundle),
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            regions = {item.id: item for item in semantic.regions}

            def region_path(region_id, *, _regions=regions):
                path = []
                current = _regions[region_id]
                while current is not None:
                    path.append(
                        {
                            "id": current.id,
                            "kind": current.kind,
                            "actor_hint": current.actor_hint,
                        }
                    )
                    current = (
                        None
                        if current.parent_id is None
                        else _regions[current.parent_id]
                    )
                return list(reversed(path))

            accesses = {item.id: item for item in semantic.accesses}
            buffers = {item.id: item for item in semantic.buffers}
            expressions = {item.id: item for item in semantic.expressions}

            def expression_tree(
                expression_id,
                seen=frozenset(),
                *,
                _expressions=expressions,
                _accesses=accesses,
                _buffers=buffers,
            ):
                if expression_id in seen or expression_id not in _expressions:
                    return {"id": expression_id, "cycle_or_missing": True}
                item = _expressions[expression_id]
                leaf = None
                if item.access_leaf_id is not None:
                    access = _accesses[item.access_leaf_id]
                    buffer = _buffers[access.buffer_id]
                    leaf = {
                        "access_kind": access.access_kind,
                        "buffer": buffer.name,
                        "scope": buffer.scope,
                    }
                return {
                    "id": item.id,
                    "opcode": item.opcode,
                    "literal": item.literal,
                    "leaf": leaf,
                    "operands": [
                        expression_tree(child, seen | {expression_id})
                        for child in item.operand_ids
                    ],
                }
            rows.append(
                {
                    "kernel_id": kernel_id,
                    "operations": [
                        {
                            "id": item.id,
                            "kind": item.kind,
                            "call_identity": item.call_identity,
                            "region_path": region_path(item.region_id),
                            "accesses": [
                                {
                                    "kind": accesses[access_id].access_kind,
                                    "transport": accesses[access_id].requested_transport,
                                    "buffer": buffers[accesses[access_id].buffer_id].name,
                                    "scope": buffers[accesses[access_id].buffer_id].scope,
                                    "role": buffers[accesses[access_id].buffer_id].role,
                                    "shape": buffers[accesses[access_id].buffer_id].shape,
                                }
                                for access_id in item.access_ids
                            ],
                        }
                        for item in semantic.operations
                    ],
                    "loops": [
                        {
                            "id": item.id,
                            "region_id": item.region_id,
                            "kind": item.loop_kind,
                            "trip_count": item.trip_count,
                            "pipeline_stages": item.pipeline_stages,
                            "persistent": item.persistent,
                        }
                        for item in semantic.loops
                    ],
                    "controls": [
                        {
                            "id": item.id,
                            "kind": item.kind,
                            "identity": item.control_identity,
                            "region_id": item.region_id,
                            "true_region_id": item.true_region_id,
                            "false_region_id": item.false_region_id,
                            "token_expr_ids": item.token_expr_ids,
                            "paired_control_ids": item.paired_control_ids,
                        }
                        for item in semantic.controls
                    ],
                    "explicit_dependencies": [
                        {
                            "source": item.source_fact_id,
                            "target": item.target_fact_id,
                            "kind": item.kind,
                            "distance": item.iteration_distance,
                        }
                        for item in semantic.explicit_dependencies
                    ],
                    "control_token_expressions": {
                        item.id: [
                            expression_tree(expression_id)
                            for expression_id in item.token_expr_ids
                        ]
                        for item in semantic.controls
                        if item.token_expr_ids
                    },
                    "coverage": semantic.coverage_state,
                    "diagnostics": [item.code for item in semantic.diagnostics],
                }
            )
    text = json.dumps(rows, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
