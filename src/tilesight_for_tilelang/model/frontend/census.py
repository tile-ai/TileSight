"""Full-tree census for semantic TIRX snapshots."""

from __future__ import annotations

from collections import Counter
from typing import Any

from tilesight_for_tilelang.model.frontend.ir import ir_value
from tilesight_for_tilelang.model.frontend.occurrence import OccurrenceIndex
from tilesight_for_tilelang.contracts.core import CensusReport, IRComponentOccurrence, IRSnapshot, SCHEMA_VERSION


def census_snapshot(snapshot: IRSnapshot, *, occurrence_index: OccurrenceIndex | None = None) -> CensusReport:
    from tvm import tirx

    occurrence_index = occurrence_index or OccurrenceIndex(snapshot.prim_func.body)

    node_types: Counter[str] = Counter()
    call_ops: Counter[str] = Counter()
    annotation_keys: Counter[str] = Counter()
    memory_scopes: Counter[str] = Counter()
    occurrences: list[IRComponentOccurrence] = []
    buffers_seen: set[str] = set()

    def add_buffer(buffer: Any) -> None:
        key = f"{buffer.name}:{buffer.scope()}:{','.join(map(str, buffer.shape))}"
        if key not in buffers_seen:
            buffers_seen.add(key)
            memory_scopes[str(buffer.scope())] += 1

    for buffer in snapshot.prim_func.buffer_map.values():
        add_buffer(buffer)

    def visit(node: Any, source_path: str) -> None:
        node_type = type(node).__name__
        node_types[node_type] += 1
        op_name = None
        summary: dict[str, Any] = {}

        if isinstance(node, tirx.Call):
            op_name = str(getattr(node.op, "name", node.op))
            call_ops[op_name] += 1
            summary["arg_count"] = len(node.args)
        if isinstance(node, tirx.For):
            summary.update(
                kind=int(node.kind),
                extent=ir_value(node.extent),
                thread_tag=(
                    str(node.thread_binding.thread_tag)
                    if node.thread_binding is not None
                    else None
                ),
            )
        if isinstance(node, tirx.SBlock):
            for buffer in node.alloc_buffers:
                add_buffer(buffer)
        annotations = getattr(node, "annotations", None)
        if annotations:
            for key in annotations.keys():
                annotation_keys[str(key)] += 1
        if isinstance(node, tirx.AttrStmt):
            annotation_keys[str(node.attr_key)] += 1

        occurrences.append(
            IRComponentOccurrence(
                source_path=source_path,
                node_type=node_type,
                op_name=op_name,
                field_summary=summary,
            )
        )
    for record in occurrence_index.records:
        visit(record.node, record.path)
    return CensusReport(
        schema_version=SCHEMA_VERSION,
        node_type_counts=dict(sorted(node_types.items())),
        call_op_counts=dict(sorted(call_ops.items())),
        annotation_key_counts=dict(sorted(annotation_keys.items())),
        memory_scope_counts=dict(sorted(memory_scopes.items())),
        occurrences=tuple(occurrences),
    )
