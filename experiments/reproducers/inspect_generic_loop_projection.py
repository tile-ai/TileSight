"""Print the structural loop/dependency projection for one TileOps fixture."""

from __future__ import annotations

from experiments.reproducers.gate_dag_lowering_stage1_semantics import _primfunc
from experiments.reproducers.inspect_tileops_kernel_enumeration import (
    build_kernel_scan_fixtures,
)
from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver


def main() -> None:
    fixture = next(
        item
        for item in build_kernel_scan_fixtures()
        if type(item.op).__module__ + "." + type(item.op).__qualname__
        == "tileops.ops.gemm.GemmOp"
    )
    kernel = next(iter(fixture.op.iter_kernels()))
    specialization = dict(kernel.config)
    prim_func = _primfunc(kernel.kernel.get_tir(**specialization))
    _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
        prim_func,
        kernel_id="inspect.generic.gemm",
        target_arch="sm_90a",
        specialization=specialization,
    )
    projection = SemanticStructuralDeriver().derive(semantic=bundle.semantic)
    operations = {item.id: item for item in bundle.semantic.operations}
    accesses = {item.id: item for item in bundle.semantic.accesses}
    buffers = {item.id: item for item in bundle.semantic.buffers}
    phases = {item.phase_id: item for item in projection.phases}
    loops = {item.id: item for item in bundle.semantic.loops}
    axes = {item.id: item for item in bundle.semantic.axes}

    print("LOOPS")
    for item in bundle.semantic.loops:
        axis = axes.get(item.axis_id)
        print(
            item.id,
            item.loop_kind,
            item.trip_count,
            None if axis is None else (axis.name, axis.kind, axis.binding_tag),
        )
    print("DESCRIPTORS")
    for item in projection.periodic_descriptors:
        print(item.descriptor_id, item.source_loop_ids, item.phase_ids)
    print("PHASES")
    for phase in projection.phases:
        operation = operations[phase.operation_ids[0]]
        access_summary = []
        for access_id in (*phase.read_access_ids, *phase.write_access_ids):
            access = accesses[access_id]
            buffer = buffers[access.buffer_id]
            access_summary.append((access.access_kind, buffer.name, buffer.scope))
        print(
            phase.phase_id,
            operation.kind,
            operation.call_identity,
            phase.actor_hint_ids,
            access_summary,
        )
    print("CROSS-LOOP DEPENDENCIES")
    for item in projection.dependencies:
        source_hints = set(phases[item.source_phase_id].actor_hint_ids) & set(loops)
        target_hints = set(phases[item.target_phase_id].actor_hint_ids) & set(loops)
        if source_hints != target_hints:
            print(
                item.dependency_id,
                item.kind,
                item.source_phase_id,
                tuple(sorted(source_hints)),
                "->",
                item.target_phase_id,
                tuple(sorted(target_hints)),
            )


if __name__ == "__main__":
    main()
