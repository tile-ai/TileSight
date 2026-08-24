"""TileLang v0.1.x semantic TIRX decoder for the first GEMM slice."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from math import prod
from typing import Any

from .decoder_registry import (
    TileOpDecodeContext,
    get_registered_tileop_decoder,
    register_tileop_decoder,
)
from .ir_utils import expr_value, ir_value
from .tilelang_compat import (
    build_tileop,
    get_tileop_builder,
    semantic_cuda_arch,
    select_gemm_instruction,
    tilesight_mma_type,
)
from .models import (
    BufferPlan,
    CopyOp,
    CoverageReport,
    DependencyEdge,
    Diagnostic,
    FillOp,
    KernelPlan,
    LaunchPlan,
    LoopPlan,
    MatmulOp,
    OpaqueOp,
    RegionPlan,
    SCHEMA_VERSION,
)


_FOR_KIND = {
    0: "serial",
    1: "parallel",
    2: "vectorized",
    3: "unrolled",
    4: "thread_binding",
}


def _range_plan(buffer_id: str, ranges: Any) -> RegionPlan:
    return RegionPlan(
        buffer_id=buffer_id,
        ranges=tuple((expr_value(item.min), expr_value(item.extent)) for item in ranges),
    )


@register_tileop_decoder("tl.tileop.copy")
def _decode_copy(built: Any, context: TileOpDecodeContext) -> CopyOp:
    src_id = context.add_buffer(built.src, "workspace")
    dst_id = context.add_buffer(built.dst, "workspace")
    return CopyOp(
        id=context.operation_id,
        source_path=context.source_path,
        loop_ids=context.loop_ids,
        source=_range_plan(src_id, built.src_range),
        destination=_range_plan(dst_id, built.dst_range),
        annotations=ir_value(built.annotations),
    )


@register_tileop_decoder("tl.tileop.fill")
def _decode_fill(built: Any, context: TileOpDecodeContext) -> FillOp:
    dst_id = context.add_buffer(built.dst, "workspace")
    return FillOp(
        id=context.operation_id,
        source_path=context.source_path,
        loop_ids=context.loop_ids,
        destination=_range_plan(dst_id, built.region),
        value=ir_value(built.value),
    )


@register_tileop_decoder("tl.tileop.gemm")
def _decode_gemm(built: Any, context: TileOpDecodeContext) -> MatmulOp:
    lhs_id = context.add_buffer(built.a, "workspace")
    rhs_id = context.add_buffer(built.b, "workspace")
    acc_id = context.add_buffer(built.c, "workspace")
    return MatmulOp(
        id=context.operation_id,
        source_path=context.source_path,
        loop_ids=context.loop_ids,
        lhs=_range_plan(lhs_id, built.aRegion.region),
        rhs=_range_plan(rhs_id, built.bRegion.region),
        accumulator=_range_plan(acc_id, built.cRegion.region),
        m=0,
        n=0,
        k=0,
        tile_m=int(ir_value(built.m)),
        tile_n=int(ir_value(built.n)),
        tile_k=int(ir_value(built.k)),
        warp_m=0,
        warp_n=0,
        warp_k=int(ir_value(built.k)),
        transpose_a=bool(ir_value(built.transA)),
        transpose_b=bool(ir_value(built.transB)),
        stage_num=1,
        mma_type=(
            "utcmma_cta1"
            if bool(ir_value(built.isTcgen05))
            else "wgmma"
            if bool(ir_value(built.isWgmma))
            else "wmma"
        ),
    )


def _thread_tag(loop: Any) -> str | None:
    if loop.thread_binding is None:
        return None
    return str(loop.thread_binding.thread_tag)


def _parse_swizzle(value: Any) -> dict[str, Any]:
    if type(value).__name__ == "Call" and getattr(value.op, "name", "") == "tirx.tvm_tuple":
        items = [ir_value(item) for item in value.args]
        if items:
            return {"pattern": items[0], "panel_size": items[1] if len(items) > 1 else None}
    return {"raw": ir_value(value)}


def decode_gemm_plan(snapshot: Any, census: Any, *, kernel_id: str) -> KernelPlan:
    from tvm import tirx
    from tvm.target import Target

    prim_func = snapshot.prim_func
    buffers: dict[str, BufferPlan] = {}
    buffer_objects: dict[str, Any] = {}
    loops: list[LoopPlan] = []
    operations: list[Any] = []
    builder_objects: dict[str, Any] = {}
    schedule_attributes: dict[str, Any] = {}
    diagnostics: list[Diagnostic] = []
    loop_stack: list[str] = []
    top_component_count = 0
    decoded_count = 0
    opaque_count = 0
    unknown_ops: list[str] = []

    output_indices: set[int] = set()
    attrs = prim_func.attrs
    if attrs is not None and attrs.get("tilelang_out_idx") is not None:
        raw_indices = [int(ir_value(item)) for item in attrs["tilelang_out_idx"]]
        size = len(prim_func.params)
        output_indices = {item if item >= 0 else size + item for item in raw_indices}

    def add_buffer(buffer: Any, role: str) -> str:
        name = str(buffer.name)
        buffer_id = name
        if buffer_id in buffers:
            return buffer_id
        buffers[buffer_id] = BufferPlan(
            id=buffer_id,
            name=name,
            shape=tuple(expr_value(item) for item in buffer.shape),
            dtype=str(buffer.dtype),
            scope=str(buffer.scope()),
            role=role,
        )
        buffer_objects[buffer_id] = buffer
        return buffer_id

    for index, param in enumerate(prim_func.params):
        if param in prim_func.buffer_map:
            add_buffer(prim_func.buffer_map[param], "output" if index in output_indices else "input")

    @tirx.functor.visitor
    class DecodeVisitor(tirx.functor.PyStmtExprVisitor):
        def visit_sblock_(self, op: Any) -> None:
            for buffer in op.alloc_buffers:
                add_buffer(buffer, "workspace")
            super().visit_sblock_(op)

        def visit_for_(self, op: Any) -> None:
            loop_id = f"loop_{len(loops):03d}"
            annotation_dict = {
                str(key): ir_value(value) for key, value in op.annotations.items()
            }
            loops.append(
                LoopPlan(
                    id=loop_id,
                    parent_id=loop_stack[-1] if loop_stack else None,
                    kind=_FOR_KIND.get(int(op.kind), f"unknown_{int(op.kind)}"),
                    extent=expr_value(op.extent),
                    thread_tag=_thread_tag(op),
                    annotations=annotation_dict,
                )
            )
            loop_stack.append(loop_id)
            super().visit_for_(op)
            loop_stack.pop()

        def visit_attr_stmt_(self, op: Any) -> None:
            key = str(op.attr_key)
            if key == "threadblock_swizzle_pattern":
                schedule_attributes["threadblock_swizzle"] = _parse_swizzle(op.value)
            else:
                schedule_attributes.setdefault("opaque_attrs", {})[key] = ir_value(op.value)
            super().visit_attr_stmt_(op)

        def visit_evaluate_(self, op: Any) -> None:
            nonlocal top_component_count, decoded_count, opaque_count
            value = op.value
            if isinstance(value, tirx.Call):
                op_name = str(getattr(value.op, "name", value.op))
                if op_name.startswith("tl.tileop.") and op_name != "tl.tileop.region":
                    component_index = top_component_count
                    top_component_count += 1
                    source_path = f"body.tileop[{component_index:03d}]"
                    operation_id = f"op_{component_index:03d}"
                    builder = get_tileop_builder(value)
                    if builder is None:
                        operations.append(
                            OpaqueOp(
                                id=operation_id,
                                source_path=source_path,
                                loop_ids=tuple(loop_stack),
                                original_op_name=op_name,
                                raw_summary={"arg_count": len(value.args), "reason": "missing TLOpBuilder"},
                            )
                        )
                        opaque_count += 1
                        unknown_ops.append(op_name)
                    elif (decoder := get_registered_tileop_decoder(op_name)) is None:
                        operations.append(
                            OpaqueOp(
                                id=operation_id,
                                source_path=source_path,
                                loop_ids=tuple(loop_stack),
                                original_op_name=op_name,
                                raw_summary={
                                    "arg_count": len(value.args),
                                    "reason": "no registered semantic decoder",
                                },
                            )
                        )
                        opaque_count += 1
                        unknown_ops.append(op_name)
                    else:
                        try:
                            built = build_tileop(value)
                            operation = decoder(
                                built,
                                TileOpDecodeContext(
                                    operation_id=operation_id,
                                    source_path=source_path,
                                    loop_ids=tuple(loop_stack),
                                    add_buffer=add_buffer,
                                ),
                            )
                            operations.append(operation)
                            if isinstance(operation, MatmulOp):
                                builder_objects[operation_id] = built
                            decoded_count += 1
                        except Exception as error:
                            operations.append(
                                OpaqueOp(
                                    id=operation_id,
                                    source_path=source_path,
                                    loop_ids=tuple(loop_stack),
                                    original_op_name=op_name,
                                    raw_summary={"decode_error": repr(error)},
                                )
                            )
                            opaque_count += 1
                            unknown_ops.append(op_name)
                            diagnostics.append(
                                Diagnostic(
                                    code="TILEOP_DECODE_FAILED",
                                    severity="error",
                                    message=f"Failed to decode {op_name}: {error}",
                                    source_path=source_path,
                                )
                            )
            super().visit_evaluate_(op)

    DecodeVisitor().visit_stmt(prim_func.body)

    launch_dims: dict[str, int | str] = {
        "blockIdx.x": 1,
        "blockIdx.y": 1,
        "blockIdx.z": 1,
        "threadIdx.x": 1,
        "threadIdx.y": 1,
        "threadIdx.z": 1,
    }
    for loop in loops:
        if loop.thread_tag in launch_dims:
            launch_dims[loop.thread_tag] = loop.extent
    launch = LaunchPlan(
        grid=(launch_dims["blockIdx.x"], launch_dims["blockIdx.y"], launch_dims["blockIdx.z"]),
        block=(launch_dims["threadIdx.x"], launch_dims["threadIdx.y"], launch_dims["threadIdx.z"]),
    )

    matmuls = [item for item in operations if isinstance(item, MatmulOp)]
    copies = [item for item in operations if isinstance(item, CopyOp)]
    updated_operations = list(operations)
    if len(matmuls) == 1:
        matmul = matmuls[0]
        reverse_copy = {item.destination.buffer_id: item.source.buffer_id for item in copies}
        forward_copy = {item.source.buffer_id: item.destination.buffer_id for item in copies}

        def trace(mapping: dict[str, str], start: str) -> str:
            seen: set[str] = set()
            current = start
            while current in mapping and current not in seen:
                seen.add(current)
                current = mapping[current]
            return current

        lhs_root = trace(reverse_copy, matmul.lhs.buffer_id)
        rhs_root = trace(reverse_copy, matmul.rhs.buffer_id)
        out_root = trace(forward_copy, matmul.accumulator.buffer_id)
        lhs_shape = buffers[lhs_root].shape
        rhs_shape = buffers[rhs_root].shape
        out_shape = buffers[out_root].shape
        dimensions_are_static = all(
            isinstance(value, int) for shape in (lhs_shape, rhs_shape, out_shape) for value in shape
        )
        if dimensions_are_static and len(lhs_shape) == len(rhs_shape) == len(out_shape) == 2:
            lhs_m = int(lhs_shape[1] if matmul.transpose_a else lhs_shape[0])
            lhs_k = int(lhs_shape[0] if matmul.transpose_a else lhs_shape[1])
            rhs_k = int(rhs_shape[1] if matmul.transpose_b else rhs_shape[0])
            rhs_n = int(rhs_shape[0] if matmul.transpose_b else rhs_shape[1])
            out_m, out_n = map(int, out_shape)
            if (lhs_m, rhs_n) != (out_m, out_n) or lhs_k != rhs_k:
                diagnostics.append(
                    Diagnostic(
                        code="GEMM_SHAPE_MISMATCH",
                        severity="error",
                        message="GEMM input/output shapes are inconsistent",
                        source_path=matmul.source_path,
                        details={"lhs": lhs_shape, "rhs": rhs_shape, "output": out_shape},
                    )
                )
            else:
                thread_values = [value for value in launch.block if isinstance(value, int)]
                threads = prod(thread_values) if len(thread_values) == 3 else 0
                built = builder_objects[matmul.id]
                try:
                    query_arch = semantic_cuda_arch(snapshot.provenance.target_arch)
                    if query_arch != snapshot.provenance.target_arch:
                        diagnostics.append(
                            Diagnostic(
                                code="SEMANTIC_TARGET_NORMALIZED",
                                severity="info",
                                message=(
                                    f"Used {query_arch} for TileLang semantic GEMM queries; "
                                    f"the exact compile target remains {snapshot.provenance.target_arch}"
                                ),
                                source_path=matmul.source_path,
                            )
                        )
                    target = Target({"kind": "cuda", "arch": query_arch})
                    instruction = select_gemm_instruction(built, threads, target)
                    mma_type = tilesight_mma_type(instruction)
                    m_partitions, n_partitions = built.policy.compute_warp_partition(
                        matmul.tile_m,
                        matmul.tile_n,
                        threads,
                        target,
                        instruction,
                    )
                    stage_num = 1
                    for loop in reversed(loops):
                        if loop.id in matmul.loop_ids and "num_stages" in loop.annotations:
                            stage_num = int(loop.annotations["num_stages"])
                            break
                    resolved = replace(
                        matmul,
                        m=out_m,
                        n=out_n,
                        k=lhs_k,
                        warp_m=matmul.tile_m // int(m_partitions),
                        warp_n=matmul.tile_n // int(n_partitions),
                        stage_num=stage_num,
                        mma_type=mma_type,
                    )
                    updated_operations[updated_operations.index(matmul)] = resolved
                except Exception as error:
                    diagnostics.append(
                        Diagnostic(
                            code="WARP_TILE_RESOLUTION_FAILED",
                            severity="error",
                            message=f"Could not resolve GEMM warp tile: {error}",
                            source_path=matmul.source_path,
                        )
                    )
        else:
            diagnostics.append(
                Diagnostic(
                    code="SYMBOLIC_GEMM_SHAPE_UNSUPPORTED",
                    severity="error",
                    message="The v0 TileSight GEMM bridge requires static rank-2 shapes",
                    source_path=matmul.source_path,
                )
            )
    else:
        diagnostics.append(
            Diagnostic(
                code="GEMM_COUNT_UNSUPPORTED",
                severity="error",
                message=f"The v0 bridge requires exactly one GEMM, found {len(matmuls)}",
            )
        )

    dependencies: list[DependencyEdge] = []
    for left, right in zip(updated_operations, updated_operations[1:]):
        if isinstance(left, OpaqueOp) or isinstance(right, OpaqueOp):
            dependencies.append(
                DependencyEdge(left.id, right.id, "opaque_barrier")
            )
            continue
        left_writes: set[str] = set()
        right_reads: set[str] = set()
        if isinstance(left, FillOp):
            left_writes.add(left.destination.buffer_id)
        elif isinstance(left, CopyOp):
            left_writes.add(left.destination.buffer_id)
        elif isinstance(left, MatmulOp):
            left_writes.add(left.accumulator.buffer_id)
        if isinstance(right, CopyOp):
            right_reads.add(right.source.buffer_id)
        elif isinstance(right, MatmulOp):
            right_reads.update((right.lhs.buffer_id, right.rhs.buffer_id, right.accumulator.buffer_id))
        shared = left_writes & right_reads
        dependencies.append(
            DependencyEdge(
                left.id,
                right.id,
                "raw" if shared else "control",
                next(iter(shared)) if shared else None,
            )
        )

    known_annotations = {"num_stages", "threadblock_swizzle_pattern"}
    unconsumed = sorted(set(census.annotation_key_counts) - known_annotations)
    has_errors = any(item.severity == "error" for item in diagnostics)
    coverage = CoverageReport(
        total_components=top_component_count,
        decoded_components=decoded_count,
        opaque_components=opaque_count,
        unsupported_components=1 if len(matmuls) != 1 or has_errors else 0,
        unknown_op_names=tuple(sorted(set(unknown_ops))),
        unconsumed_annotations=tuple(unconsumed),
        semantic_complete=opaque_count == 0 and not has_errors,
        dependency_complete=opaque_count == 0,
    )
    return KernelPlan(
        schema_version=SCHEMA_VERSION,
        kernel_id=kernel_id,
        provenance=snapshot.provenance,
        launch=launch,
        buffers=tuple(buffers.values()),
        loops=tuple(loops),
        operations=tuple(updated_operations),
        dependencies=tuple(dependencies),
        schedule_attributes=schedule_attributes,
        coverage=coverage,
        diagnostics=tuple(diagnostics),
    )
