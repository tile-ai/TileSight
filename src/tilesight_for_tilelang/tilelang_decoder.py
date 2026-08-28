"""TileLang v0.1.x semantic TIRX decoder for primitive kernel graphs."""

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
from .identity import stable_plan_id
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
    ElementwiseOp,
    FillOp,
    KernelPlan,
    LaunchPlan,
    LoopPlan,
    MatmulOp,
    OpaqueOp,
    ReductionOp,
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


_CONTROL_CALL_KINDS = {
    "tl.set_max_nreg": "register_allocation_hint",
    "tl.mbarrier_wait_parity": "barrier_wait",
    "tirx.ptx_arrive_barrier": "barrier_arrive",
    "tl.wait_wgmma": "wgmma_wait",
    "tl.warpgroup_fence_operand": "warpgroup_operand_fence",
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
        stable_id=context.stable_id,
    )


@register_tileop_decoder("tl.tileop.tma_copy")
def _decode_tma_copy(built: Any, context: TileOpDecodeContext) -> CopyOp:
    """Decode explicit TMA with the same semantic regions as a copy.

    The TMA engine and barrier annotations are retained on the CopyOp; actor,
    resource and synchronization interpretation belongs to the schedule layer.
    """

    return _decode_copy(built, context)


@register_tileop_decoder("tl.tileop.fill")
def _decode_fill(built: Any, context: TileOpDecodeContext) -> FillOp:
    dst_id = context.add_buffer(built.dst, "workspace")
    return FillOp(
        id=context.operation_id,
        source_path=context.source_path,
        loop_ids=context.loop_ids,
        destination=_range_plan(dst_id, built.region),
        value=ir_value(built.value),
        stable_id=context.stable_id,
    )


@register_tileop_decoder("tl.tileop.gemm")
def _decode_gemm(built: Any, context: TileOpDecodeContext) -> MatmulOp:
    lhs_id = context.add_buffer(built.a, "workspace")
    rhs_id = context.add_buffer(built.b, "workspace")
    acc_id = context.add_buffer(built.c, "workspace")
    stage_candidates: list[int] = []
    for buffer, region in (
        (built.a, built.aRegion.region),
        (built.b, built.bRegion.region),
    ):
        shape = tuple(expr_value(item) for item in buffer.shape)
        ranges = tuple((expr_value(item.min), expr_value(item.extent)) for item in region)
        if (
            len(shape) >= 3
            and len(ranges) == len(shape)
            and isinstance(shape[0], int)
            and shape[0] > 1
            and ranges[0][1] == 1
        ):
            stage_candidates.append(shape[0])
    stage_num = stage_candidates[0] if stage_candidates and len(set(stage_candidates)) == 1 else 1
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
        stage_num=stage_num,
        mma_type=(
            "utcmma_cta1"
            if bool(ir_value(built.isTcgen05))
            else "wgmma"
            if bool(ir_value(built.isWgmma))
            else "wmma"
        ),
        stable_id=context.stable_id,
    )


@register_tileop_decoder("tl.tileop.wgmma_gemm")
def _decode_wgmma_gemm(built: Any, context: TileOpDecodeContext) -> MatmulOp:
    """Decode TileLang's explicit asynchronous WGMMA semantic operator."""

    return _decode_gemm(built, context)


_REDUCE_TYPES = {
    0: "sum",
    1: "abssum",
    2: "max",
    3: "min",
    4: "absmax",
    5: "bitand",
    6: "bitor",
    7: "bitxor",
}


@register_tileop_decoder("tl.tileop.reduce")
def _decode_reduce(built: Any, context: TileOpDecodeContext) -> ReductionOp:
    src_id = context.add_buffer(built.src, "workspace")
    dst_id = context.add_buffer(built.dst, "workspace")
    dim = int(ir_value(built.dim))
    source_shape = tuple(expr_value(item) for item in built.src.shape)
    reduction_extent = source_shape[dim]
    dst_region = _range_plan(dst_id, built.dstRegion.region)
    output_extents = tuple(extent for _minimum, extent in dst_region.ranges)
    output_elements: int | str = (
        prod(int(item) for item in output_extents)
        if all(isinstance(item, int) for item in output_extents)
        else "*".join(str(item) for item in output_extents)
    )
    reduce_type = int(ir_value(built.type.type))
    clear = bool(ir_value(built.clear))
    return ReductionOp(
        id=context.operation_id,
        source_path=context.source_path,
        loop_ids=context.loop_ids,
        source=_range_plan(src_id, built.srcRegion.region),
        destination=dst_region,
        reducer=_REDUCE_TYPES.get(reduce_type, f"unknown_{reduce_type}"),
        reduction_extent=reduction_extent,
        output_elements=output_elements,
        cross_thread=None,
        reads_destination=not clear,
        attributes={
            "dim": dim,
            "clear": clear,
            "batch": int(ir_value(built.batch)),
            "nan_propagate": bool(ir_value(built.nan_propagate)),
            "execution_scope_status": "requires_layout_or_lowering_enrichment",
        },
        stable_id=context.stable_id,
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


def decode_kernel_plan(snapshot: Any, census: Any, *, kernel_id: str) -> KernelPlan:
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
    stable_loop_stack: list[str] = []
    stable_id_counts: dict[str, int] = defaultdict(int)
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
            stable_id=stable_plan_id(
                "buffer",
                {
                    "name": name,
                    "shape": tuple(expr_value(item) for item in buffer.shape),
                    "dtype": str(buffer.dtype),
                    "scope": str(buffer.scope()),
                },
            ),
        )
        buffer_objects[buffer_id] = buffer
        return buffer_id

    for index, param in enumerate(prim_func.params):
        if param in prim_func.buffer_map:
            add_buffer(prim_func.buffer_map[param], "output" if index in output_indices else "input")

    def full_region(buffer_id: str, buffer: Any) -> RegionPlan:
        return RegionPlan(
            buffer_id,
            tuple((0, expr_value(extent)) for extent in buffer.shape),
        )

    def unique_stable_id(namespace: str, fingerprint: Any) -> str:
        base = stable_plan_id(
            namespace,
            fingerprint,
            parent_ids=tuple(stable_loop_stack),
        )
        duplicate_index = stable_id_counts[base]
        stable_id_counts[base] += 1
        return base if duplicate_index == 0 else f"{base}#{duplicate_index}"

    def referenced_buffers(node: Any) -> tuple[str, ...]:
        found: dict[str, None] = {}

        def visit(value: Any) -> bool:
            if isinstance(value, tirx.BufferLoad):
                found.setdefault(add_buffer(value.buffer, "workspace"), None)
            return True

        tirx.stmt_functor.pre_order_visit(node, visit)
        return tuple(found)

    def decode_store_expression(
        store: Any,
        operation_id: str,
        stable_id: str,
        source_path: str,
    ) -> ElementwiseOp:
        load_buffers: dict[str, Any] = {}
        expression_ops: list[str] = []
        scalar_flops = 0
        sfu_ops = 0
        arithmetic_nodes = {
            "Add": "add",
            "Sub": "subtract",
            "Mul": "multiply",
            "Div": "divide",
            "FloorDiv": "floor_divide",
            "FloorMod": "modulo",
            "Max": "max",
            "Min": "min",
            "Select": "select",
        }
        sfu_names = ("exp", "exp2", "log", "log2", "tanh", "sigmoid", "sqrt", "rsqrt")

        def visit_expression(node: Any) -> bool:
            nonlocal scalar_flops, sfu_ops
            node_type = type(node).__name__
            if isinstance(node, tirx.BufferLoad):
                buffer_id = add_buffer(node.buffer, "workspace")
                load_buffers.setdefault(buffer_id, node.buffer)
            elif node_type in arithmetic_nodes:
                expression_ops.append(arithmetic_nodes[node_type])
                scalar_flops += 1
            elif isinstance(node, tirx.Call):
                op_name = str(getattr(node.op, "name", node.op)).lower()
                short_name = op_name.rsplit(".", 1)[-1]
                if short_name in sfu_names:
                    expression_ops.append(short_name)
                    sfu_ops += 1
                elif short_name not in ("if_then_else", "reinterpret"):
                    expression_ops.append(short_name)
            elif node_type == "Cast":
                expression_ops.append("cast")
            return True

        tirx.stmt_functor.pre_order_visit(store.value, visit_expression)
        output_id = add_buffer(store.buffer, "workspace")
        parallel_extents = [
            item.extent
            for item in loops
            if item.id in loop_stack and item.kind in ("parallel", "vectorized")
        ]
        if parallel_extents and all(isinstance(item, int) for item in parallel_extents):
            element_count: int | str = prod(int(item) for item in parallel_extents)
        else:
            shape = tuple(expr_value(item) for item in store.buffer.shape)
            element_count = (
                prod(int(item) for item in shape)
                if all(isinstance(item, int) for item in shape)
                else "*".join(str(item) for item in shape)
            )
        return ElementwiseOp(
            id=operation_id,
            source_path=source_path,
            loop_ids=tuple(loop_stack),
            inputs=tuple(
                full_region(buffer_id, buffer)
                for buffer_id, buffer in load_buffers.items()
            ),
            output=full_region(output_id, store.buffer),
            # TIR traversal is outer-to-inner; reverse it into a valid
            # dependency order for the expression tree (inputs before users).
            expression_ops=tuple(reversed(expression_ops)),
            element_count=element_count,
            scalar_flops_per_element=float(scalar_flops),
            sfu_ops_per_element=float(sfu_ops),
            attributes={"extraction": "buffer_store_expression_v0"},
            stable_id=stable_id,
        )

    def is_control_state_store(store: Any) -> bool:
        """Recognize scalar integer state emitted by ``T.alloc_var``.

        These stores implement loop/stage counters and predicates.  They are
        retained as control facts but are not independent schedulable work.
        Restricting the rule to TileLang's dedicated ``local.var`` scope avoids
        filtering fragment/local tensor computation by name or shape alone.
        """

        buffer = store.buffer
        shape = tuple(expr_value(item) for item in buffer.shape)
        dtype = str(buffer.dtype).lower()
        return (
            str(buffer.scope()) == "local.var"
            and shape == (1,)
            and (dtype.startswith("int") or dtype.startswith("uint"))
        )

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
            loop_stable_id = unique_stable_id(
                "loop",
                {
                    "kind": _FOR_KIND.get(int(op.kind), f"unknown_{int(op.kind)}"),
                    "extent": expr_value(op.extent),
                    "thread_tag": _thread_tag(op),
                    "annotations": annotation_dict,
                },
            )
            loops.append(
                LoopPlan(
                    id=loop_id,
                    parent_id=loop_stack[-1] if loop_stack else None,
                    kind=_FOR_KIND.get(int(op.kind), f"unknown_{int(op.kind)}"),
                    extent=expr_value(op.extent),
                    thread_tag=_thread_tag(op),
                    annotations=annotation_dict,
                    stable_id=loop_stable_id,
                )
            )
            loop_stack.append(loop_id)
            stable_loop_stack.append(loop_stable_id)
            super().visit_for_(op)
            stable_loop_stack.pop()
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
                    operation_stable_id = unique_stable_id(
                        "operation",
                        {"op_name": op_name, "call": str(value)},
                    )
                    builder = get_tileop_builder(value)
                    if builder is None:
                        operations.append(
                            OpaqueOp(
                                id=operation_id,
                                source_path=source_path,
                                loop_ids=tuple(loop_stack),
                                original_op_name=op_name,
                                raw_summary={"arg_count": len(value.args), "reason": "missing TLOpBuilder"},
                                referenced_buffer_ids=referenced_buffers(value),
                                stable_id=operation_stable_id,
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
                                referenced_buffer_ids=referenced_buffers(value),
                                stable_id=operation_stable_id,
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
                                    stable_id=operation_stable_id,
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
                                    referenced_buffer_ids=referenced_buffers(value),
                                    stable_id=operation_stable_id,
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
                elif op_name in _CONTROL_CALL_KINDS:
                    component_index = top_component_count
                    top_component_count += 1
                    source_path = f"body.control[{component_index:03d}]"
                    schedule_attributes.setdefault("control_calls", []).append(
                        {
                            "kind": _CONTROL_CALL_KINDS[op_name],
                            "op_name": op_name,
                            "source_path": source_path,
                            "loop_ids": tuple(loop_stack),
                            "referenced_buffer_ids": referenced_buffers(value),
                            "arguments": tuple(ir_value(item) for item in value.args),
                        }
                    )
                    decoded_count += 1
                elif op_name != "tl.tileop.region":
                    component_index = top_component_count
                    top_component_count += 1
                    source_path = f"body.call[{component_index:03d}]"
                    operation_id = f"op_{component_index:03d}"
                    operation_stable_id = unique_stable_id(
                        "operation",
                        {"op_name": op_name, "call": str(value)},
                    )
                    operations.append(
                        OpaqueOp(
                            id=operation_id,
                            source_path=source_path,
                            loop_ids=tuple(loop_stack),
                            original_op_name=op_name,
                            raw_summary={
                                "arg_count": len(value.args),
                                "reason": "standalone call without semantic decoder",
                            },
                            referenced_buffer_ids=referenced_buffers(value),
                            stable_id=operation_stable_id,
                        )
                    )
                    opaque_count += 1
                    unknown_ops.append(op_name)
            super().visit_evaluate_(op)

        def visit_buffer_store_(self, op: Any) -> None:
            nonlocal top_component_count, decoded_count
            component_index = top_component_count
            top_component_count += 1
            source_path = f"body.store[{component_index:03d}]"
            if is_control_state_store(op):
                buffer_id = add_buffer(op.buffer, "workspace")
                schedule_attributes.setdefault("control_state_stores", []).append(
                    {
                        "buffer_id": buffer_id,
                        "source_path": source_path,
                        "loop_ids": tuple(loop_stack),
                        "value": ir_value(op.value),
                    }
                )
                decoded_count += 1
                super().visit_buffer_store_(op)
                return
            operation_id = f"op_{component_index:03d}"
            operation_stable_id = unique_stable_id(
                "operation",
                {
                    "op_name": "tir.BufferStore",
                    "store": str(op),
                },
            )
            operations.append(
                decode_store_expression(
                    op,
                    operation_id,
                    operation_stable_id,
                    source_path,
                )
            )
            decoded_count += 1
            super().visit_buffer_store_(op)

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
    operation_indices = {item.id: index for index, item in enumerate(operations)}

    # Properties local to the emitted MMA are resolvable without classifying the
    # whole kernel as GEMM or Attention.  Keep that enrichment independent from
    # the optional single-GEMM, rank-2 global-shape enrichment below.
    thread_values = [value for value in launch.block if isinstance(value, int)]
    threads = prod(thread_values) if len(thread_values) == 3 else 0
    for matmul in matmuls:
        stage_num = matmul.stage_num
        for loop in reversed(loops):
            if loop.id in matmul.loop_ids and "num_stages" in loop.annotations:
                stage_num = int(loop.annotations["num_stages"])
                break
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
            built = builder_objects[matmul.id]
            instruction = select_gemm_instruction(built, threads, target)
            m_partitions, n_partitions = built.policy.compute_warp_partition(
                matmul.tile_m,
                matmul.tile_n,
                threads,
                target,
                instruction,
            )
            resolved = replace(
                matmul,
                warp_m=matmul.tile_m // int(m_partitions),
                warp_n=matmul.tile_n // int(n_partitions),
                stage_num=stage_num,
                mma_type=tilesight_mma_type(instruction),
            )
            updated_operations[operation_indices[matmul.id]] = resolved
        except Exception as error:
            updated_operations[operation_indices[matmul.id]] = replace(
                matmul,
                stage_num=stage_num,
            )
            diagnostics.append(
                Diagnostic(
                    code="MMA_ENRICHMENT_INCOMPLETE",
                    severity="warning",
                    message=f"Could not resolve MMA instruction/warp tile: {error}",
                    source_path=matmul.source_path,
                )
            )

    if len(matmuls) == 1:
        original_matmul = matmuls[0]
        matmul = updated_operations[operation_indices[original_matmul.id]]
        reverse_copy = {item.destination.buffer_id: item.source.buffer_id for item in copies}
        forward_copy = {item.source.buffer_id: item.destination.buffer_id for item in copies}
        for item in updated_operations:
            if isinstance(item, ElementwiseOp) and len(item.inputs) == 1:
                forward_copy.setdefault(item.inputs[0].buffer_id, item.output.buffer_id)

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
                resolved = replace(matmul, m=out_m, n=out_n, k=lhs_k)
                updated_operations[operation_indices[matmul.id]] = resolved
        else:
            diagnostics.append(
                Diagnostic(
                    code="GLOBAL_GEMM_SHAPE_UNRESOLVED",
                    severity="info",
                    message=(
                        "Global M/N/K enrichment was skipped because the traced "
                        "buffers are not static rank-2 matrices"
                    ),
                    source_path=matmul.source_path,
                )
            )

    def operation_accesses(operation: Any) -> tuple[set[str], set[str]]:
        reads: set[str] = set()
        writes: set[str] = set()
        if isinstance(operation, FillOp):
            writes.add(operation.destination.buffer_id)
        elif isinstance(operation, CopyOp):
            reads.add(operation.source.buffer_id)
            writes.add(operation.destination.buffer_id)
        elif isinstance(operation, MatmulOp):
            reads.update(
                (
                    operation.lhs.buffer_id,
                    operation.rhs.buffer_id,
                    operation.accumulator.buffer_id,
                )
            )
            writes.add(operation.accumulator.buffer_id)
        elif isinstance(operation, ElementwiseOp):
            reads.update(item.buffer_id for item in operation.inputs)
            writes.add(operation.output.buffer_id)
        elif isinstance(operation, ReductionOp):
            reads.add(operation.source.buffer_id)
            if operation.reads_destination:
                reads.add(operation.destination.buffer_id)
            writes.add(operation.destination.buffer_id)
        return reads, writes

    dependencies: list[DependencyEdge] = []
    emitted_dependencies: set[tuple[str, str, str, str | None]] = set()

    def add_dependency(
        source: str,
        destination: str,
        reason: str,
        buffer_id: str | None = None,
    ) -> None:
        key = (source, destination, reason, buffer_id)
        if source != destination and key not in emitted_dependencies:
            emitted_dependencies.add(key)
            dependencies.append(DependencyEdge(source, destination, reason, buffer_id))

    last_writer: dict[str, str] = {}
    readers_since_write: dict[str, set[str]] = defaultdict(set)
    pending_opaque: str | None = None
    previous_operation_id: str | None = None
    for operation in updated_operations:
        if isinstance(operation, OpaqueOp):
            if previous_operation_id is not None:
                add_dependency(previous_operation_id, operation.id, "opaque_barrier")
            pending_opaque = operation.id
            last_writer.clear()
            readers_since_write.clear()
            previous_operation_id = operation.id
            continue
        if pending_opaque is not None:
            add_dependency(pending_opaque, operation.id, "opaque_barrier")
            pending_opaque = None
        reads, writes = operation_accesses(operation)
        for buffer_id in sorted(reads):
            if buffer_id in last_writer:
                add_dependency(last_writer[buffer_id], operation.id, "raw", buffer_id)
            readers_since_write[buffer_id].add(operation.id)
        for buffer_id in sorted(writes):
            if buffer_id in last_writer:
                add_dependency(last_writer[buffer_id], operation.id, "waw", buffer_id)
            for reader in sorted(readers_since_write[buffer_id] - {operation.id}):
                add_dependency(reader, operation.id, "war", buffer_id)
            last_writer[buffer_id] = operation.id
            readers_since_write[buffer_id].clear()
        previous_operation_id = operation.id

    known_annotations = {"num_stages", "threadblock_swizzle_pattern"}
    unconsumed = sorted(set(census.annotation_key_counts) - known_annotations)
    has_errors = any(item.severity == "error" for item in diagnostics)
    coverage = CoverageReport(
        total_components=top_component_count,
        decoded_components=decoded_count,
        opaque_components=opaque_count,
        unsupported_components=sum(1 for item in diagnostics if item.severity == "error"),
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
