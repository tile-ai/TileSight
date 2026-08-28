"""One-way vNext-to-legacy projection used during the migration window.

This module never traverses TIR.  It can only project observed semantic facts
or derive values from those facts.  Legacy-only fields that have no vNext
semantic equivalent are visibly diagnosed and must not be copied back into the
vNext bundle.
"""

from __future__ import annotations

from collections import defaultdict
from math import prod
from typing import Any

from .models import (
    SCHEMA_VERSION,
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
    Provenance,
    ReductionOp,
    RegionPlan,
)

_SFU_OPS = frozenset({"exp", "exp2", "log", "log2", "tanh", "sigmoid", "sqrt", "rsqrt"})
_SCALAR_OPS = frozenset(
    {
        "add",
        "sub",
        "subtract",
        "mul",
        "multiply",
        "div",
        "divide",
        "floordiv",
        "floor_divide",
        "floormod",
        "modulo",
        "max",
        "min",
        "select",
    }
)


def _argument_map(operation: Any) -> dict[str, Any]:
    payload = operation.primitive_payload
    if payload is None:
        return {}
    return {item.name: item for item in payload.arguments}


def _literal(arguments: dict[str, Any], name: str, default: Any = None) -> Any:
    argument = arguments.get(name)
    return default if argument is None else argument.literal


def _fact_ref(arguments: dict[str, Any], name: str) -> str | None:
    argument = arguments.get(name)
    if argument is None or len(argument.semantic_fact_ids) != 1:
        return None
    return argument.semantic_fact_ids[0]


def _expression_value(expression_id: str, expressions: dict[str, Any]) -> Any:
    """Render one typed expression without consulting source text."""

    expression = expressions[expression_id]
    if expression.literal is not None:
        return expression.literal
    operands = tuple(
        _expression_value(item, expressions)
        for item in expression.operand_ids
        if item in expressions
    )
    if expression.opcode == "tirx.tvm_tuple":
        return operands
    if not operands:
        return expression.opcode
    return f"{expression.opcode}({', '.join(map(str, operands))})"


def _source_path(fact: Any) -> str:
    return fact.source.source_ref or fact.id


def _product_or_symbolic(values: tuple[int | str, ...]) -> int | str:
    if all(type(item) is int for item in values):
        return prod(values)
    return "*".join(map(str, values)) if values else 1


def project_vnext_bundle_to_legacy(
    bundle: Any,
    *,
    provenance: Provenance,
) -> KernelPlan:
    """Project one validated vNext bundle into the temporary legacy plan."""

    from .vnext_schema import require_valid_vnext_bundle

    require_valid_vnext_bundle(bundle)
    semantic = bundle.semantic
    diagnostics = list(semantic.diagnostics)
    mma_policy_by_operation = {
        item.payload.operation_id: item.payload
        for item in bundle.derived_evidence
        if item.kind == "mma_lowering_policy"
    }

    # Preserve the historical name-based buffer IDs where they are unique.
    name_counts: dict[str, int] = defaultdict(int)
    buffer_ids: dict[str, str] = {}
    buffers: list[BufferPlan] = []
    for buffer in semantic.buffers:
        duplicate_index = name_counts[buffer.name]
        name_counts[buffer.name] += 1
        legacy_id = (
            buffer.name if duplicate_index == 0 else f"{buffer.name}#{duplicate_index}"
        )
        buffer_ids[buffer.id] = legacy_id
        buffers.append(
            BufferPlan(
                legacy_id,
                buffer.name,
                buffer.shape,
                buffer.dtype,
                buffer.scope,
                buffer.role,
                buffer.stable_id,
            )
        )

    axis_by_id = {item.id: item for item in semantic.axes}
    region_by_id = {item.id: item for item in semantic.regions}
    loop_by_region = {item.region_id: item for item in semantic.loops}
    annotation_by_target: dict[str, dict[str, Any]] = defaultdict(dict)
    expressions = {item.id: item for item in semantic.expressions}
    for annotation in semantic.annotations:
        value = annotation.literal
        if value is None and len(annotation.value_expr_ids) == 1:
            value = _expression_value(annotation.value_expr_ids[0], expressions)
        for target in annotation.target_fact_ids:
            annotation_by_target[target][annotation.key] = value

    def enclosing_loop_ids(region_id: str) -> tuple[str, ...]:
        result: list[str] = []
        current: str | None = region_id
        while current is not None:
            loop = loop_by_region.get(current)
            if loop is not None:
                result.append(loop.id)
            current = region_by_id[current].parent_id
        return tuple(reversed(result))

    loops: list[LoopPlan] = []
    for loop in semantic.loops:
        axis = axis_by_id.get(loop.axis_id)
        parent_region = region_by_id[loop.region_id].parent_id
        parent_loop_id = None
        while parent_region is not None:
            if parent_region in loop_by_region:
                parent_loop_id = loop_by_region[parent_region].id
                break
            parent_region = region_by_id[parent_region].parent_id
        annotations = dict(annotation_by_target.get(loop.id, {}))
        if loop.pipeline_stages is not None:
            annotations.setdefault("num_stages", loop.pipeline_stages)
        kind = "unknown" if axis is None else axis.kind
        if kind in {"thread_binding", "block_binding"}:
            kind = "thread_binding"
        extent: int | str = (
            loop.trip_count
            if loop.trip_count is not None
            else (
                _expression_value(loop.trip_count_expr_id, expressions)
                if loop.trip_count_expr_id in expressions
                else "unknown"
            )
        )
        loops.append(
            LoopPlan(
                loop.id,
                parent_loop_id,
                kind,
                extent,
                None if axis is None else axis.binding_tag,
                annotations,
                loop.stable_id,
            )
        )

    launch_fact = semantic.launch
    if launch_fact is None:  # Guarded by require_valid_vnext_bundle.
        raise ValueError("vNext semantic plan has no launch fact")
    launch = LaunchPlan(launch_fact.grid, launch_fact.block, launch_fact.cluster)
    accesses = {item.id: item for item in semantic.accesses}
    domains = {item.id: item for item in semantic.domains}
    buffer_map = {item.id: item for item in semantic.buffers}

    def region(access_id: str) -> RegionPlan:
        access = accesses[access_id]
        minima = tuple(
            _expression_value(item, expressions) for item in access.index_root_ids
        )
        return RegionPlan(
            buffer_ids[access.buffer_id],
            tuple(zip(minima, access.region_shape, strict=True)),
        )

    def expression_ops(operation: Any) -> tuple[tuple[str, ...], int, int]:
        visited: set[str] = set()
        ordered: list[str] = []

        def visit(expression_id: str) -> None:
            if expression_id in visited or expression_id not in expressions:
                return
            visited.add(expression_id)
            expression = expressions[expression_id]
            for operand_id in expression.operand_ids:
                visit(operand_id)
            if expression.expression_class == "compute":
                ordered.append(expression.opcode.rsplit(".", 1)[-1].lower())

        for root_id in operation.value_root_ids:
            visit(root_id)
        sfu = sum(item in _SFU_OPS for item in ordered)
        scalar = sum(item in _SCALAR_OPS for item in ordered)
        return tuple(ordered), scalar, sfu

    projected: list[Any] = []
    skipped_scalar_state: list[dict[str, Any]] = []
    for operation in semantic.operations:
        operation_accesses = tuple(
            accesses[item] for item in operation.access_ids if item in accesses
        )
        write_accesses = tuple(
            item
            for item in operation_accesses
            if item.access_kind in {"write", "read_write", "atomic"}
        )
        if (
            operation.kind == "elementwise"
            and write_accesses
            and all(
                buffer_map[item.buffer_id].scope == "scalar_state"
                for item in write_accesses
            )
        ):
            skipped_scalar_state.append(
                {
                    "operation_id": operation.id,
                    "source_path": _source_path(operation),
                    "loop_ids": enclosing_loop_ids(operation.region_id),
                    "access_ids": operation.access_ids,
                }
            )
            continue

        arguments = _argument_map(operation)
        loop_ids = enclosing_loop_ids(operation.region_id)
        common = {
            "id": operation.id,
            "source_path": _source_path(operation),
            "loop_ids": loop_ids,
            "stable_id": operation.stable_id,
        }
        if operation.kind == "fill":
            destination = _fact_ref(arguments, "destination")
            if destination is None:
                raise ValueError(f"fill {operation.id} has no destination access")
            projected.append(
                FillOp(
                    destination=region(destination),
                    value=_literal(arguments, "value", 0),
                    **common,
                )
            )
        elif operation.kind == "copy":
            source = _fact_ref(arguments, "source")
            destination = _fact_ref(arguments, "destination")
            if source is None or destination is None:
                raise ValueError(f"copy {operation.id} has incomplete access arguments")
            projected.append(
                CopyOp(
                    source=region(source),
                    destination=region(destination),
                    annotations={
                        "requested_transport": accesses[destination].requested_transport
                    },
                    **common,
                )
            )
        elif operation.kind == "contraction":
            lhs = _fact_ref(arguments, "lhs")
            rhs = _fact_ref(arguments, "rhs")
            accumulator = _fact_ref(arguments, "accumulator")
            if lhs is None or rhs is None or accumulator is None:
                raise ValueError(
                    f"contraction {operation.id} has incomplete access arguments"
                )
            tile_m = int(_literal(arguments, "m"))
            tile_n = int(_literal(arguments, "n"))
            tile_k = int(_literal(arguments, "k"))
            stage_num = next(
                (
                    item.pipeline_stages
                    for item in reversed(semantic.loops)
                    if item.id in loop_ids and item.pipeline_stages is not None
                ),
                1,
            )
            policy = mma_policy_by_operation.get(operation.id)
            if policy is None:
                warp_m, warp_n, warp_k, mma_type = 0, 0, 0, "unknown"
                diagnostics.append(
                    Diagnostic(
                        code="LEGACY_MMA_FIELDS_UNRESOLVED",
                        severity="warning",
                        message=(
                            "Legacy MMA fields were left unresolved because no "
                            "TileLang lowering-policy evidence was available"
                        ),
                        source_path=_source_path(operation),
                        category="unsupported",
                        stage="legacy_projection",
                        boundary="adapter.compatibility.legacy_projector",
                        details={"operation_id": operation.id},
                    )
                )
            else:
                from .tilelang_compat import tilesight_mma_type

                warp_m, warp_n, warp_k = policy.warp_tile
                mma_type = tilesight_mma_type(policy.instruction_identity)
            projected.append(
                MatmulOp(
                    lhs=region(lhs),
                    rhs=region(rhs),
                    accumulator=region(accumulator),
                    m=0,
                    n=0,
                    k=0,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k,
                    warp_m=warp_m,
                    warp_n=warp_n,
                    warp_k=warp_k,
                    transpose_a=bool(_literal(arguments, "transpose_a", False)),
                    transpose_b=bool(_literal(arguments, "transpose_b", False)),
                    stage_num=stage_num,
                    mma_type=mma_type,
                    **common,
                )
            )
            if policy is not None:
                diagnostics.append(
                    Diagnostic(
                        code="LEGACY_MMA_FIELDS_FROM_LOWERING_POLICY",
                        severity="info",
                        message=(
                            "Legacy MMA fields came from versioned TileLang lowering-policy "
                            "evidence and remain subject to Phase-2 physical verification"
                        ),
                        source_path=_source_path(operation),
                        category="unsupported",
                        stage="legacy_projection",
                        boundary="adapter.compatibility.legacy_projector",
                        details={
                            "operation_id": operation.id,
                            "instruction_identity": policy.instruction_identity,
                            "target_arch": policy.target_arch,
                        },
                    )
                )
        elif operation.kind == "reduction":
            source = _fact_ref(arguments, "source")
            destination = _fact_ref(arguments, "destination")
            domain = domains.get(operation.domain_id)
            dimension = int(_literal(arguments, "dimension", 0))
            if source is None or destination is None or domain is None:
                raise ValueError(f"reduction {operation.id} has incomplete facts")
            destination_shape = accesses[destination].region_shape
            projected.append(
                ReductionOp(
                    source=region(source),
                    destination=region(destination),
                    reducer=str(_literal(arguments, "reducer", "unknown")),
                    reduction_extent=domain.shape[dimension],
                    output_elements=_product_or_symbolic(destination_shape),
                    cross_thread=None,
                    reads_destination=not bool(_literal(arguments, "clear", True)),
                    attributes={
                        "dim": dimension,
                        "clear": bool(_literal(arguments, "clear", True)),
                        "execution_scope_status": (
                            "requires_layout_or_lowering_enrichment"
                        ),
                    },
                    **common,
                )
            )
        elif operation.kind == "elementwise":
            reads = tuple(
                item
                for item in operation_accesses
                if item.access_kind in {"read", "read_write"}
            )
            writes = tuple(
                item
                for item in operation_accesses
                if item.access_kind in {"write", "read_write"}
            )
            if not writes:
                continue
            ops, scalar_flops, sfu_ops = expression_ops(operation)
            parallel_extents = tuple(
                axis_by_id[axis_id].extent
                for axis_id in writes[-1].enclosing_axis_ids
                if axis_id in axis_by_id
                and axis_by_id[axis_id].kind in {"parallel", "vectorized"}
            )
            output_buffer = buffer_map[writes[-1].buffer_id]
            element_count = _product_or_symbolic(
                parallel_extents if parallel_extents else output_buffer.shape
            )
            projected.append(
                ElementwiseOp(
                    inputs=tuple(region(item.id) for item in reads),
                    output=region(writes[-1].id),
                    expression_ops=ops,
                    element_count=element_count,
                    scalar_flops_per_element=float(scalar_flops),
                    sfu_ops_per_element=float(sfu_ops),
                    attributes={"extraction": "vnext_expression_dag_projection_v1"},
                    **common,
                )
            )
        elif operation.kind in {"arithmetic"} and operation.call_identity is None:
            # Bind-only arithmetic is represented through the value DAG reached
            # by its users; legacy graphs did not schedule it independently.
            continue
        else:
            projected.append(
                OpaqueOp(
                    original_op_name=(
                        operation.call_identity
                        or operation.primitive_identity
                        or operation.kind
                    ),
                    raw_summary={
                        "reason": "vNext fact has no legacy operation vocabulary",
                        "semantic_kind": operation.kind,
                    },
                    side_effects_known=operation.side_effect_status != "unknown",
                    referenced_buffer_ids=tuple(
                        dict.fromkeys(
                            buffer_ids[item.buffer_id] for item in operation_accesses
                        )
                    ),
                    **common,
                )
            )

    # Resolve global rank-2 M/N/K only from the projected access graph.
    matmuls = [item for item in projected if isinstance(item, MatmulOp)]
    copies = [item for item in projected if isinstance(item, CopyOp)]
    if len(matmuls) == 1:
        matmul = matmuls[0]
        reverse = {item.destination.buffer_id: item.source.buffer_id for item in copies}
        forward = {item.source.buffer_id: item.destination.buffer_id for item in copies}

        def trace(mapping: dict[str, str], start: str) -> str:
            current = start
            seen: set[str] = set()
            while current in mapping and current not in seen:
                seen.add(current)
                current = mapping[current]
            return current

        legacy_buffers = {item.id: item for item in buffers}
        lhs_shape = legacy_buffers[trace(reverse, matmul.lhs.buffer_id)].shape
        rhs_shape = legacy_buffers[trace(reverse, matmul.rhs.buffer_id)].shape
        out_shape = legacy_buffers[trace(forward, matmul.accumulator.buffer_id)].shape
        if all(
            len(shape) == 2 and all(type(value) is int for value in shape)
            for shape in (lhs_shape, rhs_shape, out_shape)
        ):
            lhs_m = int(lhs_shape[1] if matmul.transpose_a else lhs_shape[0])
            lhs_k = int(lhs_shape[0] if matmul.transpose_a else lhs_shape[1])
            rhs_k = int(rhs_shape[1] if matmul.transpose_b else rhs_shape[0])
            rhs_n = int(rhs_shape[0] if matmul.transpose_b else rhs_shape[1])
            if (lhs_m, rhs_n, lhs_k) == (out_shape[0], out_shape[1], rhs_k):
                index = projected.index(matmul)
                from dataclasses import replace

                projected[index] = replace(matmul, m=lhs_m, n=rhs_n, k=lhs_k)

    def read_write_sets(operation: Any) -> tuple[set[str], set[str]]:
        reads: set[str] = set()
        writes: set[str] = set()
        if isinstance(operation, FillOp):
            writes.add(operation.destination.buffer_id)
        elif isinstance(operation, CopyOp):
            reads.add(operation.source.buffer_id)
            writes.add(operation.destination.buffer_id)
        elif isinstance(operation, MatmulOp):
            reads.update(
                {
                    operation.lhs.buffer_id,
                    operation.rhs.buffer_id,
                    operation.accumulator.buffer_id,
                }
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
    emitted: set[tuple[str, str, str, str | None]] = set()

    def add_edge(
        source: str, target: str, reason: str, buffer_id: str | None = None
    ) -> None:
        key = (source, target, reason, buffer_id)
        if source != target and key not in emitted:
            emitted.add(key)
            dependencies.append(DependencyEdge(source, target, reason, buffer_id))

    last_writer: dict[str, str] = {}
    readers: dict[str, set[str]] = defaultdict(set)
    opaque_barrier: str | None = None
    previous: str | None = None
    for operation in projected:
        if isinstance(operation, OpaqueOp):
            if previous is not None:
                add_edge(previous, operation.id, "opaque_barrier")
            opaque_barrier = operation.id
            last_writer.clear()
            readers.clear()
            previous = operation.id
            continue
        if opaque_barrier is not None:
            add_edge(opaque_barrier, operation.id, "opaque_barrier")
            opaque_barrier = None
        read_ids, write_ids = read_write_sets(operation)
        for buffer_id in sorted(read_ids):
            if buffer_id in last_writer:
                add_edge(last_writer[buffer_id], operation.id, "raw", buffer_id)
            readers[buffer_id].add(operation.id)
        for buffer_id in sorted(write_ids):
            if buffer_id in last_writer:
                add_edge(last_writer[buffer_id], operation.id, "waw", buffer_id)
            for reader in sorted(readers[buffer_id] - {operation.id}):
                add_edge(reader, operation.id, "war", buffer_id)
            last_writer[buffer_id] = operation.id
            readers[buffer_id].clear()
        previous = operation.id

    schedule_attributes: dict[str, Any] = {}
    for annotation in semantic.annotations:
        value = annotation.literal
        if value is None and len(annotation.value_expr_ids) == 1:
            value = _expression_value(annotation.value_expr_ids[0], expressions)
        if annotation.key == "threadblock_swizzle_pattern":
            if isinstance(value, tuple) and value:
                schedule_attributes["threadblock_swizzle"] = {
                    "pattern": value[0],
                    "panel_size": value[1] if len(value) > 1 else None,
                }
            else:
                schedule_attributes["threadblock_swizzle"] = {"raw": value}
    if skipped_scalar_state:
        schedule_attributes["control_state_stores"] = skipped_scalar_state
    if semantic.controls:
        schedule_attributes["control_calls"] = [
            {
                "kind": item.kind,
                "op_name": item.control_identity,
                "source_path": _source_path(item),
                "loop_ids": enclosing_loop_ids(item.region_id),
                "referenced_buffer_ids": (),
                "arguments": tuple(
                    _expression_value(expr_id, expressions)
                    for expr_id in item.token_expr_ids
                    if expr_id in expressions
                ),
            }
            for item in semantic.controls
        ]

    opaque_count = sum(isinstance(item, OpaqueOp) for item in projected)
    projected_executable = (
        len(projected) + len(semantic.controls) + len(skipped_scalar_state)
    )
    coverage = CoverageReport(
        total_components=projected_executable,
        decoded_components=projected_executable - opaque_count,
        opaque_components=opaque_count,
        unsupported_components=sum(item.severity == "error" for item in diagnostics),
        unknown_op_names=tuple(
            sorted(
                {
                    item.original_op_name
                    for item in projected
                    if isinstance(item, OpaqueOp)
                }
            )
        ),
        unconsumed_annotations=tuple(
            sorted(
                {
                    item.key
                    for item in semantic.annotations
                    if item.key not in {"num_stages", "threadblock_swizzle_pattern"}
                }
            )
        ),
        semantic_complete=semantic.coverage_state == "complete" and opaque_count == 0,
        dependency_complete=opaque_count == 0,
    )
    return KernelPlan(
        SCHEMA_VERSION,
        semantic.kernel_id,
        provenance,
        launch,
        tuple(buffers),
        tuple(loops),
        tuple(projected),
        tuple(dependencies),
        schedule_attributes,
        coverage,
        tuple(diagnostics),
    )
