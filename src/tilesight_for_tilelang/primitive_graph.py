"""Kernel-family-independent construction of primitive schedule graphs.

Primitive providers describe local work and buffer access.  This module owns
the global concerns: dependency construction, loop-carried state, pipeline
buffer lifetime, actor sequences, resource order, and RegionIR hierarchy.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import ceil, prod
from typing import Any

from .models import (
    AnalysisPlanBundle,
    CopyOp,
    DependencyEdge,
    Diagnostic,
    ElementwiseOp,
    EventDependencyPlan,
    EventRefPlan,
    FactSource,
    FillOp,
    KernelPlan,
    LoopRegionPlan,
    MatmulOp,
    OpaqueOp,
    PeriodicAxisPlan,
    PeriodicLoopPlan,
    PhaseOccurrencePlan,
    PhaseRegionPlan,
    PipelineBufferPlan,
    ReductionOp,
    ResourceOrderPlan,
    ScheduleActorPlan,
    ScheduleBufferPlan,
    ScheduleCoverageReport,
    SchedulePhasePlan,
    SchedulePlan,
    ScheduleStatePlan,
    SequenceRegionPlan,
    StateCarryPlan,
    WorkPlan,
)


def _dtype_bytes(dtype: str) -> int:
    normalized = dtype.lower()
    if normalized in ("bool", "int8", "uint8"):
        return 1
    if normalized in ("float16", "bfloat16", "int16", "uint16"):
        return 2
    if normalized in ("float32", "int32", "uint32"):
        return 4
    if normalized in ("float64", "int64", "uint64"):
        return 8
    raise ValueError(f"unsupported dtype width {dtype!r}")


def _region_elements(region: Any) -> int:
    extents = []
    for _minimum, extent in region.ranges:
        if not isinstance(extent, int):
            raise TypeError("primitive work needs concrete region extents")
        extents.append(extent)
    return prod(extents)


@dataclass(frozen=True)
class PrimitivePhaseSpec:
    operation_id: str
    source_path: str
    loop_ids: tuple[str, ...]
    actor: str
    execution_scope: str
    work: WorkPlan
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    resource: str | None
    opaque: bool = False


@dataclass(frozen=True)
class PrimitiveProviderContext:
    plan: KernelPlan
    buffer_map: Mapping[str, Any]
    periodic_loop_ids: tuple[str, ...]
    async_copy_engine: str


PrimitiveGraphProvider = Callable[[Any, PrimitiveProviderContext], PrimitivePhaseSpec]
_PROVIDERS: dict[type[Any], PrimitiveGraphProvider] = {}


def register_primitive_graph_provider(
    operation_type: type[Any],
) -> Callable[[PrimitiveGraphProvider], PrimitiveGraphProvider]:
    """Register local primitive interpretation separately from topology logic."""

    def decorator(provider: PrimitiveGraphProvider) -> PrimitiveGraphProvider:
        if operation_type in _PROVIDERS:
            raise ValueError(
                f"a primitive graph provider already exists for {operation_type.__name__}"
            )
        _PROVIDERS[operation_type] = provider
        return provider

    return decorator


def registered_primitive_graph_types() -> tuple[str, ...]:
    return tuple(sorted(item.__name__ for item in _PROVIDERS))


def _unique(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(values))


@register_primitive_graph_provider(FillOp)
def _fill_spec(
    operation: FillOp, context: PrimitiveProviderContext
) -> PrimitivePhaseSpec:
    elements = _region_elements(operation.destination)
    destination = context.buffer_map[operation.destination.buffer_id]
    return PrimitivePhaseSpec(
        operation.id,
        operation.source_path,
        operation.loop_ids,
        "consumer",
        "warpgroup",
        WorkPlan(
            "compute",
            flops=float(elements),
            engine="cuda",
            attributes={
                "op": "clear",
                "scope": "fragment",
                "dtype": destination.dtype,
                "element_count": elements,
            },
        ),
        (),
        (operation.destination.buffer_id,),
        "cuda",
    )


@register_primitive_graph_provider(CopyOp)
def _copy_spec(
    operation: CopyOp, context: PrimitiveProviderContext
) -> PrimitivePhaseSpec:
    source = context.buffer_map[operation.source.buffer_id]
    destination = context.buffer_map[operation.destination.buffer_id]
    source_scope = str(source.scope)
    destination_scope = str(destination.scope)
    in_periodic = any(item in operation.loop_ids for item in context.periodic_loop_ids)
    if source_scope == "global" and "shared" in destination_scope and in_periodic:
        engine = context.async_copy_engine
        kind = "load"
        actor = "producer"
    elif "shared" in source_scope and destination_scope == "global":
        engine = "tma_store"
        kind = "store"
        actor = "consumer"
    elif "shared" in destination_scope:
        engine = "smem"
        kind = "store"
        actor = "consumer"
    elif destination_scope == "global":
        engine = "tma_store"
        kind = "store"
        actor = "consumer"
    else:
        engine = "ldst"
        kind = "copy"
        actor = "consumer"
    byte_count = _region_elements(operation.destination) * _dtype_bytes(
        destination.dtype
    )
    return PrimitivePhaseSpec(
        operation.id,
        operation.source_path,
        operation.loop_ids,
        actor,
        "warpgroup" if actor == "producer" else "cta",
        WorkPlan(
            kind,
            bytes=float(byte_count),
            engine=engine,
            attributes={
                "source": "ddr" if source.role == "input" else source_scope,
                "destination": "smem"
                if "shared" in destination_scope
                else destination_scope,
                "dtype": destination.dtype,
                "source_scope": source_scope,
                "destination_scope": destination_scope,
            },
        ),
        (operation.source.buffer_id,),
        (operation.destination.buffer_id,),
        engine,
    )


@register_primitive_graph_provider(MatmulOp)
def _matmul_spec(
    operation: MatmulOp, context: PrimitiveProviderContext
) -> PrimitivePhaseSpec:
    if (
        operation.mma_type not in {"wmma", "wgmma", "utcmma_cta1"}
        or min(operation.warp_m, operation.warp_n, operation.warp_k) <= 0
    ):
        raise ValueError(
            "matmul graph requires resolved TileLang lowering-policy or physical MMA evidence"
        )
    lhs = context.buffer_map[operation.lhs.buffer_id]
    rhs = context.buffer_map[operation.rhs.buffer_id]
    accumulator = context.buffer_map[operation.accumulator.buffer_id]
    if "shared" in lhs.scope and "shared" in rhs.scope:
        operand_mode = "shared_shared"
    elif "fragment" in lhs.scope and "shared" in rhs.scope:
        operand_mode = "register_shared"
    else:
        operand_mode = "unknown"
    return PrimitivePhaseSpec(
        operation.id,
        operation.source_path,
        operation.loop_ids,
        "consumer",
        "warpgroup" if operation.mma_type == "wgmma" else "warp",
        WorkPlan(
            "compute",
            flops=float(2 * operation.tile_m * operation.tile_n * operation.tile_k),
            engine="tensor",
            attributes={
                "op": "gemm",
                "shape": (operation.tile_m, operation.tile_n, operation.tile_k),
                "input_dtype": lhs.dtype,
                "accumulator_dtype": accumulator.dtype,
                "mma_type": operation.mma_type,
                "lhs_scope": lhs.scope,
                "rhs_scope": rhs.scope,
                "accumulator_scope": accumulator.scope,
                "operand_mode": operand_mode,
            },
        ),
        _unique(
            (
                operation.lhs.buffer_id,
                operation.rhs.buffer_id,
                operation.accumulator.buffer_id,
            )
        ),
        (operation.accumulator.buffer_id,),
        "tensor",
    )


@register_primitive_graph_provider(ElementwiseOp)
def _elementwise_spec(
    operation: ElementwiseOp,
    context: PrimitiveProviderContext,
) -> PrimitivePhaseSpec:
    if not isinstance(operation.element_count, int):
        raise TypeError("elementwise graph v0 needs a concrete element count")
    output = context.buffer_map[operation.output.buffer_id]
    engine = "sfu" if operation.sfu_ops_per_element > 0 else "cuda"
    return PrimitivePhaseSpec(
        operation.id,
        operation.source_path,
        operation.loop_ids,
        "consumer",
        "cta",
        WorkPlan(
            "compute",
            flops=float(
                operation.element_count
                * (operation.scalar_flops_per_element + operation.sfu_ops_per_element)
            ),
            engine=engine,
            attributes={
                "op": "elementwise",
                "expression_ops": operation.expression_ops,
                "element_count": operation.element_count,
                "cuda_flops": operation.element_count
                * operation.scalar_flops_per_element,
                "sfu_ops": operation.element_count * operation.sfu_ops_per_element,
                "dtype": output.dtype,
                "output_scope": output.scope,
                **operation.attributes,
            },
        ),
        _unique(tuple(item.buffer_id for item in operation.inputs)),
        (operation.output.buffer_id,),
        engine,
    )


@register_primitive_graph_provider(ReductionOp)
def _reduction_spec(
    operation: ReductionOp,
    context: PrimitiveProviderContext,
) -> PrimitivePhaseSpec:
    if not isinstance(operation.reduction_extent, int) or not isinstance(
        operation.output_elements, int
    ):
        raise TypeError("reduction graph v0 needs concrete extents")
    source = context.buffer_map[operation.source.buffer_id]
    destination = context.buffer_map[operation.destination.buffer_id]
    return PrimitivePhaseSpec(
        operation.id,
        operation.source_path,
        operation.loop_ids,
        "consumer",
        (
            "cta"
            if operation.cross_thread is True
            else "warp"
            if operation.cross_thread is False
            else "unspecified"
        ),
        WorkPlan(
            "reduce",
            flops=float(operation.output_elements * operation.reduction_extent),
            engine="cuda",
            attributes={
                "op": "reduce",
                "reducer": operation.reducer,
                "reduction_extent": operation.reduction_extent,
                "output_elements": operation.output_elements,
                "cross_thread": operation.cross_thread,
                "dtype": source.dtype,
                "source_scope": source.scope,
                "destination_scope": destination.scope,
                **operation.attributes,
            },
        ),
        _unique(
            (operation.source.buffer_id,)
            + (
                (operation.destination.buffer_id,)
                if operation.reads_destination
                else ()
            )
        ),
        (operation.destination.buffer_id,),
        "cuda",
    )


@register_primitive_graph_provider(OpaqueOp)
def _opaque_spec(
    operation: OpaqueOp, context: PrimitiveProviderContext
) -> PrimitivePhaseSpec:
    del context
    return PrimitivePhaseSpec(
        operation.id,
        operation.source_path,
        operation.loop_ids,
        "unknown",
        "unspecified",
        WorkPlan(
            "opaque",
            engine=None,
            attributes={
                "original_op_name": operation.original_op_name,
                "side_effects_known": operation.side_effects_known,
                **operation.raw_summary,
            },
        ),
        (),
        (),
        None,
        opaque=True,
    )


@dataclass(frozen=True)
class PrimitiveGraphOptions:
    periodic_loop_id: str
    iterations: int | str
    stages: int | None
    work_grid: tuple[int | str, ...]
    co_periodic_loop_ids: tuple[str, ...] = ()
    periodic_graph_id: str = "mainloop"
    async_copy_engine: str = "tma"
    launch_name: str = "main"
    scheduler: str = "static"
    cluster: tuple[int, ...] = (1, 1, 1)
    phase_aliases: Mapping[str, str] = field(default_factory=dict)
    buffer_aliases: Mapping[str, str] = field(default_factory=dict)
    buffer_shape_overrides: Mapping[str, tuple[int | str, ...]] = field(
        default_factory=dict
    )
    boundary_anchor_operation_id: str | None = None
    fix_resource_order: bool = False
    selection_provenance: str = "explicit"

    @property
    def periodic_loop_ids(self) -> tuple[str, ...]:
        return _unique((self.periodic_loop_id,) + self.co_periodic_loop_ids)


def infer_primitive_graph_options(
    plan: KernelPlan,
    *,
    launch_name: str | None = None,
    scheduler: str = "static",
) -> PrimitiveGraphOptions:
    """Infer the smallest unambiguous v1 scheduling region.

    A unique software-pipelined loop is the periodic region.  Kernels without
    one are represented as a single finite CTA body using their blockIdx.x
    launch loop as a structural container.  Ambiguous multi-pipeline kernels
    require an explicit ``PrimitiveGraphOptions`` until nested-region inference
    is implemented; guessing one would silently discard work.
    """

    operation_counts = {
        loop.id: sum(loop.id in operation.loop_ids for operation in plan.operations)
        for loop in plan.loops
    }
    pipelined = tuple(
        loop
        for loop in plan.loops
        if "num_stages" in loop.annotations and operation_counts[loop.id] > 0
    )
    if len(pipelined) > 1:
        raise ValueError(
            "multiple software-pipelined loops require explicit region selection: "
            + ", ".join(loop.id for loop in pipelined)
        )
    co_periodic_loop_ids: tuple[str, ...] = ()
    if pipelined:
        loop = pipelined[0]
        iterations = loop.extent
        stages = int(loop.annotations["num_stages"])
        graph_id = "periodic_mainloop"
        selection = "unique_semantic_tir_num_stages_loop"
    else:
        # Explicit producer/consumer warp specialization commonly emits two
        # sibling serial K loops rather than one annotated pipeline loop.  Pair
        # them only when a single matmul and its two operand copies provide an
        # unambiguous buffer-connected proof with the same K-trip count.
        matmuls = tuple(item for item in plan.operations if isinstance(item, MatmulOp))
        manual_pipeline = None
        if len(matmuls) == 1 and matmuls[0].tile_k > 0 and matmuls[0].k > 0:
            matmul = matmuls[0]
            expected_iterations = ceil(matmul.k / matmul.tile_k)
            consumer_loops = tuple(
                item
                for item in plan.loops
                if item.id in matmul.loop_ids
                and item.kind == "serial"
                and item.extent == expected_iterations
            )
            operand_ids = {matmul.lhs.buffer_id, matmul.rhs.buffer_id}
            operand_copies = tuple(
                item
                for item in plan.operations
                if isinstance(item, CopyOp)
                and item.destination.buffer_id in operand_ids
            )
            producer_loop_sets = []
            for copy in operand_copies:
                producer_loop_sets.append(
                    {
                        item.id
                        for item in plan.loops
                        if item.id in copy.loop_ids
                        and item.kind == "serial"
                        and item.extent == expected_iterations
                    }
                )
            shared_producer_loops = (
                set.intersection(*producer_loop_sets) if producer_loop_sets else set()
            )
            if (
                len(consumer_loops) == 1
                and len(operand_copies) == len(operand_ids) == 2
                and len(shared_producer_loops) == 1
                and consumer_loops[0].id not in shared_producer_loops
            ):
                manual_pipeline = (
                    consumer_loops[0],
                    tuple(sorted(shared_producer_loops)),
                    expected_iterations,
                    matmul.stage_num,
                )
        if manual_pipeline is not None:
            loop, co_periodic_loop_ids, iterations, stages = manual_pipeline
            graph_id = "periodic_manual_ws_mainloop"
            selection = "buffer_connected_sibling_producer_consumer_loops"
        else:
            loop = None
        launch_loops = tuple(
            loop
            for loop in plan.loops
            if loop.thread_tag == "blockIdx.x" and operation_counts[loop.id] > 0
        )
        if loop is None:
            if len(launch_loops) != 1:
                raise ValueError(
                    "kernel without a unique pipelined loop needs one blockIdx.x "
                    "container or explicit PrimitiveGraphOptions"
                )
            loop = launch_loops[0]
            iterations = 1
            stages = None
            graph_id = "finite_cta_body"
            selection = "finite_cta_body_from_blockidx_x"

    periodic_operations = tuple(
        operation
        for operation in plan.operations
        if any(item in operation.loop_ids for item in (loop.id,) + co_periodic_loop_ids)
    )
    matmuls = tuple(
        operation
        for operation in periodic_operations
        if isinstance(operation, MatmulOp)
    )
    boundary_anchor = matmuls[-1].id if matmuls else periodic_operations[-1].id
    return PrimitiveGraphOptions(
        periodic_loop_id=loop.id,
        iterations=iterations,
        stages=stages,
        work_grid=plan.launch.grid,
        co_periodic_loop_ids=co_periodic_loop_ids,
        periodic_graph_id=graph_id,
        launch_name=launch_name or plan.kernel_id,
        scheduler=scheduler,
        boundary_anchor_operation_id=boundary_anchor,
        selection_provenance=selection,
    )


def _dependencies(
    specs: tuple[PrimitivePhaseSpec, ...],
    phase_ids: Mapping[str, str],
    semantic_edges: tuple[DependencyEdge, ...] = (),
) -> tuple[EventDependencyPlan, ...]:
    """Conservative buffer-level RAW/WAR/WAW dependencies for one iteration."""

    dependencies: list[EventDependencyPlan] = []
    seen: set[tuple[str, str, str]] = set()
    last_writer: dict[str, PrimitivePhaseSpec] = {}
    readers: dict[str, list[PrimitivePhaseSpec]] = defaultdict(list)
    previous: PrimitivePhaseSpec | None = None

    def add(
        source: PrimitivePhaseSpec, target: PrimitivePhaseSpec, reason: str
    ) -> None:
        if source.operation_id == target.operation_id:
            return
        key = (source.operation_id, target.operation_id, reason)
        if key in seen:
            return
        seen.add(key)
        dependencies.append(
            EventDependencyPlan(
                EventRefPlan(phase_ids[source.operation_id], "done"),
                EventRefPlan(phase_ids[target.operation_id], "start"),
                reason=reason,
                source_path=target.source_path,
            )
        )

    for spec in specs:
        if spec.opaque:
            if previous is not None:
                add(previous, spec, "opaque_barrier")
            last_writer.clear()
            readers.clear()
            previous = spec
            continue
        if previous is not None and previous.opaque:
            add(previous, spec, "opaque_barrier")
        for buffer_id in spec.reads:
            if buffer_id in last_writer:
                add(last_writer[buffer_id], spec, f"raw:{buffer_id}")
            readers[buffer_id].append(spec)
        for buffer_id in spec.writes:
            if buffer_id in last_writer:
                add(last_writer[buffer_id], spec, f"waw:{buffer_id}")
            for reader in readers[buffer_id]:
                add(reader, spec, f"war:{buffer_id}")
            readers[buffer_id].clear()
            last_writer[buffer_id] = spec
        previous = spec

    specs_by_id = {item.operation_id: item for item in specs}
    for edge in semantic_edges:
        source = specs_by_id.get(edge.source_op_id)
        target = specs_by_id.get(edge.destination_op_id)
        if source is None or target is None:
            continue
        reason = (
            f"{edge.reason}:{edge.buffer_id}"
            if edge.buffer_id is not None
            else edge.reason
        )
        add(source, target, reason)
    return tuple(dependencies)


def build_primitive_schedule_plan(
    plan: KernelPlan,
    options: PrimitiveGraphOptions,
) -> SchedulePlan:
    """Build one periodic primitive graph without classifying the kernel family."""

    buffer_map = {item.id: item for item in plan.buffers}
    context = PrimitiveProviderContext(
        plan,
        buffer_map,
        options.periodic_loop_ids,
        options.async_copy_engine,
    )
    specs = []
    diagnostics: list[Diagnostic] = []
    for operation in plan.operations:
        provider = _PROVIDERS.get(type(operation))
        if provider is None:
            raise TypeError(
                f"no primitive graph provider for {type(operation).__name__}"
            )
        try:
            specs.append(provider(operation, context))
        except Exception as error:
            raise ValueError(
                f"failed to describe primitive {operation.id} ({operation.kind}): {error}"
            ) from error
    specs_tuple = tuple(specs)
    periodic_specs = tuple(
        item
        for item in specs_tuple
        if any(loop_id in item.loop_ids for loop_id in options.periodic_loop_ids)
    )
    if not periodic_specs:
        raise ValueError(
            "primitive graph needs at least one operation in its periodic loop"
        )
    first_periodic = specs_tuple.index(periodic_specs[0])
    last_periodic = specs_tuple.index(periodic_specs[-1])
    interleaved_specs = tuple(
        item
        for item in specs_tuple[first_periodic : last_periodic + 1]
        if not any(loop_id in item.loop_ids for loop_id in options.periodic_loop_ids)
    )

    phase_ids = {
        item.operation_id: options.phase_aliases.get(
            item.operation_id, item.operation_id
        )
        for item in specs_tuple
    }
    periodic_buffer_ids = _unique(
        tuple(value for item in periodic_specs for value in item.reads + item.writes)
    )
    buffer_writers: dict[str, tuple[PrimitivePhaseSpec, ...]] = {
        value: tuple(item for item in periodic_specs if value in item.writes)
        for value in periodic_buffer_ids
    }
    buffer_readers: dict[str, tuple[PrimitivePhaseSpec, ...]] = {
        value: tuple(item for item in periodic_specs if value in item.reads)
        for value in periodic_buffer_ids
    }

    # TileLang semantic buffers are mutable, while TileSight new API v0 requires
    # one semantic producer per graph buffer.  Split only multiply-written loop
    # buffers into SSA-like graph versions.  The original semantic buffer ID is
    # retained on every ScheduleBufferPlan as provenance.
    versioned_semantic_ids = {
        semantic_id
        for semantic_id, writers in buffer_writers.items()
        if len(writers) > 1
    }
    read_access_ids: dict[tuple[str, str], str] = {}
    write_access_ids: dict[tuple[str, str], str] = {}
    versions_by_semantic_id: dict[str, list[str]] = defaultdict(list)
    current_version: dict[str, str] = {}
    for item in periodic_specs:
        for semantic_id in item.reads:
            alias = options.buffer_aliases.get(semantic_id, semantic_id)
            read_access_ids[(item.operation_id, semantic_id)] = (
                current_version.get(semantic_id, f"{alias}__entry")
                if semantic_id in versioned_semantic_ids
                else alias
            )
        for semantic_id in item.writes:
            alias = options.buffer_aliases.get(semantic_id, semantic_id)
            if semantic_id in versioned_semantic_ids:
                version = f"{alias}__v{len(versions_by_semantic_id[semantic_id])}"
                versions_by_semantic_id[semantic_id].append(version)
                current_version[semantic_id] = version
                write_access_ids[(item.operation_id, semantic_id)] = version
            else:
                write_access_ids[(item.operation_id, semantic_id)] = alias

    def phase_read_id(item: PrimitivePhaseSpec, semantic_id: str) -> str:
        if item in periodic_specs:
            return read_access_ids[(item.operation_id, semantic_id)]
        return options.buffer_aliases.get(semantic_id, semantic_id)

    def phase_write_id(item: PrimitivePhaseSpec, semantic_id: str) -> str:
        if item in periodic_specs:
            return write_access_ids[(item.operation_id, semantic_id)]
        return options.buffer_aliases.get(semantic_id, semantic_id)

    phases = {
        item.operation_id: SchedulePhasePlan(
            id=phase_ids[item.operation_id],
            actor_id=item.actor,
            work=item.work,
            read_buffer_ids=_unique(
                tuple(phase_read_id(item, value) for value in item.reads)
            ),
            write_buffer_ids=_unique(
                tuple(phase_write_id(item, value) for value in item.writes)
            ),
            semantic_op_ids=(item.operation_id,),
            source_path=item.source_path,
        )
        for item in specs_tuple
    }

    schedule_buffers = []
    pipeline_buffers = []
    states = []
    carries = []
    for semantic_id in periodic_buffer_ids:
        alias = options.buffer_aliases.get(semantic_id, semantic_id)
        buffer = buffer_map[semantic_id]
        writers = buffer_writers[semantic_id]
        readers_for_buffer = buffer_readers[semantic_id]
        cross_actor = any(
            writer.actor != reader.actor
            for writer in writers
            for reader in readers_for_buffer
        )
        first_reader_before_write: PrimitivePhaseSpec | None = None
        seen_write = False
        for item in periodic_specs:
            if semantic_id in item.reads and not seen_write:
                first_reader_before_write = item
                break
            if semantic_id in item.writes:
                seen_write = True
        carries_across_iterations = first_reader_before_write is not None and bool(
            writers
        )
        slots = int(options.stages or 1) if cross_actor else 1
        graph_buffer_ids = (
            (
                (
                    [f"{alias}__entry"]
                    if f"{alias}__entry" in read_access_ids.values()
                    else []
                )
                + versions_by_semantic_id[semantic_id]
            )
            if semantic_id in versioned_semantic_ids
            else [alias]
        )
        for graph_buffer_id in graph_buffer_ids:
            schedule_buffers.append(
                ScheduleBufferPlan(
                    graph_buffer_id,
                    scope=str(buffer.scope),
                    shape=options.buffer_shape_overrides.get(semantic_id, buffer.shape),
                    dtype=buffer.dtype,
                    slots=slots,
                    execution_scope=(
                        "warpgroup" if carries_across_iterations else "cta"
                    ),
                    semantic_buffer_id=semantic_id,
                )
            )
        if cross_actor and writers and readers_for_buffer:
            for writer in writers:
                graph_buffer_id = write_access_ids[(writer.operation_id, semantic_id)]
                version_readers = tuple(
                    item
                    for item in readers_for_buffer
                    if read_access_ids[(item.operation_id, semantic_id)]
                    == graph_buffer_id
                )
                if version_readers:
                    pipeline_buffers.append(
                        PipelineBufferPlan(
                            graph_buffer_id,
                            EventRefPlan(phase_ids[writer.operation_id], "start"),
                            EventRefPlan(
                                phase_ids[version_readers[-1].operation_id], "done"
                            ),
                            slots,
                            source_path=writer.source_path,
                        )
                    )
        if carries_across_iterations:
            state_id = f"state_{alias}"
            last_writer = writers[-1]
            storage_buffer_id = write_access_ids[
                (last_writer.operation_id, semantic_id)
            ]
            states.append(ScheduleStatePlan(state_id, storage_buffer_id))
            carries.append(
                StateCarryPlan(
                    state_id,
                    EventRefPlan(phase_ids[last_writer.operation_id], "done"),
                    EventRefPlan(
                        phase_ids[first_reader_before_write.operation_id], "start"
                    ),
                    iteration_distance=1,
                    source_path=first_reader_before_write.source_path,
                )
            )

    actor_specs: dict[str, list[PrimitivePhaseSpec]] = defaultdict(list)
    for item in periodic_specs:
        actor_specs[item.actor].append(item)
    actors = tuple(
        ScheduleActorPlan(
            actor,
            actor,
            execution_scope=items[0].execution_scope,
            phase_ids=tuple(phase_ids[item.operation_id] for item in items),
            sequence=tuple(
                PhaseOccurrencePlan(phase_ids[item.operation_id], 0) for item in items
            ),
        )
        for actor, items in actor_specs.items()
    )
    order_source = FactSource(
        "user_override",
        "primitive_graph_options.fix_resource_order",
        checkpoint="analysis_options",
        confidence="exact",
        details={
            "warning": (
                "caller explicitly fixed per-resource source order; this is an "
                "analysis assumption unless compiled evidence is attached"
            )
        },
        extractor_version="1",
    )
    resource_groups: dict[str, list[PrimitivePhaseSpec]] = defaultdict(list)
    for item in periodic_specs:
        if item.resource is not None:
            resource_groups[item.resource].append(item)
    fixed_orders = (
        tuple(
            ResourceOrderPlan(
                resource,
                tuple(
                    PhaseOccurrencePlan(phase_ids[item.operation_id], 0)
                    for item in items
                ),
                order_source,
            )
            for resource, items in resource_groups.items()
            if len(items) > 1
        )
        if options.fix_resource_order
        else ()
    )
    periodic = PeriodicLoopPlan(
        id=options.periodic_graph_id,
        semantic_loop_id=options.periodic_loop_id,
        iterations=options.iterations,
        stages=options.stages,
        buffers=tuple(schedule_buffers),
        actors=actors,
        phases=tuple(phases[item.operation_id] for item in periodic_specs),
        dependencies=_dependencies(periodic_specs, phase_ids, plan.dependencies),
        states=tuple(states),
        carries=tuple(carries),
        pipeline_buffers=tuple(pipeline_buffers),
        fixed_resource_orders=fixed_orders,
    )
    loop_id = periodic.id
    body = SequenceRegionPlan(
        f"{loop_id}_body",
        tuple(
            PhaseRegionPlan(
                f"{phase_ids[item.operation_id]}_region",
                phase_ids[item.operation_id],
            )
            for item in periodic_specs
        ),
    )
    anchor = (
        None
        if options.boundary_anchor_operation_id is None
        else phase_ids[options.boundary_anchor_operation_id]
    )
    loop_region = LoopRegionPlan(
        f"{loop_id}_region",
        options.iterations,
        body,
        periodic_axis=PeriodicAxisPlan(
            loop_id,
            "periodic_best",
            "macro",
            boundary_anchor_phase_id=anchor,
        ),
    )
    pre_specs_list = list(specs_tuple[:first_periodic])
    post_specs_list = list(specs_tuple[last_periodic + 1 :])
    periodic_reads = {value for item in periodic_specs for value in item.reads}
    periodic_writes = {value for item in periodic_specs for value in item.writes}
    for item in interleaved_specs:
        feeds_periodic = bool(set(item.writes) & periodic_reads)
        consumes_periodic = bool(set(item.reads) & periodic_writes)
        if feeds_periodic and not consumes_periodic:
            pre_specs_list.append(item)
        elif consumes_periodic and not feeds_periodic:
            post_specs_list.append(item)
        else:
            raise ValueError(
                "co-periodic sibling loops contain an interleaved phase that cannot "
                f"be placed at a pipeline boundary: {item.operation_id}"
            )
    spec_position = {item.operation_id: index for index, item in enumerate(specs_tuple)}
    pre_specs = tuple(
        sorted(pre_specs_list, key=lambda item: spec_position[item.operation_id])
    )
    post_specs = tuple(
        sorted(post_specs_list, key=lambda item: spec_position[item.operation_id])
    )
    root_children = (
        tuple(
            PhaseRegionPlan(
                f"{phase_ids[item.operation_id]}_region",
                phase_ids[item.operation_id],
            )
            for item in pre_specs
        )
        + (loop_region,)
        + tuple(
            PhaseRegionPlan(
                f"{phase_ids[item.operation_id]}_region",
                phase_ids[item.operation_id],
            )
            for item in post_specs
        )
    )
    standalone_specs = pre_specs + post_specs
    opaque_ids = tuple(item.operation_id for item in specs_tuple if item.opaque)
    if opaque_ids:
        diagnostics.append(
            Diagnostic(
                "OPAQUE_PRIMITIVE_PHASES",
                "warning",
                "opaque primitives remain in the graph with barrier semantics",
                details={"operation_ids": opaque_ids},
            )
        )
    return SchedulePlan(
        schema_version="0.3",
        launch_name=options.launch_name,
        work_grid=options.work_grid,
        scheduler=options.scheduler,
        cluster=options.cluster,
        periodic_loops=(periodic,),
        root_region=(
            loop_region
            if len(root_children) == 1
            else SequenceRegionPlan("kernel_body", root_children)
        ),
        standalone_phases=tuple(phases[item.operation_id] for item in standalone_specs),
        swizzle=dict(plan.schedule_attributes.get("threadblock_swizzle", {})),
        coverage=ScheduleCoverageReport(
            total_phases=len(specs_tuple),
            decoded_phases=len(specs_tuple) - len(opaque_ids),
            dependency_complete=not opaque_ids,
            buffer_lifetime_complete=not opaque_ids,
            resource_order_status=("fixed" if fixed_orders else "unconstrained"),
            unknown_phase_ids=tuple(phase_ids[item] for item in opaque_ids),
            diagnostics=tuple(diagnostics),
        ),
        extensions={
            "graph_builder": "generic_primitive_graph_v0",
            "semantic_periodic_loop_ids": options.periodic_loop_ids,
        },
    )


def build_primitive_analysis_bundle(
    plan: KernelPlan,
    options: PrimitiveGraphOptions,
    *,
    physical: Any | None = None,
    occupancy: Any | None = None,
) -> AnalysisPlanBundle:
    """Package a semantic plan and its generic graph without family routing."""

    return AnalysisPlanBundle(
        schema_version="0.3",
        semantic=plan,
        schedule=build_primitive_schedule_plan(plan, options),
        physical=physical,
        occupancy=occupancy,
        extensions={
            "analysis_path": "generic_primitive_dag_v0",
            "tilesight_for_tilelang.region_selection": options.selection_provenance,
        },
    )
