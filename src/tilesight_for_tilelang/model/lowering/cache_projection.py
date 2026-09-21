"""Fact-only projection into TileSight's passive-cache frontend."""

from __future__ import annotations

import re
from dataclasses import fields
from math import ceil, prod
from typing import Any

from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.vnext_schema import SemanticOperationFact, ValueExpressionFact
from tilesight_for_tilelang.model.lowering.cache_access_mapping import map_copy_operand
from tilesight_for_tilelang.model.graph.transfer_requests import access_transport_choices
from tilesight_for_tilelang.model.lowering.cache_read_region import ReadRegionProver, official_read_index_map
from tilesight_for_tilelang.model.lowering.cache import (
    AccessCacheEvidence,
    AccessCostOwnership,
    CacheAccessBinding,
    CacheModelAssumptionSnapshot,
    CacheProjectionReport,
    CacheProjectionRequest,
    CacheProjectionResult,
    CacheTraversalSnapshot,
    MemoryHierarchyEvidence,
    MemoryResourceCostOwnership,
    MemoryTrafficEvidence,
)

_DTYPE_BYTES = {
    "bool": 1,
    "int8": 1,
    "uint8": 1,
    "float8_e4m3fn": 1,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "uint16": 2,
    "float32": 4,
    "int32": 4,
    "uint32": 4,
    "float64": 8,
    "int64": 8,
    "uint64": 8,
}


def _launch_axis_rank(binding_tag: str) -> int:
    """Fast-to-slow rank of the declared x-first launch linearization policy."""
    return ("blockIdx.x", "blockIdx.y", "blockIdx.z").index(binding_tag)


class _RegularContractionContradiction(ValueError):
    """A recognized regular contraction disagrees with its own semantic facts."""


def _diagnostic(code: str, message: str) -> Diagnostic:
    return Diagnostic(
        code,
        "warning",
        message,
        category="unsupported",
        stage="cache_projection",
        boundary="adapter.cache_projection",
    )


def _descendant_region_ids(request: CacheProjectionRequest) -> tuple[str, ...]:
    graph = request.bundle.resolved_schedule
    assert graph is not None
    regions = {item.id: item for item in graph.execution_regions}
    result: list[str] = []

    def visit(region_id: str) -> None:
        result.append(region_id)
        for child_id in regions[region_id].child_ids:
            visit(child_id)

    visit(request.modeling_region_id)
    return tuple(result)


def _selected_phase_ids(request: CacheProjectionRequest) -> tuple[str, ...]:
    graph = request.bundle.resolved_schedule
    assert graph is not None
    selected_regions = set(_descendant_region_ids(request))
    return tuple(
        phase.id
        for phase in graph.phases
        if any(
            phase.id in region.phase_ids
            for region in graph.execution_regions
            if region.id in selected_regions
        )
    )


def _variable_dependencies(
    roots: tuple[str, ...],
    expressions: dict[str, ValueExpressionFact],
) -> frozenset[str]:
    result: set[str] = set()
    pending = list(roots)
    seen: set[str] = set()
    while pending:
        expression_id = pending.pop()
        if expression_id in seen:
            continue
        seen.add(expression_id)
        expression = expressions.get(expression_id)
        if expression is None:
            raise ValueError(f"missing address expression {expression_id!r}")
        opcode = expression.opcode.lower()
        if opcode.startswith("var:"):
            name = opcode.split(":", 1)[1]
            result.add(name)
        pending.extend(expression.operand_ids)
    return frozenset(result)


def _axis_dependencies(
    roots: tuple[str, ...],
    expressions: dict[str, ValueExpressionFact],
    block_axis_names: frozenset[str],
) -> frozenset[str]:
    return _variable_dependencies(roots, expressions) & block_axis_names


def _argument_literal(operation: SemanticOperationFact, name: str) -> Any:
    payload = operation.primitive_payload
    if payload is None:
        raise ValueError("contraction has no typed primitive payload")
    matches = tuple(item for item in payload.arguments if item.name == name)
    if len(matches) != 1 or matches[0].literal is None:
        raise ValueError(f"contraction argument {name!r} is not an exact literal")
    return matches[0].literal


def _argument_access_id(operation: SemanticOperationFact, name: str) -> str:
    payload = operation.primitive_payload
    if payload is None:
        raise ValueError("operation has no typed primitive payload")
    matches = tuple(item for item in payload.arguments if item.name == name)
    if len(matches) != 1 or len(matches[0].semantic_fact_ids) != 1:
        raise ValueError(f"operation argument {name!r} has no unique access fact")
    return matches[0].semantic_fact_ids[0]


def _regular_contraction_projection(
    request: CacheProjectionRequest,
) -> CacheProjectionResult:
    """Project one regular contraction by semantic lineage, never by family name."""

    from tilesight.tilesight_new_api.cache import (
        CacheAccessIR,
        CacheLevelConfig,
        CacheProblem,
        PanelTraversal,
        Projection,
        ReductionConfig,
        RowMajorTraversal,
        SamplingConfig,
        TensorTileRegion,
        TileGrid,
        WritePolicy,
    )

    bundle = request.bundle
    semantic = bundle.semantic
    transfer_choices = access_transport_choices(semantic)
    graph = bundle.resolved_schedule
    assert graph is not None
    index = request.phase_fact_index()
    selected_phases = set(_selected_phase_ids(request))
    phase_actions = {
        action_id
        for phase in graph.phases
        if phase.id in selected_phases
        for action_id in phase.candidate_action_ids
    }
    selected_action_accesses = {
        access_id
        for action in bundle.candidate_actions
        if action.id in phase_actions
        for access_id in action.access_ids
    }
    buffers = {item.id: item for item in semantic.buffers}
    accesses = {item.id: item for item in semantic.accesses}
    global_buffer_ids = frozenset(
        item.id for item in semantic.buffers if item.scope == "global"
    )
    selected_global = tuple(
        item
        for item in semantic.accesses
        if item.id in selected_action_accesses and item.buffer_id in global_buffer_ids
    )
    if not selected_global:
        raise ValueError("selected region has no global cache events")
    if any(item.access_kind not in {"read", "write"} for item in selected_global):
        raise ValueError("selected global access has unsupported read/write semantics")

    contractions = tuple(
        item
        for item in semantic.operations
        if item.kind == "contraction"
        and any(
            phase_id in selected_phases
            for phase_id in index.relevant_phase_ids_for_semantic_fact(item.id)
        )
    )
    if len(contractions) != 1:
        raise ValueError(
            "regular projection requires one contraction in the selected region"
        )
    contraction = contractions[0]
    expressions = {item.id: item for item in semantic.expressions}
    tb_m = int(_argument_literal(contraction, "m"))
    tb_n = int(_argument_literal(contraction, "n"))
    tb_k = int(_argument_literal(contraction, "k"))
    transpose_a = bool(_argument_literal(contraction, "transpose_a"))
    transpose_b = bool(_argument_literal(contraction, "transpose_b"))
    expected = {
        "lhs": (tb_k, tb_m) if transpose_a else (tb_m, tb_k),
        "rhs": (tb_n, tb_k) if transpose_b else (tb_k, tb_n),
    }
    mappings = {}
    phase_ids = {access_id: index.direct_phase_ids_for_semantic_fact(access_id)
                 for access_id in accesses}
    for role in ("lhs", "rhs"):
        mapping = map_copy_operand(
            operand_access_id=_argument_access_id(contraction, role),
            expected_shape=expected[role], operations=semantic.operations,
            accesses=accesses, global_buffer_ids=global_buffer_ids,
            expressions=expressions, pipeline_buffers=graph.pipeline_buffers,
            source_phase_ids=phase_ids,
        )
        if mapping.status == "contradiction":
            axis_label = "M/K" if role == "lhs" else "N/K"
            raise _RegularContractionContradiction(
                f"{role} access tile differs from contraction {axis_label} tile: {mapping.reason}"
            )
        if mapping.status != "proved":
            raise ValueError(mapping.reason)
        mappings[role] = mapping
    lhs_source = mappings["lhs"].source.access_id
    rhs_source = mappings["rhs"].source.access_id
    output_candidates = tuple(
        item.id for item in selected_global if item.access_kind == "write"
    )
    if len(output_candidates) != 1:
        raise ValueError("regular contraction requires one global output event")
    output_access = output_candidates[0]
    if {item.id for item in selected_global} != {lhs_source, rhs_source, output_access}:
        raise ValueError(
            "selected region has global events outside regular contraction lineage"
        )

    block_axes = tuple(
        item
        for item in semantic.axes
        if item.kind == "block_binding"
        and item.binding_tag in {"blockIdx.x", "blockIdx.y", "blockIdx.z"}
    )
    block_axis_names = frozenset(item.name for item in block_axes)
    lhs_deps = _axis_dependencies(
        accesses[lhs_source].index_root_ids, expressions, block_axis_names
    )
    rhs_deps = _axis_dependencies(
        accesses[rhs_source].index_root_ids, expressions, block_axis_names
    )
    if len(lhs_deps) != 1 or len(rhs_deps) != 1 or lhs_deps == rhs_deps:
        raise ValueError("contraction inputs do not prove distinct M/N work axes")
    logical_axis_names = (next(iter(lhs_deps)), next(iter(rhs_deps)))
    # The two-dimensional specialization must not omit a work-grid factor,
    # including an outer axis used only by the output (broadcast inputs).
    if any(axis.extent != 1 and axis.name not in logical_axis_names for axis in block_axes):
        raise ValueError("regular cache grid cannot represent additional outer launch coordinates")
    for mapping in mappings.values():
        outer_roots = tuple(mapping.source.index_root_ids[i]
                            for i in mapping.source.outer_dimensions)
        if _variable_dependencies(outer_roots, expressions):
            raise ValueError("regular cache view has varying outer source coordinates")
    if not _axis_dependencies(accesses[output_access].index_root_ids, expressions,
                              block_axis_names).issubset(logical_axis_names):
        raise ValueError("regular cache output has unrepresented outer coordinates")
    axis_extents = {item.name: item.extent for item in block_axes}
    if any(type(axis_extents[name]) is not int for name in logical_axis_names):
        raise ValueError("logical work grid has symbolic block extents")
    grid_shape = tuple(int(axis_extents[name]) for name in logical_axis_names)

    axes = {item.id: item for item in semantic.axes}
    lhs_variables = _variable_dependencies(
        accesses[lhs_source].index_root_ids, expressions
    )
    rhs_variables = _variable_dependencies(
        accesses[rhs_source].index_root_ids, expressions
    )
    lhs_k_axes = {
        axis_id
        for axis_id in accesses[lhs_source].enclosing_axis_ids
        if axis_id in axes and axes[axis_id].name in lhs_variables - block_axis_names
    }
    rhs_k_axes = {
        axis_id
        for axis_id in accesses[rhs_source].enclosing_axis_ids
        if axis_id in axes and axes[axis_id].name in rhs_variables - block_axis_names
    }
    common_k_axes = lhs_k_axes & rhs_k_axes
    exact_k = tuple(
        int(axes[axis_id].extent)
        for axis_id in common_k_axes
        if axis_id in axes and type(axes[axis_id].extent) is int
    )
    if len(exact_k) != 1 or exact_k[0] <= 0:
        raise ValueError(
            "contraction global inputs have no unique uniform inner iteration"
        )
    inner_iterations = exact_k[0]
    logical_tile_shapes = {
        lhs_source: (tb_m, tb_k),
        rhs_source: (tb_k, tb_n),
        output_access: (tb_m, tb_n),
    }

    projection_assumptions: list[str] = [
        assumption for mapping in mappings.values() for assumption in mapping.assumptions
    ]
    for mapping in mappings.values():
        if mapping.source.outer_dimensions:
            projection_assumptions.append(
                f"copy-view proof {mapping.copy_operation_id}: global access {mapping.source.access_id} "
                f"matrix dimensions {mapping.source.matrix_dimensions}; outer coordinates "
                f"{tuple(mapping.source.index_root_ids[i] for i in mapping.source.outer_dimensions)} "
                "retained in semantic facts and constant in this regular cache grid"
            )
    swizzles = tuple(
        item
        for item in semantic.annotations
        if item.key == "threadblock_swizzle_pattern"
    )
    if not swizzles and request.policy.unknown_traversal == "row_major_if_proved":
        # RowMajorTraversal varies its LAST coordinate fastest. Preserve the
        # access/launch mapping when arranging cache coordinates, rather than
        # confusing logical operand roles with launch-axis order.
        binding_by_name = {axis.name: axis.binding_tag for axis in block_axes}
        role_by_name = dict(zip(logical_axis_names, ("m", "n"), strict=True))
        logical_axis_names = tuple(
            sorted(
                logical_axis_names,
                key=lambda name: _launch_axis_rank(binding_by_name[name]),
                reverse=True,
            )
        )
        grid_shape = tuple(int(axis_extents[name]) for name in logical_axis_names)
        grid_labels = tuple(role_by_name[name] for name in logical_axis_names)
        traversal = RowMajorTraversal(
            wave_size=request.architecture.sm_count,
            sm_count=request.architecture.sm_count,
        )
        traversal_provenance = CacheTraversalSnapshot(
            "row_major",
            "policy_row_major_if_proved",
            request.architecture.sm_count,
            wave_size=request.architecture.sm_count,
            coordinate_bindings=tuple(
                (role_by_name[name], binding_by_name[name])
                for name in logical_axis_names
            ),
        )
        projection_assumptions.append(
            "no explicit swizzle; assumes blockIdx.x-fastest launch linearization, not observed CTA execution order"
        )
    else:
        if len(swizzles) != 1 or len(swizzles[0].value_expr_ids) != 1:
            raise ValueError("regular contraction traversal is not explicitly proved")
        swizzle_root = expressions[swizzles[0].value_expr_ids[0]]
        swizzle_values = tuple(expressions[item] for item in swizzle_root.operand_ids)
        if (
            len(swizzle_values) != 2
            or swizzle_values[0].literal != "rasterization2DRow"
            or type(swizzle_values[1].literal) is not int
        ):
            raise ValueError("unsupported contraction traversal annotation")
        row_panel = int(swizzle_values[1].literal)
        grid_labels = ("m", "n")
        traversal = PanelTraversal(
            row_panel=row_panel, sm_count=request.architecture.sm_count
        )
        traversal_provenance = CacheTraversalSnapshot(
            "panel_row",
            "semantic_threadblock_swizzle",
            request.architecture.sm_count,
            row_panel=row_panel,
        )

    element_bytes = {
        access_id: _DTYPE_BYTES.get(buffers[accesses[access_id].buffer_id].dtype)
        for access_id in (lhs_source, rhs_source, output_access)
    }
    if any(value is None for value in element_bytes.values()):
        raise ValueError("cache access dtype has no registered byte width")
    dependency_by_access = {
        item.id: _axis_dependencies(item.index_root_ids, expressions, block_axis_names)
        for item in selected_global
    }
    axis_positions = {
        name: position for position, name in enumerate(logical_axis_names)
    }

    periodic_region_ids = {
        item.resolved_region_id for item in graph.periodic_annotations
    }
    regions = {item.id: item for item in graph.execution_regions}

    def phase_is_inner(phase_id: str) -> bool:
        phase_regions = tuple(
            item for item in graph.execution_regions if phase_id in item.phase_ids
        )
        if len(phase_regions) != 1:
            raise ValueError("phase has no unique execution-region owner")
        region = phase_regions[0]
        current: str | None = region.id
        while current is not None:
            if current in periodic_region_ids:
                return True
            current = regions[current].parent_id
        # A semantic inner loop is still exact when physical evidence did not
        # create a periodic annotation, as long as the access itself carries
        # the unique uniform K axis proved above.
        phase_accesses = tuple(
            access_id
            for access_id in (lhs_source, rhs_source, output_access)
            if phase_id in index.direct_phase_ids_for_semantic_fact(access_id)
        )
        if len(phase_accesses) != 1:
            return False
        return bool(
            common_k_axes.intersection(accesses[phase_accesses[0]].enclosing_axis_ids)
        )

    allocation_bytes: dict[str, float] = {}
    regions_by_access: dict[str, Any] = {}
    for access in selected_global:
        physical_shape = tuple(int(item) for item in access.region_shape)
        if not physical_shape or any(
            type(item) is not int or item <= 0 for item in access.region_shape
        ):
            raise ValueError("cache access tile shape is not exact and positive")
        shape = logical_tile_shapes[access.id]
        # BufferAccessFact.region_shape is the region of one semantic access
        # occurrence.  A scalar store nested under the CTA output loops is
        # therefore (1, 1), while the cache event is the complete contraction
        # output tile.  The contraction lineage proves that aggregate shape;
        # never mistake the per-thread leaf region for CTA traffic.
        if prod(physical_shape) > prod(shape):
            raise ValueError("physical access region exceeds its logical CTA tile")
        payload = float(prod(shape) * int(element_bytes[access.id]))
        allocation_bytes[access.id] = payload
        kept_axes = tuple(
            axis_positions[name]
            for name in logical_axis_names
            if name in dependency_by_access[access.id]
        )
        regions_by_access[access.id] = TensorTileRegion(
            value=access.buffer_id.replace(":", "_"),
            index_map=Projection(kept_axes),
            tile_shape=shape,
            element_bytes=float(element_bytes[access.id]),
            payload_bytes=payload,
            allocation_bytes=payload,
        )
    reuse_unit = min(allocation_bytes[lhs_source], allocation_bytes[rhs_source])
    official_accesses: list[Any] = []
    bindings: list[CacheAccessBinding] = []
    ownership: list[AccessCostOwnership] = []
    resource_ownership: list[MemoryResourceCostOwnership] = []
    for access in selected_global:
        phase_ids = index.direct_phase_ids_for_semantic_fact(access.id)
        if len(phase_ids) != 1 or phase_ids[0] not in selected_phases:
            raise ValueError("global cache event has no unique selected phase owner")
        phase_id = phase_ids[0]
        inner = access.id in {lhs_source, rhs_source} and phase_is_inner(phase_id)
        mode = access.access_kind
        name = re.sub(r"[^A-Za-z0-9_]", "_", f"{access.id}_{mode}")
        transaction = allocation_bytes[access.id]
        if request.policy.transaction_policy == "ideal_aligned":
            transaction = float(
                ceil(transaction / request.model_config.l2_cacheline_bytes)
                * request.model_config.l2_cacheline_bytes
            )
        if mode == "read":
            official = CacheAccessIR.load(
                name, regions_by_access[access.id], transaction_bytes=transaction
            )
            tilesight_placement = "tile"
        else:
            tilesight_placement = "legacy_wave_boundary" if not inner else "tile"
            official = CacheAccessIR.store(
                name,
                regions_by_access[access.id],
                transaction_bytes=transaction,
                write_policy=WritePolicy(propagation="write_through"),
                include_in_hit_rate=False,
                placement=tilesight_placement,
            )
        official_accesses.append(official)
        binding = CacheAccessBinding(
            cache_access_name=name,
            semantic_access_ids=(access.id,),
            phase_id=phase_id,
            buffer_id=access.buffer_id,
            allocation_id=access.buffer_id,
            mode=mode,
            transport=transfer_choices.get(access.id, access.requested_transport) or "unspecified",
            payload_bytes_per_request=allocation_bytes[access.id],
            semantic_placement="inner" if inner else "post_loop",
            tilesight_placement=tilesight_placement,
            modeled_occurrence_scope=(
                "once_per_inner_iteration" if inner else "once_per_outer_tile"
            ),
            cache_events_per_phase_occurrence=1,
            inner_expansion_factor_for_kernel_report=inner_iterations if inner else 1,
            repetitions=1,
            frequency_weight=1.0,
        )
        bindings.append(binding)
        ownership.append(
            AccessCostOwnership(access.id, phase_id, "cache_hierarchy", (access.id,))
        )
        for resource in (
            "memory.ddr",
            "memory.l2",
            *(
                ("memory.l1_5",)
                if request.architecture.l1_5_group_size is not None
                else ()
            ),
        ):
            resource_ownership.append(
                MemoryResourceCostOwnership(
                    phase_id, access.id, resource, "cache_hierarchy", (access.id,)
                )
            )

    assumptions = CacheModelAssumptionSnapshot(
        request.model_config.model_revision,
        request.model_config.backend,
        request.model_config.distance_unit,
        reuse_unit,
        request.model_config.reuse_unit_policy,
        request.model_config.l2_associativity,
        request.model_config.l2_cacheline_bytes,
        request.model_config.field_sources,
    )
    l2 = CacheLevelConfig(
        "l2",
        request.architecture.l2_capacity_bytes,
        reuse_unit,
        request.model_config.l2_associativity,
        request.model_config.l2_cacheline_bytes,
        distance_unit="tile_allocation",
    )
    l1_5 = None
    if request.architecture.l1_5_group_size is not None:
        l1_5 = CacheLevelConfig(
            "l1_5",
            request.architecture.l1_5_capacity_per_group_bytes,
            reuse_unit,
            request.architecture.l1_5_associativity,
            request.architecture.l1_5_cacheline_bytes,
            distance_unit="tile_allocation",
        )
    reduction_mode = (
        "anonymous_inner"
        if request.policy.reduction_mode in {"auto", "anonymous_inner"}
        else "stable_shadow_cohort"
    )
    problem = CacheProblem(
        grid=TileGrid(grid_shape, axes=grid_labels),
        accesses=tuple(official_accesses),
        traversal=traversal,
        l2=l2,
        l1_5=l1_5,
        l1_5_group_size=request.architecture.l1_5_group_size or 0,
        inner_iterations=inner_iterations,
        reduction=ReductionConfig(mode=reduction_mode),
        sampling=SamplingConfig(
            seed=request.policy.seed, sample_budget=request.policy.sample_budget
        ),
        backend=request.model_config.backend,
    )
    assumption_labels = (
        *projection_assumptions,
        "uniform inner reduction projected with TileSight reduction model",
        *(
            ("ideal 128-byte transaction alignment",)
            if request.policy.transaction_policy == "ideal_aligned"
            else ()
        ),
        *(
            ("deterministic cache traversal sampling",)
            if request.policy.sample_budget is not None
            else ()
        ),
    )
    covered = tuple(item.id for item in selected_global)
    report = CacheProjectionReport(
        "approximate" if assumption_labels else "complete",
        problem.digest,
        covered,
        (),
        assumption_labels,
        (),
        traversal_provenance,
    )
    return CacheProjectionResult(
        request.request_digest,
        problem,
        assumptions,
        tuple(bindings),
        tuple(ownership),
        tuple(resource_ownership),
        report,
    )


def _phase_region_ancestors(
    request: CacheProjectionRequest, phase_id: str
) -> tuple[str, ...]:
    graph = request.bundle.resolved_schedule
    assert graph is not None
    regions = {item.id: item for item in graph.execution_regions}
    owners = tuple(item for item in regions.values() if phase_id in item.phase_ids)
    if len(owners) != 1:
        raise ValueError("phase has no unique execution-region owner")
    result: list[str] = []
    current: str | None = owners[0].id
    while current is not None:
        result.append(current)
        current = regions[current].parent_id
    return tuple(result)


def _generic_access_projection(
    request: CacheProjectionRequest,
) -> CacheProjectionResult:
    """Project ordinary semantic cache events without naming a kernel family."""

    from tilesight.tilesight_new_api.cache import (
        CacheAccessIR,
        CacheLevelConfig,
        CacheProblem,
        PanelTraversal,
        Projection,
        ReductionConfig,
        RowMajorTraversal,
        SamplingConfig,
        TensorTileRegion,
        TileGrid,
        WritePolicy,
    )

    bundle = request.bundle
    semantic = bundle.semantic
    graph = bundle.resolved_schedule
    transfer_choices = access_transport_choices(semantic)
    assert graph is not None
    index = request.phase_fact_index()
    selected_phases = set(_selected_phase_ids(request))
    actions = {item.id: item for item in bundle.candidate_actions}
    selected_action_ids = {
        action_id
        for phase in graph.phases
        if phase.id in selected_phases
        for action_id in phase.candidate_action_ids
    }
    selected_access_ids = {
        access_id
        for action_id in selected_action_ids
        for access_id in actions[action_id].access_ids
    }
    buffers = {item.id: item for item in semantic.buffers}
    expressions = {item.id: item for item in semantic.expressions}
    axes = {item.id: item for item in semantic.axes}
    domains = {item.id: item for item in semantic.domains}
    operations = tuple(
        item
        for item in semantic.operations
        if item.id
        in {
            operation_id
            for action_id in selected_action_ids
            for operation_id in actions[action_id].operation_ids
        }
    )
    selected_global = tuple(
        item
        for item in semantic.accesses
        if item.id in selected_access_ids and buffers[item.buffer_id].scope == "global"
    )
    phase_access_work = (
        None if request.phase_access_work is None else
        {item.access_id: item for item in request.phase_access_work}
    )
    if phase_access_work is not None:
        for access in selected_global:
            record = phase_access_work.get(access.id)
            if record is None or record.bytes_per_phase_occurrence is None:
                raise ValueError(f"cache access has no resolved phase Work: {access.id}")
        selected_global = tuple(
            access for access in selected_global
            if phase_access_work[access.id].bytes_per_phase_occurrence > 0
        )
    if not selected_global:
        raise ValueError("selected region has no global cache events")
    if any(item.access_kind not in {"read", "write"} for item in selected_global):
        raise ValueError("selected global access has unsupported read/write semantics")

    operation_by_access: dict[str, SemanticOperationFact] = {}
    for operation in operations:
        for access_id in operation.access_ids:
            if access_id not in selected_access_ids:
                continue
            if access_id in operation_by_access:
                raise ValueError("semantic access is owned by multiple operations")
            operation_by_access[access_id] = operation
    if any(item.id not in operation_by_access for item in selected_global):
        raise ValueError("global cache event has no unique semantic operation owner")

    block_axes = tuple(
        sorted(
            (
                item
                for item in semantic.axes
                if item.kind == "block_binding"
                and item.binding_tag in {"blockIdx.x", "blockIdx.y", "blockIdx.z"}
                and type(item.extent) is int
                and item.extent > 1
            ),
            key=lambda item: _launch_axis_rank(item.binding_tag),
            reverse=not any(
                a.key == "threadblock_swizzle_pattern" for a in semantic.annotations
            ),
        )
    )
    projection_assumptions: list[str] = []
    if block_axes:
        grid_shape = tuple(int(item.extent) for item in block_axes)
        grid_axis_names = tuple(
            item.binding_tag.rsplit(".", 1)[-1] for item in block_axes
        )
        block_axis_names = frozenset(item.name for item in block_axes)
    else:
        concrete_launch = tuple(
            int(item)
            for item in reversed(semantic.launch.grid)
            if type(item) is int and item > 1
        )
        grid_shape = concrete_launch or (1,)
        grid_axis_names = tuple(f"grid{index}" for index in range(len(grid_shape)))
        block_axis_names = frozenset()
        projection_assumptions.append(
            "work-grid axes come from the concrete launch because no semantic block axis is retained"
        )
    axis_positions = {item.name: index for index, item in enumerate(block_axes)}

    annotation_by_region = {
        item.resolved_region_id: item for item in graph.periodic_annotations
    }
    periodic_by_phase: dict[str, tuple[Any, ...]] = {}
    for phase_id in selected_phases:
        ancestors = set(_phase_region_ancestors(request, phase_id))
        periodic_by_phase[phase_id] = tuple(
            annotation
            for region_id, annotation in annotation_by_region.items()
            if region_id in ancestors
        )
    used_annotations = {
        annotation.id: annotation
        for access in selected_global
        for phase_id in index.direct_phase_ids_for_semantic_fact(access.id)
        for annotation in periodic_by_phase.get(phase_id, ())
    }
    if len(used_annotations) > 1:
        raise ValueError(
            "selected cache events span multiple periodic regions; select one subregion"
        )
    if used_annotations:
        periodic = next(iter(used_annotations.values()))
        if periodic.iterations is None:
            inner_iterations = 1
            projection_assumptions.append(
                "symbolic periodic extent is modeled as one representative inner iteration"
            )
        else:
            inner_iterations = periodic.iterations
    else:
        periodic = None
        inner_iterations = 1

    # A cache access bound to an inner phase describes one occurrence of that
    # phase.  Axes lifted into the periodic scheduler are multiplied later by
    # ``CacheProblem.inner_iterations`` and therefore must not also enlarge
    # the per-occurrence payload.  This is the same structural ownership rule
    # used by Work projection; keeping it here prevents a K-loop extent from
    # being counted once as bytes/request and again as iteration count.
    loops = {item.id: item for item in semantic.loops}
    selected_periodic_axis_ids = frozenset(
        loops[loop_id].axis_id
        for loop_id in (() if periodic is None else periodic.semantic_loop_ids)
        if loop_id in loops and loops[loop_id].axis_id is not None
    )
    if request.multiplicity is None:
        # Compatibility for direct projector callers.  Product lowering always
        # passes the shared Work/region ledger and is checked below.
        periodic_axis_ids = selected_periodic_axis_ids
        if periodic_axis_ids:
            projection_assumptions.append(
                "periodic factor ownership was reconstructed without a shared multiplicity ledger"
            )
    else:
        periodic_entries = tuple(
            item
            for item in request.multiplicity.entries
            if item.applied_multiplier_owner == "periodic_iteration"
        )
        periodic_axis_ids = frozenset(item.axis_fact_id for item in periodic_entries)
        if periodic_entries:
            projection_assumptions.append(
                "periodic factor ownership follows shared multiplicity ledger entries: "
                + ", ".join(item.entry_id for item in periodic_entries)
            )
        if phase_access_work is not None and selected_periodic_axis_ids:
            selected_owners = {
                item.applied_multiplier_owner for item in request.multiplicity.entries
                if item.axis_fact_id in selected_periodic_axis_ids
            }
            if "periodic_iteration" in selected_owners and len(selected_owners) > 1:
                raise ValueError("selected cache periodic axes disagree on multiplicity ownership")
            if not selected_periodic_axis_ids <= periodic_axis_ids:
                inner_iterations = 1
                projection_assumptions.append(
                    "cache does not expand graph periodic annotations whose counts are owned by Work or another region"
                )
    excluded_periodic_axis = False
    work_factor_entries: dict[tuple[str, str, int], tuple[Any, ...]] = {}
    if request.multiplicity is not None and phase_access_work is None:
        for entry in request.multiplicity.entries:
            fields_by_name = dict(entry.slice_spec)
            operation_id = fields_by_name.get("operation_id")
            domain_id = fields_by_name.get("domain_id")
            dimension = fields_by_name.get("dimension")
            if (
                entry.applied_multiplier_owner == "work"
                and type(operation_id) is str
                and type(domain_id) is str
                and type(dimension) is int
            ):
                key = (operation_id, domain_id, dimension)
                work_factor_entries[key] = (*work_factor_entries.get(key, ()), entry)

    swizzles = tuple(
        item
        for item in semantic.annotations
        if item.key == "threadblock_swizzle_pattern"
    )
    if (
        len(grid_shape) == 2
        and len(swizzles) == 1
        and len(swizzles[0].value_expr_ids) == 1
    ):
        root = expressions[swizzles[0].value_expr_ids[0]]
        values = tuple(expressions[item] for item in root.operand_ids)
        if (
            len(values) == 2
            and values[0].literal == "rasterization2DRow"
            and type(values[1].literal) is int
        ):
            traversal: Any = PanelTraversal(
                row_panel=int(values[1].literal),
                sm_count=request.architecture.sm_count,
            )
            traversal_provenance = CacheTraversalSnapshot(
                "panel_row",
                "semantic_threadblock_swizzle",
                request.architecture.sm_count,
                row_panel=int(values[1].literal),
            )
        else:
            raise ValueError("unsupported generic traversal annotation")
    else:
        traversal = RowMajorTraversal(
            wave_size=request.architecture.sm_count,
            sm_count=request.architecture.sm_count,
        )
        traversal_provenance = CacheTraversalSnapshot(
            "row_major",
            "policy_row_major_if_proved",
            request.architecture.sm_count,
            wave_size=request.architecture.sm_count,
            coordinate_bindings=tuple(
                (name, axis.binding_tag)
                for name, axis in zip(grid_axis_names, block_axes)
            ),
        )
        if not swizzles:
            projection_assumptions.append(
                "no explicit swizzle; assumes blockIdx.x-fastest launch linearization, not observed CTA execution order"
            )
        if swizzles:
            projection_assumptions.append(
                "non-panel traversal uses deterministic row-major scheduling"
            )

    official_accesses: list[Any] = []
    bindings: list[CacheAccessBinding] = []
    ownership: list[AccessCostOwnership] = []
    resource_ownership: list[MemoryResourceCostOwnership] = []
    allocation_bytes: dict[str, float] = {}
    access_projection: dict[str, tuple[int, float, tuple[int, ...], float]] = {}
    read_tables: dict[str, Any] = {}
    read_proofs: dict[str, Any] = {}
    read_prover = None
    repeated_reads = periodic is not None or (
        request.multiplicity is not None and any(
            item.applied_multiplier_owner == "finite_region"
            for item in request.multiplicity.entries
        )
    )
    for access in selected_global:
        operation = operation_by_access[access.id]
        element_bytes = _DTYPE_BYTES.get(buffers[access.buffer_id].dtype)
        if element_bytes is None:
            raise ValueError("cache access dtype has no registered byte width")
        if not access.region_shape or any(
            type(item) is not int or item <= 0 for item in access.region_shape
        ):
            raise ValueError("cache access region is not exact and positive")
        element_count = prod(int(item) for item in access.region_shape)
        if phase_access_work is not None:
            byte_count = phase_access_work[access.id].bytes_per_phase_occurrence
            if byte_count % element_bytes:
                raise ValueError("phase access Work bytes disagree with element width")
            element_count = byte_count // element_bytes
        elif operation.kind in {"arithmetic", "elementwise", "fill", "reduction"}:
            domain = domains.get(operation.domain_id)
            if domain is None:
                # Plain BufferLoad/BufferStore operations do not always own a
                # separately materialized LogicalDomainFact.  Their exact IR
                # ancestry is still preserved on the access itself.  Rebuild
                # the same per-CTA multiplicity from those enclosing axes;
                # this is structural evidence, not a kernel-family guess.
                domain_axes = tuple(
                    (axis_id, axes[axis_id].extent)
                    for axis_id in access.enclosing_axis_ids
                )
                projection_assumptions.append(
                    "direct access domain is reconstructed from exact enclosing axes"
                )
            else:
                domain_axes = tuple(zip(domain.axis_ids, domain.shape, strict=True))
            for dimension, (axis_id, extent) in enumerate(domain_axes):
                if axis_id not in access.enclosing_axis_ids:
                    continue
                axis = axes[axis_id]
                if axis.kind == "block_binding":
                    continue
                if request.multiplicity is not None and domain is not None:
                    factor_entries = work_factor_entries.get(
                        (operation.id, domain.id, dimension), ()
                    )
                    if len(factor_entries) > 1:
                        raise ValueError(
                            "shared multiplicity ledger gives one Work factor multiple owners"
                        )
                    if factor_entries:
                        factor = factor_entries[0]
                        if factor.axis_fact_id != axis_id or factor.extent != extent:
                            raise ValueError(
                                "shared multiplicity Work factor disagrees with semantic domain"
                            )
                    elif axis_id in periodic_axis_ids:
                        # The Work ledger is authoritative for phase-local
                        # payload.  A non-block domain dimension omitted from
                        # Work while the phase is inside this periodic region
                        # is an outer occurrence factor, even when TileLang
                        # materialized a distinct axis fact for the same loop.
                        # This relation-by-(operation, domain, dimension) is
                        # deliberately stronger than comparing generated axis
                        # IDs across extractors.
                        excluded_periodic_axis = True
                        continue
                    else:
                        raise ValueError(
                            "shared multiplicity ledger does not own domain factor "
                            f"{operation.id}/{domain.id}/{dimension}/{axis_id}"
                        )
                if request.multiplicity is None and axis_id in periodic_axis_ids:
                    excluded_periodic_axis = True
                    continue
                if type(extent) is not int or extent <= 0:
                    raise ValueError("direct semantic access has symbolic CTA extent")
                element_count *= extent
        payload = float(element_count * element_bytes)
        if access.access_kind == "read" and prod(access.region_shape) == 1 and payload > element_bytes:
            if read_prover is None:
                read_prover = ReadRegionProver(semantic)
            table, proof, reason = read_prover.prove(
                access, operation, block_axes, grid_shape, payload, element_bytes,
                repeated=repeated_reads,
            )
            if proof is not None:
                read_tables[access.id] = table
                read_proofs[access.id] = proof
                element_count = 1
                payload = float(proof.unique_region_bytes)
                projection_assumptions.append(f"{access.id}: {proof.assumption}; logical bytes retained in read_region_proof")
            elif reason is not None:
                projection_assumptions.append(f"{access.id}: {reason}; retains block-axis cache approximation")
        allocation_bytes[access.id] = payload
        dependencies = _axis_dependencies(
            access.index_root_ids, expressions, block_axis_names
        )
        kept_axes = tuple(
            axis_positions[name] for name in axis_positions if name in dependencies
        )
        access_projection[access.id] = (
            element_count,
            float(element_bytes),
            kept_axes,
            payload,
        )
    if excluded_periodic_axis:
        projection_assumptions.append(
            "periodic axes are owned by inner_iterations, not per-request payload"
        )
    if phase_access_work is not None:
        projection_assumptions.append(
            "logical access bytes and multiplicity consume semantic Work; proved broadcast payload uses its unique read region"
            if read_proofs else
            "per-phase payload consumes semantic Work counts; cache does not recount execution axes"
        )
        if any(item.applied_multiplier_owner == "finite_region"
               for item in request.multiplicity.entries):
            projection_assumptions.append(
                "finite-loop address evolution is not simulated by the block-coordinate cache approximation"
            )

    # TileSight requires one logical value to keep one region geometry.  A
    # semantic buffer may legitimately be viewed through several index maps
    # or tile sizes.  Give equal views one value identity and split unequal
    # views.  This conservatively omits reuse *between* unequal views instead
    # of either rejecting the kernel or inventing an equivalence proof.
    view_ids: dict[tuple[str, tuple[int, ...], float], str] = {}
    views_per_buffer: dict[str, set[tuple[tuple[int, ...], float]]] = {}
    for access in selected_global:
        _count, _element_bytes, kept_axes, payload = access_projection[access.id]
        view_key = (kept_axes, payload)
        views_per_buffer.setdefault(access.buffer_id, set()).add(view_key)
        identity_key = (access.buffer_id, kept_axes, payload)
        if identity_key not in view_ids:
            view_ids[identity_key] = (
                f"{access.buffer_id.replace(':', '_')}__view_"
                f"{len(views_per_buffer[access.buffer_id]) - 1}"
            )
    if any(len(items) > 1 for items in views_per_buffer.values()):
        projection_assumptions.append(
            "unequal index views of one buffer use distinct conservative cache values"
        )

    for access in selected_global:
        element_count, element_bytes, kept_axes, payload = access_projection[access.id]
        value_identity = view_ids[(access.buffer_id, kept_axes, payload)]
        index_map = Projection(kept_axes)
        if access.id in read_tables:
            from tilesight.tilesight_new_api.cache.ir import IndexMap
            table = read_tables[access.id]
            index_map = official_read_index_map(table, IndexMap)
            # Upstream requires a value's complete canonical map and allocation
            # to agree. Different maps never share recency, even if some keys do.
            value_identity = f"{access.buffer_id.replace(':', '_')}__proved_read_{table.digest()}"
        region = TensorTileRegion(
            value=value_identity,
            index_map=index_map,
            tile_shape=(element_count,),
            element_bytes=element_bytes,
            payload_bytes=payload,
            allocation_bytes=payload,
        )
        phase_ids = index.direct_phase_ids_for_semantic_fact(access.id)
        if len(phase_ids) != 1 or phase_ids[0] not in selected_phases:
            raise ValueError("global cache event has no unique selected phase owner")
        phase_id = phase_ids[0]
        is_inner = periodic is not None and periodic in periodic_by_phase[phase_id]
        if periodic is None:
            is_inner = True
        mode = access.access_kind
        name = re.sub(r"[^A-Za-z0-9_]", "_", f"{access.id}_{mode}")
        transaction = payload
        if request.policy.transaction_policy == "ideal_aligned":
            transaction = float(
                ceil(transaction / request.model_config.l2_cacheline_bytes)
                * request.model_config.l2_cacheline_bytes
            )
        if mode == "read":
            official = CacheAccessIR.load(name, region, transaction_bytes=transaction)
        else:
            official = CacheAccessIR.store(
                name,
                region,
                transaction_bytes=transaction,
                write_policy=WritePolicy(propagation="write_through"),
                include_in_hit_rate=False,
                placement="tile",
            )
        official_accesses.append(official)
        binding = CacheAccessBinding(
            name,
            (access.id,),
            phase_id,
            access.buffer_id,
            access.buffer_id,
            mode,
            transfer_choices.get(access.id, access.requested_transport) or "coalesced_ldst",
            payload,
            "inner" if is_inner else "post_loop",
            "tile",
            "once_per_inner_iteration" if is_inner else "once_per_outer_tile",
            1,
            inner_iterations if is_inner else 1,
            1,
            1.0,
            read_region_proof=read_proofs.get(access.id),
        )
        bindings.append(binding)
        ownership.append(
            AccessCostOwnership(access.id, phase_id, "cache_hierarchy", (access.id,))
        )
        for resource in (
            "memory.ddr",
            "memory.l2",
            *(
                ("memory.l1_5",)
                if request.architecture.l1_5_group_size is not None
                else ()
            ),
        ):
            resource_ownership.append(
                MemoryResourceCostOwnership(
                    phase_id,
                    access.id,
                    resource,
                    "cache_hierarchy",
                    (access.id,),
                )
            )

    read_units = tuple(
        allocation_bytes[item.id]
        for item in selected_global
        if item.access_kind == "read"
    )
    if read_units:
        reuse_unit = min(read_units)
    else:
        # Stores still create L2/DDR traffic even when hit-rate reporting is
        # intentionally disabled for them.  The cache distance unit only
        # needs a positive allocation quantum, so use the smallest exact
        # store view and state the approximation explicitly.
        reuse_unit = min(allocation_bytes.values())
        projection_assumptions.append(
            "write-only cache programs use the smallest exact store allocation as the reuse unit"
        )
    assumptions = CacheModelAssumptionSnapshot(
        request.model_config.model_revision,
        request.model_config.backend,
        request.model_config.distance_unit,
        reuse_unit,
        request.model_config.reuse_unit_policy,
        request.model_config.l2_associativity,
        request.model_config.l2_cacheline_bytes,
        request.model_config.field_sources,
    )
    l2 = CacheLevelConfig(
        "l2",
        request.architecture.l2_capacity_bytes,
        reuse_unit,
        request.model_config.l2_associativity,
        request.model_config.l2_cacheline_bytes,
        distance_unit="tile_allocation",
    )
    l1_5_enabled = (
        request.architecture.l1_5_group_size is not None
        and request.architecture.l1_5_capacity_per_group_bytes / reuse_unit
        > request.architecture.l1_5_associativity
    )
    l1_5 = (
        CacheLevelConfig(
            "l1_5",
            request.architecture.l1_5_capacity_per_group_bytes,
            reuse_unit,
            request.architecture.l1_5_associativity,
            request.architecture.l1_5_cacheline_bytes,
            distance_unit="tile_allocation",
        )
        if l1_5_enabled
        else None
    )
    if request.architecture.l1_5_group_size is not None and not l1_5_enabled:
        projection_assumptions.append(
            "L1.5 SDCM is omitted because the access allocation leaves no valid associativity domain"
        )
        resource_ownership = [
            item for item in resource_ownership if item.resource != "memory.l1_5"
        ]
    problem = CacheProblem(
        grid=TileGrid(grid_shape, axes=grid_axis_names),
        accesses=tuple(official_accesses),
        traversal=traversal,
        l2=l2,
        l1_5=l1_5,
        l1_5_group_size=(request.architecture.l1_5_group_size or 0)
        if l1_5_enabled
        else 0,
        inner_iterations=inner_iterations,
        reduction=ReductionConfig(mode="anonymous_inner"),
        sampling=SamplingConfig(
            seed=request.policy.seed,
            sample_budget=request.policy.sample_budget,
        ),
        backend=request.model_config.backend,
    )
    projection_assumptions.append(
        "ordinary global LD/ST uses ideal coalesced transaction service"
    )
    if request.policy.transaction_policy == "ideal_aligned":
        projection_assumptions.append("ideal 128-byte transaction alignment")
    report = CacheProjectionReport(
        "approximate",
        problem.digest,
        tuple(item.id for item in selected_global),
        (),
        tuple(projection_assumptions),
        (),
        traversal_provenance,
    )
    return CacheProjectionResult(
        request.request_digest,
        problem,
        assumptions,
        tuple(bindings),
        tuple(ownership),
        tuple(resource_ownership),
        report,
    )


def project_cache_problem(request: CacheProjectionRequest) -> CacheProjectionResult:
    """Project facts or return a stable all-or-nothing incomplete result."""

    if type(request) is not CacheProjectionRequest:
        raise TypeError("cache projection requires an exact CacheProjectionRequest")
    try:
        result = _regular_contraction_projection(request)
        if request.phase_access_work is not None:
            counts = {item.access_id: item.bytes_per_phase_occurrence
                      for item in request.phase_access_work}
            for binding in result.bindings:
                if any(counts.get(access_id) != binding.payload_bytes_per_request
                       for access_id in binding.semantic_access_ids):
                    raise ValueError("regular cache geometry differs from phase-local Work")
        return result
    except _RegularContractionContradiction as contradiction:
        error: Exception = contradiction
    except (KeyError, TypeError, ValueError):
        try:
            return _generic_access_projection(request)
        except (KeyError, TypeError, ValueError) as generic_error:
            error = generic_error
    index = request.phase_fact_index()
    selected = set(_selected_phase_ids(request))
    buffers = {item.id: item for item in request.bundle.semantic.buffers}
    relevant = tuple(
        access.id
        for access in request.bundle.semantic.accesses
        if buffers[access.buffer_id].scope == "global"
        and any(
            phase_id in selected
            for phase_id in index.direct_phase_ids_for_semantic_fact(access.id)
        )
    )
    if not relevant:
        relevant = ("cache-access-unresolved",)
    owners = tuple(
        AccessCostOwnership(
            access_id,
            (
                index.direct_phase_ids_for_semantic_fact(access_id)[0]
                if len(index.direct_phase_ids_for_semantic_fact(access_id)) == 1
                else "phase:unresolved"
            ),
            "unresolved",
            (access_id,),
        )
        for access_id in relevant
    )
    return CacheProjectionResult(
        request.request_digest,
        None,
        None,
        (),
        owners,
        (),
        CacheProjectionReport(
            "insufficient_evidence",
            None,
            (),
            relevant,
            (),
            (_diagnostic("CACHE_PROJECTION_UNSUPPORTED", str(error)),),
        ),
    )


def _traffic(value: Any) -> MemoryTrafficEvidence:
    return MemoryTrafficEvidence(
        **{
            item.name: float(getattr(value, item.name))
            for item in fields(MemoryTrafficEvidence)
        }
    )


def evaluate_cache_projection(
    projection: CacheProjectionResult,
    *,
    tilesight_revision: str,
) -> MemoryHierarchyEvidence:
    """Evaluate one official problem and immediately own the stable result."""

    if projection.problem is None or projection.model_assumptions is None:
        raise ValueError("insufficient cache projection cannot be evaluated")
    from tilesight.tilesight_new_api.cache import model_cache

    result = model_cache(projection.problem)
    result_by_name = {item.name: item for item in result.per_access}
    evidence: list[AccessCacheEvidence] = []
    for binding in projection.bindings:
        item = result_by_name[binding.cache_access_name]
        expected = projection.problem.grid.total_tiles * binding.repetitions
        if abs(item.request_count - expected) > 1e-9 * max(expected, 1):
            raise ValueError("cache request count violates outer-grid multiplicity")
        traffic = item.traffic
        evidence.append(
            AccessCacheEvidence(
                binding.cache_access_name,
                binding.semantic_access_ids,
                binding.phase_id,
                binding.semantic_placement,
                binding.tilesight_placement,
                binding.modeled_occurrence_scope,
                item.request_count,
                item.l1_5_hit_rate,
                item.l2_served_rate,
                item.l2_hit_rate_of_l1_5_misses,
                item.ddr_miss_rate,
                traffic.payload_read_bytes,
                traffic.payload_write_bytes,
                traffic.l1_5_request_bytes,
                traffic.l2_request_bytes,
                traffic.ddr_read_bytes,
                traffic.ddr_write_bytes,
                traffic.rfo_bytes,
                traffic.transaction_amplification_bytes,
            )
        )
    return MemoryHierarchyEvidence(
        "memory-hierarchy-evidence/v1",
        projection.request_digest,
        result.problem_digest,
        tilesight_revision,
        projection.report.status,
        tuple(evidence),
        result.aggregate.l1_5_hit_rate,
        result.aggregate.l2_hit_rate,
        result.aggregate.ddr_miss_rate,
        _traffic(result.traffic),
        projection.model_assumptions,
        projection.report.assumptions,
        tuple(
            _diagnostic("CACHE_MODEL_DIAGNOSTIC", message)
            for message in result.diagnostics
        ),
        projection.report.traversal_provenance,
    )


__all__ = ["evaluate_cache_projection", "project_cache_problem"]
