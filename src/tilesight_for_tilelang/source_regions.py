"""Cost-free execution-region and source-binding views.

The canonical facts remain ``KernelPlan`` and ``ResolvedScheduleGraph``.  This
module does not rediscover semantics; it gives downstream cost and TileSight
assembly one deterministic view of bindings, phase occurrences, topology, and
multiplicity ownership.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

from .contracts import content_digest
from .source_dag import SourceDAG
from .source_semantics import SourceSemanticIndex
from .source_work import (
    build_source_multiplicity_ledger,
    resolve_source_dimension,
    resolve_source_integer_bindings,
)


@dataclass(frozen=True)
class SourceBinding:
    name: str
    value: int | float | bool | str
    source: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class BufferShapeBinding:
    buffer_fact_id: str
    shape: tuple[int, ...]
    dtype: str
    source: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class ScalarBufferValueBinding:
    buffer_fact_id: str
    value: int | bool
    source: str
    evidence_ids: tuple[str, ...]
    fidelity: Literal["exact", "declared_scenario"] = "exact"


@dataclass(frozen=True)
class BranchDecision:
    control_fact_id: str
    outcome: Literal["true", "false", "unresolved"]
    source: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceBindingContext:
    scalar_parameters: tuple[SourceBinding, ...]
    buffer_shapes: tuple[BufferShapeBinding, ...]
    scalar_buffer_values: tuple[ScalarBufferValueBinding, ...] = ()
    loop_variables: tuple[SourceBinding, ...] = ()
    branch_decisions: tuple[BranchDecision, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    @property
    def scalar_values(self) -> dict[str, int | float | bool | str]:
        return {item.name: item.value for item in self.scalar_parameters}


@dataclass(frozen=True)
class PhaseOccurrence:
    occurrence_id: str
    phase_id: str
    parent_region_node_id: str
    source_region_ids: tuple[str, ...]


@dataclass(frozen=True)
class ExecutionRegionNode:
    node_id: str
    kind: Literal[
        "sequence",
        "phase",
        "finite_loop",
        "conditional",
        "periodic_loop",
        "persistent_loop",
    ]
    child_ids: tuple[str, ...]
    trip_count: int | None
    trip_count_expr_id: str | None
    source_region_ids: tuple[str, ...]
    source_phase_id: str | None = None


@dataclass(frozen=True)
class IterationRange:
    start: int
    stop_exclusive: int
    step: int
    source_loop_id: str
    equivalence_proof_ids: tuple[str, ...]

    @property
    def cardinality(self) -> int:
        return len(range(self.start, self.stop_exclusive, self.step))


@dataclass(frozen=True)
class ExecutionSegment:
    segment_id: str
    owner_axis_id: str
    parent_region_node_id: str
    predicate_expr_id: str | None
    iteration_domain: IterationRange
    trip_count: int
    work_timing_key: str
    equivalence_proof_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.iteration_domain.step == 0:
            raise ValueError("execution segment step cannot be zero")
        if self.trip_count != self.iteration_domain.cardinality:
            raise ValueError("execution segment trip count differs from its range")


@dataclass(frozen=True)
class ExecutionScenario:
    scenario_id: str
    predicate_control_ids: tuple[str, ...]
    active_region_ids: tuple[str, ...]
    active_phase_ids: tuple[str, ...]
    binding_evidence_ids: tuple[str, ...]
    mutual_exclusion_proof_ids: tuple[str, ...]
    exhaustive_proof_ids: tuple[str, ...]


@dataclass(frozen=True)
class TopologyDisposition:
    source_fact_id: str
    source_kind: Literal["dependency", "carry", "pipeline_buffer", "control"]
    disposition: Literal[
        "periodic_dependency",
        "periodic_token_or_lifetime",
        "region_source_order",
        "scenario_predicate",
        "segment_boundary",
        "structurally_redundant",
    ]
    source_phase_ids: tuple[str, ...]
    target_phase_ids: tuple[str, ...]
    source_event_kind: Literal["start", "done", "none"]
    target_event_kind: Literal["start", "done", "none"]
    iteration_distance: int
    capacity: int | str | None
    evidence_ids: tuple[str, ...]
    proof: str
    condition_expr_id: str | None = None
    condition_dependency_kinds: tuple[
        Literal["parameter", "axis", "memory_state", "effect", "unresolved"],
        ...,
    ] = ()
    launch_invariance_proof_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionRegionPlan:
    root_region_id: str
    nodes: tuple[ExecutionRegionNode, ...]
    occurrences: tuple[PhaseOccurrence, ...]
    multiplicity_entry_ids: tuple[str, ...]
    multiplicity_digest: str
    finite_region_axis_ids: tuple[str, ...]
    periodic_axis_ids: tuple[str, ...]
    segments: tuple[ExecutionSegment, ...]
    scenarios: tuple[ExecutionScenario, ...]
    topology: tuple[TopologyDisposition, ...]
    topology_expected_fact_ids: tuple[str, ...]
    topology_digest: str
    serial_policy_reasons: tuple[str, ...]
    assumptions: tuple[str, ...]
    persistent_policy: Literal[
        "not_applicable", "native_assignment", "serial_source"
    ] = "not_applicable"
    persistent_policy_evidence_ids: tuple[str, ...] = ()
    persistent_policy_reason: str | None = None

    def __post_init__(self) -> None:
        actual = tuple(item.source_fact_id for item in self.topology)
        if len(actual) != len(set(actual)):
            raise ValueError("topology disposition contains duplicate source facts")
        if set(actual) != set(self.topology_expected_fact_ids):
            raise ValueError("topology disposition is not an exact source-fact cover")

    def digest(self) -> str:
        return content_digest(asdict(self))


def _tensor_metadata(value: Any) -> tuple[tuple[int, ...], str] | None:
    if isinstance(value, Mapping) and value.get("kind") == "tensor":
        shape = value.get("shape")
        dtype = value.get("dtype")
    else:
        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
    if shape is None or dtype is None:
        return None
    try:
        return tuple(int(item) for item in shape), str(dtype).replace("torch.", "")
    except (TypeError, ValueError):
        return None


def _runtime_scalar(value: Any) -> int | float | bool | None:
    if type(value) in {int, float, bool}:
        return value
    shape = getattr(value, "shape", None)
    device = str(getattr(value, "device", ""))
    if shape is not None and tuple(shape) == () and device == "cpu":
        candidate = value.item()
        return candidate if type(candidate) in {int, float, bool} else None
    return None


def _integer_parameter(
    parameters: Mapping[str, Any], *names: str
) -> tuple[str, int] | None:
    for name in names:
        value = parameters.get(name)
        if type(value) is int:
            return name, value
    return None


def _declared_uniform_buffer_value(
    name: str, parameters: Mapping[str, Any]
) -> tuple[int, tuple[str, ...]] | None:
    """Resolve only TileOps Python contracts that prove one uniform value.

    The rule is deliberately lexical and centralized: it consumes declared
    Python specialization values, never device data.  A split-length buffer is
    uniform only when the declared total is exactly divisible by the declared
    split count; otherwise it is left unresolved for scenario/range handling.
    """

    candidates = [name]
    if name.startswith("real_"):
        candidates.append(name.removeprefix("real_"))
    if name.startswith("l_"):
        candidates.append(name.removeprefix("l_"))
    if name.endswith("_input"):
        candidates.append(name.removesuffix("_input"))
    for candidate in tuple(candidates):
        if candidate.startswith("l_"):
            candidates.append(candidate.removeprefix("l_"))
        if candidate.endswith("_input"):
            candidates.append(candidate.removesuffix("_input"))
    for candidate in dict.fromkeys(candidates):
        resolved = _integer_parameter(parameters, candidate)
        if resolved is not None:
            key, value = resolved
            return value, (f"python:{key}",)

    lowered = name.lower()
    if "num_input" in lowered:
        total = _integer_parameter(
            parameters, "seq_len_kv", "seqlen_kv", "seq_len", "seqlen"
        )
        if total is not None:
            return total[1], (f"python:{total[0]}", "proof:declared_input_length")
    if lowered.endswith("_s_min"):
        return 0, ("proof:declared_zero_start",)
    if lowered.endswith("_e_max"):
        total = _integer_parameter(
            parameters, "seq_len_kv", "seqlen_kv", "seq_len", "seqlen"
        )
        if total is not None:
            return total[1], (f"python:{total[0]}", "proof:declared_end_bound")
    if "split_length" in lowered:
        total = _integer_parameter(
            parameters, "seqlen_kv", "seq_len_kv", "max_seqlen_kv"
        )
        splits = _integer_parameter(parameters, "num_split", "num_splits")
        if total is not None and splits is not None and splits[1] > 0:
            quotient, remainder = divmod(total[1], splits[1])
            if remainder == 0:
                return quotient, (
                    f"python:{total[0]}",
                    f"python:{splits[0]}",
                    "proof:uniform_exact_split",
                )
    return None


def build_source_binding_context(
    source_dag: SourceDAG,
    *,
    scalar_parameters: Mapping[str, Any] | None = None,
    runtime_arguments: Sequence[Any] = (),
    prim_func: Any | None = None,
) -> SourceBindingContext:
    """Bind explicit scalars and positional tensor metadata without execution."""

    scalar_by_name = {
        key: SourceBinding(key, value, "python_parameter", (f"python:{key}",))
        for key, value in sorted((scalar_parameters or {}).items())
        if type(value) in {int, float, bool, str}
    }
    if prim_func is not None:
        buffer_map = prim_func.buffer_map
        runtime_by_name: dict[str, list[tuple[int, int | float | bool]]] = {}
        for index, (param, argument) in enumerate(
            zip(prim_func.params, runtime_arguments)
        ):
            if param in buffer_map:
                continue
            value = _runtime_scalar(argument)
            if value is None:
                continue
            name = str(getattr(param, "name", param))
            runtime_by_name.setdefault(name, []).append((index, value))
        for name, candidates in runtime_by_name.items():
            distinct = {value for _index, value in candidates}
            if len(distinct) != 1:
                # TIR may reuse a display name for distinct SSA scalar params.
                # A name-only binding is then not a valid identity proof.
                continue
            index, value = candidates[0]
            existing = scalar_by_name.get(name)
            if existing is not None and existing.value != value:
                raise ValueError(
                    f"conflicting source scalar binding {name!r}: "
                    f"{existing.value!r} versus runtime {value!r}"
                )
            scalar_by_name[name] = SourceBinding(
                name,
                value,
                "runtime_scalar_argument",
                (f"runtime_scalar_argument:{index}",),
            )
    scalar = tuple(scalar_by_name[key] for key in sorted(scalar_by_name))
    input_buffers = tuple(
        item
        for item in source_dag.bundle.semantic.buffers
        if item.scope == "global" and item.role in {"input", "output"}
    )
    buffers_list: list[BufferShapeBinding] = []
    scalar_buffer_values_list: list[ScalarBufferValueBinding] = []
    if prim_func is not None:
        parameter_buffers = tuple(
            (index, prim_func.buffer_map[param])
            for index, param in enumerate(prim_func.params)
            if param in prim_func.buffer_map
        )
        # Semantic extraction registers parameter buffers in PrimFunc order.
        # Keeping the positional relationship avoids guessing by display name,
        # which is not a stable identity and may be reused by SSA values.
        for (argument_index, _tir_buffer), semantic_buffer in zip(
            parameter_buffers, input_buffers
        ):
            if argument_index >= len(runtime_arguments):
                continue
            argument = runtime_arguments[argument_index]
            metadata = _tensor_metadata(argument)
            if metadata is not None:
                buffers_list.append(
                    BufferShapeBinding(
                        semantic_buffer.id,
                        metadata[0],
                        metadata[1],
                        "runtime_tensor_metadata",
                        (
                            semantic_buffer.id,
                            f"runtime_argument:{argument_index}",
                        ),
                    )
                )
            value = _runtime_scalar(argument)
            if (
                semantic_buffer.role == "input"
                and semantic_buffer.shape == ()
                and type(value) in {int, bool}
            ):
                scalar_buffer_values_list.append(
                    ScalarBufferValueBinding(
                        semantic_buffer.id,
                        value,
                        "runtime_scalar_buffer_argument",
                        (
                            semantic_buffer.id,
                            f"runtime_argument:{argument_index}",
                        ),
                    )
                )
    explicit_buffer_ids = {
        item.buffer_fact_id for item in scalar_buffer_values_list
    }
    for semantic_buffer in source_dag.bundle.semantic.buffers:
        if semantic_buffer.id in explicit_buffer_ids:
            continue
        resolved = _declared_uniform_buffer_value(
            semantic_buffer.name, scalar_parameters or {}
        )
        if resolved is None:
            continue
        value, proof_ids = resolved
        scalar_buffer_values_list.append(
            ScalarBufferValueBinding(
                semantic_buffer.id,
                value,
                "python_declared_uniform_buffer",
                (semantic_buffer.id, *proof_ids),
                "declared_scenario",
            )
        )
    total = _integer_parameter(
        scalar_parameters or {},
        "seqlen_kv",
        "seq_len_kv",
        "max_seqlen_kv",
    )
    splits = _integer_parameter(
        scalar_parameters or {}, "num_split", "num_splits"
    )
    block = _integer_parameter(
        scalar_parameters or {}, "block_N", "block_n"
    )
    if (
        total is not None
        and splits is not None
        and block is not None
        and splits[1] > 0
        and block[1] > 0
        and total[1] % splits[1] == 0
    ):
        tiles = (total[1] // splits[1] + block[1] - 1) // block[1]
        proof = (
            f"python:{total[0]}",
            f"python:{splits[0]}",
            f"python:{block[0]}",
            "proof:uniform_exact_split_tile_count",
        )
        for name in ("loop_range", "n_tiles"):
            existing = scalar_by_name.get(name)
            if existing is not None and existing.value != tiles:
                raise ValueError(
                    f"derived source scalar {name!r} conflicts with binding"
                )
            scalar_by_name[name] = SourceBinding(
                name, tiles, "python_declared_uniform_tile_count", proof
            )
        scalar = tuple(scalar_by_name[key] for key in sorted(scalar_by_name))
    buffers = tuple(buffers_list)
    scalar_buffer_values = tuple(scalar_buffer_values_list)
    evidence = tuple(
        dict.fromkeys(
            evidence_id
            for item in (*scalar, *buffers, *scalar_buffer_values)
            for evidence_id in item.evidence_ids
        )
    )
    return SourceBindingContext(
        scalar,
        buffers,
        scalar_buffer_values,
        evidence_ids=evidence,
    )


def build_execution_region_plan(
    source_dag: SourceDAG,
    *,
    externally_iterated_axis_ids: tuple[str, ...] = (),
    parameter_bindings: Mapping[str, Any] | None = None,
    scalar_buffer_values: Mapping[str, int] | None = None,
    lift_periodic_axes: bool = True,
) -> ExecutionRegionPlan:
    """Create a topology-complete audit tree from the resolved schedule graph."""

    graph = source_dag.graph
    regions = {item.id: item for item in graph.execution_regions}
    region_order = {item.id: index for index, item in enumerate(graph.execution_regions)}
    semantic_loops = {
        item.region_id: item for item in source_dag.bundle.semantic.loops
    }
    loop_by_resolved = {
        resolved.id: semantic_loops.get(resolved.semantic_region_ids[0])
        for resolved in graph.execution_regions
        if resolved.semantic_region_ids
    }
    depths: dict[str, int] = {}

    def depth(region_id: str) -> int:
        if region_id in depths:
            return depths[region_id]
        parent = regions[region_id].parent_id
        value = 0 if parent is None or parent not in regions else depth(parent) + 1
        depths[region_id] = value
        return value

    def ancestors(region_id: str) -> tuple[str, ...]:
        result = []
        current: str | None = region_id
        while current is not None and current in regions:
            result.append(current)
            current = regions[current].parent_id
        return tuple(result)

    def common_anchor(candidate_ids: tuple[str, ...]) -> str:
        if not candidate_ids:
            return graph.root_execution_region_id
        common = set(ancestors(candidate_ids[0]))
        for candidate_id in candidate_ids[1:]:
            common.intersection_update(ancestors(candidate_id))
        if not common:
            return graph.root_execution_region_id
        return max(common, key=depth)

    phase_anchor: dict[str, str] = {}
    for phase in graph.phases:
        origin_candidates = tuple(
            item.id
            for item in graph.execution_regions
            if set(item.semantic_region_ids).intersection(phase.semantic_region_ids)
        )
        ownership_candidates = tuple(
            item.id for item in graph.execution_regions if phase.id in item.phase_ids
        )
        phase_anchor[phase.id] = common_anchor(
            origin_candidates or ownership_candidates
        )

    phases_below: dict[str, set[str]] = {item: set() for item in regions}
    for phase_id, anchor in phase_anchor.items():
        for ancestor in ancestors(anchor):
            phases_below[ancestor].add(phase_id)

    semantic = source_dag.bundle.semantic
    semantic_axes = {item.id: item for item in semantic.axes}
    periodic_loop_ids = {
        loop_id
        for annotation in graph.periodic_annotations
        for loop_id in annotation.semantic_loop_ids
    }
    periodic_axis_ids = tuple(
        loop.axis_id
        for loop in semantic.loops
        if lift_periodic_axes
        and loop.id in periodic_loop_ids
        and loop.axis_id is not None
    )
    finite_region_axis_ids = []
    for resolved_region_id, loop in loop_by_resolved.items():
        if loop is None or loop.axis_id is None:
            continue
        axis = semantic_axes.get(loop.axis_id)
        binding = "" if axis is None else axis.binding_tag or ""
        if (
            binding.startswith(("blockIdx", "threadIdx"))
            or loop.persistent
            or loop.id in periodic_loop_ids
        ):
            continue
        if len(phases_below[resolved_region_id]) > 1:
            finite_region_axis_ids.append(loop.axis_id)
    finite_region_axis_ids_tuple = tuple(dict.fromkeys(finite_region_axis_ids))

    resolved_bindings = resolve_source_integer_bindings(
        semantic,
        dict(parameter_bindings or {}),
        dict(scalar_buffer_values or {}),
    )
    integer_bindings = {
        key: int(value)
        for key, value in resolved_bindings.items()
        if type(value) in {int, bool}
    }
    semantic_index = SourceSemanticIndex(semantic)

    phase_children: dict[str, list[str]] = {item.id: [] for item in graph.execution_regions}
    occurrences = []
    for index, phase in enumerate(graph.phases):
        parent = phase_anchor[phase.id]
        occurrence_id = f"source.occurrence.{index}.{phase.id.replace(':', '.')}"
        phase_children[parent].append(occurrence_id)
        occurrences.append(
            PhaseOccurrence(
                occurrence_id,
                phase.id,
                parent,
                phase.semantic_region_ids,
            )
        )

    occurrence_by_id = {item.occurrence_id: item for item in occurrences}

    def child_order_key(child_id: str) -> tuple[int, int, str]:
        if child_id in regions:
            return (region_order[child_id], 0, child_id)
        occurrence = occurrence_by_id[child_id]
        phase = next(item for item in graph.phases if item.id == occurrence.phase_id)
        origins = [
            region_order[item.id]
            for item in graph.execution_regions
            if set(item.semantic_region_ids).intersection(phase.semantic_region_ids)
        ]
        return (min(origins, default=10**9), 1, child_id)

    nodes = []
    for region in graph.execution_regions:
        loop = loop_by_resolved.get(region.id)
        if region.kind == "periodic_loop":
            kind = "periodic_loop"
        elif region.kind == "persistent_loop":
            kind = "persistent_loop"
        elif loop is not None and loop.axis_id in finite_region_axis_ids_tuple:
            kind = "finite_loop"
        elif region.kind == "branch":
            kind = "conditional"
        else:
            kind = "sequence"
        trip_count = None
        trip_count_expr_id = None
        if kind in {"finite_loop", "periodic_loop", "persistent_loop"} and loop is not None:
            trip_count = resolve_source_dimension(loop.trip_count, resolved_bindings)
            trip_count_expr_id = loop.trip_count_expr_id
            if trip_count is None and trip_count_expr_id is not None:
                try:
                    trip_count = semantic_index.evaluate_expression(
                        trip_count_expr_id,
                        integer_bindings,
                        dict(scalar_buffer_values or {}),
                    )
                except ValueError:
                    trip_count = None
        nodes.append(
            ExecutionRegionNode(
                region.id,
                kind,  # type: ignore[arg-type]
                tuple(
                    sorted(
                        (*region.child_ids, *phase_children[region.id]),
                        key=child_order_key,
                    )
                ),
                trip_count,
                trip_count_expr_id,
                region.semantic_region_ids,
            )
        )
    nodes.extend(
        ExecutionRegionNode(
            item.occurrence_id,
            "phase",
            (),
            None,
            None,
            item.source_region_ids,
            item.phase_id,
        )
        for item in occurrences
    )

    periodic_phase_sets = tuple(
        set(
            next(
                region.phase_ids
                for region in graph.execution_regions
                if region.id == annotation.resolved_region_id
            )
        )
        for annotation in graph.periodic_annotations
    )

    def same_periodic_region(source_ids: tuple[str, ...], target_ids: tuple[str, ...]) -> bool:
        endpoints = {*source_ids, *target_ids}
        return bool(endpoints) and any(endpoints.issubset(values) for values in periodic_phase_sets)

    topology = []
    for item in graph.dependencies:
        periodic = same_periodic_region(
            (item.source_phase_id,), (item.target_phase_id,)
        )
        topology.append(
            TopologyDisposition(
                item.id,
                "dependency",
                "periodic_dependency" if periodic else "region_source_order",
                (item.source_phase_id,),
                (item.target_phase_id,),
                "done",
                "start",
                item.iteration_distance,
                None,
                item.evidence_ids,
                (
                    "dependency is submitted to the periodic DAG"
                    if periodic
                    else "dependency is preserved by recursive source region order"
                ),
            )
        )
    for item in graph.carries:
        periodic = same_periodic_region(
            (item.source_phase_id,), (item.target_phase_id,)
        )
        topology.append(
            TopologyDisposition(
                item.id,
                "carry",
                "periodic_dependency" if periodic else "segment_boundary",
                (item.source_phase_id,),
                (item.target_phase_id,),
                "done",
                "start",
                item.iteration_distance,
                None,
                item.evidence_ids,
                (
                    "carry is submitted to the periodic DAG"
                    if periodic
                    else "finite iteration boundary preserves the carry distance"
                ),
            )
        )
    for item in graph.pipeline_buffers:
        periodic = same_periodic_region(
            item.producer_phase_ids, item.consumer_phase_ids
        )
        topology.append(
            TopologyDisposition(
                item.id,
                "pipeline_buffer",
                (
                    "periodic_token_or_lifetime"
                    if periodic
                    else "region_source_order"
                ),
                item.producer_phase_ids,
                item.consumer_phase_ids,
                "done",
                "start",
                0,
                item.capacity,
                item.evidence_ids,
                (
                    "buffer credit/lifetime is submitted to the periodic DAG"
                    if periodic
                    else "finite source order retains producer before consumers"
                ),
            )
        )
    axis_names = {item.name: item for item in semantic.axes}
    finite_names = {
        semantic_axes[item].name
        for item in finite_region_axis_ids_tuple
        if item in semantic_axes
    }
    mapped_names = {
        item.name
        for item in semantic.axes
        if (item.binding_tag or "").startswith(("blockIdx", "threadIdx"))
    }
    phase_facts = {
        phase.id: set(phase.semantic_region_ids) for phase in graph.phases
    }
    semantic_regions = {item.id: item for item in semantic.regions}

    def semantic_subtree_ids(region_id: str | None) -> tuple[str, ...]:
        if region_id is None or region_id not in semantic_regions:
            return ()
        pending = [region_id]
        values = []
        while pending:
            current = pending.pop()
            if current in values or current not in semantic_regions:
                continue
            values.append(current)
            pending.extend(reversed(semantic_regions[current].child_ids))
        return tuple(values)

    scenarios: list[ExecutionScenario] = []
    serial_policy_reasons: list[str] = []
    for control in semantic.controls:
        owner_phases = tuple(
            phase_id
            for phase_id, fact_ids in phase_facts.items()
            if control.region_id in fact_ids
        )
        condition_dependencies = semantic_index.expression_dependencies(
            control.condition_expr_id
        )
        variables = set(condition_dependencies.variable_names)
        dependency_kinds = []
        if variables.intersection(axis_names):
            dependency_kinds.append("axis")
        if variables - set(axis_names):
            dependency_kinds.append("parameter")
        if condition_dependencies.access_ids:
            dependency_kinds.append("memory_state")
        if condition_dependencies.effect_call_ids:
            dependency_kinds.append("effect")
        if condition_dependencies.unresolved_expression_ids:
            dependency_kinds.append("unresolved")
        launch_invariance_proof_ids: tuple[str, ...] = ()
        if control.kind == "conditional_branch":
            if condition_dependencies.depends_on_runtime_state:
                disposition = "structurally_redundant"
                proof = (
                    "runtime-data/effect predicate remains inside semantic Work; "
                    "it is not a launch-invariant whole-kernel scenario"
                )
            elif variables.intersection(finite_names):
                disposition = "segment_boundary"
                proof = "condition varies only across an explicit finite iteration boundary"
            elif variables.intersection(mapped_names) or variables.intersection(axis_names):
                disposition = "structurally_redundant"
                proof = "lane/element predicate remains inside semantic Work and adds no independent schedule edge"
            else:
                disposition = "scenario_predicate"
                proof = "launch-invariant condition is represented by the bound execution scenario"
                launch_invariance_proof_ids = tuple(
                    item
                    for item in (control.condition_expr_id, *control.occurrence_ids)
                    if item is not None
                )
        elif control.kind in {"loop_control", "persistent_break"}:
            disposition = "segment_boundary"
            proof = "loop control is represented by the corresponding finite or persistent region boundary"
        elif same_periodic_region(owner_phases, owner_phases):
            disposition = "periodic_token_or_lifetime"
            proof = "control effect is represented inside the periodic dependency graph"
        else:
            disposition = "region_source_order"
            proof = "control effect is retained by source phase and recursive region order"
        topology.append(
            TopologyDisposition(
                control.id,
                "control",
                disposition,  # type: ignore[arg-type]
                owner_phases,
                owner_phases,
                "none",
                "none",
                0,
                None,
                tuple(dict.fromkeys((control.id, *control.occurrence_ids))),
                proof,
                control.condition_expr_id,
                tuple(dependency_kinds),
                launch_invariance_proof_ids,
            )
        )
        if control.kind == "conditional_branch" and disposition == "scenario_predicate":
            true_semantics = set(semantic_subtree_ids(control.true_region_id))
            false_semantics = set(semantic_subtree_ids(control.false_region_id))
            for outcome, active_semantics in (
                ("true", true_semantics),
                ("false", false_semantics),
            ):
                active_regions = tuple(
                    item.id
                    for item in graph.execution_regions
                    if active_semantics.intersection(item.semantic_region_ids)
                )
                active_phases = tuple(
                    phase.id
                    for phase in graph.phases
                    if active_semantics.intersection(phase.semantic_region_ids)
                )
                scenarios.append(
                    ExecutionScenario(
                        scenario_id=f"source.scenario.{control.id}.{outcome}",
                        predicate_control_ids=(control.id,),
                        active_region_ids=active_regions,
                        active_phase_ids=active_phases,
                        binding_evidence_ids=launch_invariance_proof_ids,
                        mutual_exclusion_proof_ids=(control.id,),
                        exhaustive_proof_ids=(control.id,),
                    )
                )
            if disposition == "scenario_predicate":
                serial_policy_reasons.append(
                    f"unbound launch-invariant branch {control.id} is represented by "
                    "an explicit true/false scenario pair; native evaluation must "
                    "submit mutually exclusive whole-kernel scenarios separately"
                )
    ledger = build_source_multiplicity_ledger(
        source_dag,
        externally_iterated_axis_ids=externally_iterated_axis_ids,
        finite_region_axis_ids=finite_region_axis_ids_tuple,
        lift_periodic_axes=lift_periodic_axes,
    )
    topology_expected = (
        *(item.id for item in graph.dependencies),
        *(item.id for item in graph.carries),
        *(item.id for item in graph.pipeline_buffers),
        *(item.id for item in semantic.controls),
    )
    topology_digest = content_digest(tuple(asdict(item) for item in topology))
    persistent_loops = tuple(item for item in semantic.loops if item.persistent)
    persistent_policy: Literal[
        "not_applicable", "native_assignment", "serial_source"
    ] = "not_applicable"
    persistent_policy_evidence_ids: tuple[str, ...] = ()
    persistent_policy_reason: str | None = None
    if persistent_loops:
        native_evidence = []
        native_candidate = True
        for outer in persistent_loops:
            symbolic_descendants = tuple(
                item
                for item in semantic.loops
                if item.trip_count_expr_id is not None
                and semantic_index.descendant(item.region_id, outer.region_id)
            )
            if not symbolic_descendants:
                native_candidate = False
                break
            n_loop = symbolic_descendants[0]
            subwork = tuple(
                item
                for item in semantic.loops
                if item.loop_kind == "finite"
                and item.trip_count is not None
                and semantic_index.descendant(n_loop.region_id, item.region_id)
                and semantic_index.descendant(item.region_id, outer.region_id)
            )
            if not subwork:
                native_candidate = False
                break
            native_evidence.extend((outer.id, n_loop.id, subwork[-1].id))
        if native_candidate:
            persistent_policy = "native_assignment"
            persistent_policy_evidence_ids = tuple(dict.fromkeys(native_evidence))
            persistent_policy_reason = (
                "persistent loops expose symbolic assignment loops and finite "
                "sub-work loops required by the native assignment composer"
            )
        else:
            persistent_policy = "serial_source"
            persistent_policy_evidence_ids = tuple(
                item.id for item in persistent_loops
            )
            persistent_policy_reason = (
                "persistent syntax does not match the native CTA-assignment "
                "contract; retain the complete source tree in serial order"
            )
    return ExecutionRegionPlan(
        graph.root_execution_region_id,
        tuple(nodes),
        tuple(occurrences),
        tuple(item.entry_id for item in ledger.entries),
        content_digest(ledger),
        finite_region_axis_ids_tuple,
        periodic_axis_ids,
        (),
        tuple(scenarios),
        tuple(topology),
        topology_expected,
        topology_digest,
        tuple(serial_policy_reasons),
        (
            "resolved graph is the sole phase/dependency topology owner",
            "operation-local loop multiplicity remains in Work",
            "multi-phase finite, periodic, and persistent multiplicity is consumed outside Work",
        ),
        persistent_policy,
        persistent_policy_evidence_ids,
        persistent_policy_reason,
    )


__all__ = [
    "BranchDecision",
    "BufferShapeBinding",
    "ExecutionRegionNode",
    "ExecutionRegionPlan",
    "ExecutionScenario",
    "ExecutionSegment",
    "IterationRange",
    "PhaseOccurrence",
    "ScalarBufferValueBinding",
    "SourceBinding",
    "SourceBindingContext",
    "TopologyDisposition",
    "build_execution_region_plan",
    "build_source_binding_context",
]
