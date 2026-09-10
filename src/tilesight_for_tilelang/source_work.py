"""Project canonical source-DAG facts into architecture-independent Work.

This module deliberately reuses the existing semantic Work interpreter.  It
does not derive a second schedule topology: phase ownership and periodic-loop
multiplicity come exclusively from ``ResolvedScheduleGraph``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .branch_partition import prove_parameterized_selectors
from .lowering.contracts import (
    AccessProjectionSet,
    InterpretedWork,
    LogicalWorkSpec,
    MultiplicityLedger,
    MultiplicityLedgerEntry,
    MultiplicityMirror,
    WorkAxisOwnership,
    WorkDomainOwnership,
)
from .lowering.work import (
    TileLangSemanticInterpreter,
    project_logical_access_footprint,
)
from .phase_facts import PhaseFactIndex
from .semantic_order import semantic_region_preorder
from .semantic_values import SemanticValueIndex
from .source_dag import SourceDAG
from .source_semantics import SourceSemanticIndex
from .vnext_schema import KernelPlan, SemanticOperationFact


def resolve_source_dimension(
    value: int | str, bindings: dict[str, object]
) -> int | None:
    """Evaluate one source integer dimension with the restricted evaluator."""

    from .lowering.work import _resolve_dimension

    return _resolve_dimension(value, bindings)


@dataclass(frozen=True)
class SourceWorkPhase:
    """Semantic Work attached to one canonical resolved phase."""

    phase_id: str
    operation_ids: tuple[str, ...]
    operations: tuple[InterpretedWork, ...]


@dataclass(frozen=True)
class WorkAccountingDisposition:
    """Unique accounting outcome for one semantic operation."""

    semantic_operation_id: str
    phase_id: str
    disposition: Literal[
        "work", "structural_zero", "predicate_disabled", "unused_pure_definition"
    ]
    reason: str
    evidence_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceWorkProjection:
    """Architecture-independent Work projection for an entire SourceDAG."""

    domain_ownership: WorkDomainOwnership
    multiplicity: MultiplicityLedger
    interpreted_operations: tuple[InterpretedWork, ...]
    phases: tuple[SourceWorkPhase, ...]
    accounting_dispositions: tuple[WorkAccountingDisposition, ...]


@dataclass(frozen=True)
class _SemanticWorkFacts:
    """Narrow indexed view required by ``TileLangSemanticInterpreter``."""

    semantic: KernelPlan
    buffer_shape_overrides: dict[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "value_index", SemanticValueIndex(self.semantic))
        object.__setattr__(
            self, "domains", {item.id: item for item in self.semantic.domains}
        )
        object.__setattr__(self, "axes", {item.id: item for item in self.semantic.axes})
        object.__setattr__(
            self, "buffers", {item.id: item for item in self.semantic.buffers}
        )
        object.__setattr__(
            self, "accesses", {item.id: item for item in self.semantic.accesses}
        )
        object.__setattr__(
            self,
            "expressions",
            {item.id: item for item in self.semantic.expressions},
        )
        object.__setattr__(
            self,
            "_preorder",
            semantic_region_preorder(
                self.semantic.regions, self.semantic.root_region_id
            ),
        )

    def operation_order(self) -> tuple[SemanticOperationFact, ...]:
        preorder = self._preorder
        return tuple(
            sorted(
                self.semantic.operations,
                key=lambda item: (preorder.get(item.region_id, 10**9), item.id),
            )
        )


def _resolved_integer_bindings(
    semantic: KernelPlan,
    base: dict[str, object],
    buffer_values: dict[str, int] | None = None,
) -> dict[str, object]:
    """Resolve unambiguous TIR Bind definitions from the expression graph."""

    result = dict(base)
    root = next(r for r in semantic.regions if r.id == semantic.root_region_id)
    if root.source.details.get('workload_value_schema') == '1':
        # All formal quantity fields are already projected by fact identity.
        # Never turn buffer entry contents or local axis values into globals.
        return result
    buffers = {item.id: item for item in semantic.buffers}
    for buffer_id, value in (buffer_values or {}).items():
        buffer = buffers.get(buffer_id)
        if buffer is None:
            raise ValueError(f"unknown source buffer value binding {buffer_id!r}")
        existing = result.get(buffer.name)
        if existing is not None and existing != value:
            raise ValueError(
                f"source buffer value {buffer.name!r} conflicts with scalar binding"
            )
        result[buffer.name] = value
    loops_by_axis = {
        item.axis_id: item for item in semantic.loops if item.axis_id is not None
    }
    for axis in semantic.axes:
        loop = loops_by_axis.get(axis.id)
        if loop is not None and loop.trip_count == 1:
            existing = result.get(axis.name)
            if existing is not None and existing != 0:
                raise ValueError(
                    f"single-iteration loop axis {axis.name!r} conflicts with binding"
                )
            result[axis.name] = 0
    # Local values are resolved by definition identity at their use sites.
    return result


def resolve_source_integer_bindings(
    semantic: KernelPlan,
    base: dict[str, object],
    buffer_values: dict[str, int] | None = None,
) -> dict[str, object]:
    """Public source-layer entry for auditable restricted integer binding."""

    return _resolved_integer_bindings(semantic, base, buffer_values)


def project_source_access_footprint(
    source_dag: SourceDAG,
    *,
    access_ids: tuple[str, ...],
    domain_ownership: WorkDomainOwnership,
    parameter_bindings: dict[str, object] | None = None,
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
) -> AccessProjectionSet | None:
    """Project access-only actions with the ordinary semantic Work rules.

    Some TIR loads belong directly to a control or synchronization action and
    therefore have no ``SemanticOperationFact`` owner.  Their dynamic byte
    count still follows the same source axes and restricted integer bindings
    as operation-owned accesses.
    """

    semantic = source_dag.bundle.semantic
    facts = _SemanticWorkFacts(semantic, dict(buffer_shape_overrides or {}))
    resolved = _resolved_integer_bindings(
        semantic,
        dict(parameter_bindings or {}),
        scalar_buffer_values,
    )
    accesses = {item.id: item for item in semantic.accesses}
    unknown = sorted(set(access_ids) - set(accesses))
    if unknown:
        raise ValueError(f"unknown semantic access ids: {unknown!r}")
    from .access_relations import AccessUseIndex

    access_uses = AccessUseIndex(semantic)
    read_bytes, write_bytes, records = 0, 0, ()
    for access_id in access_ids:
        work_axis_ids = tuple(
            axis_id for axis_id in accesses[access_id].enclosing_axis_ids
            if axis_id not in domain_ownership.lifted_axis_ids
            and axis_id not in access_uses.loop_bound_axis_ids(access_id)
        )
        footprint = project_logical_access_footprint(
            access_ids=(access_id,), facts=facts, bindings=resolved,
            work_axis_ids=work_axis_ids,
        )
        if footprint is None:
            return None
        reads, writes, access_records = footprint
        read_bytes += reads
        write_bytes += writes
        records += access_records
    buffers = {item.id: item for item in semantic.buffers}
    return AccessProjectionSet(
        access_scopes=tuple(
            sorted(
                {
                    buffers[accesses[access_id].buffer_id].scope
                    for access_id in access_ids
                }
            )
        ),
        read_bytes=read_bytes,
        write_bytes=write_bytes,
        access_footprints=records,
    )


def build_source_work_domain_ownership(
    source_dag: SourceDAG,
    *,
    externally_iterated_axis_ids: tuple[str, ...] = (),
    finite_region_axis_ids: tuple[str, ...] = (),
    lift_periodic_axes: bool = True,
    scalar_buffer_values: dict[str, int] | None = None,
) -> WorkDomainOwnership:
    """Assign multiplicity once between Work, grid, and the periodic DAG.

    Parallel/vector loops remain inside the operation Work domain.  Only
    launch bindings and loops selected by the canonical periodic annotation
    are removed from a single phase occurrence.
    """

    semantic = source_dag.bundle.semantic
    periodic_loop_ids = {
        loop_id
        for annotation in source_dag.graph.periodic_annotations
        for loop_id in annotation.semantic_loop_ids
    }
    loops = {item.id: item for item in semantic.loops}
    periodic_axis_ids = {
        loops[loop_id].axis_id
        for loop_id in periodic_loop_ids
        if loop_id in loops and loops[loop_id].axis_id is not None
    }
    if not lift_periodic_axes:
        periodic_axis_ids.clear()
    periodic_axis_ids.update(externally_iterated_axis_ids)
    finite_axis_ids = set(finite_region_axis_ids)
    predicate_axis_ids = {
        item.candidate_axis_id for item in prove_parameterized_selectors(semantic)
    }
    ownership: list[WorkAxisOwnership] = []
    for axis in semantic.axes:
        binding = axis.binding_tag or ""
        if binding.startswith("blockIdx"):
            owner = "work_grid"
        elif binding.startswith("threadIdx"):
            owner = "non_work_mapping"
        elif axis.id in finite_axis_ids:
            owner = "finite_region"
        elif axis.id in periodic_axis_ids:
            owner = "periodic_iteration"
        elif axis.id in predicate_axis_ids:
            owner = "predicate"
        else:
            continue
        extent: int | str = axis.extent
        if type(extent) is int and extent <= 0:
            # A statically empty finite region still owns its loop axis; it
            # contributes zero RegionIR iterations and must not be multiplied
            # into phase-local Work.  The ownership contract uses a symbolic
            # mirror because its generic extent field intentionally accepts
            # only positive integers.
            extent = f"zero:{axis.id}"
        ownership.append(
            WorkAxisOwnership(
                axis_fact_id=axis.id,
                slice_spec={"kind": "whole_axis"},
                extent=extent,
                owner=owner,
                source_fact_ids=(axis.id,),
            )
        )
    return WorkDomainOwnership(
        tuple(sorted(ownership, key=lambda item: item.axis_fact_id))
    )


def build_source_multiplicity_ledger(
    source_dag: SourceDAG,
    *,
    externally_iterated_axis_ids: tuple[str, ...] = (),
    finite_region_axis_ids: tuple[str, ...] = (),
    lift_periodic_axes: bool = True,
) -> MultiplicityLedger:
    """Assign every semantic axis to exactly one multiplicity consumer."""

    semantic = source_dag.bundle.semantic
    loop_by_axis = {
        item.axis_id: item for item in semantic.loops if item.axis_id is not None
    }
    periodic_loop_ids = {
        loop_id
        for annotation in source_dag.graph.periodic_annotations
        for loop_id in annotation.semantic_loop_ids
    }
    external = set(externally_iterated_axis_ids)
    finite = set(finite_region_axis_ids)
    predicate_axes = {
        item.candidate_axis_id for item in prove_parameterized_selectors(semantic)
    }
    entries = []
    for axis in semantic.axes:
        loop = loop_by_axis.get(axis.id)
        binding = axis.binding_tag or ""
        if binding.startswith("blockIdx"):
            owner = "work_grid"
        elif binding.startswith("threadIdx"):
            owner = "non_work_mapping"
        elif axis.id in external or (loop is not None and loop.persistent):
            owner = "persistent_assignment"
        elif axis.id in finite:
            owner = "finite_region"
        elif lift_periodic_axes and loop is not None and loop.id in periodic_loop_ids:
            owner = "periodic_iteration"
        elif axis.id in predicate_axes:
            owner = "predicate"
        else:
            owner = "work"
        if type(axis.extent) is int and axis.extent <= 0:
            extent: int | str = f"zero:{axis.id}"
        else:
            extent = axis.extent
        target = {
            "work": "source.work",
            "work_grid": "source.grid",
            "non_work_mapping": "source.nonwork",
            "persistent_assignment": "source.persistent",
            "finite_region": "source.region",
            "periodic_iteration": "source.periodic",
            "predicate": "source.predicate",
        }[owner]
        entries.append(
            MultiplicityLedgerEntry(
                entry_id=f"source.multiplicity.{axis.id.replace(':', '.')}",
                axis_fact_id=axis.id,
                slice_spec={"kind": "whole_axis"},
                extent=extent,
                applied_multiplier_owner=owner,  # type: ignore[arg-type]
                representational_mirrors=(
                    MultiplicityMirror(
                        target_path=f"{target}.{axis.id.replace(':', '.')}",
                        value=extent,
                        source_fact_ids=(axis.id,),
                    ),
                ),
                proof_evidence_ids=(axis.id,),
            )
        )
    if not entries:
        root = semantic.root_region_id
        entries.append(
            MultiplicityLedgerEntry(
                entry_id="source.multiplicity.root",
                axis_fact_id=root,
                slice_spec={"kind": "identity"},
                extent=1,
                applied_multiplier_owner="predicate",
                representational_mirrors=(),
                proof_evidence_ids=(root,),
            )
        )
    return MultiplicityLedger(tuple(entries))


def project_source_work(
    source_dag: SourceDAG,
    *,
    parameter_bindings: dict[str, object] | None = None,
    externally_iterated_axis_ids: tuple[str, ...] = (),
    finite_region_axis_ids: tuple[str, ...] = (),
    buffer_shape_overrides: dict[str, tuple[int, ...]] | None = None,
    scalar_buffer_values: dict[str, int] | None = None,
    lift_periodic_axes: bool = True,
) -> SourceWorkProjection:
    """Interpret Work and attach it to the existing resolved phases."""

    if source_dag.assessment.status != "complete":
        raise ValueError("source Work requires a complete SourceDAG")
    facts = _SemanticWorkFacts(
        source_dag.bundle.semantic,
        dict(buffer_shape_overrides or {}),
    )
    ownership = build_source_work_domain_ownership(
        source_dag,
        externally_iterated_axis_ids=externally_iterated_axis_ids,
        finite_region_axis_ids=finite_region_axis_ids,
        lift_periodic_axes=lift_periodic_axes,
    )
    multiplicity = build_source_multiplicity_ledger(
        source_dag,
        externally_iterated_axis_ids=externally_iterated_axis_ids,
        finite_region_axis_ids=finite_region_axis_ids,
        lift_periodic_axes=lift_periodic_axes,
    )
    resolved_bindings = _resolved_integer_bindings(
        source_dag.bundle.semantic,
        dict(parameter_bindings or {}),
        scalar_buffer_values,
    )
    interpreted = TileLangSemanticInterpreter().interpret_all(
        facts=facts,
        domain_ownership=ownership,
        parameter_bindings=tuple(sorted(resolved_bindings.items())),
    )
    by_operation = {item.operation_id: item for item in interpreted}

    def structural_zero(item: InterpretedWork) -> bool:
        compute = item.compute.value
        access = item.access.value
        return (
            isinstance(compute, LogicalWorkSpec)
            and compute.flops == 0
            and compute.bytes == 0
            and isinstance(access, AccessProjectionSet)
            and access.read_bytes == 0
            and access.write_bytes == 0
        )

    semantic_index = SourceSemanticIndex(source_dag.bundle.semantic)
    integer_bindings = {
        key: value for key, value in resolved_bindings.items() if type(value) is int
    }
    operation_order = {
        operation.id: index for index, operation in enumerate(facts.operation_order())
    }
    phases: list[SourceWorkPhase] = []
    accounting: list[WorkAccountingDisposition] = []
    accounted_operation_ids: set[str] = set()
    for view in PhaseFactIndex.build(source_dag.bundle).views():
        direct_ids = view.direct_semantic_fact_ids
        direct_operations = tuple(
            sorted(
                (
                    operation
                    for operation in view.semantic_operations
                    if operation.id in direct_ids
                ),
                key=lambda item: operation_order[item.id],
            )
        )
        for operation in direct_operations:
            if operation.id in accounted_operation_ids:
                raise ValueError(
                    f"semantic operation {operation.id!r} belongs to multiple phases"
                )
            accounted_operation_ids.add(operation.id)
            enabled = semantic_index.operation_enabled(operation, integer_bindings)
            zero = structural_zero(by_operation[operation.id])
            if not enabled:
                disposition = "predicate_disabled"
                reason = "operation predicate is false in the bound source scenario"
            elif operation.id in facts.value_index.unused_definition_operation_ids():
                disposition = "unused_pure_definition"
                reason = "pure definition has no observable use"
            elif zero:
                disposition = "structural_zero"
                reason = "resolved compute and access work are both zero"
            else:
                disposition = "work"
                reason = "operation contributes semantic Work to its owning phase"
            accounting.append(
                WorkAccountingDisposition(
                    operation.id,
                    view.phase_id,
                    disposition,
                    reason,
                    (operation.id, view.phase_id),
                )
            )
        operation_ids = tuple(
            operation.id
            for operation in direct_operations
            if semantic_index.operation_enabled(operation, integer_bindings)
            and not structural_zero(by_operation[operation.id])
        )
        phases.append(
            SourceWorkPhase(
                phase_id=view.phase_id,
                operation_ids=operation_ids,
                operations=tuple(by_operation[item] for item in operation_ids),
            )
        )
    expected_operation_ids = {item.id for item in source_dag.bundle.semantic.operations}
    if accounted_operation_ids != expected_operation_ids:
        missing = sorted(expected_operation_ids - accounted_operation_ids)
        extra = sorted(accounted_operation_ids - expected_operation_ids)
        raise ValueError(
            "source Work accounting does not exactly cover semantic operations: "
            f"missing={missing}, extra={extra}"
        )
    if len(accounting) != len({item.semantic_operation_id for item in accounting}):
        raise ValueError("source Work accounting contains duplicate operations")
    return SourceWorkProjection(
        ownership,
        multiplicity,
        interpreted,
        tuple(phases),
        tuple(accounting),
    )


__all__ = [
    "SourceWorkPhase",
    "SourceWorkProjection",
    "WorkAccountingDisposition",
    "build_source_multiplicity_ledger",
    "build_source_work_domain_ownership",
    "project_source_access_footprint",
    "project_source_work",
]
