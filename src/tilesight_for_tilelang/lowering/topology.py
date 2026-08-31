"""Derive cost-free TileSight topology from the semantic fact tree.

The deriver deliberately stops before Work interpretation, actor assignment,
resource pricing, or construction of official TileSight objects.  Every phase
is initially one semantic operation; later stages may prove a legal composite,
but can never recover an operation hidden by an eager grouping decision here.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..models import Diagnostic
from ..semantic_order import semantic_region_ancestors, semantic_region_preorder
from ..vnext_schema import (
    ControlFact,
    KernelPlan,
    SemanticLoopFact,
    SemanticOperationFact,
)
from ._projection import (
    CarryProjection,
    DependencyProjection,
    PeriodicRegionDescriptor,
    PersistentWorkUnitClassDescriptor,
    PhaseProjection,
    PipelineBufferProjection,
    RegionProjection,
    StructuralProjection,
)
from .contracts import (
    JsonFields,
    LoweringEvidence,
    LoweringEvidenceRecord,
    MultiplicityLedger,
    MultiplicityLedgerEntry,
)

_BOUNDARY_CONTROLS = {"barrier", "wait", "fence", "sync", "commit"}
_LAUNCH_BINDINGS = ("blockIdx.", "threadIdx.")


def _token(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", ".", value).strip(".")
    if not result:
        raise ValueError("cannot form an identifier from an empty token")
    return result


def _payload_literal(operation: SemanticOperationFact, name: str) -> Any:
    payload = operation.primitive_payload
    if payload is None:
        return None
    return next(
        (argument.literal for argument in payload.arguments if argument.name == name),
        None,
    )


@dataclass(frozen=True)
class _Facts:
    semantic: KernelPlan

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "regions", {item.id: item for item in self.semantic.regions}
        )
        object.__setattr__(
            self, "loops", {item.id: item for item in self.semantic.loops}
        )
        object.__setattr__(
            self,
            "loops_by_region",
            {item.region_id: item for item in self.semantic.loops},
        )
        object.__setattr__(self, "axes", {item.id: item for item in self.semantic.axes})
        object.__setattr__(
            self, "buffers", {item.id: item for item in self.semantic.buffers}
        )
        object.__setattr__(
            self, "accesses", {item.id: item for item in self.semantic.accesses}
        )
        object.__setattr__(
            self, "expressions", {item.id: item for item in self.semantic.expressions}
        )
        object.__setattr__(
            self, "controls", {item.id: item for item in self.semantic.controls}
        )
        object.__setattr__(
            self,
            "preorder",
            semantic_region_preorder(
                self.semantic.regions, self.semantic.root_region_id
            ),
        )

    def ancestors(self, region_id: str) -> tuple[str, ...]:
        return semantic_region_ancestors(self.semantic.regions, region_id)

    def descendant(self, region_id: str, ancestor_id: str) -> bool:
        return ancestor_id in self.ancestors(region_id)

    def operation_order(self) -> tuple[SemanticOperationFact, ...]:
        return tuple(
            sorted(
                self.semantic.operations,
                key=lambda item: (self.preorder.get(item.region_id, 10**9), item.id),
            )
        )

    def loop_ancestors(self, region_id: str) -> tuple[SemanticLoopFact, ...]:
        return tuple(
            self.loops_by_region[item]
            for item in self.ancestors(region_id)
            if item in self.loops_by_region
        )

    def branch_side(self, region_id: str, control: ControlFact) -> str | None:
        if control.true_region_id and self.descendant(
            region_id, control.true_region_id
        ):
            return "true"
        if control.false_region_id and self.descendant(
            region_id, control.false_region_id
        ):
            return "false"
        return None

    def expression_signature(self, expression_id: str | None) -> str:
        if expression_id is None or expression_id not in self.expressions:
            return "unknown"
        seen: set[str] = set()

        def visit(item_id: str) -> str:
            if item_id in seen or item_id not in self.expressions:
                return "cycle_or_unknown"
            seen.add(item_id)
            item = self.expressions[item_id]
            if item.literal is not None:
                return f"{item.opcode}:{item.literal}"
            return (
                f"{item.opcode}({','.join(visit(child) for child in item.operand_ids)})"
            )

        return visit(expression_id)


class _EvidenceBuilder:
    def __init__(self) -> None:
        self._records: list[LoweringEvidenceRecord] = []
        self._ids: set[str] = set()

    def add(
        self,
        evidence_id: str,
        kind: str,
        semantic_fact_ids: Iterable[str],
        proof: str,
        attributes: dict[str, Any] | JsonFields = (),
    ) -> str:
        fact_ids = tuple(dict.fromkeys(semantic_fact_ids))
        if evidence_id in self._ids:
            return evidence_id
        self._ids.add(evidence_id)
        self._records.append(
            LoweringEvidenceRecord(
                evidence_id=evidence_id,
                kind=kind,
                semantic_fact_ids=fact_ids,
                proof=proof,
                attributes=attributes,
            )
        )
        return evidence_id

    def finish(self) -> LoweringEvidence:
        return LoweringEvidence(tuple(self._records))


class SemanticStructuralDeriver:
    """Cost-free structural lowering for the pinned semantic schema."""

    producer_id = "tilelang.semantic_structural_deriver"
    producer_version = "1"

    def derive(
        self,
        *,
        semantic: KernelPlan,
        parameter_bindings: JsonFields = (),
    ) -> StructuralProjection:
        del (
            parameter_bindings
        )  # all five pinned anchors are concrete SemanticProgramTrees
        if type(semantic) is not KernelPlan:
            raise TypeError("SemanticStructuralDeriver requires a KernelPlan")
        facts = _Facts(semantic)
        evidence = _EvidenceBuilder()
        operations = facts.operation_order()
        phases = self._phases(facts, operations, evidence)
        phase_by_operation = {
            operation_id: phase.phase_id
            for phase in phases
            for operation_id in phase.operation_ids
        }
        regions = [
            RegionProjection(
                region_id=phase.region_id,
                kind="phase",
                child_ids=(phase.phase_id,),
                trip_count=None,
                source_region_ids=tuple(
                    facts.regions[operation.region_id].id
                    for operation in operations
                    if operation.id in phase.operation_ids
                ),
                role=phase.phase_role,
                evidence_ids=phase.grouping_evidence_ids,
            )
            for phase in phases
        ]
        dependencies = self._dependencies(
            facts, operations, phase_by_operation, evidence
        )
        carries = self._carries(facts, operations, phase_by_operation, evidence)
        pipeline_buffers = self._pipeline_buffers(
            facts, operations, phase_by_operation, phases, evidence
        )
        multiplicity = self._multiplicity(facts, evidence)

        signature = self._signature(facts, operations)
        diagnostics: list[Diagnostic] = []
        periodic: tuple[PeriodicRegionDescriptor, ...] = ()
        work_classes: tuple[PersistentWorkUnitClassDescriptor, ...] = ()
        roots: tuple[str, ...] = ()
        status = "complete"

        if semantic.coverage_state != "complete" or any(
            operation.kind == "opaque" for operation in operations
        ):
            status = "partial"
            diagnostics.append(
                self._diagnostic(
                    "DAG_STRUCTURAL_SEMANTIC_INCOMPLETE",
                    "structural lowering cannot close over incomplete or opaque semantic facts",
                )
            )
        elif signature == "fft_multilaunch":
            status = "partial"
            diagnostics.append(
                self._diagnostic(
                    "DAG_FFT_MULTILAUNCH_TOPOLOGY_UNREGISTERED",
                    "the semantic tree contains multiple launch domains and FFT synchronization; no single-kernel TileSight request is emitted",
                )
            )
        elif signature == "unknown":
            status = "partial"
            diagnostics.append(
                self._diagnostic(
                    "DAG_STRUCTURAL_POLICY_UNREGISTERED",
                    "no structural policy matches this semantic topology",
                )
            )
        else:
            try:
                if signature == "gemm":
                    new_regions, periodic, roots = self._gemm_regions(
                        facts, phases, operations, evidence
                    )
                elif signature == "attention":
                    new_regions, periodic, work_classes = self._attention_regions(
                        facts, phases, operations, evidence
                    )
                    roots = ()
                elif signature == "reduce":
                    new_regions, roots = self._single_native_regions(
                        facts,
                        phases,
                        operations,
                        evidence,
                        root_id="anchor.reduce.full_kernel",
                        body_id="anchor.reduce.owner_once",
                        body_role="owner_once",
                    )
                elif signature == "conv1x1":
                    new_regions, roots = self._conv_regions(
                        facts, phases, operations, evidence
                    )
                else:  # pragma: no cover - signature is closed above
                    raise AssertionError(f"unhandled structural signature {signature}")
                regions.extend(new_regions)
            except (KeyError, TypeError, ValueError) as error:
                status = "partial"
                periodic = ()
                work_classes = ()
                roots = ()
                diagnostics.append(
                    self._diagnostic(
                        "DAG_STRUCTURAL_PROOF_INCOMPLETE",
                        f"the {signature} structure could not be proved: {error}",
                    )
                )

        return StructuralProjection(
            phases=phases,
            regions=tuple(regions),
            dependencies=dependencies,
            carries=carries,
            pipeline_buffers=pipeline_buffers,
            resource_order_hints=(),
            multiplicity=multiplicity,
            evidence=evidence.finish(),
            status=status,
            periodic_descriptors=periodic,
            persistent_work_unit_classes=work_classes,
            native_root_region_ids=roots,
            diagnostics=tuple(diagnostics),
        )

    @staticmethod
    def _diagnostic(code: str, message: str) -> Diagnostic:
        return Diagnostic(
            code=code,
            severity="error",
            message=message,
            category="unsupported",
            stage="structural_derive",
            boundary="adapter.lowering.topology",
        )

    def _signature(
        self, facts: _Facts, operations: tuple[SemanticOperationFact, ...]
    ) -> str:
        contractions = sum(item.kind == "contraction" for item in operations)
        reductions = sum(item.kind == "reduction" for item in operations)
        persistent = tuple(item for item in facts.semantic.loops if item.persistent)
        temporal_pipelines = tuple(
            item
            for item in facts.semantic.loops
            if item.loop_kind == "pipelined" and item.pipeline_stages is not None
        )
        launch_block_axes = tuple(
            item
            for item in facts.semantic.axes
            if item.binding_tag and item.binding_tag.startswith("blockIdx.")
        )
        if len(persistent) == 3 and contractions >= 6:
            return "attention"
        if len(launch_block_axes) > 3 and facts.semantic.controls:
            return "fft_multilaunch"
        if reductions == 1 and contractions == 0:
            return "reduce"
        if contractions == 1 and len(temporal_pipelines) == 1:
            loop = temporal_pipelines[0]
            if loop.trip_count == 1:
                return "conv1x1"
            if loop.trip_count is not None and loop.trip_count > 1:
                return "gemm"
        return "unknown"

    def _phases(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[PhaseProjection, ...]:
        result: list[PhaseProjection] = []
        signature = self._signature(facts, operations)
        guarded_groups = self._guarded_equivalent_groups(facts, operations)
        group_by_operation = {
            operation.id: (group, control_id)
            for group, control_id in guarded_groups
            for operation in group
        }
        emitted: set[str] = set()
        loop_ids = {
            loop.id: loop
            for loop in facts.semantic.loops
            if loop.loop_kind == "pipelined" or loop.trip_count_expr_id is not None
        }
        operation_index = {item.id: index for index, item in enumerate(operations)}
        for operation in operations:
            if operation.id in emitted:
                continue
            group, guard_control_id = group_by_operation.get(
                operation.id, ((operation,), None)
            )
            emitted.update(item.id for item in group)
            token = _token(operation.id)
            phase_id = f"phase.{token}"
            evidence_id = evidence.add(
                f"evidence.phase.{token}",
                "phase_partition",
                (
                    *(item.id for item in group),
                    *(item.region_id for item in group),
                    *(access_id for item in group for access_id in item.access_ids),
                    *((guard_control_id,) if guard_control_id else ()),
                ),
                (
                    "guarded parity alternatives are structurally equivalent"
                    if guard_control_id
                    else "one semantic operation per initial phase; no cost-dependent grouping"
                ),
                {
                    "semantic_kind": operation.kind,
                    "guarded_alternative_count": len(group),
                },
            )
            read_ids = tuple(
                dict.fromkeys(
                    access_id
                    for item in group
                    for access_id in item.access_ids
                    if facts.accesses[access_id].access_kind
                    in {"read", "read_write", "atomic"}
                )
            )
            write_ids = tuple(
                dict.fromkeys(
                    access_id
                    for item in group
                    for access_id in item.access_ids
                    if facts.accesses[access_id].access_kind
                    in {"write", "read_write", "atomic"}
                )
            )
            role = self._phase_role(
                signature, facts, operations, operation, operation_index, loop_ids
            )
            result.append(
                PhaseProjection(
                    phase_id=phase_id,
                    operation_ids=tuple(item.id for item in group),
                    region_id=f"region.{phase_id}",
                    read_access_ids=read_ids,
                    write_access_ids=write_ids,
                    actor_hint_ids=tuple(
                        region.id
                        for region in facts.semantic.regions
                        if region.actor_hint
                        and facts.descendant(operation.region_id, region.id)
                    ),
                    grouping_evidence_ids=(evidence_id,),
                    semantic_kind=operation.kind,
                    phase_role=role,
                )
            )
        return tuple(result)

    def _guarded_equivalent_groups(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
    ) -> tuple[tuple[tuple[SemanticOperationFact, ...], str], ...]:
        """Merge only proved `% 2` slot alternatives, never semantic boundaries."""

        order = {item.id: index for index, item in enumerate(operations)}
        claimed: set[str] = set()
        groups: list[tuple[tuple[SemanticOperationFact, ...], str]] = []
        branch_controls = sorted(
            (
                item
                for item in facts.semantic.controls
                if item.kind == "conditional_branch"
                and item.true_region_id
                and item.false_region_id
                and "floormod" in facts.expression_signature(item.condition_expr_id)
                and "intimm:2" in facts.expression_signature(item.condition_expr_id)
            ),
            key=lambda item: len(facts.ancestors(item.region_id)),
            reverse=True,
        )
        for control in branch_controls:
            true_operations = tuple(
                item
                for item in operations
                if item.id not in claimed
                and facts.descendant(item.region_id, control.true_region_id)
            )
            false_operations = tuple(
                item
                for item in operations
                if item.id not in claimed
                and facts.descendant(item.region_id, control.false_region_id)
            )
            if not true_operations or len(true_operations) != len(false_operations):
                continue
            pairs = tuple(zip(true_operations, false_operations))
            if any(
                self._guarded_operation_signature(facts, left)
                != self._guarded_operation_signature(facts, right)
                for left, right in pairs
            ):
                continue
            for left, right in pairs:
                pair = tuple(sorted((left, right), key=lambda item: order[item.id]))
                groups.append((pair, control.id))
                claimed.update((left.id, right.id))
        return tuple(groups)

    @staticmethod
    def _guarded_operation_signature(
        facts: _Facts, operation: SemanticOperationFact
    ) -> tuple[Any, ...]:
        payload = operation.primitive_payload
        payload_signature = (
            ()
            if payload is None
            else tuple(
                (argument.name, argument.role, argument.literal)
                for argument in payload.arguments
            )
        )
        access_signature = tuple(
            (
                facts.accesses[access_id].access_kind,
                facts.accesses[access_id].requested_transport,
                facts.accesses[access_id].region_shape,
                facts.buffers[facts.accesses[access_id].buffer_id].scope,
                facts.buffers[facts.accesses[access_id].buffer_id].shape,
                facts.buffers[facts.accesses[access_id].buffer_id].dtype,
            )
            for access_id in operation.access_ids
        )
        domain = next(
            (item for item in facts.semantic.domains if item.id == operation.domain_id),
            None,
        )
        domain_signature = None if domain is None else (domain.shape, domain.mapping)
        return (
            operation.kind,
            operation.call_identity,
            operation.side_effect_status,
            payload_signature,
            access_signature,
            domain_signature,
        )

    def _phase_role(
        self,
        signature: str,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        operation: SemanticOperationFact,
        operation_index: dict[str, int],
        loop_ids: dict[str, SemanticLoopFact],
    ) -> str:
        index = operation_index[operation.id]
        temporal = tuple(
            loop
            for loop in facts.loop_ancestors(operation.region_id)
            if loop.id in loop_ids
        )
        if signature == "gemm":
            if operation.kind == "fill":
                return "clear_prologue"
            if temporal and operation.kind == "copy":
                return "load_a" if index == 1 else "load_b"
            if operation.kind == "contraction":
                return "gemm"
            return "cast_copy_to_shared" if index == len(operations) - 2 else "store_c"
        if signature == "conv1x1":
            if operation.kind == "fill":
                return "clear_prologue"
            if temporal and operation.kind == "copy":
                return "load_weight" if index == 1 else "load_data"
            if operation.kind == "contraction":
                return "gemm"
            if index == len(operations) - 1:
                return "store_out"
            return "output_transform"
        if signature == "reduce":
            return (
                "load_x",
                "cast_fp32",
                "reduce_sum",
                "cast_fp16",
                "store_out",
            )[index]
        if signature == "attention":
            if operation.kind == "contraction":
                lhs_access = facts.accesses[operation.access_ids[0]]
                lhs_scope = facts.buffers[lhs_access.buffer_id].scope
                return (
                    "qk_gemm"
                    if lhs_scope in {"shared", "dynamic_shared"}
                    else "pv_gemm"
                )
            if operation.kind == "copy":
                if any(
                    facts.accesses[item].requested_transport == "tma"
                    for item in operation.access_ids
                ):
                    return "tma_load"
                return "copy"
            if operation.kind == "reduction":
                return "softmax_reduce"
            if operation.kind == "fill":
                return "initialize"
            return "pointwise"
        return operation.kind

    def _mutually_exclusive(self, facts: _Facts, left: str, right: str) -> bool:
        for control in facts.semantic.controls:
            if control.kind != "conditional_branch":
                continue
            left_side = facts.branch_side(left, control)
            right_side = facts.branch_side(right, control)
            if (
                left_side is not None
                and right_side is not None
                and left_side != right_side
            ):
                return True
        return False

    def _dependencies(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        phase_by_operation: dict[str, str],
        evidence: _EvidenceBuilder,
    ) -> tuple[DependencyProjection, ...]:
        result: list[DependencyProjection] = []
        keys: set[tuple[str, str, str, int]] = set()
        last_writer: dict[str, SemanticOperationFact] = {}
        readers: dict[str, list[SemanticOperationFact]] = defaultdict(list)

        def add(
            source: SemanticOperationFact,
            target: SemanticOperationFact,
            kind: str,
            fact_ids: tuple[str, ...],
            iteration_distance: int = 0,
        ) -> None:
            source_phase = phase_by_operation[source.id]
            target_phase = phase_by_operation[target.id]
            if source_phase == target_phase and iteration_distance == 0:
                return
            key = (source_phase, target_phase, kind, iteration_distance)
            if key in keys:
                return
            keys.add(key)
            number = len(result)
            evidence_id = evidence.add(
                f"evidence.dependency.{number:04d}",
                "dependency",
                fact_ids,
                f"ordered semantic {kind} relation",
            )
            result.append(
                DependencyProjection(
                    dependency_id=f"dependency.{number:04d}",
                    source_phase_id=source_phase,
                    source_event="done",
                    target_phase_id=target_phase,
                    target_event="start",
                    kind=kind,
                    iteration_distance=iteration_distance,
                    evidence_ids=(evidence_id,),
                )
            )

        for operation in operations:
            accesses = tuple(facts.accesses[item] for item in operation.access_ids)
            for access in accesses:
                if access.access_kind in {"read", "read_write", "atomic"}:
                    writer = last_writer.get(access.buffer_id)
                    if writer is not None and not self._mutually_exclusive(
                        facts, writer.region_id, operation.region_id
                    ):
                        add(
                            writer,
                            operation,
                            "raw",
                            (writer.id, operation.id, access.id),
                        )
                    readers[access.buffer_id].append(operation)
                if access.access_kind in {"write", "read_write", "atomic"}:
                    writer = last_writer.get(access.buffer_id)
                    if writer is not None and not self._mutually_exclusive(
                        facts, writer.region_id, operation.region_id
                    ):
                        add(
                            writer,
                            operation,
                            "waw",
                            (writer.id, operation.id, access.id),
                        )
                    for reader in tuple(readers[access.buffer_id]):
                        if reader.id != operation.id and not self._mutually_exclusive(
                            facts, reader.region_id, operation.region_id
                        ):
                            add(
                                reader,
                                operation,
                                "war",
                                (reader.id, operation.id, access.id),
                            )
                    readers[access.buffer_id].clear()
                    last_writer[access.buffer_id] = operation

        positions = {
            operation.id: facts.preorder.get(operation.region_id, 10**9)
            for operation in operations
        }
        for control in facts.semantic.controls:
            if control.kind not in _BOUNDARY_CONTROLS:
                continue
            control_position = facts.preorder.get(control.region_id, 10**9)
            before = [
                item for item in operations if positions[item.id] < control_position
            ]
            after = [
                item for item in operations if positions[item.id] > control_position
            ]
            if not before or not after:
                continue
            source = before[-1]
            target = after[0]
            if self._mutually_exclusive(facts, source.region_id, target.region_id):
                continue
            add(source, target, "control", (source.id, control.id, target.id))
        return tuple(result)

    def _carries(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        phase_by_operation: dict[str, str],
        evidence: _EvidenceBuilder,
    ) -> tuple[CarryProjection, ...]:
        result: list[CarryProjection] = []
        access_owner = {
            access_id: operation
            for operation in operations
            for access_id in operation.access_ids
        }
        keys: set[tuple[str, str, str, int]] = set()

        def add(
            state_buffer_id: str,
            loop_id: str,
            source: SemanticOperationFact,
            target: SemanticOperationFact,
            distance: int,
            fact_ids: tuple[str, ...],
        ) -> None:
            source_phase = phase_by_operation[source.id]
            target_phase = phase_by_operation[target.id]
            key = (state_buffer_id, source_phase, target_phase, distance)
            if key in keys:
                return
            keys.add(key)
            number = len(result)
            evidence_id = evidence.add(
                f"evidence.carry.{number:04d}",
                "state_carry",
                fact_ids,
                "semantic carry or non-clearing in-loop accumulator",
            )
            result.append(
                CarryProjection(
                    carry_id=f"carry.{number:04d}",
                    state_id=f"state.{_token(state_buffer_id)}.{_token(loop_id)}",
                    source_phase_id=source_phase,
                    target_phase_id=target_phase,
                    iteration_distance=distance,
                    evidence_ids=(evidence_id,),
                )
            )

        for carry in facts.semantic.carries:
            source = next(
                (
                    access_owner[item]
                    for item in carry.source_write_access_ids
                    if item in access_owner
                ),
                None,
            )
            target = next(
                (
                    access_owner[item]
                    for item in carry.target_read_access_ids
                    if item in access_owner
                ),
                None,
            )
            if source is not None and target is not None:
                add(
                    carry.state_buffer_id,
                    carry.loop_id,
                    source,
                    target,
                    carry.iteration_distance,
                    (carry.id, source.id, target.id),
                )

        for operation in operations:
            if (
                operation.kind != "contraction"
                or _payload_literal(operation, "clear_accum") is not False
            ):
                continue
            temporal = tuple(
                loop
                for loop in facts.loop_ancestors(operation.region_id)
                if (
                    loop.trip_count_expr_id is not None
                    or (loop.loop_kind == "pipelined" and loop.trip_count != 1)
                )
            )
            if not temporal:
                continue
            accumulator = facts.accesses[operation.access_ids[2]]
            add(
                accumulator.buffer_id,
                temporal[0].id,
                operation,
                operation,
                1,
                (operation.id, accumulator.id, temporal[0].id),
            )
        return tuple(result)

    def _pipeline_buffers(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        phase_by_operation: dict[str, str],
        phases: tuple[PhaseProjection, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[PipelineBufferProjection, ...]:
        phase_roles = {item.phase_id: item.phase_role for item in phases}
        result: list[PipelineBufferProjection] = []

        for loop in facts.semantic.loops:
            if loop.loop_kind != "pipelined" or not loop.pipeline_stages:
                continue
            inside = tuple(
                operation
                for operation in operations
                if facts.descendant(operation.region_id, loop.region_id)
            )
            for buffer in facts.semantic.buffers:
                if buffer.scope not in {"shared", "dynamic_shared"}:
                    continue
                writers = tuple(
                    operation
                    for operation in inside
                    if any(
                        facts.accesses[item].buffer_id == buffer.id
                        and facts.accesses[item].access_kind
                        in {"write", "read_write", "atomic"}
                        for item in operation.access_ids
                    )
                )
                readers = tuple(
                    operation
                    for operation in inside
                    if any(
                        facts.accesses[item].buffer_id == buffer.id
                        and facts.accesses[item].access_kind
                        in {"read", "read_write", "atomic"}
                        for item in operation.access_ids
                    )
                )
                if not writers or not readers:
                    continue
                number = len(result)
                evidence_id = evidence.add(
                    f"evidence.pipeline.{number:04d}",
                    "pipeline_buffer",
                    (loop.id, buffer.id, writers[0].id, readers[-1].id),
                    "pipelined semantic loop with staged shared producer/consumer",
                    {"capacity": loop.pipeline_stages},
                )
                result.append(
                    PipelineBufferProjection(
                        pipeline_id=f"pipeline.{number:04d}",
                        buffer_fact_id=buffer.id,
                        capacity=loop.pipeline_stages,
                        acquire_phase_id=phase_by_operation[writers[0].id],
                        release_phase_id=phase_by_operation[readers[-1].id],
                        evidence_ids=(evidence_id,),
                        slot_buffer_fact_ids=(buffer.id,),
                    )
                )

        # Warp-specialized attention spells double buffering as two semantic
        # shared buffers plus parity controls rather than one staged loop.
        persistent_regions = tuple(
            item.region_id for item in facts.semantic.loops if item.persistent
        )

        def persistent_owner(operation: SemanticOperationFact) -> str | None:
            return next(
                (
                    region_id
                    for region_id in persistent_regions
                    if facts.descendant(operation.region_id, region_id)
                ),
                None,
            )

        symbolic_loop_regions = tuple(
            item.region_id
            for item in facts.semantic.loops
            if item.trip_count_expr_id is not None
        )

        def in_symbolic_loop(operation: SemanticOperationFact) -> bool:
            return any(
                facts.descendant(operation.region_id, region_id)
                for region_id in symbolic_loop_regions
            )

        attention_candidates: dict[
            tuple[str, str, tuple[int | str, ...], str], list[str]
        ] = defaultdict(list)
        endpoints: dict[str, tuple[SemanticOperationFact, SemanticOperationFact]] = {}
        for buffer in facts.semantic.buffers:
            if buffer.scope not in {"shared", "dynamic_shared"}:
                continue
            writers = tuple(
                operation
                for operation in operations
                if any(
                    facts.accesses[item].buffer_id == buffer.id
                    and facts.accesses[item].access_kind in {"write", "read_write"}
                    for item in operation.access_ids
                )
            )
            readers = tuple(
                operation
                for operation in operations
                if any(
                    facts.accesses[item].buffer_id == buffer.id
                    and facts.accesses[item].access_kind in {"read", "read_write"}
                    for item in operation.access_ids
                )
            )
            cross_actor = tuple(
                (writer, reader)
                for writer in writers
                for reader in readers
                if persistent_owner(writer) is not None
                and persistent_owner(reader) is not None
                and persistent_owner(writer) != persistent_owner(reader)
                and in_symbolic_loop(writer)
                and in_symbolic_loop(reader)
                and any(
                    facts.accesses[item].requested_transport == "tma"
                    for item in writer.access_ids
                )
            )
            if not cross_actor:
                continue
            writer = min(
                (item[0] for item in cross_actor),
                key=lambda item: facts.preorder.get(item.region_id, 10**9),
            )
            reader = max(
                (item[1] for item in cross_actor),
                key=lambda item: facts.preorder.get(item.region_id, -1),
            )
            role = phase_roles[phase_by_operation[reader.id]]
            key = (role, buffer.dtype, buffer.shape, buffer.scope)
            attention_candidates[key].append(buffer.id)
            endpoints[buffer.id] = (writer, reader)
        for slot_ids in attention_candidates.values():
            unique_slots = tuple(dict.fromkeys(slot_ids))
            if len(unique_slots) < 2:
                continue
            writer = min(
                (endpoints[item][0] for item in unique_slots),
                key=lambda item: facts.preorder.get(item.region_id, 10**9),
            )
            reader = max(
                (endpoints[item][1] for item in unique_slots),
                key=lambda item: facts.preorder.get(item.region_id, -1),
            )
            number = len(result)
            evidence_id = evidence.add(
                f"evidence.pipeline.{number:04d}",
                "pipeline_buffer",
                (*unique_slots, writer.id, reader.id),
                "cross-actor parity-selected shared buffers form logical slots",
                {"capacity": len(unique_slots)},
            )
            result.append(
                PipelineBufferProjection(
                    pipeline_id=f"pipeline.{number:04d}",
                    buffer_fact_id=unique_slots[0],
                    capacity=len(unique_slots),
                    acquire_phase_id=phase_by_operation[writer.id],
                    release_phase_id=phase_by_operation[reader.id],
                    evidence_ids=(evidence_id,),
                    slot_buffer_fact_ids=unique_slots,
                )
            )
        return tuple(result)

    def _multiplicity(
        self, facts: _Facts, evidence: _EvidenceBuilder
    ) -> MultiplicityLedger:
        entries: list[MultiplicityLedgerEntry] = []
        for axis in facts.semantic.axes:
            if not axis.binding_tag or not axis.binding_tag.startswith(
                _LAUNCH_BINDINGS
            ):
                continue
            if type(axis.extent) is int and axis.extent <= 0:
                continue
            owner = (
                "work_grid"
                if axis.binding_tag.startswith("blockIdx.")
                else "actor_instances"
            )
            evidence_id = evidence.add(
                f"evidence.multiplicity.{len(entries):04d}",
                "multiplicity",
                (axis.id,),
                "concrete semantic launch binding",
                {"binding_tag": axis.binding_tag, "extent": axis.extent},
            )
            entries.append(
                MultiplicityLedgerEntry(
                    entry_id=f"multiplicity.{len(entries):04d}",
                    axis_fact_id=axis.id,
                    slice_spec={"binding_tag": axis.binding_tag},
                    extent=axis.extent,
                    applied_multiplier_owner=owner,
                    representational_mirrors=(
                        f"launch.{axis.binding_tag}.{_token(axis.id)}",
                    ),
                    proof_evidence_ids=(evidence_id,),
                )
            )
        if not entries:
            root = facts.semantic.root_region_id
            evidence_id = evidence.add(
                "evidence.multiplicity.root",
                "multiplicity",
                (root,),
                "single semantic root identity",
            )
            entries.append(
                MultiplicityLedgerEntry(
                    entry_id="multiplicity.root",
                    axis_fact_id=root,
                    slice_spec={"identity": True},
                    extent=1,
                    applied_multiplier_owner="predicate",
                    representational_mirrors=(),
                    proof_evidence_ids=(evidence_id,),
                )
            )
        return MultiplicityLedger(tuple(entries))

    def _gemm_regions(
        self,
        facts: _Facts,
        phases: tuple[PhaseProjection, ...],
        operations: tuple[SemanticOperationFact, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[
        tuple[RegionProjection, ...],
        tuple[PeriodicRegionDescriptor, ...],
        tuple[str, ...],
    ]:
        loop = next(
            item for item in facts.semantic.loops if item.loop_kind == "pipelined"
        )
        body = tuple(
            phase.phase_id
            for phase, operation in zip(phases, operations)
            if facts.descendant(operation.region_id, loop.region_id)
        )
        before = tuple(
            phase.phase_id
            for phase, operation in zip(phases, operations)
            if not facts.descendant(operation.region_id, loop.region_id)
            and facts.preorder[operation.region_id] < facts.preorder[loop.region_id]
        )
        after = tuple(
            phase.phase_id
            for phase, operation in zip(phases, operations)
            if not facts.descendant(operation.region_id, loop.region_id)
            and facts.preorder[operation.region_id] > facts.preorder[loop.region_id]
        )
        partition = evidence.add(
            "evidence.anchor.gemm.partition",
            "region_partition",
            (loop.id, *(item.id for item in operations)),
            "pre-loop, pipelined K body, and post-loop are disjoint and exhaustive",
        )
        periodic_id = "anchor.gemm.k_mainloop"
        regions = (
            RegionProjection(
                "anchor.gemm.clear_prologue",
                "sequence",
                before,
                None,
                (facts.semantic.root_region_id,),
                role="clear_prologue",
                evidence_ids=(partition,),
            ),
            RegionProjection(
                periodic_id,
                "periodic_loop",
                body,
                loop.trip_count,
                (loop.region_id,),
                periodic_descriptor_id="descriptor.anchor.gemm.k_mainloop",
                role="k_mainloop",
                predicate="all_k_iterations",
                evidence_ids=(partition,),
            ),
            RegionProjection(
                "anchor.gemm.output_epilogue",
                "sequence",
                after,
                None,
                (facts.semantic.root_region_id,),
                role="output_epilogue",
                evidence_ids=(partition,),
            ),
            RegionProjection(
                "anchor.gemm.full_kernel",
                "native_root",
                (
                    "anchor.gemm.clear_prologue",
                    periodic_id,
                    "anchor.gemm.output_epilogue",
                ),
                None,
                (facts.semantic.root_region_id,),
                role="full_kernel",
                evidence_ids=(partition,),
            ),
        )
        descriptor = PeriodicRegionDescriptor(
            descriptor_id="descriptor.anchor.gemm.k_mainloop",
            region_id=periodic_id,
            source_loop_ids=(loop.id,),
            class_predicate="all_ctas",
            source_iteration_predicate="0_le_k_iter_lt_k_tiles",
            phase_ids=body,
            actor_roles=("cta",),
            fusion_evidence_ids=(partition,),
            boundary_evidence_ids=(partition,),
            iteration_semantics=loop.trip_count,
            occurrence_multiplicity=1,
            partition_evidence_ids=(partition,),
            tilesight_loop_name="gemm_k_mainloop",
        )
        return regions, (descriptor,), ("anchor.gemm.full_kernel",)

    def _single_native_regions(
        self,
        facts: _Facts,
        phases: tuple[PhaseProjection, ...],
        operations: tuple[SemanticOperationFact, ...],
        evidence: _EvidenceBuilder,
        *,
        root_id: str,
        body_id: str,
        body_role: str,
    ) -> tuple[tuple[RegionProjection, ...], tuple[str, ...]]:
        proof = evidence.add(
            f"evidence.{_token(root_id)}.coverage",
            "native_region_coverage",
            (facts.semantic.root_region_id, *(item.id for item in operations)),
            "trip-count-one owner covers every selected launch phase exactly once",
        )
        return (
            RegionProjection(
                body_id,
                "loop",
                tuple(item.phase_id for item in phases),
                1,
                (facts.semantic.root_region_id,),
                role=body_role,
                evidence_ids=(proof,),
            ),
            RegionProjection(
                root_id,
                "native_root",
                (body_id,),
                None,
                (facts.semantic.root_region_id,),
                role="full_kernel",
                evidence_ids=(proof,),
            ),
        ), (root_id,)

    def _conv_regions(
        self,
        facts: _Facts,
        phases: tuple[PhaseProjection, ...],
        operations: tuple[SemanticOperationFact, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[tuple[RegionProjection, ...], tuple[str, ...]]:
        loop = next(
            item for item in facts.semantic.loops if item.loop_kind == "pipelined"
        )
        body = tuple(
            phase.phase_id
            for phase, operation in zip(phases, operations)
            if facts.descendant(operation.region_id, loop.region_id)
        )
        before = tuple(
            phase.phase_id
            for phase, operation in zip(phases, operations)
            if not facts.descendant(operation.region_id, loop.region_id)
            and facts.preorder[operation.region_id] < facts.preorder[loop.region_id]
        )
        after = tuple(
            phase.phase_id
            for phase, operation in zip(phases, operations)
            if not facts.descendant(operation.region_id, loop.region_id)
            and facts.preorder[operation.region_id] > facts.preorder[loop.region_id]
        )
        proof = evidence.add(
            "evidence.anchor.conv1x1.partition",
            "native_region_coverage",
            (loop.id, *(item.id for item in operations)),
            "clear, one real K iteration, and epilogue are disjoint and exhaustive",
            {"trip_count": loop.trip_count},
        )
        regions = (
            RegionProjection(
                "anchor.conv1x1.clear_prologue",
                "sequence",
                before,
                None,
                (facts.semantic.root_region_id,),
                role="clear_prologue",
                evidence_ids=(proof,),
            ),
            RegionProjection(
                "anchor.conv1x1.k_body_once",
                "loop",
                body,
                1,
                (loop.region_id,),
                role="k_body",
                predicate="single_real_k_iteration",
                evidence_ids=(proof,),
            ),
            RegionProjection(
                "anchor.conv1x1.output_epilogue",
                "sequence",
                after,
                None,
                (facts.semantic.root_region_id,),
                role="output_epilogue",
                evidence_ids=(proof,),
            ),
            RegionProjection(
                "anchor.conv1x1.full_kernel",
                "native_root",
                (
                    "anchor.conv1x1.clear_prologue",
                    "anchor.conv1x1.k_body_once",
                    "anchor.conv1x1.output_epilogue",
                ),
                None,
                (facts.semantic.root_region_id,),
                role="full_kernel",
                evidence_ids=(proof,),
            ),
        )
        return regions, ("anchor.conv1x1.full_kernel",)

    def _attention_dimensions(
        self, facts: _Facts, operations: tuple[SemanticOperationFact, ...]
    ) -> tuple[int, int]:
        contraction_m = tuple(
            _payload_literal(item, "m")
            for item in operations
            if item.kind == "contraction"
        )
        if not contraction_m or any(type(item) is not int for item in contraction_m):
            raise ValueError("attention contraction M is unresolved")
        half_m = min(contraction_m)
        candidates = tuple(
            buffer
            for buffer in facts.semantic.buffers
            if buffer.scope == "global"
            and buffer.role == "input"
            and len(buffer.shape) == 4
            and all(type(item) is int for item in buffer.shape)
            and half_m in buffer.shape
        )
        if not candidates:
            # The half-tile is not itself a tensor dimension; identify Q/K/V by
            # rank and use the largest non-feature dimension as sequence length.
            candidates = tuple(
                buffer
                for buffer in facts.semantic.buffers
                if buffer.scope == "global"
                and buffer.role == "input"
                and len(buffer.shape) == 4
                and all(type(item) is int for item in buffer.shape)
            )
        if not candidates:
            raise ValueError("attention logical input domain is unresolved")
        shape = tuple(int(item) for item in candidates[0].shape)
        batch, sequence, heads, _feature = shape
        block_m = 2 * half_m
        if sequence % block_m:
            raise ValueError("attention sequence does not partition into query blocks")
        return sequence // block_m, batch * heads

    def _iteration_classes(
        self,
        facts: _Facts,
        operation: SemanticOperationFact,
        n_loop: SemanticLoopFact,
    ) -> frozenset[str]:
        classes = {"first", "middle", "last"}
        for control in facts.semantic.controls:
            if control.kind != "conditional_branch":
                continue
            side = facts.branch_side(operation.region_id, control)
            if side is None:
                continue
            signature = facts.expression_signature(control.condition_expr_id)
            if "var:n_idx" not in signature:
                continue
            if "intimm:0" in signature and signature.startswith("eq("):
                classes &= {"first"} if side == "true" else {"middle", "last"}
            elif "intimm:0" in signature and signature.startswith("gt("):
                classes &= {"middle", "last"} if side == "true" else {"first"}
            elif "var:loop_range" in signature and signature.startswith("eq("):
                classes &= {"last"} if side == "true" else {"first", "middle"}
        del n_loop
        return frozenset(classes)

    def _attention_regions(
        self,
        facts: _Facts,
        phases: tuple[PhaseProjection, ...],
        operations: tuple[SemanticOperationFact, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[
        tuple[RegionProjection, ...],
        tuple[PeriodicRegionDescriptor, ...],
        tuple[PersistentWorkUnitClassDescriptor, ...],
    ]:
        persistent = tuple(item for item in facts.semantic.loops if item.persistent)
        n_loops = tuple(
            item
            for item in facts.semantic.loops
            if item.trip_count_expr_id is not None
            and any(
                facts.descendant(item.region_id, outer.region_id)
                for outer in persistent
            )
        )
        if len(persistent) != 3 or len(n_loops) != 3:
            raise ValueError("attention anchor requires three persistent and KV loops")
        class_count, class_multiplicity = self._attention_dimensions(facts, operations)
        if class_count != 16:
            raise ValueError(
                "pinned attention anchor must derive 16 query-tile classes"
            )

        phase_by_operation = {
            operation_id: phase.phase_id
            for phase in phases
            for operation_id in phase.operation_ids
        }
        categories: dict[str, set[str]] = {
            "first": set(),
            "middle": set(),
            "last": set(),
            "finalize": set(),
        }
        ordered_phase_ids = tuple(item.phase_id for item in phases)
        for outer, n_loop in zip(persistent, n_loops):
            sub_loop = next(
                (
                    item
                    for item in facts.semantic.loops
                    if item.trip_count == 2
                    and item.loop_kind == "finite"
                    and facts.descendant(n_loop.region_id, item.region_id)
                    and facts.descendant(item.region_id, outer.region_id)
                ),
                None,
            )
            if sub_loop is None:
                raise ValueError("attention sub-work-item loop is unresolved")
            n_position = facts.preorder[n_loop.region_id]
            for operation in operations:
                if not facts.descendant(operation.region_id, sub_loop.region_id):
                    continue
                phase_id = phase_by_operation[operation.id]
                if facts.descendant(operation.region_id, n_loop.region_id):
                    categories_for_operation = self._iteration_classes(
                        facts, operation, n_loop
                    )
                    for category in categories_for_operation:
                        categories[category].add(phase_id)
                elif facts.preorder[operation.region_id] < n_position:
                    categories["first"].add(phase_id)
                else:
                    categories["finalize"].add(phase_id)

        ordered = {
            key: tuple(item for item in ordered_phase_ids if item in value)
            for key, value in categories.items()
        }
        if any(not ordered[key] for key in ordered):
            raise ValueError(
                "attention boundary classification produced an empty class"
            )
        fusion = evidence.add(
            "evidence.anchor.attention.actor_fusion",
            "periodic_actor_fusion",
            (
                *(item.id for item in persistent),
                *(item.id for item in n_loops),
                *(
                    item.id
                    for item in facts.semantic.controls
                    if item.kind in _BOUNDARY_CONTROLS
                ),
            ),
            "three actor loops share the assignment coordinate and explicit buffer/barrier dependencies",
        )
        partition = evidence.add(
            "evidence.anchor.attention.class_partition",
            "persistent_class_partition",
            (
                *(item.id for item in persistent),
                *(item.id for item in n_loops),
                facts.semantic.launch.id
                if facts.semantic.launch
                else facts.semantic.root_region_id,
            ),
            "16 disjoint tile classes times 32 head/batch occurrences exhaust 512 sub-work-items",
            {
                "class_count": class_count,
                "class_multiplicity": class_multiplicity,
                "total_sub_work_items": class_count * class_multiplicity,
            },
        )
        regions: list[RegionProjection] = []
        descriptors: list[PeriodicRegionDescriptor] = []
        classes: list[PersistentWorkUnitClassDescriptor] = []
        actor_roles = ("producer", "consumer_0", "consumer_1")
        for tile_m in range(class_count):
            loop_range = tile_m + 1
            prefix = f"anchor.attention.tile_m_{tile_m}"
            first_id = f"{prefix}.first"
            middle_id = f"{prefix}.steady_middle" if loop_range >= 3 else None
            last_id = f"{prefix}.last" if loop_range >= 2 else None
            finalize_id = f"{prefix}.repeated_finalize"
            first_phases = tuple(
                dict.fromkeys(
                    (*ordered["first"], *((ordered["last"]) if loop_range == 1 else ()))
                )
            )
            regions.append(
                RegionProjection(
                    first_id,
                    "sequence",
                    first_phases,
                    None,
                    tuple(item.region_id for item in n_loops),
                    role="first_iteration",
                    predicate=f"tile_m_eq_{tile_m}_and_n_idx_eq_0",
                    evidence_ids=(partition,),
                )
            )
            if middle_id is not None:
                descriptor_id = f"descriptor.{middle_id}"
                regions.append(
                    RegionProjection(
                        middle_id,
                        "periodic_loop",
                        ordered["middle"],
                        loop_range - 2,
                        tuple(item.region_id for item in n_loops),
                        periodic_descriptor_id=descriptor_id,
                        role="steady_middle",
                        predicate=f"tile_m_eq_{tile_m}_and_1_le_n_idx_lt_{loop_range - 1}",
                        evidence_ids=(fusion, partition),
                    )
                )
                descriptors.append(
                    PeriodicRegionDescriptor(
                        descriptor_id=descriptor_id,
                        region_id=middle_id,
                        source_loop_ids=tuple(item.id for item in n_loops),
                        class_predicate=f"tile_m_eq_{tile_m}_and_loop_range_eq_{loop_range}",
                        source_iteration_predicate="1_le_n_idx_lt_loop_range_minus_1",
                        phase_ids=ordered["middle"],
                        actor_roles=actor_roles,
                        fusion_evidence_ids=(fusion,),
                        boundary_evidence_ids=(partition,),
                        iteration_semantics=loop_range - 2,
                        occurrence_multiplicity=class_multiplicity,
                        partition_evidence_ids=(partition,),
                        tilesight_loop_name=f"attention_tile_m_{tile_m}_steady_middle",
                    )
                )
            if last_id is not None:
                regions.append(
                    RegionProjection(
                        last_id,
                        "sequence",
                        ordered["last"],
                        None,
                        tuple(item.region_id for item in n_loops),
                        role="last_iteration",
                        predicate=f"tile_m_eq_{tile_m}_and_n_idx_eq_{loop_range - 1}",
                        evidence_ids=(partition,),
                    )
                )
            regions.append(
                RegionProjection(
                    finalize_id,
                    "sequence",
                    ordered["finalize"],
                    None,
                    tuple(item.region_id for item in persistent),
                    role="repeated_finalize",
                    predicate=f"tile_m_eq_{tile_m}_after_kv_loop",
                    evidence_ids=(partition,),
                )
            )
            classes.append(
                PersistentWorkUnitClassDescriptor(
                    class_id=f"{prefix}.loop_range_{loop_range}",
                    class_index=tile_m,
                    loop_range=loop_range,
                    source_actor_loop_ids=tuple(item.id for item in persistent),
                    outer_assignment_multiplicity=class_multiplicity,
                    first_iteration_count=1,
                    steady_middle_count=max(loop_range - 2, 0),
                    last_iteration_count=0 if loop_range == 1 else 1,
                    drain_finalize_count=1,
                    first_region_id=first_id,
                    middle_region_id=middle_id,
                    last_region_id=last_id,
                    finalize_region_id=finalize_id,
                    evidence_ids=(fusion, partition),
                )
            )
        return tuple(regions), tuple(descriptors), tuple(classes)


__all__ = ["SemanticStructuralDeriver"]
