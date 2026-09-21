"""Derive cost-free TileSight topology from the semantic fact tree.

The deriver deliberately stops before Work interpretation, actor assignment,
resource pricing, or construction of official TileSight objects.  Every phase
is initially one semantic operation; later stages may prove a legal composite,
but can never recover an operation hidden by an eager grouping decision here.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.model.semantics.literals import LossyLiteralProjectionError, literal_runtime_value
from tilesight_for_tilelang.contracts.relations import (
    semantic_region_ancestors,
    semantic_region_precedes,
    semantic_region_preorder,
)
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.vnext_schema import (
    ControlFact,
    KernelPlan,
    SemanticLoopFact,
    SemanticOperationFact,
)
from tilesight_for_tilelang.model.lowering._projection import (
    BranchResolutionProjection,
    CarryProjection,
    DependencyProjection,
    PeriodicRegionDescriptor,
    PersistentPartitionProjection,
    PersistentWorkUnitClassDescriptor,
    PhaseProjection,
    PipelineBufferProjection,
    RegionProjection,
    SlotFamilyProjection,
    StructuralProjection,
)
from tilesight_for_tilelang.contracts.work import (
    JsonFields,
    LoweringEvidence,
    LoweringEvidenceRecord,
    MultiplicityLedger,
    MultiplicityLedgerEntry,
    MultiplicityMirror,
    PipelineReleaseRequirement,
)

_BOUNDARY_CONTROLS = {"barrier", "wait", "fence", "sync", "commit"}
_LAUNCH_BINDINGS = ("blockIdx.", "threadIdx.")
_SLOT_SUFFIX = re.compile(r"^(?P<base>.+)_(?P<slot>[0-9]+)$")


def _token(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", ".", value).strip(".")
    if not result:
        raise ValueError("cannot form an identifier from an empty token")
    return result


def _payload_literal(operation: SemanticOperationFact, name: str) -> Any:
    payload = operation.primitive_payload
    if payload is None:
        return None
    argument = next(
        (argument for argument in payload.arguments if argument.name == name),
        None,
    )
    if argument is None:
        return None
    try:
        return literal_runtime_value(argument.literal)
    except LossyLiteralProjectionError:
        return None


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
            self, "domains", {item.id: item for item in self.semantic.domains}
        )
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
        object.__setattr__(self, "_precedes_cache", {})
        from tilesight_for_tilelang.model.graph.transfer_requests import access_transport_choices
        object.__setattr__(self, "transfer_choices", access_transport_choices(self.semantic))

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

        def visit(item_id: str, stack: frozenset[str]) -> str:
            if item_id in stack or item_id not in self.expressions:
                return "cycle_or_unknown"
            item = self.expressions[item_id]
            if item.literal is not None:
                return f"{item.opcode}:{item.dtype}:{item.literal!r}"
            next_stack = stack | {item_id}
            return (
                f"{item.opcode}:{item.dtype}"
                f"({','.join(visit(child, next_stack) for child in item.operand_ids)})"
            )

        return visit(expression_id, frozenset())

    def canonical_expression(
        self,
        expression_id: str | None,
        *,
        buffer_families: dict[str, str] | None = None,
    ) -> tuple[Any, ...] | None:
        """Return an ID-free expression DAG signature, including load leaves."""

        if expression_id is None:
            return None
        families = buffer_families or {}

        def visit(item_id: str, stack: frozenset[str]) -> tuple[Any, ...]:
            if item_id in stack or item_id not in self.expressions:
                raise ValueError(f"unresolved expression DAG node {item_id!r}")
            item = self.expressions[item_id]
            leaf: tuple[Any, ...] | None = None
            if item.access_leaf_id is not None:
                access = self.accesses.get(item.access_leaf_id)
                if access is None:
                    raise ValueError("expression load leaf has no typed access")
                buffer = self.buffers[access.buffer_id]
                leaf = (
                    families.get(buffer.id, f"buffer:{buffer.name}"),
                    access.access_kind,
                    access.requested_transport,
                    access.region_shape,
                    tuple(
                        visit(child, stack | {item_id})
                        for child in access.index_root_ids
                    ),
                )
            return (
                item.opcode,
                item.dtype,
                item.expression_class,
                item.root_kind,
                item.literal,
                leaf,
                tuple(visit(child, stack | {item_id}) for child in item.operand_ids),
            )

        return visit(expression_id, frozenset())

    def evaluate_expression(self, expression_id: str, bindings: dict[str, int]) -> int:
        """Evaluate the small integer expression subset used by loop topology."""

        def visit(item_id: str, stack: frozenset[str]) -> int:
            if item_id in stack or item_id not in self.expressions:
                raise ValueError(f"unresolved integer expression {item_id!r}")
            item = self.expressions[item_id]
            if type(item.literal) is int:
                return item.literal
            opcode = item.opcode.lower().replace("tir.", "")
            if opcode.startswith("var:"):
                name = opcode.split(":", 1)[1]
                if name in bindings:
                    return bindings[name]
            children = tuple(
                visit(child, stack | {item_id}) for child in item.operand_ids
            )
            if opcode.startswith("var:"):
                name = opcode.split(":", 1)[1]
                if len(children) == 1:
                    return children[0]
                raise ValueError(f"unbound symbolic variable {name!r}")
            if opcode in {"intimm", "int.imm"} and type(item.literal) is int:
                return item.literal
            if opcode in {"add", "+"} and len(children) == 2:
                return children[0] + children[1]
            if opcode in {"sub", "-"} and len(children) == 2:
                return children[0] - children[1]
            if opcode in {"mul", "*"} and len(children) == 2:
                return children[0] * children[1]
            if opcode in {"div", "floordiv", "//"} and len(children) == 2:
                return children[0] // children[1]
            if opcode in {"mod", "floormod", "%"} and len(children) == 2:
                return children[0] % children[1]
            if opcode in {"ceildiv", "ceil.div"} and len(children) == 2:
                return (children[0] + children[1] - 1) // children[1]
            if opcode in {"eq", "=="} and len(children) == 2:
                return int(children[0] == children[1])
            if opcode in {"ne", "!="} and len(children) == 2:
                return int(children[0] != children[1])
            if opcode in {"lt", "<"} and len(children) == 2:
                return int(children[0] < children[1])
            if opcode in {"le", "<="} and len(children) == 2:
                return int(children[0] <= children[1])
            if opcode in {"gt", ">"} and len(children) == 2:
                return int(children[0] > children[1])
            if opcode in {"ge", ">="} and len(children) == 2:
                return int(children[0] >= children[1])
            if opcode in {"and", "logical_and"} and len(children) == 2:
                return int(bool(children[0]) and bool(children[1]))
            if opcode in {"or", "logical_or"} and len(children) == 2:
                return int(bool(children[0]) or bool(children[1]))
            if opcode in {"not", "logical_not"} and len(children) == 1:
                return int(not bool(children[0]))
            raise ValueError(f"unsupported integer expression opcode {item.opcode!r}")

        return visit(expression_id, frozenset())

    def expression_variables(self, expression_id: str | None) -> tuple[str, ...]:
        """Return normalized symbolic variable names from an expression DAG."""

        if expression_id is None:
            return ()
        result: list[str] = []
        stack = [expression_id]
        visited: set[str] = set()
        while stack:
            item_id = stack.pop()
            if item_id in visited:
                continue
            visited.add(item_id)
            item = self.expressions.get(item_id)
            if item is None:
                raise ValueError(f"unresolved expression DAG node {item_id!r}")
            opcode = item.opcode.lower().replace("tir.", "")
            if opcode.startswith("var:"):
                result.append(opcode.split(":", 1)[1])
            stack.extend(reversed(item.operand_ids))
        return tuple(dict.fromkeys(result))

    def precedes(self, left_region_id: str, right_region_id: str) -> bool:
        key = (left_region_id, right_region_id)
        cached = self._precedes_cache.get(key)
        if cached is not None:
            return cached
        result = semantic_region_precedes(
            self.semantic.regions, left_region_id, right_region_id
        )
        self._precedes_cache[key] = result
        return result

    def operation_enabled(
        self,
        operation: SemanticOperationFact,
        bindings: dict[str, int],
        *,
        variable_prefixes: tuple[str, ...],
    ) -> bool:
        """Specialize only predicates whose variables are entirely in scope."""

        for control in self.semantic.controls:
            if control.kind != "conditional_branch":
                continue
            side = self.branch_side(operation.region_id, control)
            if side is None or control.condition_expr_id is None:
                continue
            stack = [control.condition_expr_id]
            variables: set[str] = set()
            while stack:
                item = self.expressions.get(stack.pop())
                if item is None:
                    raise ValueError("predicate expression is unresolved")
                if item.opcode.startswith("var:"):
                    name = item.opcode.split(":", 1)[1]
                    variables.add(name)
                    if name in bindings:
                        continue
                stack.extend(item.operand_ids)
            if not variables or not all(
                any(name.startswith(prefix) for prefix in variable_prefixes)
                for name in variables
            ):
                continue
            truth = bool(self.evaluate_expression(control.condition_expr_id, bindings))
            if (side == "true") != truth:
                return False
        return True


@dataclass(frozen=True)
class _BranchProofs:
    guarded_groups: tuple[tuple[tuple[SemanticOperationFact, ...], str], ...]
    resolutions: tuple[BranchResolutionProjection, ...]
    slot_families: tuple[SlotFamilyProjection, ...]
    unresolved: tuple[str, ...]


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

    def prove_branches(
        self,
        *,
        semantic: KernelPlan,
        phase_by_operation: dict[str, str],
    ) -> _BranchProofs:
        """Prove branch policies without rebuilding phases or topology.

        This is the shared, cost-free branch-proof boundary for consumers that
        already own a canonical operation-to-phase mapping.  It deliberately
        does not derive dependencies, carries, pipeline buffers, regions, or
        persistent partitions.
        """

        if type(semantic) is not KernelPlan:
            raise TypeError("branch proof requires a KernelPlan")
        facts = _Facts(semantic)
        operations = facts.operation_order()
        operation_ids = {item.id for item in operations}
        if set(phase_by_operation) != operation_ids:
            missing = sorted(operation_ids - set(phase_by_operation))
            extra = sorted(set(phase_by_operation) - operation_ids)
            raise ValueError(
                "branch proof phase mapping must cover every semantic operation; "
                f"missing={missing}; extra={extra}"
            )
        evidence = _EvidenceBuilder()
        guarded_groups, slot_families, guarded_issues = (
            self._prove_slot_families_and_guarded_branches(
                facts, operations, evidence
            )
        )
        resolutions, branch_issues = self._branch_resolutions(
            facts,
            operations,
            phase_by_operation,
            guarded_groups,
            evidence,
        )
        return _BranchProofs(
            guarded_groups=guarded_groups,
            resolutions=resolutions,
            slot_families=slot_families,
            unresolved=(*guarded_issues, *branch_issues),
        )

    def derive(
        self,
        *,
        semantic: KernelPlan,
        parameter_bindings: JsonFields = (),
    ) -> StructuralProjection:
        if type(semantic) is not KernelPlan:
            raise TypeError("SemanticStructuralDeriver requires a KernelPlan")
        bindings = dict(parameter_bindings)
        if len(bindings) != len(parameter_bindings):
            raise ValueError("structural parameter bindings cannot contain duplicates")
        facts = _Facts(semantic)
        evidence = _EvidenceBuilder()
        operations = facts.operation_order()
        topology_kind = self._topology_kind(facts)
        extent_issues = self._symbolic_extent_issues(facts, topology_kind, bindings)
        guarded_groups, slot_families, guarded_issues = (
            self._prove_slot_families_and_guarded_branches(facts, operations, evidence)
        )
        phases = self._phases(facts, operations, evidence, guarded_groups)
        phase_by_operation = {
            operation_id: phase.phase_id
            for phase in phases
            for operation_id in phase.operation_ids
        }
        branch_resolutions, branch_issues = self._branch_resolutions(
            facts,
            operations,
            phase_by_operation,
            guarded_groups,
            evidence,
        )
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
        dependencies, dependency_issues = self._dependencies(
            facts, operations, phase_by_operation, evidence
        )
        carries, carry_issues = self._carries(
            facts, operations, phase_by_operation, evidence
        )
        pipeline_buffers, pipeline_issues = self._pipeline_buffers(
            facts,
            operations,
            phase_by_operation,
            slot_families,
            evidence,
        )
        multiplicity = self._multiplicity(facts, evidence)

        diagnostics: list[Diagnostic] = []
        periodic: tuple[PeriodicRegionDescriptor, ...] = ()
        work_classes: tuple[PersistentWorkUnitClassDescriptor, ...] = ()
        persistent_partitions: tuple[PersistentPartitionProjection, ...] = ()
        roots: tuple[str, ...] = ()
        status = "complete"

        proof_issues = (
            ()
            if topology_kind == "unsupported_launch_topology"
            else (
                *guarded_issues,
                *branch_issues,
                *dependency_issues,
                *carry_issues,
                *pipeline_issues,
                *extent_issues,
            )
        )
        if proof_issues:
            status = "partial"
            diagnostics.extend(
                self._diagnostic("DAG_STRUCTURAL_PROOF_INCOMPLETE", message)
                for message in proof_issues
            )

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
        elif topology_kind == "unsupported_launch_topology":
            status = "partial"
            diagnostics.append(
                self._diagnostic(
                    "DAG_MULTIPLE_LAUNCH_DOMAINS_UNSUPPORTED",
                    "the semantic tree contains more block-bound launch axes than the single-kernel launch can represent",
                )
            )
        elif status == "complete":
            try:
                if topology_kind == "persistent":
                    (
                        new_regions,
                        periodic,
                        work_classes,
                        persistent_partitions,
                    ) = self._persistent_regions(
                        facts,
                        phases,
                        operations,
                        dependencies,
                        pipeline_buffers,
                        evidence,
                    )
                    roots = ()
                else:
                    new_regions, periodic, roots = self._finite_regions(
                        facts,
                        phases,
                        operations,
                        dependencies,
                        bindings,
                        evidence,
                    )
                regions.extend(new_regions)
            except (KeyError, TypeError, ValueError) as error:
                status = "partial"
                periodic = ()
                work_classes = ()
                persistent_partitions = ()
                roots = ()
                diagnostics.append(
                    self._diagnostic(
                        "DAG_STRUCTURAL_PROOF_INCOMPLETE",
                        f"the semantic schedule structure could not be proved: {error}",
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
            branch_resolutions=branch_resolutions,
            slot_families=slot_families,
            persistent_partitions=persistent_partitions,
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

    @staticmethod
    def _topology_kind(facts: _Facts) -> str:
        """Classify only graph structure, never a kernel or workload family."""

        launch = facts.semantic.launch
        launch_rank = 0 if launch is None else len(launch.grid)
        block_axes = tuple(
            item
            for item in facts.semantic.axes
            if item.binding_tag and item.binding_tag.startswith("blockIdx.")
        )
        if len(block_axes) > launch_rank:
            return "unsupported_launch_topology"
        if any(item.persistent for item in facts.semantic.loops):
            return "persistent"
        return "finite"

    @staticmethod
    def _resolved_trip_count(
        facts: _Facts, loop: SemanticLoopFact, bindings: dict[str, Any]
    ) -> int:
        if loop.trip_count is not None:
            return loop.trip_count
        if loop.trip_count_expr_id is None:
            raise ValueError(f"loop {loop.id} has no extent")
        if any(type(value) is not int for value in bindings.values()):
            raise TypeError("structural parameter bindings must be integers")
        value = facts.evaluate_expression(
            loop.trip_count_expr_id,
            {key: int(item) for key, item in bindings.items()},
        )
        if value <= 0:
            raise ValueError(f"loop {loop.id} resolved to a non-positive extent")
        return value

    @staticmethod
    def _repeated_primitive_loops(
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
    ) -> tuple[SemanticLoopFact, ...]:
        """Return outermost semantic loops that repeat scheduled primitive work.

        Ordinary expression/reduction domains are priced by Work interpretation.
        A finite loop becomes a schedule multiplicity owner only when it encloses
        an explicit primitive call.  An explicitly pipelined loop is already a
        semantic scheduling boundary and therefore does not require that test.
        """

        def contains_operation(loop: SemanticLoopFact) -> bool:
            return any(
                facts.descendant(operation.region_id, loop.region_id)
                for operation in operations
            )

        def candidate(loop: SemanticLoopFact) -> bool:
            if not contains_operation(loop):
                return False
            if loop.loop_kind == "pipelined":
                return True
            if loop.loop_kind != "finite" or loop.axis_id is None:
                return False
            axis = facts.axes.get(loop.axis_id)
            return (
                axis is not None
                and axis.kind in {"serial", "reduction", "unrolled"}
                and any(
                    (operation.call_identity or operation.primitive_identity)
                    and facts.descendant(operation.region_id, loop.region_id)
                    for operation in operations
                )
            )

        candidates = tuple(loop for loop in facts.semantic.loops if candidate(loop))
        return tuple(
            loop
            for loop in candidates
            if not any(
                other.id != loop.id
                and facts.descendant(loop.region_id, other.region_id)
                for other in candidates
            )
        )

    def _symbolic_extent_issues(
        self,
        facts: _Facts,
        topology_kind: str,
        bindings: dict[str, Any],
    ) -> tuple[str, ...]:
        issues: list[str] = []
        for loop in facts.semantic.loops:
            if topology_kind == "persistent" and any(
                outer.persistent and facts.descendant(loop.region_id, outer.region_id)
                for outer in facts.semantic.loops
            ):
                # Persistent inner extents are concretized per work class.
                continue
            if loop.trip_count_expr_id is None:
                continue
            try:
                self._resolved_trip_count(facts, loop, bindings)
            except (TypeError, ValueError) as error:
                issues.append(f"symbolic loop {loop.id} is unresolved: {error}")
        return tuple(issues)

    def _branch_resolutions(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        phase_by_operation: dict[str, str],
        guarded_groups: tuple[tuple[tuple[SemanticOperationFact, ...], str], ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[tuple[BranchResolutionProjection, ...], tuple[str, ...]]:
        guarded_controls = {control_id for _group, control_id in guarded_groups}
        semantic_index = SourceSemanticIndex(facts.semantic)
        results: list[BranchResolutionProjection] = []
        issues: list[str] = []
        for control in facts.semantic.controls:
            if control.kind != "conditional_branch":
                continue
            controlled = tuple(
                item
                for item in operations
                if (
                    control.true_region_id
                    and facts.descendant(item.region_id, control.true_region_id)
                )
                or (
                    control.false_region_id
                    and facts.descendant(item.region_id, control.false_region_id)
                )
            )
            condition_dependencies = semantic_index.expression_dependencies(
                control.condition_expr_id
            )
            variables = set(condition_dependencies.variable_names)
            referenced_axes = tuple(
                item for item in facts.semantic.axes if item.name in variables
            )
            loop_axis_ids = {
                item.axis_id for item in facts.semantic.loops if item.axis_id is not None
            }
            persistent_axis_ids = {
                item.axis_id
                for item in facts.semantic.loops
                if item.persistent and item.axis_id is not None
            }
            in_persistent = any(
                loop.persistent and facts.descendant(control.region_id, loop.region_id)
                for loop in facts.semantic.loops
            )
            if control.id in guarded_controls:
                policy = "guarded_equivalent"
            elif condition_dependencies.depends_on_runtime_state:
                policy = "data_predicate"
            elif (
                in_persistent
                and any(item.id in persistent_axis_ids for item in referenced_axes)
                and any(
                    item.binding_tag and item.binding_tag.startswith("blockIdx.")
                    for item in referenced_axes
                )
            ):
                policy = "persistent_scheduler"
            elif any(
                item.binding_tag and item.binding_tag.startswith("threadIdx.")
                for item in referenced_axes
            ):
                policy = "actor_partition"
            elif any(item.id in loop_axis_ids for item in referenced_axes):
                policy = "iteration_boundary"
            elif any(
                item.binding_tag and item.binding_tag.startswith("blockIdx.")
                for item in referenced_axes
            ):
                policy = "launch_predicate"
            elif not controlled and control.side_effects_known:
                policy = "non_executable"
            else:
                policy = "unresolved"
                issues.append(
                    f"runtime branch {control.id} has no proved structural policy"
                )
            phase_ids = tuple(
                dict.fromkeys(phase_by_operation[item.id] for item in controlled)
            )
            evidence_id = evidence.add(
                f"evidence.branch.{_token(control.id)}",
                "branch_resolution",
                (
                    control.id,
                    *(
                        (control.condition_expr_id,)
                        if control.condition_expr_id
                        else ()
                    ),
                    *(item.id for item in controlled),
                ),
                f"runtime branch classified as {policy}",
                {
                    "policy": policy,
                    "condition_expr_id": control.condition_expr_id,
                    "access_ids": condition_dependencies.access_ids,
                    "effect_call_ids": condition_dependencies.effect_call_ids,
                    "unresolved_expression_ids": (
                        condition_dependencies.unresolved_expression_ids
                    ),
                },
            )
            results.append(
                BranchResolutionProjection(
                    control_fact_id=control.id,
                    policy=policy,
                    phase_ids=phase_ids,
                    evidence_ids=(evidence_id,),
                )
            )
        return tuple(results), tuple(issues)

    def _phases(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        evidence: _EvidenceBuilder,
        guarded_groups: tuple[tuple[tuple[SemanticOperationFact, ...], str], ...],
    ) -> tuple[PhaseProjection, ...]:
        result: list[PhaseProjection] = []
        group_by_operation = {
            operation.id: (group, control_id)
            for group, control_id in guarded_groups
            for operation in group
        }
        emitted: set[str] = set()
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
            role = self._phase_role(facts, operation)
            result.append(
                PhaseProjection(
                    phase_id=phase_id,
                    operation_ids=tuple(item.id for item in group),
                    region_id=f"region.{phase_id}",
                    read_access_ids=read_ids,
                    write_access_ids=write_ids,
                    actor_hint_ids=tuple(
                        dict.fromkeys(
                            (
                                *(
                                    region.id
                                    for region in facts.semantic.regions
                                    if region.actor_hint
                                    and facts.descendant(operation.region_id, region.id)
                                ),
                                *(
                                    loop.id
                                    for loop in facts.loop_ancestors(
                                        operation.region_id
                                    )
                                ),
                            )
                        )
                    ),
                    grouping_evidence_ids=(evidence_id,),
                    semantic_kind=operation.kind,
                    phase_role=role,
                    operation_semantics=(
                        "guarded_equivalent" if guard_control_id else "single"
                    ),
                )
            )
        return tuple(result)

    def _prove_slot_families_and_guarded_branches(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[
        tuple[tuple[tuple[SemanticOperationFact, ...], str], ...],
        tuple[SlotFamilyProjection, ...],
        tuple[str, ...],
    ]:
        """Prove exact two-slot families before merging guarded alternatives."""

        order = {item.id: index for index, item in enumerate(operations)}
        claimed: set[str] = set()
        groups: list[tuple[tuple[SemanticOperationFact, ...], str]] = []
        issues: list[str] = []
        family_members: dict[str, dict[int, str]] = defaultdict(dict)
        invalid_family_bases: set[str] = set()
        for buffer in facts.semantic.buffers:
            match = _SLOT_SUFFIX.fullmatch(buffer.name)
            if match is not None:
                base = match.group("base")
                slot = int(match.group("slot"))
                if slot in family_members[base]:
                    invalid_family_bases.add(base)
                family_members[base][slot] = buffer.id
        used_families: dict[str, set[str]] = defaultdict(set)
        branch_controls = sorted(
            (
                item
                for item in facts.semantic.controls
                if item.kind == "conditional_branch"
                and item.true_region_id
                and item.false_region_id
                and self._is_parity_selector(facts, item.condition_expr_id)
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
                issues.append(
                    f"parity branch {control.id} does not have aligned executable alternatives"
                )
                continue
            pairs = tuple(zip(true_operations, false_operations))
            branch_family_names: set[str] = set()
            valid_families = True
            for left, right in pairs:
                left_buffers = tuple(
                    facts.accesses[item].buffer_id for item in left.access_ids
                )
                right_buffers = tuple(
                    facts.accesses[item].buffer_id for item in right.access_ids
                )
                if len(left_buffers) != len(right_buffers):
                    valid_families = False
                    break
                different = tuple(
                    (left_id, right_id)
                    for left_id, right_id in zip(
                        left_buffers, right_buffers, strict=True
                    )
                    if left_id != right_id
                )
                if not different:
                    valid_families = False
                    break
                for left_id, right_id in different:
                    left_match = _SLOT_SUFFIX.fullmatch(facts.buffers[left_id].name)
                    right_match = _SLOT_SUFFIX.fullmatch(facts.buffers[right_id].name)
                    if (
                        left_match is None
                        or right_match is None
                        or left_match.group("base") != right_match.group("base")
                        or {
                            int(left_match.group("slot")),
                            int(right_match.group("slot")),
                        }
                        != {0, 1}
                    ):
                        valid_families = False
                        break
                    base = left_match.group("base")
                    if base in invalid_family_bases or set(family_members[base]) != {
                        0,
                        1,
                    }:
                        valid_families = False
                        break
                    branch_family_names.add(base)
                if not valid_families:
                    break
            if not valid_families or not branch_family_names:
                issues.append(
                    f"parity branch {control.id} has no exact two-slot buffer-family proof"
                )
                continue
            buffer_families = {
                buffer_id: f"slot_family:{base}"
                for base in branch_family_names
                for buffer_id in family_members[base].values()
            }
            if any(
                self._guarded_operation_signature(facts, left, buffer_families)
                != self._guarded_operation_signature(facts, right, buffer_families)
                for left, right in pairs
            ):
                issues.append(
                    f"parity branch {control.id} alternatives are not fully semantically equivalent"
                )
                continue
            true_region = facts.regions[control.true_region_id]
            false_region = facts.regions[control.false_region_id]
            if true_region.parent_id != false_region.parent_id:
                issues.append(
                    f"parity branch {control.id} alternatives do not reconverge structurally"
                )
                continue
            for left, right in pairs:
                pair = tuple(sorted((left, right), key=lambda item: order[item.id]))
                groups.append((pair, control.id))
                claimed.update((left.id, right.id))
            for base in branch_family_names:
                used_families[base].add(control.id)

        slot_projections: list[SlotFamilyProjection] = []
        for base, selector_ids in sorted(used_families.items()):
            members = family_members[base]
            member_ids = (members[0], members[1])
            evidence_id = evidence.add(
                f"evidence.slot_family.{_token(base)}",
                "slot_family",
                (*member_ids, *sorted(selector_ids)),
                "exact _0/_1 semantic buffers selected by proved parity alternatives",
                {"capacity": 2, "base": base},
            )
            slot_projections.append(
                SlotFamilyProjection(
                    family_id=f"slot_family.{_token(base)}",
                    slot_buffer_fact_ids=member_ids,
                    selector_control_fact_ids=tuple(sorted(selector_ids)),
                    capacity=2,
                    evidence_ids=(evidence_id,),
                )
            )
        return tuple(groups), tuple(slot_projections), tuple(issues)

    @staticmethod
    def _is_parity_selector(facts: _Facts, expression_id: str | None) -> bool:
        if expression_id is None:
            return False
        root = facts.expressions.get(expression_id)
        if root is None or root.opcode.lower() not in {"eq", "tir.eq"}:
            return False
        if len(root.operand_ids) != 2:
            return False
        operands = tuple(facts.expressions.get(item) for item in root.operand_ids)
        if any(item is None for item in operands):
            return False
        zero = next(
            (
                item
                for item in operands
                if type(item.literal) is int and item.literal == 0
            ),
            None,
        )
        modulus = next(
            (
                item
                for item in operands
                if item.opcode.lower() in {"floormod", "mod", "tir.floormod"}
            ),
            None,
        )
        if zero is None or modulus is None or len(modulus.operand_ids) != 2:
            return False
        divisor = facts.expressions.get(modulus.operand_ids[1])
        selector = facts.expressions.get(modulus.operand_ids[0])
        if divisor is None or type(divisor.literal) is not int or divisor.literal != 2:
            return False
        if selector is None:
            return False
        stack = [selector.id]
        while stack:
            item = facts.expressions.get(stack.pop())
            if item is None:
                return False
            if item.expression_class == "load":
                if item.access_leaf_id is None:
                    return False
                access = facts.accesses[item.access_leaf_id]
                return facts.buffers[access.buffer_id].scope == "scalar_state"
            stack.extend(item.operand_ids)
        return False

    def _guarded_operation_signature(
        self,
        facts: _Facts,
        operation: SemanticOperationFact,
        buffer_families: dict[str, str],
    ) -> tuple[Any, ...]:
        def access_signature(access_id: str) -> tuple[Any, ...]:
            access = facts.accesses[access_id]
            buffer = facts.buffers[access.buffer_id]
            return (
                access.access_kind,
                access.requested_transport,
                access.region_shape,
                buffer_families.get(access.buffer_id, access.buffer_id),
                buffer.scope,
                buffer.shape,
                buffer.dtype,
                tuple(
                    facts.canonical_expression(item, buffer_families=buffer_families)
                    for item in access.index_root_ids
                ),
                facts.canonical_expression(
                    access.value_root_id,
                    buffer_families=buffer_families,
                ),
                facts.canonical_expression(
                    access.predicate_expr_id,
                    buffer_families=buffer_families,
                ),
            )

        def semantic_reference(item_id: str) -> Any:
            if item_id in buffer_families:
                return buffer_families[item_id]
            if item_id in facts.accesses:
                return ("access", access_signature(item_id))
            if item_id in facts.buffers:
                buffer = facts.buffers[item_id]
                return ("buffer", buffer.scope, buffer.shape, buffer.dtype, buffer.name)
            return item_id

        payload = operation.primitive_payload
        payload_signature = (
            ()
            if payload is None
            else (
                payload.schema_id,
                payload.call_identity,
                tuple(
                    (
                        argument.name,
                        argument.role,
                        argument.literal,
                        tuple(
                            facts.canonical_expression(
                                item, buffer_families=buffer_families
                            )
                            for item in argument.value_expr_ids
                        ),
                        tuple(
                            semantic_reference(item)
                            for item in argument.semantic_fact_ids
                        ),
                    )
                    for argument in payload.arguments
                ),
                tuple(
                    facts.canonical_expression(item, buffer_families=buffer_families)
                    for item in payload.result_expr_ids
                ),
            )
        )
        operation_access_signature = tuple(
            access_signature(access_id) for access_id in operation.access_ids
        )
        domain = next(
            (item for item in facts.semantic.domains if item.id == operation.domain_id),
            None,
        )
        domain_signature = (
            None
            if domain is None
            else (
                domain.shape,
                domain.mapping,
                tuple(
                    facts.canonical_expression(item, buffer_families=buffer_families)
                    for item in domain.mapping_expr_ids
                ),
                tuple(semantic_reference(item) for item in domain.fact_refs),
            )
        )
        loop_signature = tuple(
            (
                item.loop_kind,
                item.trip_count,
                facts.canonical_expression(
                    item.trip_count_expr_id, buffer_families=buffer_families
                ),
                item.pipeline_stages,
                item.persistent,
            )
            for item in facts.loop_ancestors(operation.region_id)
        )
        actor_signature = (
            tuple(
                facts.regions[item].actor_hint
                for item in facts.ancestors(operation.region_id)
                if facts.regions[item].actor_hint is not None
            ),
            tuple(
                (
                    facts.branch_side(operation.region_id, control),
                    facts.canonical_expression(
                        control.condition_expr_id,
                        buffer_families=buffer_families,
                    ),
                )
                for control in facts.semantic.controls
                if control.kind == "conditional_branch"
                and facts.branch_side(operation.region_id, control) is not None
                and not self._is_parity_selector(facts, control.condition_expr_id)
            ),
        )
        carry_signature = tuple(
            (
                carry.iteration_distance,
                buffer_families.get(carry.state_buffer_id, carry.state_buffer_id),
                bool(set(carry.source_write_access_ids) & set(operation.access_ids)),
                bool(set(carry.target_read_access_ids) & set(operation.access_ids)),
            )
            for carry in facts.semantic.carries
            if set(carry.state_access_ids) & set(operation.access_ids)
        )
        return (
            operation.kind,
            operation.call_identity,
            operation.primitive_identity,
            operation.side_effect_status,
            payload_signature,
            operation_access_signature,
            domain_signature,
            tuple(
                facts.canonical_expression(item, buffer_families=buffer_families)
                for item in operation.value_root_ids
            ),
            tuple(operation.control_ids),
            loop_signature,
            actor_signature,
            carry_signature,
        )

    def _phase_role(
        self,
        facts: _Facts,
        operation: SemanticOperationFact,
    ) -> str:
        """Describe a phase from semantic Work facts, not a kernel family."""

        accesses = tuple(facts.accesses[item] for item in operation.access_ids)
        read_scopes = tuple(
            dict.fromkeys(
                facts.buffers[item.buffer_id].scope
                for item in accesses
                if item.access_kind in {"read", "read_write", "atomic"}
            )
        )
        write_scopes = tuple(
            dict.fromkeys(
                facts.buffers[item.buffer_id].scope
                for item in accesses
                if item.access_kind in {"write", "read_write", "atomic"}
            )
        )
        if operation.kind == "copy":
            transport = next(
                (
                    facts.transfer_choices.get(item.id, item.requested_transport)
                    for item in accesses
                    if item.requested_transport is not None
                ),
                "synchronous",
            )
            source = read_scopes[0] if len(read_scopes) == 1 else "mixed"
            target = write_scopes[0] if len(write_scopes) == 1 else "mixed"
            return f"transfer.{transport}.{source}_to_{target}"
        if operation.kind == "contraction":
            operands = "_".join(read_scopes[:2]) if read_scopes else "unknown"
            return f"contraction.{operands}"
        if operation.kind == "fill":
            target = write_scopes[0] if len(write_scopes) == 1 else "mixed"
            return f"initialize.{target}"
        if operation.kind == "reduction":
            return "reduction"
        if operation.kind in {"arithmetic", "elementwise"}:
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
    ) -> tuple[tuple[DependencyProjection, ...], tuple[str, ...]]:
        result: list[DependencyProjection] = []
        issues: list[str] = []
        keys: set[tuple[str, str, str, int]] = set()

        def add(
            source: SemanticOperationFact | str,
            target: SemanticOperationFact | str,
            kind: str,
            fact_ids: tuple[str, ...],
            iteration_distance: int = 0,
        ) -> None:
            source_phase = (
                phase_by_operation[source.id]
                if isinstance(source, SemanticOperationFact)
                else source
            )
            target_phase = (
                phase_by_operation[target.id]
                if isinstance(target, SemanticOperationFact)
                else target
            )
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

        accesses_by_buffer: dict[str, list[tuple[SemanticOperationFact, str, str]]] = (
            defaultdict(list)
        )
        access_owner: dict[str, SemanticOperationFact] = {}
        for operation in operations:
            for access_id in operation.access_ids:
                access = facts.accesses[access_id]
                accesses_by_buffer[access.buffer_id].append(
                    (operation, access_id, access.access_kind)
                )
                access_owner[access_id] = operation

        repeated_loops = self._repeated_primitive_loops(facts, operations)
        repeated_owner_by_operation: dict[str, SemanticLoopFact] = {}
        for operation in operations:
            owners = tuple(
                loop
                for loop in repeated_loops
                if facts.descendant(operation.region_id, loop.region_id)
            )
            if len(owners) == 1:
                repeated_owner_by_operation[operation.id] = owners[0]

        def same_iteration_domain(
            left: SemanticLoopFact, right: SemanticLoopFact
        ) -> bool:
            if left.trip_count is not None or right.trip_count is not None:
                return (
                    left.trip_count is not None
                    and left.trip_count == right.trip_count
                )
            return facts.expression_signature(
                left.trip_count_expr_id
            ) == facts.expression_signature(right.trip_count_expr_id)

        def maximal_predecessors(
            candidates: tuple[SemanticOperationFact, ...],
            target: SemanticOperationFact,
        ) -> tuple[SemanticOperationFact, ...]:
            preceding = tuple(
                item
                for item in candidates
                if item.id != target.id
                and facts.precedes(item.region_id, target.region_id)
            )
            return tuple(
                item
                for item in preceding
                if not any(
                    other.id != item.id
                    and facts.precedes(item.region_id, other.region_id)
                    and facts.precedes(other.region_id, target.region_id)
                    for other in preceding
                )
            )

        for buffer_id, records in accesses_by_buffer.items():
            writers = tuple(
                operation
                for operation, _access_id, kind in records
                if kind in {"write", "read_write", "atomic"}
            )
            readers = tuple(
                operation
                for operation, _access_id, kind in records
                if kind in {"read", "read_write", "atomic"}
            )
            for target, target_access_id, target_kind in records:
                if target_kind in {"read", "read_write", "atomic"}:
                    reaching = maximal_predecessors(writers, target)
                    reaching_phases = {phase_by_operation[item.id] for item in reaching}
                    unordered = tuple(
                        (left, right)
                        for index, left in enumerate(reaching)
                        for right in reaching[index + 1 :]
                        if not self._mutually_exclusive(
                            facts, left.region_id, right.region_id
                        )
                        and phase_by_operation[left.id] != phase_by_operation[right.id]
                    )
                    if unordered:
                        issues.append(
                            f"buffer {buffer_id} has unordered reaching writers for {target.id}"
                        )
                    for source in reaching:
                        add(
                            source,
                            target,
                            "raw",
                            (source.id, target.id, target_access_id),
                        )
                    if len(reaching_phases) > 1 and not all(
                        self._mutually_exclusive(facts, left.region_id, right.region_id)
                        for index, left in enumerate(reaching)
                        for right in reaching[index + 1 :]
                    ):
                        issues.append(
                            f"buffer {buffer_id} does not have a unique reaching-definition phase"
                        )
                if target_kind in {"write", "read_write", "atomic"}:
                    previous_writers = maximal_predecessors(writers, target)
                    for source in previous_writers:
                        add(
                            source,
                            target,
                            "waw",
                            (source.id, target.id, target_access_id),
                        )
                    previous_readers = maximal_predecessors(readers, target)
                    for source in previous_readers:
                        add(
                            source,
                            target,
                            "war",
                            (source.id, target.id, target_access_id),
                        )

        # Warp-specialized actors are sibling regions: neither actor is ordered
        # before the other in the semantic tree.  Program-order reaching
        # definitions therefore cannot discover their producer/consumer edge.
        # A unique explicit-primitive writer and reader over the same on-chip
        # buffer and the same repeated iteration domain is nevertheless a direct
        # semantic RAW fact, independent of the eventual hardware schedule.
        concurrent_scopes = {
            "shared",
            "dynamic_shared",
            "local",
            "fragment",
            "tensor_memory",
        }
        for buffer_id, records in accesses_by_buffer.items():
            if facts.buffers[buffer_id].scope not in concurrent_scopes:
                continue
            writers = tuple(
                operation
                for operation, _access_id, kind in records
                if kind in {"write", "read_write", "atomic"}
                and operation.id in repeated_owner_by_operation
            )
            readers = tuple(
                operation
                for operation, _access_id, kind in records
                if kind in {"read", "read_write", "atomic"}
                and operation.id in repeated_owner_by_operation
            )
            writer_phases = {phase_by_operation[item.id] for item in writers}
            if len(writer_phases) != 1:
                continue
            for source in writers:
                source_loop = repeated_owner_by_operation[source.id]
                for target in readers:
                    target_loop = repeated_owner_by_operation[target.id]
                    if (
                        source_loop.id == target_loop.id
                        or facts.precedes(source.region_id, target.region_id)
                        or facts.precedes(target.region_id, source.region_id)
                        or not same_iteration_domain(source_loop, target_loop)
                    ):
                        continue
                    add(
                        source,
                        target,
                        "raw",
                        (buffer_id, source.id, source_loop.id, target.id, target_loop.id),
                    )

        for control in facts.semantic.controls:
            if control.kind not in _BOUNDARY_CONTROLS:
                continue
            before_candidates = tuple(
                item
                for item in operations
                if facts.precedes(item.region_id, control.region_id)
            )
            after_candidates = tuple(
                item
                for item in operations
                if facts.precedes(control.region_id, item.region_id)
            )
            before = tuple(
                item
                for item in before_candidates
                if not any(
                    item.id != other.id
                    and facts.precedes(item.region_id, other.region_id)
                    and facts.precedes(other.region_id, control.region_id)
                    for other in before_candidates
                )
            )
            after = tuple(
                item
                for item in after_candidates
                if not any(
                    item.id != other.id
                    and facts.precedes(control.region_id, other.region_id)
                    and facts.precedes(other.region_id, item.region_id)
                    for other in after_candidates
                )
            )
            if not before or not after:
                continue
            for source in before:
                for target in after:
                    if self._mutually_exclusive(
                        facts, source.region_id, target.region_id
                    ):
                        continue
                    add(source, target, "control", (source.id, control.id, target.id))

        dependency_kind = {
            "read_after_write": "raw",
            "write_after_read": "war",
            "write_after_write": "waw",
            "control": "control",
            "token": "control",
            "barrier": "control",
            "program_order": "issue_order",
        }

        for explicit in facts.semantic.explicit_dependencies:
            if explicit.kind == "loop_carried":
                continue
            source_phase = self._endpoint_phase(
                facts,
                operations,
                phase_by_operation,
                access_owner,
                explicit.source_fact_id,
                source=True,
            )
            target_phase = self._endpoint_phase(
                facts,
                operations,
                phase_by_operation,
                access_owner,
                explicit.target_fact_id,
                source=False,
            )
            if source_phase is None or target_phase is None:
                issues.append(
                    f"explicit dependency {explicit.id} has an unresolved phase endpoint"
                )
                continue
            kind = dependency_kind[explicit.kind]
            key = (
                source_phase,
                target_phase,
                kind,
                explicit.iteration_distance,
            )
            fact_ids = (
                explicit.id,
                explicit.source_fact_id,
                explicit.target_fact_id,
                *explicit.token_expr_ids,
            )
            if key in keys:
                evidence_id = evidence.add(
                    f"evidence.dependency.explicit.{_token(explicit.id)}",
                    "explicit_dependency_reconciliation",
                    fact_ids,
                    "explicit semantic dependency reconciles with an inferred phase edge",
                    {"kind": kind, "iteration_distance": explicit.iteration_distance},
                )
                index = next(
                    index
                    for index, item in enumerate(result)
                    if (
                        item.source_phase_id,
                        item.target_phase_id,
                        item.kind,
                        item.iteration_distance,
                    )
                    == key
                )
                result[index] = replace(
                    result[index],
                    evidence_ids=tuple(
                        dict.fromkeys((*result[index].evidence_ids, evidence_id))
                    ),
                )
            else:
                add(
                    source_phase,
                    target_phase,
                    kind,
                    fact_ids,
                    explicit.iteration_distance,
                )
        return tuple(result), tuple(dict.fromkeys(issues))

    @staticmethod
    def _endpoint_phase(
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        phase_by_operation: dict[str, str],
        access_owner: dict[str, SemanticOperationFact],
        fact_id: str,
        *,
        source: bool,
    ) -> str | None:
        """Resolve one explicit semantic endpoint by structural frontier proof."""

        if fact_id in phase_by_operation:
            return phase_by_operation[fact_id]
        owner = access_owner.get(fact_id)
        if owner is not None:
            return phase_by_operation[owner.id]
        region_id: str | None = None
        if fact_id in facts.controls:
            region_id = facts.controls[fact_id].region_id
        elif fact_id in facts.regions:
            region_id = fact_id
        if region_id is None:
            return None
        if source:
            candidates = tuple(
                item for item in operations if facts.precedes(item.region_id, region_id)
            )
            frontier = tuple(
                item
                for item in candidates
                if not any(
                    item.id != other.id
                    and facts.precedes(item.region_id, other.region_id)
                    and facts.precedes(other.region_id, region_id)
                    for other in candidates
                )
            )
        else:
            candidates = tuple(
                item for item in operations if facts.precedes(region_id, item.region_id)
            )
            frontier = tuple(
                item
                for item in candidates
                if not any(
                    item.id != other.id
                    and facts.precedes(region_id, other.region_id)
                    and facts.precedes(other.region_id, item.region_id)
                    for other in candidates
                )
            )
        phases = tuple(dict.fromkeys(phase_by_operation[item.id] for item in frontier))
        return phases[0] if len(phases) == 1 else None

    def _carries(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        phase_by_operation: dict[str, str],
        evidence: _EvidenceBuilder,
    ) -> tuple[tuple[CarryProjection, ...], tuple[str, ...]]:
        result: list[CarryProjection] = []
        issues: list[str] = []
        access_owner = {
            access_id: operation
            for operation in operations
            for access_id in operation.access_ids
        }
        carry_index: dict[tuple[str, str, str, str, int], int] = {}

        def add_phases(
            state_buffer_id: str,
            loop_id: str,
            source_phase: str,
            target_phase: str,
            distance: int,
            fact_ids: tuple[str, ...],
        ) -> None:
            key = (
                state_buffer_id,
                loop_id,
                source_phase,
                target_phase,
                distance,
            )
            if key in carry_index:
                index = carry_index[key]
                evidence_id = evidence.add(
                    f"evidence.carry.reconcile.{index:04d}.{_token(fact_ids[0])}",
                    "state_carry_reconciliation",
                    fact_ids,
                    "duplicate semantic carry reconciles with an existing recurrence",
                )
                result[index] = replace(
                    result[index],
                    evidence_ids=tuple(
                        dict.fromkeys((*result[index].evidence_ids, evidence_id))
                    ),
                )
                return
            number = len(result)
            carry_index[key] = number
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
            add_phases(
                state_buffer_id,
                loop_id,
                source_phase,
                target_phase,
                distance,
                fact_ids,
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

        for explicit in facts.semantic.explicit_dependencies:
            if explicit.kind != "loop_carried":
                continue
            source_phase = self._endpoint_phase(
                facts,
                operations,
                phase_by_operation,
                access_owner,
                explicit.source_fact_id,
                source=True,
            )
            target_phase = self._endpoint_phase(
                facts,
                operations,
                phase_by_operation,
                access_owner,
                explicit.target_fact_id,
                source=False,
            )
            if source_phase is None or target_phase is None:
                issues.append(
                    f"loop-carried dependency {explicit.id} has an unresolved phase endpoint"
                )
                continue
            endpoint_accesses = tuple(
                item
                for item in (
                    facts.accesses.get(explicit.source_fact_id),
                    facts.accesses.get(explicit.target_fact_id),
                )
                if item is not None
            )
            state_buffers = tuple(
                dict.fromkeys(item.buffer_id for item in endpoint_accesses)
            )
            if len(state_buffers) > 1:
                issues.append(
                    f"loop-carried dependency {explicit.id} crosses distinct state buffers"
                )
                continue
            state_buffer_id = (
                state_buffers[0] if state_buffers else f"explicit.{explicit.id}"
            )
            source_operation = next(
                item
                for item in operations
                if phase_by_operation[item.id] == source_phase
            )
            target_operation = next(
                item
                for item in operations
                if phase_by_operation[item.id] == target_phase
            )
            source_loops = facts.loop_ancestors(source_operation.region_id)
            target_loop_ids = {
                item.id for item in facts.loop_ancestors(target_operation.region_id)
            }
            common_loops = tuple(
                item for item in source_loops if item.id in target_loop_ids
            )
            loop_id = common_loops[0].id if common_loops else f"explicit.{explicit.id}"
            add_phases(
                state_buffer_id,
                loop_id,
                source_phase,
                target_phase,
                explicit.iteration_distance,
                (
                    explicit.id,
                    explicit.source_fact_id,
                    explicit.target_fact_id,
                    *explicit.token_expr_ids,
                ),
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
        return tuple(result), tuple(dict.fromkeys(issues))

    def _pipeline_buffers(
        self,
        facts: _Facts,
        operations: tuple[SemanticOperationFact, ...],
        phase_by_operation: dict[str, str],
        slot_families: tuple[SlotFamilyProjection, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[tuple[PipelineBufferProjection, ...], tuple[str, ...]]:
        result: list[PipelineBufferProjection] = []
        issues: list[str] = []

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
                writer_phases = tuple(
                    dict.fromkeys(phase_by_operation[item.id] for item in writers)
                )
                maximal_readers = tuple(
                    item
                    for item in readers
                    if not any(
                        item.id != other.id
                        and facts.precedes(item.region_id, other.region_id)
                        for other in readers
                    )
                )
                reader_phases = tuple(
                    dict.fromkeys(
                        phase_by_operation[item.id] for item in maximal_readers
                    )
                )
                if len(writer_phases) != 1 or len(reader_phases) != 1:
                    issues.append(
                        f"staged buffer {buffer.id} has unresolved producer or last-consumer order"
                    )
                    continue
                number = len(result)
                evidence_id = evidence.add(
                    f"evidence.pipeline.{number:04d}",
                    "pipeline_buffer",
                    (
                        loop.id,
                        buffer.id,
                        *(item.id for item in writers),
                        *(item.id for item in maximal_readers),
                    ),
                    "pipelined semantic loop with staged shared producer/consumer",
                    {"capacity": loop.pipeline_stages},
                )
                result.append(
                    PipelineBufferProjection(
                        pipeline_id=f"pipeline.{number:04d}",
                        buffer_fact_id=buffer.id,
                        capacity=loop.pipeline_stages,
                        acquire_phase_id=writer_phases[0],
                        release_phase_id=reader_phases[0],
                        evidence_ids=(evidence_id,),
                        slot_buffer_fact_ids=(buffer.id,),
                        release_candidate_phase_ids=reader_phases,
                    )
                )

        # Persistent producer/consumer graphs may spell double buffering as
        # multiple semantic buffers selected by proved parity controls.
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

        symbolic_loops = tuple(
            item
            for item in facts.semantic.loops
            if item.trip_count_expr_id is not None
        )
        symbolic_loop_regions = tuple(item.region_id for item in symbolic_loops)
        steady_specialization: dict[str, int] = {}
        for loop in symbolic_loops:
            if loop.axis_id is None or loop.axis_id not in facts.axes:
                continue
            assert loop.trip_count_expr_id is not None
            root = facts.expressions[loop.trip_count_expr_id]
            opcode = root.opcode.lower().replace("tir.", "")
            if not opcode.startswith("var:"):
                continue
            steady_specialization[facts.axes[loop.axis_id].name] = 1
            steady_specialization[opcode.split(":", 1)[1]] = 3

        def in_symbolic_loop(operation: SemanticOperationFact) -> bool:
            return any(
                facts.descendant(operation.region_id, region_id)
                for region_id in symbolic_loop_regions
            )

        for family in slot_families:
            unique_slots = family.slot_buffer_fact_ids
            writers = tuple(
                operation
                for operation in operations
                if in_symbolic_loop(operation)
                and any(
                    facts.accesses[item].buffer_id in unique_slots
                    and facts.accesses[item].access_kind in {"write", "read_write"}
                    and facts.accesses[item].requested_transport == "tma"
                    for item in operation.access_ids
                )
            )
            readers = tuple(
                operation
                for operation in operations
                if in_symbolic_loop(operation)
                and (
                    not steady_specialization
                    or facts.operation_enabled(
                        operation,
                        steady_specialization,
                        variable_prefixes=tuple(steady_specialization),
                    )
                )
                and any(
                    facts.accesses[item].buffer_id in unique_slots
                    and facts.accesses[item].access_kind
                    in {"read", "read_write", "atomic"}
                    for item in operation.access_ids
                )
            )
            writer_phases = tuple(
                dict.fromkeys(phase_by_operation[item.id] for item in writers)
            )
            if len(writer_phases) != 1:
                issues.append(
                    f"slot family {family.family_id} has no unique guarded producer phase"
                )
                continue
            readers_by_actor: dict[str, list[SemanticOperationFact]] = defaultdict(list)
            for reader in readers:
                owner = persistent_owner(reader)
                if owner is not None:
                    readers_by_actor[owner].append(reader)
            if not readers_by_actor:
                issues.append(
                    f"slot family {family.family_id} has no persistent consumer actor"
                )
                continue
            release_candidates: list[str] = []
            for actor_readers in readers_by_actor.values():
                maximal = tuple(
                    item
                    for item in actor_readers
                    if not any(
                        item.id != other.id
                        and facts.precedes(item.region_id, other.region_id)
                        for other in actor_readers
                    )
                )
                phases_for_actor = tuple(
                    dict.fromkeys(phase_by_operation[item.id] for item in maximal)
                )
                if len(phases_for_actor) != 1:
                    issues.append(
                        f"slot family {family.family_id} has unordered consumers within one actor"
                    )
                    release_candidates = []
                    break
                release_candidates.append(phases_for_actor[0])
            if not release_candidates:
                continue
            release_phases = tuple(dict.fromkeys(release_candidates))
            operation_by_phase: dict[str, list[SemanticOperationFact]] = defaultdict(
                list
            )
            for operation in operations:
                operation_by_phase[phase_by_operation[operation.id]].append(operation)
            work_family_by_kind = {
                "copy": "transfer",
                "contraction": "contraction",
                "fill": "pointwise",
                "arithmetic": "pointwise",
                "elementwise": "pointwise",
                "reduction": "reduction",
            }
            release_families = {
                work_family_by_kind.get(item.kind)
                for phase_id in release_phases
                for item in operation_by_phase[phase_id]
            }
            if None in release_families or len(release_families) != 1:
                issues.append(
                    f"slot family {family.family_id} multi-consumer frontier lacks "
                    "a common Work-family proof"
                )
                continue
            release_family = next(iter(release_families))
            assert release_family is not None
            number = len(result)
            evidence_id = evidence.add(
                f"evidence.pipeline.{number:04d}",
                "pipeline_buffer",
                (
                    *unique_slots,
                    *(item.id for item in writers),
                    *(item.id for item in readers),
                    *family.evidence_ids,
                ),
                "proved parity slots have one producer and an explicit all-consumer completion frontier",
                {
                    "capacity": family.capacity,
                    "release_candidate_count": len(release_phases),
                },
            )
            result.append(
                PipelineBufferProjection(
                    pipeline_id=f"pipeline.{number:04d}",
                    buffer_fact_id=unique_slots[0],
                    capacity=family.capacity,
                    acquire_phase_id=writer_phases[0],
                    release_phase_id=(
                        release_phases[0] if len(release_phases) == 1 else None
                    ),
                    evidence_ids=(evidence_id,),
                    slot_buffer_fact_ids=unique_slots,
                    release_candidate_phase_ids=release_phases,
                    release_policy=(
                        "proved_last_consumer"
                        if len(release_phases) == 1
                        else "deferred_common_resource_order"
                    ),
                    release_requirement=(
                        None
                        if len(release_phases) == 1
                        else PipelineReleaseRequirement(
                            pipeline_id=f"pipeline.{number:04d}",
                            candidate_phase_ids=release_phases,
                            required_work_family=release_family,
                            resolution_policy="last_on_common_resource",
                            evidence_ids=(evidence_id,),
                        )
                    ),
                )
            )
        return tuple(result), tuple(dict.fromkeys(issues))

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
                else "non_work_mapping"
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
                        MultiplicityMirror(
                            target_path=(
                                f"launch.{axis.binding_tag}.{_token(axis.id)}"
                                if owner == "work_grid"
                                else f"nonwork.thread_mapping.{_token(axis.id)}"
                            ),
                            value=axis.extent,
                            source_fact_ids=(axis.id,),
                        ),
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

    def _finite_regions(
        self,
        facts: _Facts,
        phases: tuple[PhaseProjection, ...],
        operations: tuple[SemanticOperationFact, ...],
        dependencies: tuple[DependencyProjection, ...],
        bindings: dict[str, Any],
        evidence: _EvidenceBuilder,
    ) -> tuple[
        tuple[RegionProjection, ...],
        tuple[PeriodicRegionDescriptor, ...],
        tuple[str, ...],
    ]:
        """Project every non-persistent kernel through one structural policy."""

        operation_by_id = {item.id: item for item in operations}
        phase_operation = {
            phase.phase_id: operation_by_id[phase.operation_ids[0]] for phase in phases
        }

        modeled_loops = self._repeated_primitive_loops(facts, operations)
        loop_owner_by_phase: dict[str, SemanticLoopFact] = {}
        for phase in phases:
            operation = phase_operation[phase.phase_id]
            owners = tuple(
                loop
                for loop in modeled_loops
                if facts.descendant(operation.region_id, loop.region_id)
            )
            if len(owners) > 1:
                raise ValueError(
                    f"phase {phase.phase_id} belongs to overlapping modeled loops"
                )
            if owners:
                loop_owner_by_phase[phase.phase_id] = owners[0]

        phase_by_id = {item.phase_id: item for item in phases}
        trip_count_by_loop = {
            loop.id: self._resolved_trip_count(facts, loop, bindings)
            for loop in modeled_loops
        }

        def phase_buffers(phase_id: str, *, writes: bool) -> set[str]:
            phase = phase_by_id[phase_id]
            access_ids = phase.write_access_ids if writes else phase.read_access_ids
            return {facts.accesses[item].buffer_id for item in access_ids}

        on_chip_scopes = {
            "shared",
            "dynamic_shared",
            "local",
            "fragment",
            "tensor_memory",
        }
        loop_adjacency: dict[str, set[str]] = {
            item.id: set() for item in modeled_loops
        }
        fusion_dependencies: dict[frozenset[str], list[DependencyProjection]] = (
            defaultdict(list)
        )
        for dependency in dependencies:
            if dependency.kind != "raw" or dependency.iteration_distance != 0:
                continue
            source_owner = loop_owner_by_phase.get(dependency.source_phase_id)
            target_owner = loop_owner_by_phase.get(dependency.target_phase_id)
            if (
                source_owner is None
                or target_owner is None
                or source_owner.id == target_owner.id
                or trip_count_by_loop[source_owner.id]
                != trip_count_by_loop[target_owner.id]
            ):
                continue
            transferred = phase_buffers(
                dependency.source_phase_id, writes=True
            ) & phase_buffers(dependency.target_phase_id, writes=False)
            if not transferred or not any(
                facts.buffers[item].scope in on_chip_scopes for item in transferred
            ):
                continue
            loop_adjacency[source_owner.id].add(target_owner.id)
            loop_adjacency[target_owner.id].add(source_owner.id)
            fusion_dependencies[
                frozenset((source_owner.id, target_owner.id))
            ].append(dependency)

        loop_by_id = {item.id: item for item in modeled_loops}
        loop_groups: list[tuple[SemanticLoopFact, ...]] = []
        visited: set[str] = set()
        for seed in sorted(
            modeled_loops, key=lambda item: facts.preorder[item.region_id]
        ):
            if seed.id in visited:
                continue
            frontier = [seed.id]
            component: list[SemanticLoopFact] = []
            while frontier:
                loop_id = frontier.pop()
                if loop_id in visited:
                    continue
                visited.add(loop_id)
                component.append(loop_by_id[loop_id])
                frontier.extend(sorted(loop_adjacency[loop_id], reverse=True))
            loop_groups.append(
                tuple(sorted(component, key=lambda item: facts.preorder[item.region_id]))
            )

        group_by_loop_id = {
            loop.id: group for group in loop_groups for loop in group
        }
        owner_group_by_phase = {
            phase_id: group_by_loop_id[loop.id]
            for phase_id, loop in loop_owner_by_phase.items()
        }

        regions: list[RegionProjection] = []
        descriptors: list[PeriodicRegionDescriptor] = []
        group_region_id: dict[tuple[str, ...], str] = {}
        for group_number, group in enumerate(loop_groups):
            group_key = tuple(item.id for item in group)
            child_ids = tuple(
                phase.phase_id
                for phase in phases
                if owner_group_by_phase.get(phase.phase_id) == group
            )
            if not child_ids:
                continue
            trip_counts = {trip_count_by_loop[item.id] for item in group}
            if len(trip_counts) != 1:
                raise ValueError("fused repeated-work loops disagree on trip count")
            trip_count = trip_counts.pop()
            token = _token(group[0].id)
            region_id = (
                f"schedule.loop.{token}"
                if len(group) == 1
                else f"schedule.loop_group.{group_number:04d}"
            )
            descriptor_id = (
                f"descriptor.{region_id}" if trip_count > 1 else None
            )
            relevant_fusions = tuple(
                dependency
                for key, items in fusion_dependencies.items()
                if key <= set(group_key)
                for dependency in items
            )
            proof = evidence.add(
                f"evidence.{region_id}.partition",
                "region_partition",
                (
                    *group_key,
                    *(item.dependency_id for item in relevant_fusions),
                    *(
                        item.id
                        for item in operations
                        if any(
                            facts.descendant(item.region_id, loop.region_id)
                            for loop in group
                        )
                    ),
                ),
                (
                    "equal-trip repeated-work loops connected by on-chip RAW "
                    "dependencies form one periodic actor group"
                    if len(group) > 1
                    else "outermost semantic repeated-work loop determines multiplicity"
                ),
                {
                    "trip_count": trip_count,
                    "source_loop_count": len(group),
                    "fusion_dependency_count": len(relevant_fusions),
                },
            )
            regions.append(
                RegionProjection(
                    region_id=region_id,
                    kind="periodic_loop" if descriptor_id else "loop",
                    child_ids=child_ids,
                    trip_count=trip_count,
                    source_region_ids=tuple(item.region_id for item in group),
                    periodic_descriptor_id=descriptor_id,
                    role="periodic_body" if descriptor_id else "finite_body",
                    predicate="semantic_loop_extent",
                    evidence_ids=(proof,),
                )
            )
            group_region_id[group_key] = region_id
            if descriptor_id is not None:
                descriptors.append(
                    PeriodicRegionDescriptor(
                        descriptor_id=descriptor_id,
                        region_id=region_id,
                        source_loop_ids=group_key,
                        class_predicate="all_launch_work_items",
                        source_iteration_predicate="semantic_loop_domain",
                        phase_ids=child_ids,
                        actor_roles=(
                            ("cta",)
                            if len(group) == 1
                            else tuple(
                                f"actor_{index}" for index in range(len(group))
                            )
                        ),
                        fusion_evidence_ids=(proof,),
                        boundary_evidence_ids=(proof,),
                        iteration_semantics=trip_count,
                        occurrence_multiplicity=1,
                        partition_evidence_ids=(proof,),
                        tilesight_loop_name=f"semantic_loop_{token}",
                    )
                )

        events: list[tuple[int, str]] = []
        emitted_groups: set[tuple[str, ...]] = set()
        for phase in phases:
            group = owner_group_by_phase.get(phase.phase_id)
            if group is None:
                events.append(
                    (
                        facts.preorder[phase_operation[phase.phase_id].region_id],
                        phase.region_id,
                    )
                )
                continue
            group_key = tuple(item.id for item in group)
            if group_key not in emitted_groups:
                events.append(
                    (
                        min(facts.preorder[item.region_id] for item in group),
                        group_region_id[group_key],
                    )
                )
                emitted_groups.add(group_key)
        phase_by_region = {item.region_id: item for item in phases}
        ordered_items = tuple(item for _position, item in sorted(events))
        root_items: list[str] = []
        pending_phases: list[PhaseProjection] = []

        def flush_sequence() -> None:
            if not pending_phases:
                return
            number = len(root_items)
            region_id = f"schedule.sequence.{number:04d}"
            proof = evidence.add(
                f"evidence.{region_id}.coverage",
                "region_partition",
                tuple(
                    operation_id
                    for phase in pending_phases
                    for operation_id in phase.operation_ids
                ),
                "consecutive semantic phases outside modeled loops form one ordered sequence",
            )
            regions.append(
                RegionProjection(
                    region_id=region_id,
                    kind="sequence",
                    child_ids=tuple(item.phase_id for item in pending_phases),
                    trip_count=None,
                    source_region_ids=tuple(
                        operation_by_id[item.operation_ids[0]].region_id
                        for item in pending_phases
                    ),
                    role="ordered_sequence",
                    evidence_ids=(proof,),
                )
            )
            root_items.append(region_id)
            pending_phases.clear()

        for item_id in ordered_items:
            phase = phase_by_region.get(item_id)
            if phase is not None:
                pending_phases.append(phase)
                continue
            flush_sequence()
            root_items.append(item_id)
        flush_sequence()
        root_children = tuple(root_items)
        if not root_children:
            raise ValueError("the semantic root has no executable schedule children")
        root_proof = evidence.add(
            "evidence.schedule.root.coverage",
            "native_region_coverage",
            (facts.semantic.root_region_id, *(item.id for item in operations)),
            "root sequence and modeled loop regions cover every semantic phase exactly once",
        )
        root_id = "schedule.root.full_kernel"
        regions.append(
            RegionProjection(
                region_id=root_id,
                kind="native_root",
                child_ids=root_children,
                trip_count=None,
                source_region_ids=(facts.semantic.root_region_id,),
                role="full_kernel",
                evidence_ids=(root_proof,),
            )
        )
        return tuple(regions), tuple(descriptors), (root_id,)

    def _prove_persistent_partition(
        self,
        facts: _Facts,
        persistent: tuple[SemanticLoopFact, ...],
        n_loops: tuple[SemanticLoopFact, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[PersistentPartitionProjection, dict[int, int]]:
        """Execute persistent assignment and inner-loop expressions over their domain."""

        if (
            facts.semantic.launch is None
            or type(facts.semantic.launch.grid[0]) is not int
        ):
            raise ValueError("persistent assignment requires a concrete semantic grid")
        grid_x = facts.semantic.launch.grid[0]
        if grid_x <= 0:
            raise ValueError("persistent grid must be positive")
        if any(loop.trip_count is None or loop.trip_count <= 0 for loop in persistent):
            raise ValueError("persistent wave extents are unresolved")

        block_x_axes = tuple(
            item
            for item in facts.semantic.axes
            if item.binding_tag == "blockIdx.x"
        )
        if len(block_x_axes) != 1:
            raise ValueError("persistent assignment requires one blockIdx.x axis")
        block_variable = block_x_axes[0].name

        sub_loops: list[SemanticLoopFact] = []
        loop_signatures: list[tuple[Any, ...] | None] = []
        valid_assignments_by_actor: list[tuple[tuple[int, int], ...]] = []
        for outer, n_loop in zip(persistent, n_loops, strict=True):
            candidates = tuple(
                item
                for item in facts.semantic.loops
                if item.loop_kind == "finite"
                and item.trip_count is not None
                and item.trip_count > 0
                and facts.descendant(n_loop.region_id, item.region_id)
                and facts.descendant(item.region_id, outer.region_id)
            )
            if not candidates:
                raise ValueError(
                    "persistent actor requires a concrete sub-work loop"
                )
            sub_loop = max(
                candidates, key=lambda item: len(facts.ancestors(item.region_id))
            )
            sub_loops.append(sub_loop)
            if n_loop.trip_count_expr_id is None:
                raise ValueError("persistent inner-loop extent expression is missing")
            loop_signatures.append(
                facts.canonical_expression(n_loop.trip_count_expr_id)
            )
            exit_controls = tuple(
                facts.controls[item]
                for item in outer.exit_control_ids
                if item in facts.controls
            )
            if len(exit_controls) != 1 or exit_controls[0].condition_expr_id is None:
                raise ValueError(
                    "persistent assignment has no unique exit proof"
                )
            exit_control = exit_controls[0]
            if outer.axis_id is None or outer.axis_id not in facts.axes:
                raise ValueError("persistent loop has no semantic assignment axis")
            outer_variable = facts.axes[outer.axis_id].name
            valid: list[tuple[int, int]] = []
            for wave in range(int(outer.trip_count)):
                for bx in range(grid_x):
                    should_exit = bool(
                        facts.evaluate_expression(
                            exit_control.condition_expr_id,
                            {outer_variable: wave, block_variable: bx},
                        )
                    )
                    if not should_exit:
                        valid.append((wave, bx))
            linear = tuple(wave * grid_x + bx for wave, bx in valid)
            if linear != tuple(range(len(linear))):
                raise ValueError("persistent assignment is not a gap-free work prefix")
            valid_assignments_by_actor.append(tuple(valid))

        if len(set(loop_signatures)) != 1:
            raise ValueError("persistent actors disagree on the inner-loop expression")
        if len(set(valid_assignments_by_actor)) != 1:
            raise ValueError("persistent actors disagree on work assignment")
        valid_assignments = valid_assignments_by_actor[0]
        sub_loop_counts = {item.trip_count for item in sub_loops}
        if len(sub_loop_counts) != 1 or None in sub_loop_counts:
            raise ValueError("persistent actors disagree on sub-work multiplicity")
        sub_loop_count = next(iter(sub_loop_counts))
        assert sub_loop_count is not None
        class_counts: Counter[int] = Counter()
        reference_expr = n_loops[0].trip_count_expr_id
        if reference_expr is None:  # defensive narrowing after the proof above
            raise ValueError("persistent reference inner-loop expression is missing")
        reference_outer = persistent[0]
        reference_sub = sub_loops[0]
        if (
            reference_outer.axis_id is None
            or reference_outer.axis_id not in facts.axes
            or reference_sub.axis_id is None
            or reference_sub.axis_id not in facts.axes
        ):
            raise ValueError("persistent work loops lack semantic axes")
        outer_variable = facts.axes[reference_outer.axis_id].name
        sub_variable = facts.axes[reference_sub.axis_id].name
        for wave, bx in valid_assignments:
            for sub_index in range(sub_loop_count):
                expression_bindings = {
                    outer_variable: wave,
                    block_variable: bx,
                    sub_variable: sub_index,
                }
                loop_range = facts.evaluate_expression(
                    reference_expr,
                    expression_bindings,
                )
                if loop_range <= 0:
                    raise ValueError("persistent inner-loop range must be positive")
                class_counts[loop_range] += 1
        class_values = tuple(sorted(class_counts))
        evidence_id = evidence.add(
            "evidence.schedule.persistent.executable_partition",
            "persistent_class_partition",
            (
                *(item.id for item in persistent),
                *(item.id for item in sub_loops),
                *(item.id for item in n_loops),
                *(item.exit_control_ids[0] for item in persistent),
                facts.semantic.launch.id,
            ),
            "semantic exit and inner-loop expressions exhaustively enumerate persistent work classes",
            {
                "grid_x": grid_x,
                "assignment_count": len(valid_assignments),
                "sub_work_items": sum(class_counts.values()),
                "class_count": len(class_values),
            },
        )
        partition = PersistentPartitionProjection(
            partition_id="partition.schedule.persistent_work",
            persistent_loop_ids=tuple(item.id for item in persistent),
            sub_loop_ids=tuple(item.id for item in sub_loops),
            iteration_loop_ids=tuple(item.id for item in n_loops),
            assignment_count=len(valid_assignments),
            sub_work_items_per_assignment=sub_loop_count,
            work_class_values=class_values,
            class_multiplicities=tuple(class_counts[item] for item in class_values),
            evidence_ids=(evidence_id,),
        )
        return partition, dict(class_counts)

    def _persistent_regions(
        self,
        facts: _Facts,
        phases: tuple[PhaseProjection, ...],
        operations: tuple[SemanticOperationFact, ...],
        dependencies: tuple[DependencyProjection, ...],
        pipeline_buffers: tuple[PipelineBufferProjection, ...],
        evidence: _EvidenceBuilder,
    ) -> tuple[
        tuple[RegionProjection, ...],
        tuple[PeriodicRegionDescriptor, ...],
        tuple[PersistentWorkUnitClassDescriptor, ...],
        tuple[PersistentPartitionProjection, ...],
    ]:
        persistent = tuple(item for item in facts.semantic.loops if item.persistent)
        if not persistent:
            raise ValueError("persistent topology has no persistent loops")
        symbolic_loops = tuple(
            item for item in facts.semantic.loops if item.trip_count_expr_id is not None
        )
        if any(
            len(
                tuple(
                    item
                    for item in symbolic_loops
                    if facts.descendant(item.region_id, outer.region_id)
                )
            )
            != 1
            for outer in persistent
        ):
            raise ValueError(
                "persistent topology requires one inner symbolic loop per persistent actor"
            )
        persistent = tuple(
            sorted(persistent, key=lambda item: facts.preorder[item.region_id])
        )
        n_loops = tuple(
            next(
                item
                for item in symbolic_loops
                if facts.descendant(item.region_id, outer.region_id)
            )
            for outer in persistent
        )
        partition_projection, class_counts = self._prove_persistent_partition(
            facts, persistent, n_loops, evidence
        )
        class_values = partition_projection.work_class_values
        phase_by_operation = {
            operation_id: phase.phase_id
            for phase in phases
            for operation_id in phase.operation_ids
        }
        ordered_phase_ids = tuple(item.phase_id for item in phases)
        sub_loops = tuple(
            facts.loops[item] for item in partition_projection.sub_loop_ids
        )

        iteration_variables = tuple(
            facts.axes[item.axis_id].name
            for item in n_loops
            if item.axis_id is not None and item.axis_id in facts.axes
        )
        if len(iteration_variables) != len(n_loops):
            raise ValueError("persistent inner loops lack semantic iteration axes")
        extent_variables: list[str] = []
        for loop in n_loops:
            assert loop.trip_count_expr_id is not None
            root = facts.expressions[loop.trip_count_expr_id]
            opcode = root.opcode.lower().replace("tir.", "")
            if not opcode.startswith("var:"):
                raise ValueError(
                    "persistent inner-loop extent lacks a bindable expression root"
                )
            extent_variables.append(opcode.split(":", 1)[1])
        if len(set(extent_variables)) != 1:
            raise ValueError("persistent actors disagree on inner extent identity")

        def phases_for_iteration(n_idx: int, loop_range: int) -> tuple[str, ...]:
            specialization = {
                **{name: n_idx for name in iteration_variables},
                extent_variables[0]: loop_range,
            }
            selected: set[str] = set()
            for n_loop in n_loops:
                for operation in operations:
                    if not facts.descendant(operation.region_id, n_loop.region_id):
                        continue
                    if facts.operation_enabled(
                        operation,
                        specialization,
                        variable_prefixes=tuple(specialization),
                    ):
                        selected.add(phase_by_operation[operation.id])
            return tuple(item for item in ordered_phase_ids if item in selected)

        setup_phases: set[str] = set()
        finalize_phases: set[str] = set()
        for sub_loop, n_loop in zip(sub_loops, n_loops, strict=True):
            n_position = facts.preorder[n_loop.region_id]
            for operation in operations:
                if not facts.descendant(operation.region_id, sub_loop.region_id):
                    continue
                if facts.descendant(operation.region_id, n_loop.region_id):
                    continue
                if facts.preorder[operation.region_id] < n_position:
                    setup_phases.add(phase_by_operation[operation.id])
                else:
                    finalize_phases.add(phase_by_operation[operation.id])
        ordered_setup = tuple(
            item for item in ordered_phase_ids if item in setup_phases
        )
        ordered_finalize = tuple(
            item for item in ordered_phase_ids if item in finalize_phases
        )
        if not ordered_setup or not ordered_finalize:
            raise ValueError("persistent setup/finalize boundaries are unresolved")

        # Fusion is proved from identical assignment/iteration expressions plus
        # cross-actor data/control surfaces.  Text alone is never evidence.
        persistent_owner_by_phase: dict[str, str] = {}
        for phase in phases:
            owners = {
                outer.id
                for operation_id in phase.operation_ids
                for outer in persistent
                if facts.descendant(
                    next(
                        item.region_id for item in operations if item.id == operation_id
                    ),
                    outer.region_id,
                )
            }
            if len(owners) == 1:
                persistent_owner_by_phase[phase.phase_id] = owners.pop()
        cross_actor_dependencies = tuple(
            item
            for item in dependencies
            if persistent_owner_by_phase.get(item.source_phase_id)
            and persistent_owner_by_phase.get(item.target_phase_id)
            and persistent_owner_by_phase[item.source_phase_id]
            != persistent_owner_by_phase[item.target_phase_id]
        )
        boundary_controls = tuple(
            item
            for item in facts.semantic.controls
            if item.kind in _BOUNDARY_CONTROLS
            and any(
                facts.descendant(item.region_id, outer.region_id)
                for outer in persistent
            )
        )
        boundary_controls_by_actor = tuple(
            tuple(
                item
                for item in boundary_controls
                if facts.descendant(item.region_id, outer.region_id)
            )
            for outer in persistent
        )
        cross_actor_pipelines = tuple(
            item
            for item in pipeline_buffers
            if len(item.slot_buffer_fact_ids) == 2
            and len(item.release_candidate_phase_ids) >= 2
        )
        if any(not items for items in boundary_controls_by_actor) or (
            len(persistent) > 1
            and not cross_actor_dependencies
            and not cross_actor_pipelines
        ):
            raise ValueError(
                "persistent actor fusion lacks synchronization or shared-slot evidence"
            )
        fusion = evidence.add(
            "evidence.schedule.persistent.actor_fusion",
            "periodic_actor_fusion",
            (
                *(item.id for item in persistent),
                *(item.id for item in n_loops),
                *(item.id for item in boundary_controls),
                *(item.dependency_id for item in cross_actor_dependencies),
                *(
                    evidence_id
                    for item in cross_actor_pipelines
                    for evidence_id in item.evidence_ids
                ),
                *partition_projection.evidence_ids,
            ),
            "persistent actor loops have identical executable work partitions and synchronization surfaces",
            {
                "boundary_control_count": len(boundary_controls),
                "cross_actor_dependency_count": len(cross_actor_dependencies),
                "cross_actor_pipeline_count": len(cross_actor_pipelines),
            },
        )
        partition_evidence = evidence.add(
            "evidence.schedule.persistent.class_partition",
            "persistent_class_partition",
            (
                *partition_projection.evidence_ids,
                *(item.id for item in persistent),
                *(item.id for item in n_loops),
            ),
            "executable class counts are disjoint and exhaust every assigned sub-work-item",
            {
                "class_count": len(class_values),
                "total_sub_work_items": sum(class_counts.values()),
            },
        )
        regions: list[RegionProjection] = []
        descriptors: list[PeriodicRegionDescriptor] = []
        classes: list[PersistentWorkUnitClassDescriptor] = []
        actor_roles = tuple(
            (
                facts.regions[outer.region_id].actor_hint
                or next(
                    (
                        facts.regions[item].actor_hint
                        for item in reversed(facts.ancestors(outer.region_id))
                        if facts.regions[item].actor_hint
                    ),
                    None,
                )
                or f"actor_{index}"
            )
            for index, outer in enumerate(persistent)
        )
        if len(actor_roles) != len(set(actor_roles)):
            actor_roles = tuple(f"actor_{index}" for index in range(len(persistent)))
        reference_middle_phases: tuple[str, ...] | None = None
        for class_index, loop_range in enumerate(class_values):
            class_multiplicity = class_counts[loop_range]
            prefix = f"schedule.persistent.class_{class_index}"
            first_id = f"{prefix}.first"
            middle_id = f"{prefix}.steady_middle" if loop_range >= 3 else None
            last_id = f"{prefix}.last" if loop_range >= 2 else None
            finalize_id = f"{prefix}.repeated_finalize"
            first_phases = tuple(
                dict.fromkeys(
                    (
                        *ordered_setup,
                        *phases_for_iteration(0, loop_range),
                    )
                )
            )
            if loop_range >= 3:
                middle_variants = {
                    phases_for_iteration(n_idx, loop_range)
                    for n_idx in range(1, loop_range - 1)
                }
                if len(middle_variants) != 1:
                    raise ValueError(
                        "persistent middle iterations are not structurally homogeneous"
                    )
                middle_phases = next(iter(middle_variants))
                if reference_middle_phases is None:
                    reference_middle_phases = middle_phases
                elif middle_phases != reference_middle_phases:
                    raise ValueError(
                        "persistent work classes disagree on the steady-middle body"
                    )
            else:
                middle_phases = ()
            last_phases = (
                phases_for_iteration(loop_range - 1, loop_range)
                if loop_range >= 2
                else ()
            )
            if (
                not first_phases
                or (middle_id and not middle_phases)
                or (last_id and not last_phases)
            ):
                raise ValueError("persistent boundary specialization is empty")
            regions.append(
                RegionProjection(
                    first_id,
                    "sequence",
                    first_phases,
                    None,
                    tuple(item.region_id for item in n_loops),
                    role="first_iteration",
                    predicate=f"class_{class_index}_iteration_0",
                    evidence_ids=(partition_evidence,),
                )
            )
            if middle_id is not None:
                descriptor_id = f"descriptor.{middle_id}"
                regions.append(
                    RegionProjection(
                        middle_id,
                        "periodic_loop",
                        middle_phases,
                        loop_range - 2,
                        tuple(item.region_id for item in n_loops),
                        periodic_descriptor_id=descriptor_id,
                        role="steady_middle",
                        predicate=f"class_{class_index}_steady_middle",
                        evidence_ids=(fusion, partition_evidence),
                    )
                )
                descriptors.append(
                    PeriodicRegionDescriptor(
                        descriptor_id=descriptor_id,
                        region_id=middle_id,
                        source_loop_ids=tuple(item.id for item in n_loops),
                        class_predicate=f"work_class_{class_index}_extent_{loop_range}",
                        source_iteration_predicate="strict_inner_iterations",
                        phase_ids=middle_phases,
                        actor_roles=actor_roles,
                        fusion_evidence_ids=(fusion,),
                        boundary_evidence_ids=(partition_evidence,),
                        iteration_semantics=loop_range - 2,
                        occurrence_multiplicity=class_multiplicity,
                        partition_evidence_ids=(partition_evidence,),
                        tilesight_loop_name=f"persistent_class_{class_index}_steady_middle",
                    )
                )
            if last_id is not None:
                regions.append(
                    RegionProjection(
                        last_id,
                        "sequence",
                        last_phases,
                        None,
                        tuple(item.region_id for item in n_loops),
                        role="last_iteration",
                        predicate=f"class_{class_index}_last_iteration",
                        evidence_ids=(partition_evidence,),
                    )
                )
            regions.append(
                RegionProjection(
                    finalize_id,
                    "sequence",
                    ordered_finalize,
                    None,
                    tuple(item.region_id for item in persistent),
                    role="repeated_finalize",
                    predicate=f"class_{class_index}_after_inner_loop",
                    evidence_ids=(partition_evidence,),
                )
            )
            classes.append(
                PersistentWorkUnitClassDescriptor(
                    class_id=f"{prefix}.loop_range_{loop_range}",
                    class_index=class_index,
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
                    evidence_ids=(fusion, partition_evidence),
                )
            )
        return (
            tuple(regions),
            tuple(descriptors),
            tuple(classes),
            (partition_projection,),
        )


__all__ = ["SemanticStructuralDeriver"]
