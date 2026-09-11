"""Canonical contracts schema validation definitions."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.core import FactSource
from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors
from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
from tilesight_for_tilelang.contracts.schema.common import PostconditionReport
from tilesight_for_tilelang.contracts.schema.common import VNEXT_SCHEMA_VERSION
from tilesight_for_tilelang.contracts.schema.common import _duplicate_ids
from tilesight_for_tilelang.contracts.schema.common import _error
from tilesight_for_tilelang.contracts.schema.common import _invalid_identity_paths
from tilesight_for_tilelang.contracts.schema.graph import AccessCanonicalizationEvidence
from tilesight_for_tilelang.contracts.schema.graph import ActorIntentEvidence
from tilesight_for_tilelang.contracts.schema.graph import CompletionDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import ContractionDomainEvidence
from tilesight_for_tilelang.contracts.schema.graph import DependencyDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import DerivedEvidencePayload
from tilesight_for_tilelang.contracts.schema.graph import LogicalMultiplicityEvidence
from tilesight_for_tilelang.contracts.schema.graph import MmaLoweringPolicyEvidence
from tilesight_for_tilelang.contracts.schema.graph import ResolvedScheduleGraph
from tilesight_for_tilelang.contracts.schema.graph import StateDerivationEvidence
from tilesight_for_tilelang.contracts.schema.physical import PhysicalCheckpoint
from tilesight_for_tilelang.contracts.schema.physical import PhysicalControlGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalExecutionOverlay
from tilesight_for_tilelang.contracts.schema.physical import PhysicalInstructionGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalOccurrenceCoverage
from tilesight_for_tilelang.contracts.schema.physical import PhysicalThreadGroup
from tilesight_for_tilelang.contracts.schema.physical import PhysicalTransportDirection
from tilesight_for_tilelang.contracts.schema.physical import PhysicalUnknownGroup
from tilesight_for_tilelang.contracts.schema.semantic import ControlFact
from tilesight_for_tilelang.contracts.schema.semantic import ExplicitDependencyFact
from tilesight_for_tilelang.contracts.schema.semantic import KernelPlan
from tilesight_for_tilelang.contracts.schema.semantic import PrimitiveCallOccurrence
from tilesight_for_tilelang.contracts.schema.semantic import SemanticAnnotationFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticAxisFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticBufferFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticLaunchFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticLoopFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticOperationFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticRegionFact
from tilesight_for_tilelang.contracts.schema.semantic import SemanticStateCarryFact
from typing import Any
import re


def _derived_payload_fact_ids(payload: DerivedEvidencePayload) -> frozenset[str]:
    """Return only semantic facts explicitly named by a typed payload."""

    result: set[str] = set()
    if type(payload) is LogicalMultiplicityEvidence:
        result.update((*payload.operation_ids, *payload.axis_ids))
    elif type(payload) is AccessCanonicalizationEvidence:
        result.update(
            (
                payload.access_id,
                payload.canonical_buffer_id,
                *payload.canonical_index_expr_ids,
            )
        )
    elif type(payload) is ContractionDomainEvidence:
        result.update(
            (
                payload.operation_id,
                *payload.operand_access_ids,
                *payload.result_access_ids,
                *payload.batch_axis_ids,
                *payload.free_axis_ids,
                *payload.reduction_axis_ids,
            )
        )
    elif type(payload) is ActorIntentEvidence:
        result.update((payload.region_id, payload.control_id, payload.mode_expr_id))
    elif type(payload) is MmaLoweringPolicyEvidence:
        result.update((payload.operation_id, *payload.thread_axis_ids))
    elif type(payload) is DependencyDerivationEvidence:
        result.update((*payload.source_fact_ids, *payload.target_fact_ids))
    elif type(payload) is CompletionDerivationEvidence:
        result.update(payload.target_fact_ids)
    elif type(payload) is StateDerivationEvidence:
        result.update((*payload.state_access_ids, *payload.semantic_loop_ids))
    return frozenset(result)


def validate_kernel_plan_purity(tree: KernelPlan) -> PostconditionReport:
    """Require observed semantic facts to retain source evidence only."""

    diagnostics: list[Diagnostic] = []
    if invalid_paths := _invalid_identity_paths(tree, "semantic"):
        diagnostics.append(
            _error(
                "VNEXT_INVALID_IDENTITY",
                "contract identities must be non-empty and whitespace-normalized",
                field_paths=invalid_paths,
            )
        )
    if tree.schema_version != VNEXT_SCHEMA_VERSION:
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_SCHEMA_MISMATCH",
                "semantic tree schema version is not the frozen vNext schema",
                actual=tree.schema_version,
                expected=VNEXT_SCHEMA_VERSION,
            )
        )
    ids = tuple(fact.id for fact in tree.all_facts())
    if duplicates := _duplicate_ids(ids):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_FACT_ID",
                "semantic fact ids are not unique",
                ids=duplicates,
            )
        )
    stable_ids = tuple(fact.stable_id for fact in tree.all_facts())
    if duplicates := _duplicate_ids(stable_ids):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_STABLE_ID",
                "semantic stable ids are not unique",
                ids=duplicates,
            )
        )
    for fact in tree.all_facts():
        if fact.source.kind != "semantic_tir":
            diagnostics.append(
                _error(
                    "VNEXT_DERIVED_FACT_IN_SEMANTIC_TREE",
                    "semantic tree contains non-observed evidence",
                    fact_id=fact.id,
                    source_kind=fact.source.kind,
                )
            )
        if not fact.occurrence_ids or not fact.source.source_ref:
            diagnostics.append(
                _error(
                    "VNEXT_UNSOURCED_SEMANTIC_FACT",
                    "semantic TIR fact has no census occurrence",
                    fact_id=fact.id,
                )
            )
        if duplicates := _duplicate_ids(fact.occurrence_ids):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_FACT_OCCURRENCE",
                    "semantic fact occurrence ids must be unique",
                    fact_id=fact.id,
                    occurrence_ids=duplicates,
                )
            )
    if tree.launch is None:
        diagnostics.append(
            _error("VNEXT_MISSING_LAUNCH_FACT", "semantic tree requires launch intent")
        )
    if duplicates := _duplicate_ids(tree.census_occurrence_ids):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_CENSUS_OCCURRENCE",
                "census occurrence ids are not unique",
                occurrence_ids=duplicates,
            )
        )
    dispositions = tuple(item.occurrence_id for item in tree.dispositions)
    if duplicates := _duplicate_ids(dispositions):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_OCCURRENCE_DISPOSITION",
                "a census occurrence has more than one disposition",
                occurrence_ids=duplicates,
            )
        )
    for disposition in tree.dispositions:
        if duplicates := _duplicate_ids(disposition.fact_ids):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_DISPOSITION_FACT",
                    "one disposition cannot repeat a fact id",
                    occurrence_id=disposition.occurrence_id,
                    fact_ids=duplicates,
                )
            )
    census_ids = set(tree.census_occurrence_ids)
    disposition_ids = set(dispositions)
    if missing := tuple(sorted(census_ids - disposition_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNCLASSIFIED_CENSUS_OCCURRENCE",
                "census occurrences have no disposition",
                occurrence_ids=missing,
            )
        )
    if extra := tuple(sorted(disposition_ids - census_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_DISPOSITION_OCCURRENCE",
                "dispositions reference occurrences outside the census",
                occurrence_ids=extra,
            )
        )
    fact_ids = {fact.id for fact in tree.all_facts()}
    disposition_fact_ids = {
        fact_id for disposition in tree.dispositions for fact_id in disposition.fact_ids
    }
    if unknown := tuple(sorted(disposition_fact_ids - fact_ids)):
        diagnostics.append(
            _error(
                "VNEXT_DISPOSITION_UNKNOWN_FACT",
                "occurrence disposition references unknown facts",
                fact_ids=unknown,
            )
        )
    if unaccounted := tuple(sorted(fact_ids - disposition_fact_ids)):
        diagnostics.append(
            _error(
                "VNEXT_FACT_WITHOUT_DISPOSITION",
                "semantic facts are not owned by any occurrence disposition",
                fact_ids=unaccounted,
            )
        )
    for fact in tree.all_facts():
        if unknown := tuple(sorted(set(fact.occurrence_ids) - census_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_FACT_UNKNOWN_OCCURRENCE",
                    "semantic fact references occurrences outside the census",
                    fact_id=fact.id,
                    occurrence_ids=unknown,
                )
            )
        owner_occurrences = {
            disposition.occurrence_id
            for disposition in tree.dispositions
            if fact.id in disposition.fact_ids
        }
        if owner_occurrences != set(fact.occurrence_ids):
            diagnostics.append(
                _error(
                    "VNEXT_FACT_DISPOSITION_MISMATCH",
                    "fact occurrence_ids and disposition ownership disagree",
                    fact_id=fact.id,
                    fact_occurrence_ids=tuple(sorted(fact.occurrence_ids)),
                    disposition_occurrence_ids=tuple(sorted(owner_occurrences)),
                )
            )
    facts_by_id = {fact.id: fact for fact in tree.all_facts()}
    calls_by_id = {item.id: item for item in tree.calls}
    for disposition in tree.dispositions:
        owned = tuple(
            facts_by_id[fact_id]
            for fact_id in disposition.fact_ids
            if fact_id in facts_by_id
        )
        expected_type: type[Any] | tuple[type[Any], ...] | None = None
        if disposition.state == "decoded_operation":
            expected_type = (SemanticOperationFact, PrimitiveCallOccurrence)
        elif disposition.state == "decoded_control":
            expected_type = ControlFact
        elif disposition.state == "decoded_region_metadata":
            expected_type = (
                SemanticRegionFact,
                SemanticBufferFact,
                SemanticLaunchFact,
                SemanticAxisFact,
                SemanticAnnotationFact,
                SemanticLoopFact,
                SemanticStateCarryFact,
                ExplicitDependencyFact,
            )
        elif disposition.state == "opaque_executable":
            if not any(
                (isinstance(fact, SemanticOperationFact) and fact.kind == "opaque")
                or (
                    isinstance(fact, PrimitiveCallOccurrence)
                    and fact.resolution == "opaque"
                )
                or (isinstance(fact, ControlFact) and fact.kind == "unknown_control")
                or (isinstance(fact, SemanticRegionFact) and fact.kind == "unknown")
                for fact in owned
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_OPAQUE_DISPOSITION_WITHOUT_OPAQUE_FACT",
                        "opaque executable disposition must retain an opaque fact",
                        occurrence_id=disposition.occurrence_id,
                    )
                )
        elif disposition.state == "explicitly_non_executable" and owned:
            diagnostics.append(
                _error(
                    "VNEXT_NON_EXECUTABLE_WITH_FACTS",
                    "explicitly non-executable occurrence cannot own semantic facts",
                    occurrence_id=disposition.occurrence_id,
                )
            )
        if expected_type is not None and not any(
            isinstance(fact, expected_type) for fact in owned
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DISPOSITION_STATE_MISMATCH",
                    "occurrence disposition does not own the required fact type",
                    occurrence_id=disposition.occurrence_id,
                    state=disposition.state,
                )
            )
        if disposition.state == "decoded_operation" and any(
            isinstance(fact, SemanticOperationFact) and fact.kind == "opaque"
            for fact in owned
        ):
            diagnostics.append(
                _error(
                    "VNEXT_OPAQUE_OPERATION_DISPOSITION_MISMATCH",
                    "opaque operation must use opaque_executable disposition",
                    occurrence_id=disposition.occurrence_id,
                )
            )
    if tree.coverage_state == "complete" and (
        any(item.state == "opaque_executable" for item in tree.dispositions)
        or any(item.kind == "opaque" for item in tree.operations)
        or any(item.expression_class == "unknown" for item in tree.expressions)
        or any(item.kind == "unknown_control" for item in tree.controls)
        or any(item.kind == "unknown" for item in tree.regions)
        or any(item.kind == "unknown" for item in tree.axes)
        or any(
            item.role == "unknown" or item.scope == "unknown" for item in tree.buffers
        )
        or any(item.access_kind == "unknown" for item in tree.accesses)
        or any(item.requested_transport == "unknown" for item in tree.accesses)
        or any(item.mapping == "unknown" for item in tree.domains)
        or any(item.layout_kind == "unknown" for item in tree.layouts)
        or any(item.loop_kind == "unknown" for item in tree.loops)
        or any(item.side_effect_status == "unknown" for item in tree.operations)
        or any(item.resolution == "opaque" for item in tree.calls)
    ):
        diagnostics.append(
            _error(
                "VNEXT_FALSE_COMPLETE_SEMANTIC_COVERAGE",
                "semantic coverage cannot be complete while executable facts are opaque",
            )
        )
    diagnostics.extend(_validate_semantic_references(tree))
    for operation in tree.operations:
        if operation.call_occurrence_id is None:
            continue
        call = calls_by_id.get(operation.call_occurrence_id)
        if call is None or operation.primitive_payload is None:
            continue
        payload = operation.primitive_payload
        payload_expr_ids = tuple(
            expression_id
            for argument in payload.arguments
            for expression_id in argument.value_expr_ids
        )
        payload_fact_ids = tuple(
            fact_id
            for argument in payload.arguments
            for fact_id in argument.semantic_fact_ids
        )
        mismatches: list[str] = []
        if operation.call_identity != call.operator_identity:
            mismatches.append("operation.call_identity")
        if payload.call_identity != call.operator_identity:
            mismatches.append("payload.call_identity")
        if payload_expr_ids != call.argument_expr_ids:
            mismatches.append("argument_expr_ids")
        if payload_fact_ids != call.argument_fact_ids:
            mismatches.append("argument_fact_ids")
        if payload.result_expr_ids != call.result_expr_ids:
            mismatches.append("result_expr_ids")
        if call.callee_identity != call.operator_identity:
            callee_arguments = tuple(
                argument.literal
                for argument in payload.arguments
                if argument.role == "callee_symbol"
            )
            if callee_arguments != (call.callee_identity,):
                mismatches.append("callee_identity")
        if mismatches:
            diagnostics.append(
                _error(
                    "VNEXT_CALL_PAYLOAD_CONSERVATION_MISMATCH",
                    "operation payload and authoritative call occurrence disagree",
                    operation_id=operation.id,
                    call_occurrence_id=call.id,
                    mismatches=tuple(mismatches),
                )
            )
    for control in tree.controls:
        if control.kind == "conditional_branch" and (
            control.condition_expr_id is None or control.true_region_id is None
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INCOMPLETE_CONDITIONAL_BRANCH",
                    "conditional branch requires condition and true region references",
                    control_id=control.id,
                )
            )
    return PostconditionReport(
        not diagnostics,
        tuple(diagnostics),
        tree.coverage_state if not diagnostics else "failed",
    )


def _validate_semantic_references(tree: KernelPlan) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    facts = {fact.id for fact in tree.all_facts()}
    axes = {fact.id for fact in tree.axes}
    buffers = {fact.id for fact in tree.buffers}
    expressions = {fact.id for fact in tree.expressions}
    calls = {fact.id for fact in tree.calls}
    accesses = {fact.id for fact in tree.accesses}
    domains = {fact.id for fact in tree.domains}
    controls = {fact.id for fact in tree.controls}
    regions = {fact.id for fact in tree.regions}
    loops = {fact.id for fact in tree.loops}
    carries = {fact.id for fact in tree.carries}
    access_by_id = {fact.id: fact for fact in tree.accesses}
    expression_by_id = {fact.id: fact for fact in tree.expressions}
    region_by_id = {fact.id: fact for fact in tree.regions}

    def check(owner: str, label: str, values: tuple[str, ...], known: set[str]) -> None:
        if unknown := tuple(sorted(set(values) - known)):
            diagnostics.append(
                _error(
                    "VNEXT_DANGLING_SEMANTIC_REFERENCE",
                    f"{label} references unknown semantic facts",
                    owner_id=owner,
                    reference_kind=label,
                    fact_ids=unknown,
                )
            )

    for axis in tree.axes:
        check(
            axis.id,
            "parent_axis",
            (() if axis.parent_axis_id is None else (axis.parent_axis_id,)),
            axes,
        )
    for expression in tree.expressions:
        check(expression.id, "expression_operand", expression.operand_ids, expressions)
        if expression.definition_id is not None:
            definitions = {item.id: item for item in tree.variable_definitions}
            check(
                expression.id,
                "variable_definition",
                (expression.definition_id,),
                set(definitions),
            )
            definition = definitions.get(expression.definition_id)
            if definition is not None and (
                expression.expression_class != "reference"
                or expression.operand_ids != (definition.value_expr_id,)
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_VARIABLE_REFERENCE_MISMATCH",
                        "definition reference and operand link disagree",
                        expression_id=expression.id,
                    )
                )
        check(
            expression.id,
            "expression_access_leaf",
            (() if expression.access_leaf_id is None else (expression.access_leaf_id,)),
            accesses,
        )
        if expression.access_leaf_id in access_by_id and access_by_id[
            expression.access_leaf_id
        ].access_kind not in {"read", "read_write", "atomic"}:
            diagnostics.append(
                _error(
                    "VNEXT_EXPRESSION_ACCESS_LEAF_NOT_READABLE",
                    "expression load leaf must reference a readable access",
                    expression_id=expression.id,
                    access_id=expression.access_leaf_id,
                )
            )
        if expression.expression_class == "load" and expression.access_leaf_id is None:
            diagnostics.append(
                _error(
                    "VNEXT_BUFFER_LOAD_WITHOUT_ACCESS_LEAF",
                    "buffer-load expression requires a typed readable access leaf",
                    expression_id=expression.id,
                )
            )
    for definition in tree.variable_definitions:
        check(
            definition.id, "definition_value", (definition.value_expr_id,), expressions
        )
        check(
            definition.id,
            "definition_operation",
            (definition.owner_operation_id,),
            {op.id for op in tree.operations},
        )
        check(definition.id, "definition_region", (definition.region_id,), regions)
        if definition.domain_id is not None:
            check(definition.id, "definition_domain", (definition.domain_id,), domains)
        owner = next(
            (op for op in tree.operations if op.id == definition.owner_operation_id),
            None,
        )
        if owner is not None and (
            definition.value_expr_id not in owner.value_root_ids
            or definition.region_id != owner.region_id
            or definition.domain_id != owner.domain_id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DEFINITION_OWNER_MISMATCH",
                    "definition value and execution domain must belong to its owner operation",
                    definition_id=definition.id,
                )
            )
    for call in tree.calls:
        check(call.id, "call_argument_expr", call.argument_expr_ids, expressions)
        check(
            call.id,
            "call_argument_fact",
            call.argument_fact_ids,
            facts - {call.id},
        )
        check(call.id, "call_result_expr", call.result_expr_ids, expressions)
    for access in tree.accesses:
        check(access.id, "buffer", (access.buffer_id,), buffers)
        check(access.id, "access_index", access.index_root_ids, expressions)
        check(access.id, "access_enclosing_axis", access.enclosing_axis_ids, axes)
        check(
            access.id,
            "access_value",
            (() if access.value_root_id is None else (access.value_root_id,)),
            expressions,
        )
        check(
            access.id,
            "access_predicate",
            (() if access.predicate_expr_id is None else (access.predicate_expr_id,)),
            expressions,
        )
        invalid_indices = tuple(
            expression_id
            for expression_id in access.index_root_ids
            if expression_id in expression_by_id
            and expression_by_id[expression_id].root_kind != "address"
        )
        if invalid_indices:
            diagnostics.append(
                _error(
                    "VNEXT_ACCESS_INDEX_NOT_ADDRESS_ROOT",
                    "buffer access indices must reference address-root expressions",
                    access_id=access.id,
                    expression_ids=invalid_indices,
                )
            )
        if (
            access.value_root_id in expression_by_id
            and expression_by_id[access.value_root_id].root_kind != "value"
        ):
            diagnostics.append(
                _error(
                    "VNEXT_ACCESS_VALUE_NOT_VALUE_ROOT",
                    "buffer access value must reference a value-root expression",
                    access_id=access.id,
                )
            )
        if (
            access.predicate_expr_id in expression_by_id
            and expression_by_id[access.predicate_expr_id].root_kind != "predicate"
        ):
            diagnostics.append(
                _error(
                    "VNEXT_ACCESS_PREDICATE_NOT_PREDICATE_ROOT",
                    "buffer access predicate must reference a predicate-root expression",
                    access_id=access.id,
                )
            )
    expression_edges = {
        expression.id: (
            *expression.operand_ids,
            *(
                access_by_id[expression.access_leaf_id].index_root_ids
                if expression.access_leaf_id in access_by_id
                else ()
            ),
        )
        for expression in tree.expressions
    }
    visiting: set[str] = set()
    visited: set[str] = set()

    def expression_has_cycle(expression_id: str) -> bool:
        if expression_id in visiting:
            return True
        if expression_id in visited:
            return False
        visiting.add(expression_id)
        cyclic = any(
            child in expression_edges and expression_has_cycle(child)
            for child in expression_edges.get(expression_id, ())
        )
        visiting.remove(expression_id)
        visited.add(expression_id)
        return cyclic

    cyclic_expression_ids = tuple(
        expression_id
        for expression_id in expression_edges
        if expression_has_cycle(expression_id)
    )
    if cyclic_expression_ids:
        diagnostics.append(
            _error(
                "VNEXT_EXPRESSION_GRAPH_CYCLE",
                "semantic value/address expression graph must be acyclic",
                expression_ids=cyclic_expression_ids,
            )
        )
    for domain in tree.domains:
        check(domain.id, "domain_axis", domain.axis_ids, axes)
        check(domain.id, "domain_mapping_expr", domain.mapping_expr_ids, expressions)
        check(domain.id, "domain_fact_ref", domain.fact_refs, expressions | accesses)
    for layout in tree.layouts:
        check(layout.id, "layout_domain", (layout.logical_domain_id,), domains)
        check(layout.id, "layout_mapping_expr", layout.mapping_expr_ids, expressions)
        check(layout.id, "layout_fact_ref", layout.fact_refs, expressions | accesses)
    for annotation in tree.annotations:
        check(
            annotation.id,
            "annotation_target",
            annotation.target_fact_ids,
            facts - {annotation.id},
        )
        check(
            annotation.id,
            "annotation_value",
            annotation.value_expr_ids,
            expressions,
        )
    for operation in tree.operations:
        check(operation.id, "operation_region", (operation.region_id,), regions)
        check(
            operation.id,
            "operation_domain",
            (() if operation.domain_id is None else (operation.domain_id,)),
            domains,
        )
        check(operation.id, "operation_value", operation.value_root_ids, expressions)
        check(operation.id, "operation_access", operation.access_ids, accesses)
        check(operation.id, "operation_control", operation.control_ids, controls)
        check(
            operation.id,
            "operation_call_occurrence",
            (
                ()
                if operation.call_occurrence_id is None
                else (operation.call_occurrence_id,)
            ),
            calls,
        )
        payload = operation.primitive_payload
        if payload is not None:
            if not payload.schema_id or not payload.call_identity:
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_PRIMITIVE_PAYLOAD",
                        "typed primitive payload requires schema and call identity",
                        operation_id=operation.id,
                    )
                )
            for argument in payload.arguments:
                check(
                    operation.id,
                    f"primitive_argument_value:{argument.name}",
                    argument.value_expr_ids,
                    expressions,
                )
                check(
                    operation.id,
                    f"primitive_argument_fact:{argument.name}",
                    argument.semantic_fact_ids,
                    facts,
                )
            check(
                operation.id,
                "primitive_result_expr",
                payload.result_expr_ids,
                expressions,
            )
    for control in tree.controls:
        check(control.id, "control_region", (control.region_id,), regions)
        check(control.id, "control_token", control.token_expr_ids, expressions)
        check(
            control.id,
            "control_domain",
            (
                ()
                if control.participant_domain_id is None
                else (control.participant_domain_id,)
            ),
            domains,
        )
        check(control.id, "paired_control", control.paired_control_ids, controls)
        check(
            control.id,
            "control_condition",
            (() if control.condition_expr_id is None else (control.condition_expr_id,)),
            expressions,
        )
        check(
            control.id,
            "branch_region",
            tuple(
                item
                for item in (control.true_region_id, control.false_region_id)
                if item is not None
            ),
            regions,
        )
        check(
            control.id,
            "control_loop_region",
            (() if control.loop_region_id is None else (control.loop_region_id,)),
            regions,
        )
        check(
            control.id,
            "work_assignment_expr",
            (
                ()
                if control.work_assignment_expr_id is None
                else (control.work_assignment_expr_id,)
            ),
            expressions,
        )
        if (
            control.condition_expr_id in expression_by_id
            and expression_by_id[control.condition_expr_id].root_kind != "predicate"
        ):
            diagnostics.append(
                _error(
                    "VNEXT_CONTROL_CONDITION_NOT_PREDICATE",
                    "control condition must reference a predicate expression",
                    control_id=control.id,
                )
            )
        if control.kind == "conditional_branch" and control.region_id in region_by_id:
            if region_by_id[control.region_id].kind != "branch":
                diagnostics.append(
                    _error(
                        "VNEXT_CONDITIONAL_OWNER_NOT_BRANCH",
                        "conditional control must be owned by a branch region",
                        control_id=control.id,
                        region_id=control.region_id,
                    )
                )
            branch_children = set(region_by_id[control.region_id].child_ids)
            required_children = {
                item
                for item in (control.true_region_id, control.false_region_id)
                if item is not None
            }
            if not required_children <= branch_children:
                diagnostics.append(
                    _error(
                        "VNEXT_BRANCH_REGION_STRUCTURE_MISMATCH",
                        "conditional branch targets must be children of its owning region",
                        control_id=control.id,
                    )
                )
            if (
                control.true_region_id is not None
                and control.true_region_id == control.false_region_id
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_BRANCH_TARGETS_NOT_DISTINCT",
                        "conditional true and false regions must be distinct",
                        control_id=control.id,
                    )
                )
        if control.kind == "persistent_break" and (
            control.condition_expr_id is None or control.loop_region_id is None
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INCOMPLETE_PERSISTENT_BREAK",
                    "persistent break requires condition and target loop region",
                    control_id=control.id,
                )
            )
        elif control.kind == "persistent_break" and control.loop_region_id not in {
            loop.region_id for loop in tree.loops
        }:
            diagnostics.append(
                _error(
                    "VNEXT_BREAK_TARGET_NOT_LOOP",
                    "persistent break target must own a semantic loop fact",
                    control_id=control.id,
                    region_id=control.loop_region_id,
                )
            )
    for region in tree.regions:
        check(
            region.id,
            "region_parent",
            (() if region.parent_id is None else (region.parent_id,)),
            regions,
        )
        check(region.id, "region_child", region.child_ids, regions)
        check(
            region.id,
            "region_loop_axis",
            (() if region.loop_axis_id is None else (region.loop_axis_id,)),
            axes,
        )
        check(
            region.id,
            "region_predicate",
            (() if region.predicate_expr_id is None else (region.predicate_expr_id,)),
            expressions,
        )
        check(
            region.id,
            "region_operation",
            (() if region.operation_id is None else (region.operation_id,)),
            {item.id for item in tree.operations},
        )
        check(
            region.id,
            "region_control",
            (() if region.control_id is None else (region.control_id,)),
            controls,
        )
    loop_region_counts = Counter(loop.region_id for loop in tree.loops)
    invalid_loop_region_owners = tuple(
        sorted(
            region.id
            for region in tree.regions
            if (
                loop_region_counts[region.id] > 1
                or (
                    tree.coverage_state == "complete"
                    and region.kind in {"loop", "pipelined_loop", "persistent_loop"}
                    and loop_region_counts[region.id] != 1
                )
            )
        )
    )
    if invalid_loop_region_owners:
        diagnostics.append(
            _error(
                "VNEXT_LOOP_REGION_OWNERSHIP",
                "each complete semantic loop region must own exactly one loop fact",
                region_ids=invalid_loop_region_owners,
                owner_counts=tuple(
                    (item, loop_region_counts[item])
                    for item in invalid_loop_region_owners
                ),
            )
        )
    for loop in tree.loops:
        check(loop.id, "loop_region", (loop.region_id,), regions)
        check(
            loop.id,
            "loop_axis",
            (() if loop.axis_id is None else (loop.axis_id,)),
            axes,
        )
        check(
            loop.id,
            "loop_trip_count_expr",
            (() if loop.trip_count_expr_id is None else (loop.trip_count_expr_id,)),
            expressions,
        )
        check(
            loop.id,
            "loop_work_assignment",
            (
                ()
                if loop.work_assignment_expr_id is None
                else (loop.work_assignment_expr_id,)
            ),
            expressions,
        )
        check(loop.id, "loop_exit_control", loop.exit_control_ids, controls)
        check(loop.id, "loop_carry", loop.carry_ids, carries)
        owner_region = region_by_id.get(loop.region_id)
        if owner_region is not None and owner_region.kind not in {
            "loop",
            "pipelined_loop",
            "persistent_loop",
        }:
            diagnostics.append(
                _error(
                    "VNEXT_LOOP_OWNED_BY_NON_LOOP_REGION",
                    "semantic loop must be owned by a typed loop region",
                    loop_id=loop.id,
                    region_id=loop.region_id,
                    region_kind=owner_region.kind,
                )
            )
        expected_region_kind = {
            "finite": "loop",
            "pipelined": "pipelined_loop",
            "persistent": "persistent_loop",
        }.get(loop.loop_kind)
        if (
            owner_region is not None
            and expected_region_kind is not None
            and owner_region.kind != expected_region_kind
        ):
            diagnostics.append(
                _error(
                    "VNEXT_LOOP_KIND_REGION_MISMATCH",
                    "semantic loop kind must match its owning typed loop region",
                    loop_id=loop.id,
                    loop_kind=loop.loop_kind,
                    region_id=loop.region_id,
                    expected_region_kind=expected_region_kind,
                    actual_region_kind=owner_region.kind,
                )
            )
        if loop.loop_kind not in {"pipelined", "persistent"} and (
            loop.pipeline_stages is not None
        ):
            diagnostics.append(
                _error(
                    "VNEXT_NONPIPELINED_LOOP_STAGES",
                    "only pipelined or persistent loops may declare pipeline stages",
                    loop_id=loop.id,
                    loop_kind=loop.loop_kind,
                    pipeline_stages=loop.pipeline_stages,
                )
            )
        if (
            owner_region is not None
            and loop.axis_id is not None
            and owner_region.loop_axis_id != loop.axis_id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_LOOP_AXIS_REGION_MISMATCH",
                    "semantic loop axis must match its owning loop region",
                    loop_id=loop.id,
                    region_id=loop.region_id,
                )
            )
        trip_expression = expression_by_id.get(loop.trip_count_expr_id or "")
        if trip_expression is not None and not (
            trip_expression.root_kind == "value"
            and trip_expression.dtype.lower().startswith(("int", "uint"))
            and (
                trip_expression.expression_class != "literal"
                or type(trip_expression.literal) is int
            )
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_LOOP_TRIP_COUNT_EXPRESSION",
                    "dynamic loop trip count must be an integer value expression",
                    loop_id=loop.id,
                    expression_id=trip_expression.id,
                )
            )
        if (
            trip_expression is not None
            and trip_expression.expression_class == "literal"
            and type(trip_expression.literal) is int
        ):
            diagnostics.append(
                _error(
                    "VNEXT_NONCANONICAL_LITERAL_LOOP_TRIP_COUNT",
                    "statically known integer loop counts must use trip_count, not trip_count_expr_id",
                    loop_id=loop.id,
                    expression_id=trip_expression.id,
                    literal=trip_expression.literal,
                )
            )
        if loop.persistent and not loop.exit_control_ids:
            diagnostics.append(
                _error(
                    "VNEXT_INCOMPLETE_PERSISTENT_LOOP",
                    "persistent loop requires an explicit exit control",
                    loop_id=loop.id,
                )
            )
        if loop.persistent:
            controls_by_id = {item.id: item for item in tree.controls}
            invalid_exit = tuple(
                control_id
                for control_id in loop.exit_control_ids
                if control_id not in controls_by_id
                or controls_by_id[control_id].kind != "persistent_break"
                or controls_by_id[control_id].loop_region_id != loop.region_id
            )
            if invalid_exit:
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_PERSISTENT_EXIT",
                        "persistent loop exits must be breaks targeting that loop",
                        loop_id=loop.id,
                        control_ids=invalid_exit,
                    )
                )
    for carry in tree.carries:
        check(carry.id, "carry_loop", (carry.loop_id,), loops)
        check(carry.id, "carry_access", carry.state_access_ids, accesses)
        check(carry.id, "carry_buffer", (carry.state_buffer_id,), buffers)
        check(
            carry.id,
            "carry_source_write",
            carry.source_write_access_ids,
            accesses,
        )
        check(
            carry.id,
            "carry_target_read",
            carry.target_read_access_ids,
            accesses,
        )
        check(
            carry.id,
            "carry_control",
            tuple(
                item
                for item in (carry.source_control_id, carry.target_control_id)
                if item is not None
            ),
            controls,
        )
        if carry.iteration_distance <= 0:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_CARRY_DISTANCE",
                    "semantic carry iteration distance must be positive",
                    carry_id=carry.id,
                )
            )
        buffer_by_id = {item.id: item for item in tree.buffers}
        carry_accesses = tuple(
            access_by_id[item]
            for item in carry.state_access_ids
            if item in access_by_id
        )
        if (
            carry.state_buffer_id not in buffer_by_id
            or buffer_by_id[carry.state_buffer_id].scope
            not in {"scalar_state", "fragment"}
            or any(item.buffer_id != carry.state_buffer_id for item in carry_accesses)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_CARRY_STATE_BUFFER",
                    "semantic carry endpoints must reference one local state buffer",
                    carry_id=carry.id,
                )
            )
        invalid_source = tuple(
            item
            for item in carry.source_write_access_ids
            if item in access_by_id
            and access_by_id[item].access_kind not in {"write", "read_write", "atomic"}
        )
        invalid_target = tuple(
            item
            for item in carry.target_read_access_ids
            if item in access_by_id
            and access_by_id[item].access_kind not in {"read", "read_write", "atomic"}
        )
        if invalid_source or invalid_target:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_CARRY_ENDPOINT_MODE",
                    "semantic carry requires source writes and target reads",
                    carry_id=carry.id,
                    invalid_source_access_ids=invalid_source,
                    invalid_target_access_ids=invalid_target,
                )
            )
        loop_by_id = {item.id: item for item in tree.loops}
        operation_region_by_access = {
            access_id: operation.region_id
            for operation in tree.operations
            for access_id in operation.access_ids
        }

        def region_is_within(region_id: str, ancestor_id: str) -> bool:
            current: str | None = region_id
            while current is not None:
                if current == ancestor_id:
                    return True
                current = region_by_id[current].parent_id
            return False

        semantic_loop = loop_by_id.get(carry.loop_id)
        if semantic_loop is not None and any(
            access_id not in operation_region_by_access
            or not region_is_within(
                operation_region_by_access[access_id], semantic_loop.region_id
            )
            for access_id in carry.state_access_ids
        ):
            diagnostics.append(
                _error(
                    "VNEXT_CARRY_ENDPOINT_OUTSIDE_LOOP",
                    "semantic carry endpoints must be owned inside the referenced loop",
                    carry_id=carry.id,
                )
            )
    for dependency in tree.explicit_dependencies:
        check(
            dependency.id,
            "dependency_endpoint",
            (dependency.source_fact_id, dependency.target_fact_id),
            facts,
        )
        check(
            dependency.id,
            "dependency_token",
            dependency.token_expr_ids,
            expressions,
        )
    return diagnostics


def validate_no_topology_duplication(
    tree: KernelPlan,
    resolved: ResolvedScheduleGraph | None,
) -> PostconditionReport:
    """Validate one rooted semantic tree and ID-only resolved references."""

    diagnostics: list[Diagnostic] = []
    regions = {item.id: item for item in tree.regions}
    if tree.root_region_id not in regions:
        diagnostics.append(
            _error("VNEXT_UNKNOWN_ROOT_REGION", "semantic root region is missing")
        )
    else:
        if regions[tree.root_region_id].parent_id is not None:
            diagnostics.append(
                _error(
                    "VNEXT_ROOT_REGION_HAS_PARENT",
                    "semantic root region cannot have a parent",
                    region_id=tree.root_region_id,
                )
            )
        seen: set[str] = set()
        active: set[str] = set()

        def visit(region_id: str) -> None:
            if region_id in active:
                diagnostics.append(
                    _error(
                        "VNEXT_REGION_CYCLE",
                        "semantic region tree contains a cycle",
                        region_id=region_id,
                    )
                )
                return
            if region_id in seen:
                diagnostics.append(
                    _error(
                        "VNEXT_REGION_MULTIPLE_PARENTS",
                        "semantic region is reachable more than once",
                        region_id=region_id,
                    )
                )
                return
            region = regions.get(region_id)
            if region is None:
                diagnostics.append(
                    _error(
                        "VNEXT_UNKNOWN_CHILD_REGION",
                        "semantic region references an unknown child",
                        region_id=region_id,
                    )
                )
                return
            seen.add(region_id)
            active.add(region_id)
            for child_id in region.child_ids:
                child = regions.get(child_id)
                if child is not None and child.parent_id != region_id:
                    diagnostics.append(
                        _error(
                            "VNEXT_REGION_PARENT_MISMATCH",
                            "child parent_id disagrees with parent child_ids",
                            region_id=child_id,
                        )
                    )
                visit(child_id)
            active.remove(region_id)

        visit(tree.root_region_id)
        unreachable = tuple(sorted(set(regions) - seen))
        if unreachable:
            diagnostics.append(
                _error(
                    "VNEXT_UNREACHABLE_REGION",
                    "semantic regions are outside the root tree",
                    region_ids=unreachable,
                )
            )
    if resolved is not None:
        known_regions = set(regions)
        referenced = {
            region_id
            for phase in resolved.phases
            for region_id in phase.semantic_region_ids
        }
        if unknown := tuple(sorted(referenced - known_regions)):
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_UNKNOWN_REGION",
                    "resolved phases reference unknown semantic regions",
                    region_ids=unknown,
                )
            )
        if resolved.semantic_root_region_id != tree.root_region_id:
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_ROOT_MISMATCH",
                    "resolved graph must reference the semantic root",
                )
            )
        execution_regions = {item.id: item for item in resolved.execution_regions}
        if resolved.root_execution_region_id not in execution_regions:
            diagnostics.append(
                _error(
                    "VNEXT_UNKNOWN_RESOLVED_ROOT",
                    "resolved execution root region is missing",
                )
            )
        else:
            if (
                execution_regions[resolved.root_execution_region_id].parent_id
                is not None
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_RESOLVED_ROOT_HAS_PARENT",
                        "resolved execution root cannot have a parent",
                        region_id=resolved.root_execution_region_id,
                    )
                )
            resolved_seen: set[str] = set()
            resolved_active: set[str] = set()

            def visit_resolved(region_id: str) -> None:
                if region_id in resolved_active:
                    diagnostics.append(
                        _error(
                            "VNEXT_RESOLVED_REGION_CYCLE",
                            "resolved execution region tree contains a cycle",
                            region_id=region_id,
                        )
                    )
                    return
                if region_id in resolved_seen:
                    diagnostics.append(
                        _error(
                            "VNEXT_RESOLVED_REGION_MULTIPLE_PARENTS",
                            "resolved execution region is reachable more than once",
                            region_id=region_id,
                        )
                    )
                    return
                region = execution_regions.get(region_id)
                if region is None:
                    diagnostics.append(
                        _error(
                            "VNEXT_UNKNOWN_RESOLVED_CHILD",
                            "resolved region references an unknown child",
                            region_id=region_id,
                        )
                    )
                    return
                resolved_seen.add(region_id)
                resolved_active.add(region_id)
                for child_id in region.child_ids:
                    child = execution_regions.get(child_id)
                    if child is not None and child.parent_id != region_id:
                        diagnostics.append(
                            _error(
                                "VNEXT_RESOLVED_PARENT_MISMATCH",
                                "resolved child parent_id disagrees with parent child_ids",
                                region_id=child_id,
                            )
                        )
                    visit_resolved(child_id)
                resolved_active.remove(region_id)

            visit_resolved(resolved.root_execution_region_id)
            if unreachable := tuple(sorted(set(execution_regions) - resolved_seen)):
                diagnostics.append(
                    _error(
                        "VNEXT_UNREACHABLE_RESOLVED_REGION",
                        "resolved regions are outside the execution root",
                        region_ids=unreachable,
                    )
                )
        phase_ids = {item.id for item in resolved.phases}
        annotation_ids = {item.id for item in resolved.periodic_annotations}
        if duplicates := _duplicate_ids(
            tuple(item.id for item in resolved.execution_regions)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_RESOLVED_REGION_ID",
                    "resolved execution region ids are not unique",
                    region_ids=duplicates,
                )
            )
        if duplicates := _duplicate_ids(
            tuple(item.id for item in resolved.periodic_annotations)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_PERIODIC_ANNOTATION_ID",
                    "periodic annotation ids are not unique",
                    annotation_ids=duplicates,
                )
            )
        region_phase_occurrences: list[str] = []
        for region in resolved.execution_regions:
            if unknown := tuple(
                sorted(set(region.semantic_region_ids) - known_regions)
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_RESOLVED_REGION_UNKNOWN_SEMANTIC_REF",
                        "resolved region references unknown semantic regions",
                        region_id=region.id,
                        semantic_region_ids=unknown,
                    )
                )
            if unknown := tuple(sorted(set(region.phase_ids) - phase_ids)):
                diagnostics.append(
                    _error(
                        "VNEXT_RESOLVED_REGION_UNKNOWN_PHASE",
                        "resolved region references unknown phases",
                        region_id=region.id,
                        phase_ids=unknown,
                    )
                )
            region_phase_occurrences.extend(region.phase_ids)
            if (
                region.periodic_annotation_id is not None
                and region.periodic_annotation_id not in annotation_ids
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_RESOLVED_REGION_UNKNOWN_PERIODIC_ANNOTATION",
                        "resolved region references an unknown periodic annotation",
                        region_id=region.id,
                    )
                )
        missing_region_phases = phase_ids - set(region_phase_occurrences)
        duplicate_region_phases = _duplicate_ids(tuple(region_phase_occurrences))
        if missing_region_phases or duplicate_region_phases:
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_REGION_PHASE_COVERAGE",
                    "each resolved phase must belong to exactly one execution region",
                    missing=tuple(sorted(missing_region_phases)),
                    duplicates=duplicate_region_phases,
                )
            )
        loop_ids = {item.id for item in tree.loops}
        loops_by_id = {item.id: item for item in tree.loops}
        for annotation in resolved.periodic_annotations:
            if annotation.resolved_region_id not in execution_regions:
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_UNKNOWN_RESOLVED_REGION",
                        "periodic annotation references an unknown resolved region",
                        annotation_id=annotation.id,
                    )
                )
            if unknown := tuple(sorted(set(annotation.semantic_loop_ids) - loop_ids)):
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_UNKNOWN_SEMANTIC_LOOP",
                        "periodic annotation references unknown semantic loops",
                        annotation_id=annotation.id,
                        loop_ids=unknown,
                    )
                )
            region = execution_regions.get(annotation.resolved_region_id)
            if region is not None and region.periodic_annotation_id != annotation.id:
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_REGION_BACKREFERENCE_MISMATCH",
                        "periodic annotation and execution region must reference each other",
                        annotation_id=annotation.id,
                        region_id=annotation.resolved_region_id,
                    )
                )
            if (
                region is not None
                and region.kind
                not in {
                    "loop",
                    "periodic_loop",
                    "persistent_loop",
                }
                and not (
                    region.kind == "branch" and len(annotation.semantic_loop_ids) > 1
                )
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_ANNOTATION_ON_NON_LOOP",
                        "periodic annotation must target a resolved loop region",
                        annotation_id=annotation.id,
                        region_id=region.id,
                    )
                )
            semantic_loop_regions = {
                loops_by_id[loop_id].region_id
                for loop_id in annotation.semantic_loop_ids
                if loop_id in loops_by_id
            }
            retained_or_nested = (
                set() if region is None else set(region.semantic_region_ids)
            )
            if region is not None:
                for loop_region_id in semantic_loop_regions:
                    if any(
                        semantic_region_id
                        in semantic_region_ancestors(tree.regions, loop_region_id)
                        for semantic_region_id in region.semantic_region_ids
                    ):
                        retained_or_nested.add(loop_region_id)
            if region is not None and not semantic_loop_regions <= retained_or_nested:
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_SEMANTIC_REGION_MISMATCH",
                        "periodic resolved region must retain its semantic loop regions",
                        annotation_id=annotation.id,
                    )
                )
    operation_owners = Counter(
        region.operation_id
        for region in tree.regions
        if region.operation_id is not None
    )
    control_owners = Counter(
        region.control_id for region in tree.regions if region.control_id is not None
    )
    for operation in tree.operations:
        if operation_owners[operation.id] != 1:
            diagnostics.append(
                _error(
                    "VNEXT_OPERATION_REGION_OWNERSHIP",
                    "semantic operation must have exactly one owning region",
                    operation_id=operation.id,
                    owner_count=operation_owners[operation.id],
                )
            )
        elif (
            operation.region_id not in regions
            or regions[operation.region_id].operation_id != operation.id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_OPERATION_REGION_MISMATCH",
                    "operation region_id disagrees with region ownership",
                    operation_id=operation.id,
                )
            )
    for control in tree.controls:
        if control_owners[control.id] != 1:
            diagnostics.append(
                _error(
                    "VNEXT_CONTROL_REGION_OWNERSHIP",
                    "semantic control must have exactly one owning region",
                    control_id=control.id,
                    owner_count=control_owners[control.id],
                )
            )
        elif (
            control.region_id not in regions
            or regions[control.region_id].control_id != control.id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_CONTROL_REGION_MISMATCH",
                    "control region_id disagrees with region ownership",
                    control_id=control.id,
                )
            )
    return PostconditionReport(
        not diagnostics,
        tuple(diagnostics),
        (
            resolved.coverage_state
            if resolved is not None and not diagnostics
            else tree.coverage_state
            if not diagnostics
            else "failed"
        ),
    )


def validate_domain_layout_physical_separation(
    tree: KernelPlan,
    overlay: PhysicalExecutionOverlay | None,
) -> PostconditionReport:
    """Protect logical-domain -> layout -> physical-lane directionality."""

    diagnostics: list[Diagnostic] = []
    expressions = {item.id for item in tree.expressions}
    accesses = {item.id for item in tree.accesses}
    domains = {item.id for item in tree.domains}
    layouts = {item.id for item in tree.layouts}
    physical_ids = overlay.all_evidence_ids() if overlay is not None else frozenset()
    for domain in tree.domains:
        invalid = set(domain.fact_refs) - expressions - accesses
        if invalid:
            diagnostics.append(
                _error(
                    "VNEXT_DOMAIN_NON_SEMANTIC_REF",
                    "logical domain references facts outside value/access semantics",
                    domain_id=domain.id,
                    fact_ids=tuple(sorted(invalid)),
                )
            )
    for layout in tree.layouts:
        if layout.logical_domain_id not in domains:
            diagnostics.append(
                _error(
                    "VNEXT_LAYOUT_UNKNOWN_DOMAIN",
                    "layout mapping references an unknown logical domain",
                    layout_id=layout.id,
                )
            )
        leaked = set(layout.fact_refs) & set(physical_ids)
        if leaked:
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_REF_IN_LAYOUT",
                    "semantic layout references physical evidence",
                    layout_id=layout.id,
                    evidence_ids=tuple(sorted(leaked)),
                )
            )
    if overlay is not None:
        for lane in overlay.lane_mappings:
            if lane.layout_mapping_id not in layouts:
                diagnostics.append(
                    _error(
                        "VNEXT_LANE_UNKNOWN_LAYOUT",
                        "physical lane mapping references an unknown semantic layout",
                        lane_mapping_id=lane.id,
                    )
                )
    return PostconditionReport(
        not diagnostics,
        tuple(diagnostics),
        (
            overlay.coverage_state
            if overlay is not None and not diagnostics
            else tree.coverage_state
            if not diagnostics
            else "failed"
        ),
    )


def _physical_source_descriptor(source: FactSource) -> tuple[str, str, str, str] | None:
    if (
        type(source.source_ref) is not str
        or not source.source_ref
        or type(source.extractor_id) is not str
        or not source.extractor_id
        or type(source.extractor_version) is not str
        or not source.extractor_version
    ):
        return None
    return (
        source.kind,
        source.source_ref,
        source.extractor_id,
        source.extractor_version,
    )


def _checkpoint_owner_descriptors(
    checkpoints: tuple[PhysicalCheckpoint, ...],
) -> tuple[tuple[str, tuple[str, str, str, str]], ...]:
    """Return only direct successful checkpoint owners.

    A checkpoint's nested metadata is audit context, never an owner grant.
    Composed evidence resolves each child against these direct descriptors.
    """

    owners: list[tuple[str, tuple[str, str, str, str]]] = []
    for checkpoint in checkpoints:
        direct = _physical_source_descriptor(checkpoint.source)
        if direct is not None:
            owners.append((checkpoint.id, direct))
    return tuple(owners)


def _canonical_composed_physical_source(source: FactSource) -> bool:
    if source.kind != "composed_physical":
        return True
    field_sources = source.details.get("field_sources")
    if not isinstance(field_sources, Mapping) or not field_sources:
        return False
    for field_name, child in field_sources.items():
        if (
            type(field_name) is not str
            or not field_name
            or field_name.strip() != field_name
        ):
            return False
        if not isinstance(child, Mapping):
            return False
        descriptor = (
            child.get("kind"),
            child.get("source_ref"),
            child.get("extractor_id"),
            child.get("extractor_version"),
        )
        if not all(
            type(value) is str and value and value.strip() == value
            for value in descriptor
        ):
            return False
    try:
        expected_ref = f"composed_physical:{content_digest(field_sources)}"
    except (TypeError, ValueError):
        return False
    return source.source_ref == expected_ref


def _physical_source_owner_ids(
    source: FactSource,
    checkpoints: tuple[PhysicalCheckpoint, ...],
) -> frozenset[str]:
    owners = _checkpoint_owner_descriptors(checkpoints)
    if not _canonical_composed_physical_source(source):
        return frozenset()
    direct = _physical_source_descriptor(source)
    direct_matches = {
        checkpoint_id
        for checkpoint_id, descriptor in owners
        if direct is not None and descriptor == direct
    }
    if direct_matches:
        return frozenset(direct_matches)
    if source.kind != "composed_physical":
        return frozenset()
    field_sources = source.details.get("field_sources")
    if not isinstance(field_sources, Mapping) or not field_sources:
        return frozenset()
    matched: set[str] = set()
    for child in field_sources.values():
        if not isinstance(child, Mapping):
            return frozenset()
        descriptor = (
            child.get("kind"),
            child.get("source_ref"),
            child.get("extractor_id"),
            child.get("extractor_version"),
        )
        child_matches = {
            checkpoint_id
            for checkpoint_id, owner_descriptor in owners
            if descriptor == owner_descriptor
        }
        if not child_matches:
            return frozenset()
        matched.update(child_matches)
    return frozenset(matched)


def _thread_group_members(group: PhysicalThreadGroup) -> frozenset[int]:
    return frozenset(
        thread for start, end in group.thread_ranges for thread in range(start, end + 1)
    )


def _leaf_thread_group_ids(
    groups: tuple[PhysicalThreadGroup, ...],
) -> set[str]:
    obligations: set[str] = {item.id for item in groups}
    by_kernel: dict[str, list[PhysicalThreadGroup]] = {}
    for group in groups:
        by_kernel.setdefault(group.compiled_kernel_id, []).append(group)
    for kernel_groups in by_kernel.values():
        members = {group.id: _thread_group_members(group) for group in kernel_groups}
        for parent in kernel_groups:
            parent_members = members[parent.id]
            descendants = tuple(
                child
                for child in kernel_groups
                if child.id != parent.id and members[child.id] < parent_members
            )
            direct_children = tuple(
                child
                for child in descendants
                if not any(
                    child.id != middle.id
                    and members[child.id] < members[middle.id] < parent_members
                    for middle in descendants
                )
            )
            child_members = [members[child.id] for child in direct_children]
            disjoint = all(
                not left & right
                for index, left in enumerate(child_members)
                for right in child_members[index + 1 :]
            )
            if (
                direct_children
                and disjoint
                and frozenset().union(*child_members) == parent_members
            ):
                obligations.discard(parent.id)
    return obligations


def physical_group_coverage_signature(
    group: PhysicalInstructionGroup | PhysicalControlGroup | PhysicalUnknownGroup,
) -> str | None:
    """Derive the census signature from typed group fields, never source details."""

    if type(group) is PhysicalInstructionGroup:
        if len(group.instruction_fingerprints) != 1:
            return None
        return f"instruction:{group.kind}:{group.instruction_fingerprints[0]}"
    if type(group) is PhysicalControlGroup:
        return f"control:{group.kind}"
    if type(group) is PhysicalUnknownGroup:
        kind_hint = group.kind_hint or "unknown"
        return f"unknown:{kind_hint}:{group.reason}"
    return None


def _semantic_transport_direction(
    tree: KernelPlan, operation: SemanticOperationFact
) -> PhysicalTransportDirection:
    accesses = {item.id: item for item in tree.accesses}
    buffers = {item.id: item for item in tree.buffers}
    reads = tuple(
        accesses[item]
        for item in operation.access_ids
        if item in accesses and accesses[item].access_kind in {"read", "read_write"}
    )
    writes = tuple(
        accesses[item]
        for item in operation.access_ids
        if item in accesses and accesses[item].access_kind in {"write", "read_write"}
    )
    if len(reads) != 1 or len(writes) != 1 or reads[0].id == writes[0].id:
        return "unknown"
    source = buffers.get(reads[0].buffer_id)
    target = buffers.get(writes[-1].buffer_id)
    if source is None or target is None:
        return "unknown"
    shared = {"shared", "dynamic_shared"}
    register = {"fragment", "register", "local"}
    scopes = (source.scope, target.scope)
    return {
        ("global", "shared"): "global_to_shared",
        ("global", "dynamic_shared"): "global_to_shared",
        ("shared", "global"): "shared_to_global",
        ("dynamic_shared", "global"): "shared_to_global",
        **{
            (left, right): "shared_to_register" for left in shared for right in register
        },
        **{
            (left, right): "register_to_shared" for left in register for right in shared
        },
        **{("global", right): "global_to_register" for right in register},
        **{(left, "global"): "register_to_global" for left in register},
        **{(left, right): "shared_to_shared" for left in shared for right in shared},
    }.get(scopes, "unknown")


def _transport_contract_gaps(bundle: AnalysisPlanBundle) -> tuple[str, ...]:
    overlay = bundle.physical_overlay
    if overlay is None:
        return ()
    operations = {item.id: item for item in bundle.semantic.operations}
    accesses = {item.id for item in bundle.semantic.accesses}
    groups = {item.id: item for item in overlay.instruction_groups}
    gaps: set[str] = set()
    for transport in overlay.transports:
        copy_ops = tuple(
            operations[item]
            for item in transport.semantic_fact_ids
            if item in operations and operations[item].kind == "copy"
        )
        if len(copy_ops) != 1:
            gaps.add("transport_copy_operation")
            continue
        operation = copy_ops[0]
        if (
            set(transport.semantic_fact_ids)
            != {
                operation.id,
                *operation.access_ids,
            }
            or not set(operation.access_ids) <= accesses
        ):
            gaps.add("transport_semantic_endpoints")
        expected_direction = _semantic_transport_direction(bundle.semantic, operation)
        operation_accesses = {
            item.id: item
            for item in bundle.semantic.accesses
            if item.id in operation.access_ids
        }
        read_ids = {
            item.id
            for item in operation_accesses.values()
            if item.access_kind in {"read", "read_write"}
        }
        write_ids = {
            item.id
            for item in operation_accesses.values()
            if item.access_kind in {"write", "read_write"}
        }
        if len(read_ids) != 1 or len(write_ids) != 1 or read_ids == write_ids:
            gaps.add("transport_access_cardinality")
        if expected_direction == "unknown" or transport.direction != expected_direction:
            gaps.add("transport_direction")
        referenced_groups = tuple(
            groups.get(group_id) for group_id in transport.physical_group_ids
        )
        if not referenced_groups or any(group is None for group in referenced_groups):
            gaps.add("transport_instruction_group")
            continue
        fingerprint = transport.instruction_fingerprint
        if (
            type(fingerprint) is not str
            or not fingerprint
            or not all(
                fingerprint in group.instruction_fingerprints
                for group in referenced_groups
                if group is not None
            )
        ):
            gaps.add("transport_fingerprint")
            continue
        compatible_kind = (
            (
                transport.transport == "tma"
                and fingerprint in {"tma.load", "tma.store"}
                and all(
                    group is not None and group.kind == "tma"
                    for group in referenced_groups
                )
            )
            or (
                transport.transport == "cp_async"
                and fingerprint == "cp_async.global_to_shared"
                and all(
                    group is not None and group.kind == "load_store"
                    for group in referenced_groups
                )
            )
            or (
                transport.transport == "vector_ldst"
                and fingerprint.startswith("vector_ldst:")
                and all(
                    group is not None and group.kind == "load_store"
                    for group in referenced_groups
                )
            )
            or (
                transport.transport == "scalar_ldst"
                and fingerprint == "scalar_ldst"
                and all(
                    group is not None and group.kind == "load_store"
                    for group in referenced_groups
                )
            )
        )
        if not compatible_kind:
            gaps.add("transport_fingerprint_kind")
        if transport.transport in {"tma", "cp_async"} and (
            (fingerprint.endswith("load") or transport.transport == "cp_async")
            and transport.direction != "global_to_shared"
            or fingerprint.endswith("store")
            and transport.direction != "shared_to_global"
        ):
            gaps.add("transport_instruction_direction")
    return tuple(sorted(gaps))


def _reduction_contract_gaps(bundle: AnalysisPlanBundle) -> tuple[str, ...]:
    overlay = bundle.physical_overlay
    if overlay is None:
        return ()
    operations = {item.id: item for item in bundle.semantic.operations}
    groups = {item.id: item for item in overlay.instruction_groups}
    threads = {item.id: item for item in overlay.thread_groups}
    gaps: set[str] = set()
    for reduction in overlay.reductions:
        operation = operations.get(reduction.operation_id)
        if operation is None or operation.kind != "reduction":
            gaps.add("reduction_operation_kind")
            continue
        physical_groups = tuple(
            groups.get(item) for item in reduction.physical_group_ids
        )
        participants = tuple(
            threads.get(item) for item in reduction.participant_thread_group_ids
        )
        if any(item is None for item in physical_groups):
            gaps.add("reduction_instruction_group")
            continue
        if any(item is None for item in participants):
            gaps.add("reduction_participants")
            continue
        fingerprints = tuple(
            fingerprint
            for group in physical_groups
            if group is not None
            for fingerprint in group.instruction_fingerprints
        )
        if reduction.topology == "cta_allreduce":
            matches = tuple(
                re.search(
                    r"^allreduce\.(?P<kind>[^.]+)\.width\d+\.offset(?P<offset>\d+)\.participants(?P<count>\d+)$",
                    fingerprint,
                )
                for fingerprint in fingerprints
            )
            matches = tuple(item for item in matches if item is not None)
            if (
                len(physical_groups) != 1
                or len(fingerprints) != 1
                or len(matches) != 1
                or any(
                    group is not None and group.kind != "cuda_core"
                    for group in physical_groups
                )
            ):
                gaps.add("reduction_fingerprint_kind")
                continue
            match = matches[0]
            expected_range = (
                int(match.group("offset")),
                int(match.group("offset")) + int(match.group("count")) - 1,
            )
            participant_member_sets = tuple(
                _thread_group_members(participant)
                for participant in participants
                if participant is not None
            )
            participant_ranges_disjoint = all(
                not left & right
                for index, left in enumerate(participant_member_sets)
                for right in participant_member_sets[index + 1 :]
            )
            expected_members = frozenset(
                range(expected_range[0], expected_range[1] + 1)
            )
            if (
                not participant_member_sets
                or not participant_ranges_disjoint
                or frozenset().union(*participant_member_sets) != expected_members
            ):
                gaps.add("reduction_participant_range")
            reduction_kernel_id = physical_groups[0].compiled_kernel_id
            if any(
                participant is not None
                and participant.compiled_kernel_id != reduction_kernel_id
                for participant in participants
            ):
                gaps.add("reduction_participant_kernel")
            payload = operation.primitive_payload
            reduction_kinds = (
                ()
                if payload is None
                else tuple(
                    str(argument.literal).lower()
                    for argument in payload.arguments
                    if argument.role == "reduction_kind"
                    and argument.literal is not None
                )
            )
            if (
                len(reduction_kinds) != 1
                or reduction_kinds[0] != match.group("kind").lower()
            ):
                gaps.add("reduction_operation_fingerprint")
        elif reduction.topology == "warp_shuffle":
            if not fingerprints or not all("shuffle" in item for item in fingerprints):
                gaps.add("reduction_fingerprint_kind")
        elif reduction.topology == "shared_tree":
            if not physical_groups or not all(
                group is not None and group.kind == "shared_memory"
                for group in physical_groups
            ):
                gaps.add("reduction_fingerprint_kind")
        elif reduction.topology == "multi_stage":
            if len(physical_groups) < 2:
                gaps.add("reduction_fingerprint_kind")
    return tuple(sorted(gaps))


def _occurrence_coverage_gaps(bundle: AnalysisPlanBundle) -> tuple[str, ...]:
    overlay = bundle.physical_overlay
    if overlay is None:
        return ()
    groups = {
        item.id: item
        for item in (
            *overlay.instruction_groups,
            *overlay.control_groups,
            *overlay.unknown_groups,
        )
    }
    generated_checkpoints = {
        item.id: item
        for item in overlay.checkpoints
        if item.source.kind == "generated_cuda"
    }
    coverages_by_checkpoint: dict[str, list[PhysicalOccurrenceCoverage]] = {}
    gaps: set[str] = set()
    for coverage in overlay.occurrence_coverages:
        coverages_by_checkpoint.setdefault(coverage.checkpoint_id, []).append(coverage)
        checkpoint = generated_checkpoints.get(coverage.checkpoint_id)
        if checkpoint is None or _physical_source_descriptor(
            coverage.source
        ) != _physical_source_descriptor(checkpoint.source):
            gaps.add("occurrence_coverage_owner")
        declared = dict(coverage.evidence_occurrence_counts)
        if sum(declared.values()) != coverage.observed_executable_occurrences:
            gaps.add("occurrence_coverage_total")
        declared_signatures = dict(coverage.observed_signature_counts)
        if (
            sum(declared_signatures.values())
            != coverage.observed_executable_occurrences
        ):
            gaps.add("occurrence_coverage_signature_total")
        evidence_signatures: Counter[str] = Counter()
        for evidence_id, count in declared.items():
            group = groups.get(evidence_id)
            source_count = (
                None
                if group is None
                else group.source.details.get("source_occurrences")
            )
            if (
                group is None
                or type(source_count) is not int
                or source_count <= 0
                or source_count != count
            ):
                gaps.add("occurrence_coverage_count")
                continue
            signature = physical_group_coverage_signature(group)
            if signature is None:
                gaps.add("occurrence_coverage_signature")
                continue
            evidence_signatures[signature] += count
        if dict(evidence_signatures) != declared_signatures:
            gaps.add("occurrence_coverage_signature_partition")
        owned_groups = {
            group.id
            for group in groups.values()
            if coverage.checkpoint_id
            in _physical_source_owner_ids(group.source, overlay.checkpoints)
        }
        if set(declared) != owned_groups:
            gaps.add("occurrence_coverage_partition")
    if any(
        len(coverages_by_checkpoint.get(item, ())) != 1
        for item in generated_checkpoints
    ):
        gaps.add("occurrence_coverage")
    if set(coverages_by_checkpoint) - set(generated_checkpoints):
        gaps.add("occurrence_coverage_owner")
    return tuple(sorted(gaps))


def physical_overlay_completeness_gaps(
    bundle: AnalysisPlanBundle,
) -> tuple[str, ...]:
    """Centrally derive completeness; checkpoint extractors cannot self-certify it."""

    overlay = bundle.physical_overlay
    if overlay is None:
        return ("physical_overlay",)
    gaps: set[str] = set()
    if not overlay.checkpoints:
        gaps.add("checkpoints")
    if not overlay.compiled_kernels:
        gaps.add("compiled_kernels")
    if not overlay.launches:
        gaps.add("launches")
    if not overlay.thread_groups:
        gaps.add("thread_groups")
    schedulable = set(overlay.schedulable_group_ids())
    if not schedulable:
        gaps.add("schedulable_groups")
    if not overlay.occupancy:
        gaps.add("occupancy")
    if not overlay.memory_allocations:
        gaps.add("memory_allocations")
    if overlay.unknown_groups:
        gaps.add("unknown_groups")
    if any(item.kind == "unknown" for item in overlay.binding_candidates):
        gaps.add("unknown_bindings")
    if any(
        item.transport == "unknown" or item.direction == "unknown"
        for item in overlay.transports
    ):
        gaps.add("unknown_transports")
    if any(item.topology == "unknown" for item in overlay.reductions):
        gaps.add("unknown_reductions")
    if any(item.uncovered_semantic_region_ids for item in overlay.checkpoints):
        gaps.add("checkpoint_coverage")
    if any(item.severity in {"warning", "error"} for item in overlay.diagnostics):
        gaps.add("diagnostics")
    gaps.update(_occurrence_coverage_gaps(bundle))
    gaps.update(_transport_contract_gaps(bundle))
    gaps.update(_reduction_contract_gaps(bundle))

    owned_physical_evidence = (
        *overlay.occurrence_coverages,
        *overlay.launches,
        *overlay.instruction_groups,
        *overlay.control_groups,
        *overlay.thread_groups,
        *overlay.lane_mappings,
        *overlay.transports,
        *overlay.reductions,
        *overlay.memory_allocations,
        *overlay.register_policies,
        *overlay.occupancy,
        *overlay.binding_candidates,
        *overlay.unknown_groups,
    )
    if any(
        not _physical_source_owner_ids(item.source, overlay.checkpoints)
        for item in owned_physical_evidence
    ):
        gaps.add("physical_provenance")

    action_ids = {item.id for item in bundle.candidate_actions}
    bound_action_ids = {
        semantic_id
        for binding in overlay.binding_candidates
        if binding.scope == "action" and binding.kind != "unknown"
        for semantic_id in binding.semantic_fact_ids
    }
    if action_ids - bound_action_ids:
        gaps.add("candidate_actions")
    actor_bindings = tuple(
        binding
        for binding in overlay.binding_candidates
        if binding.scope == "actor" and binding.kind != "unknown"
    )
    declared_actor_ids = {
        actor_id
        for action in bundle.candidate_actions
        for actor_id in action.candidate_actor_ids
    }
    bound_actor_ids = {
        semantic_id
        for binding in actor_bindings
        for semantic_id in binding.semantic_fact_ids
    }
    if declared_actor_ids - bound_actor_ids:
        gaps.add("actor_binding")
    bound_thread_group_ids = {
        physical_id
        for binding in actor_bindings
        for physical_id in binding.physical_group_ids
    }
    if _leaf_thread_group_ids(overlay.thread_groups) - bound_thread_group_ids:
        gaps.add("thread_group_actor_binding")

    consumed_groups = {
        group_id
        for binding in overlay.binding_candidates
        for group_id in binding.physical_group_ids
    }
    consumed_groups.update(
        group_id
        for transport in overlay.transports
        for group_id in transport.physical_group_ids
    )
    consumed_groups.update(
        group_id
        for reduction in overlay.reductions
        for group_id in reduction.physical_group_ids
    )
    if schedulable - consumed_groups:
        gaps.add("schedulable_group_consumption")

    copy_operation_ids = {
        operation.id
        for operation in bundle.semantic.operations
        if operation.kind == "copy"
    }
    transported_semantic_ids = {
        semantic_id
        for transport in overlay.transports
        if transport.transport != "unknown" and transport.direction != "unknown"
        for semantic_id in transport.semantic_fact_ids
    }
    if copy_operation_ids - transported_semantic_ids:
        gaps.add("transport_topology")
    reduction_operation_ids = {
        operation.id
        for operation in bundle.semantic.operations
        if operation.kind == "reduction"
    }
    resolved_reduction_ids = {
        reduction.operation_id
        for reduction in overlay.reductions
        if reduction.topology != "unknown"
    }
    if reduction_operation_ids - resolved_reduction_ids:
        gaps.add("reduction_topology")
    if any(
        item.resident_ctas_per_sm is None
        or type(item.resident_ctas_per_sm) is not int
        or item.resident_ctas_per_sm <= 0
        or "unknown" in item.limiting_resources
        for item in overlay.occupancy
    ):
        gaps.add("occupancy_unknown")
    runtime_checkpoint_ids = {
        checkpoint.id
        for checkpoint in overlay.checkpoints
        if checkpoint.source.kind == "runtime_query"
    }
    if any(
        item.source.kind != "runtime_query"
        or not (
            _physical_source_owner_ids(item.source, overlay.checkpoints)
            & runtime_checkpoint_ids
        )
        for item in overlay.occupancy
    ):
        gaps.add("occupancy_provenance")
    if any(
        str(item.size_bytes).lower() == "unknown" or item.scope == "unknown"
        for item in overlay.memory_allocations
    ):
        gaps.add("memory_allocation_unknown")
    if any(
        str(item.registers_per_thread).lower() == "unknown" or item.policy == "unknown"
        for item in overlay.register_policies
    ):
        gaps.add("register_policy_unknown")
    return tuple(sorted(gaps))
