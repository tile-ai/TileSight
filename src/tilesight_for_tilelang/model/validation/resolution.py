"""Canonical model validation resolution definitions."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import field
from itertools import pairwise
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.relations import semantic_region_ancestors
from tilesight_for_tilelang.contracts.relations import semantic_region_precedes
from tilesight_for_tilelang.contracts.relations import semantic_region_preorder
from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
from tilesight_for_tilelang.contracts.schema.common import VNEXT_SCHEMA_VERSION
from tilesight_for_tilelang.contracts.schema.common import _duplicate_ids
from tilesight_for_tilelang.contracts.schema.common import _error
from tilesight_for_tilelang.contracts.schema.graph import AccessCanonicalizationEvidence
from tilesight_for_tilelang.contracts.schema.graph import ActorIntentEvidence
from tilesight_for_tilelang.contracts.schema.graph import CompletionDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import ContractionDomainEvidence
from tilesight_for_tilelang.contracts.schema.graph import DependencyDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import LogicalMultiplicityEvidence
from tilesight_for_tilelang.contracts.schema.graph import MmaLoweringPolicyEvidence
from tilesight_for_tilelang.contracts.schema.graph import ResolvedDependency
from tilesight_for_tilelang.contracts.schema.graph import ResolvedExecutionRegion
from tilesight_for_tilelang.contracts.schema.graph import StateDerivationEvidence
from tilesight_for_tilelang.contracts.schema.graph import UnknownDerivedEvidence
from tilesight_for_tilelang.contracts.schema.physical import BindingScope
from tilesight_for_tilelang.contracts.schema.validation import _canonical_composed_physical_source
from tilesight_for_tilelang.contracts.schema.validation import _derived_payload_fact_ids
from tilesight_for_tilelang.contracts.schema.validation import _occurrence_coverage_gaps
from tilesight_for_tilelang.contracts.schema.validation import _physical_source_descriptor
from tilesight_for_tilelang.contracts.schema.validation import _physical_source_owner_ids
from tilesight_for_tilelang.contracts.schema.validation import _reduction_contract_gaps
from tilesight_for_tilelang.contracts.schema.validation import _transport_contract_gaps
from tilesight_for_tilelang.contracts.schema.validation import physical_overlay_completeness_gaps


def _validate_resolution_references(bundle: AnalysisPlanBundle) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    tree = bundle.semantic
    semantic_facts = {item.id for item in tree.all_facts()}
    regions = {item.id for item in tree.regions}
    operations = {item.id for item in tree.operations}
    accesses = {item.id for item in tree.accesses}
    controls = {item.id for item in tree.controls}
    derived = {item.id for item in bundle.derived_evidence}
    actions = {item.id for item in bundle.candidate_actions}
    grouping_evidence = {item.id for item in bundle.phase_grouping_evidence}
    hints = {item.id for item in bundle.accepted_hints.hints}
    overlay = bundle.physical_overlay
    physical = set(overlay.all_evidence_ids()) if overlay is not None else set()
    candidate_bindings = (
        {item.id for item in overlay.binding_candidates}
        if overlay is not None
        else set()
    )
    raw_physical = physical - candidate_bindings
    owned_ids: list[str] = [
        *(item.id for item in tree.all_facts()),
        *(item.id for item in bundle.derived_evidence),
        *(item.id for item in bundle.candidate_actions),
        *(item.id for item in bundle.phase_grouping_evidence),
        *(item.id for item in bundle.accepted_hints.hints),
    ]
    if overlay is not None:
        owned_ids.extend(overlay.all_evidence_ids())
    if bundle.compiled_constraints is not None:
        owned_ids.append(bundle.compiled_constraints.id)
    if bundle.resolved_schedule is not None:
        resolved_objects = bundle.resolved_schedule
        owned_ids.extend(
            (
                *(item.id for item in resolved_objects.execution_regions),
                *(item.id for item in resolved_objects.periodic_annotations),
                *(item.id for item in resolved_objects.phases),
                *(item.id for item in resolved_objects.actors),
                *(item.id for item in resolved_objects.dependencies),
                *(item.id for item in resolved_objects.states),
                *(item.id for item in resolved_objects.carries),
                *(item.id for item in resolved_objects.pipeline_buffers),
                *(item.id for item in resolved_objects.resource_orders),
                *(item.id for item in resolved_objects.compiled_constraint_witnesses),
                *(item.id for item in resolved_objects.bindings),
            )
        )
    if duplicates := _duplicate_ids(tuple(owned_ids)):
        diagnostics.append(
            _error(
                "VNEXT_GLOBAL_ID_COLLISION",
                "owning facts and resolved artifacts require globally unique ids",
                ids=duplicates,
            )
        )

    def semantic_targets_for_scope(scope: BindingScope) -> set[str]:
        return {
            "action": actions,
            "access": accesses,
            "control": controls,
            "actor": regions,
            "region": regions,
        }[scope]

    def physical_targets_for_scope(scope: BindingScope) -> set[str]:
        if overlay is None:
            return set()
        instruction_groups = {item.id for item in overlay.instruction_groups}
        control_groups = {item.id for item in overlay.control_groups}
        thread_groups = {item.id for item in overlay.thread_groups}
        unknown_groups = set(overlay.unknown_group_ids)
        return {
            "action": instruction_groups | control_groups | unknown_groups,
            "access": instruction_groups | unknown_groups,
            "control": control_groups | unknown_groups,
            "actor": thread_groups,
            "region": instruction_groups
            | control_groups
            | thread_groups
            | unknown_groups,
        }[scope]

    def check(owner: str, label: str, values: tuple[str, ...], known: set[str]) -> None:
        if unknown := tuple(sorted(set(values) - known)):
            diagnostics.append(
                _error(
                    "VNEXT_DANGLING_RESOLUTION_REFERENCE",
                    f"{label} references unknown facts",
                    owner_id=owner,
                    reference_kind=label,
                    fact_ids=unknown,
                )
            )

    for label, values in (
        ("derived", tuple(item.id for item in bundle.derived_evidence)),
        ("candidate_action", tuple(item.id for item in bundle.candidate_actions)),
        (
            "phase_grouping_evidence",
            tuple(item.id for item in bundle.phase_grouping_evidence),
        ),
    ):
        if duplicate := _duplicate_ids(values):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_INTERMEDIATE_ID",
                    f"{label} ids are not unique",
                    kind=label,
                    ids=duplicate,
                )
            )
    for evidence in bundle.derived_evidence:
        check(evidence.id, "derived_input", evidence.input_fact_ids, semantic_facts)
        if not 0.0 <= evidence.confidence <= 1.0:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_DERIVED_CONFIDENCE",
                    "derived evidence confidence must be in [0, 1]",
                    evidence_id=evidence.id,
                )
            )
        payload = evidence.payload
        if type(payload) is LogicalMultiplicityEvidence:
            check(
                evidence.id, "multiplicity_operation", payload.operation_ids, operations
            )
            check(
                evidence.id,
                "multiplicity_axis",
                payload.axis_ids,
                {item.id for item in tree.axes},
            )
        elif type(payload) is AccessCanonicalizationEvidence:
            check(evidence.id, "canonical_access", (payload.access_id,), accesses)
            check(
                evidence.id,
                "canonical_buffer",
                (payload.canonical_buffer_id,),
                {item.id for item in tree.buffers},
            )
            check(
                evidence.id,
                "canonical_index",
                payload.canonical_index_expr_ids,
                {item.id for item in tree.expressions},
            )
        elif type(payload) is ContractionDomainEvidence:
            check(
                evidence.id,
                "contraction_operation",
                (payload.operation_id,),
                operations,
            )
            check(
                evidence.id,
                "contraction_access",
                (*payload.operand_access_ids, *payload.result_access_ids),
                accesses,
            )
            check(
                evidence.id,
                "contraction_axis",
                (
                    *payload.batch_axis_ids,
                    *payload.free_axis_ids,
                    *payload.reduction_axis_ids,
                ),
                {item.id for item in tree.axes},
            )
        elif type(payload) is ActorIntentEvidence:
            check(evidence.id, "actor_intent_region", (payload.region_id,), regions)
            check(evidence.id, "actor_intent_control", (payload.control_id,), controls)
            check(
                evidence.id,
                "actor_intent_mode_expression",
                (payload.mode_expr_id,),
                {item.id for item in tree.expressions},
            )
        elif type(payload) is MmaLoweringPolicyEvidence:
            check(
                evidence.id,
                "mma_policy_operation",
                (payload.operation_id,),
                operations,
            )
            check(
                evidence.id,
                "mma_policy_thread_axis",
                payload.thread_axis_ids,
                {item.id for item in tree.axes},
            )
        elif type(payload) is DependencyDerivationEvidence:
            check(
                evidence.id,
                "derived_dependency_fact",
                (*payload.source_fact_ids, *payload.target_fact_ids),
                semantic_facts,
            )
        elif type(payload) is CompletionDerivationEvidence:
            check(
                evidence.id,
                "derived_completion_fact",
                payload.target_fact_ids,
                semantic_facts,
            )
        elif type(payload) is StateDerivationEvidence:
            check(
                evidence.id,
                "derived_state_access",
                payload.state_access_ids,
                accesses,
            )
            check(
                evidence.id,
                "derived_state_loop",
                payload.semantic_loop_ids,
                {item.id for item in tree.loops},
            )
        payload_fact_ids = _derived_payload_fact_ids(payload)
        declared_input_ids = set(evidence.input_fact_ids)
        if missing := tuple(sorted(payload_fact_ids - declared_input_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_DERIVED_PAYLOAD_INPUT_MISMATCH",
                    "typed derived payload references must be declared as input facts",
                    evidence_id=evidence.id,
                    fact_ids=missing,
                )
            )
        if type(payload) is not UnknownDerivedEvidence and (
            unused := tuple(sorted(declared_input_ids - payload_fact_ids))
        ):
            diagnostics.append(
                _error(
                    "VNEXT_DERIVED_UNUSED_INPUT",
                    "typed derived inputs must equal the facts explicitly named by the payload",
                    evidence_id=evidence.id,
                    fact_ids=unused,
                )
            )
    for action in bundle.candidate_actions:
        if not action.producer_id or not action.producer_version:
            diagnostics.append(
                _error(
                    "VNEXT_UNSOURCED_CANDIDATE_ACTION",
                    "candidate schedule action requires analyzer identity and version",
                    action_id=action.id,
                )
            )
        check(action.id, "action_region", action.semantic_region_ids, regions)
        check(action.id, "action_operation", action.operation_ids, operations)
        check(action.id, "action_access", action.access_ids, accesses)
        check(action.id, "action_control", action.control_ids, controls)
        check(action.id, "action_evidence", action.evidence_ids, derived)
        check(action.id, "candidate_actor", action.candidate_actor_ids, regions)
        if action.operation_ids or action.access_ids or action.control_ids:
            from tilesight_for_tilelang.model.graph.phase_projector import action_semantic_regions

            canonical_regions = action_semantic_regions(bundle, action)
            if action.semantic_region_ids != canonical_regions:
                diagnostics.append(
                    _error(
                        "VNEXT_ACTION_SEMANTIC_ORIGIN_MISMATCH",
                        "candidate action semantic regions must equal its typed fact-owner projection",
                        action_id=action.id,
                        expected_region_ids=canonical_regions,
                        actual_region_ids=action.semantic_region_ids,
                    )
                )
        if (
            not action.operation_ids
            and not action.access_ids
            and not action.control_ids
        ):
            region_only_origins = tuple(
                item for item in tree.regions if item.id in action.semantic_region_ids
            )
            if not region_only_origins or any(
                item.kind not in {"native", "unknown"} for item in region_only_origins
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_NONEXECUTABLE_REGION_ONLY_ACTION",
                        "region-only action requires a native or opaque executable region",
                        action_id=action.id,
                    )
                )
    actions_by_id_for_grouping = {item.id: item for item in bundle.candidate_actions}
    regions_by_id_for_grouping = {item.id: item for item in tree.regions}
    domains_by_id_for_grouping = {item.id: item for item in tree.domains}
    operations_by_id_for_grouping = {item.id: item for item in tree.operations}
    derived_by_id_for_grouping = {item.id: item for item in bundle.derived_evidence}
    binding_candidates_by_id_for_grouping = (
        {item.id: item for item in overlay.binding_candidates}
        if overlay is not None
        else {}
    )

    def grouping_action_origins(action_id: str) -> set[str]:
        action = actions_by_id_for_grouping.get(action_id)
        if action is None:
            return set()
        return {
            *action.semantic_region_ids,
            *action.operation_ids,
            *action.access_ids,
            *action.control_ids,
        }

    def directed_reachable(
        adjacency: Mapping[str, set[str]], source_action: str, target_action: str
    ) -> bool:
        visited: set[str] = set()
        pending = [source_action]
        while pending:
            action_id = pending.pop()
            if action_id == target_action:
                return True
            if action_id in visited:
                continue
            visited.add(action_id)
            pending.extend(adjacency[action_id] - visited)
        return False

    def region_is_within(region_id: str, ancestor_id: str) -> bool:
        current_id: str | None = region_id
        visited: set[str] = set()
        while current_id is not None and current_id not in visited:
            if current_id == ancestor_id:
                return True
            visited.add(current_id)
            current = regions_by_id_for_grouping.get(current_id)
            current_id = None if current is None else current.parent_id
        return False

    def grouping_iteration_facts(action_id: str) -> set[str]:
        action = actions_by_id_for_grouping.get(action_id)
        if action is None:
            return set()
        result: set[str] = set()
        for operation_id in action.operation_ids:
            operation = operations_by_id_for_grouping.get(operation_id)
            if operation is None or operation.domain_id is None:
                continue
            domain = domains_by_id_for_grouping.get(operation.domain_id)
            if domain is not None:
                result.update(domain.axis_ids)
        for loop in tree.loops:
            if any(
                region_is_within(region_id, loop.region_id)
                for region_id in action.semantic_region_ids
            ):
                result.add(loop.id)
                if loop.axis_id is not None:
                    result.add(loop.axis_id)
        return result

    for grouping in bundle.phase_grouping_evidence:
        check(grouping.id, "grouping_action", grouping.action_ids, actions)
        check(
            grouping.id,
            "grouping_semantic_fact",
            grouping.semantic_fact_ids,
            semantic_facts,
        )
        check(
            grouping.id,
            "grouping_derived_evidence",
            grouping.derived_evidence_ids,
            derived,
        )
        check(
            grouping.id,
            "grouping_physical_binding",
            grouping.physical_binding_ids,
            candidate_bindings,
        )
        if (
            grouping.source.kind
            not in {
                "semantic_tir",
                "enriched_fact",
                "compiled_fact",
                "user_assertion",
            }
            or not grouping.source.source_ref
            or not grouping.source.extractor_version
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_GROUPING_PROVENANCE",
                    "phase grouping evidence requires replayable analyzer/compiler provenance",
                    grouping_id=grouping.id,
                )
            )
        grouping_action_ids = set(grouping.action_ids)
        related_action_ids: set[str] = set()
        relation_valid = False
        if grouping.rationale in {"explicit_sequence", "producer_consumer_pipeline"}:
            relation_edges: set[tuple[str, str]] = set()
            allowed_kinds = (
                {"program_order", "control", "token", "barrier"}
                if grouping.rationale == "explicit_sequence"
                else {"read_after_write"}
            )
            for evidence_id in grouping.derived_evidence_ids:
                record = derived_by_id_for_grouping.get(evidence_id)
                payload = None if record is None else record.payload
                if (
                    type(payload) is not DependencyDerivationEvidence
                    or payload.dependency_kind not in allowed_kinds
                ):
                    continue
                source_actions = {
                    action_id
                    for action_id in grouping_action_ids
                    if set(payload.source_fact_ids) & grouping_action_origins(action_id)
                }
                target_actions = {
                    action_id
                    for action_id in grouping_action_ids
                    if set(payload.target_fact_ids) & grouping_action_origins(action_id)
                }
                for source_action in source_actions:
                    for target_action in target_actions:
                        if source_action != target_action:
                            relation_edges.add((source_action, target_action))
            if relation_edges:
                adjacency = {action_id: set() for action_id in grouping_action_ids}
                indegree = {action_id: 0 for action_id in grouping_action_ids}
                for source_action, target_action in relation_edges:
                    adjacency[source_action].add(target_action)
                    indegree[target_action] += 1

                if grouping.rationale == "explicit_sequence":
                    ordered_pairs = pairwise(grouping.action_ids)
                    relation_valid = all(
                        directed_reachable(adjacency, source_action, target_action)
                        for source_action, target_action in ordered_pairs
                    )
                    if relation_valid:
                        related_action_ids.update(grouping_action_ids)
                else:
                    roots = tuple(
                        action_id
                        for action_id, degree in indegree.items()
                        if degree == 0
                    )
                    if len(roots) == 1:
                        root = roots[0]
                        related_action_ids.update(
                            action_id
                            for action_id in grouping_action_ids
                            if directed_reachable(adjacency, root, action_id)
                        )
                        relation_valid = related_action_ids == grouping_action_ids
        elif grouping.rationale == "shared_iteration":
            iteration_support = set(grouping.semantic_fact_ids)
            action_iteration_sets = tuple(
                grouping_iteration_facts(action_id) for action_id in grouping_action_ids
            )
            common_iteration_facts = (
                set.intersection(*action_iteration_sets)
                if action_iteration_sets
                else set()
            )
            if iteration_support & common_iteration_facts:
                related_action_ids.update(grouping_action_ids)
                relation_valid = True
        elif grouping.rationale == "physical_fusion_candidate":
            cited_bindings = tuple(
                binding_candidates_by_id_for_grouping[item]
                for item in grouping.physical_binding_ids
                if item in binding_candidates_by_id_for_grouping
            )
            fusion_candidate = any(
                binding.kind == "candidate"
                and binding.confidence > 0.0
                and binding.scope == "action"
                and set(binding.semantic_fact_ids) == grouping_action_ids
                and len(binding.physical_group_ids) == 1
                for binding in cited_bindings
            )
            if fusion_candidate:
                related_action_ids.update(grouping_action_ids)
                relation_valid = True
        unsupported_actions = tuple(sorted(grouping_action_ids - related_action_ids))
        if not relation_valid or unsupported_actions:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PHASE_GROUPING_RELATION",
                    "grouping rationale requires typed relational proof connecting every action",
                    grouping_id=grouping.id,
                    action_ids=unsupported_actions,
                )
            )
    for hint in bundle.accepted_hints.hints:
        check(hint.id, "hint_target", hint.target_semantic_fact_ids, semantic_facts)
        check(hint.id, "hint_ordered_target", hint.ordered_target_ids, semantic_facts)
        if hint.source.kind not in {"semantic_tir", "user_assertion"}:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_HINT_PROVENANCE",
                    "accepted graph hint requires semantic or explicit user provenance",
                    hint_id=hint.id,
                    source_kind=hint.source.kind,
                )
            )
    if duplicate := _duplicate_ids(
        tuple(item.id for item in bundle.accepted_hints.hints)
    ):
        diagnostics.append(
            _error(
                "VNEXT_DUPLICATE_HINT_ID",
                "accepted graph hint ids are not unique",
                hint_ids=duplicate,
            )
        )
    if set(bundle.accepted_hints.rejected_hint_ids) & hints:
        diagnostics.append(
            _error(
                "VNEXT_HINT_ACCEPT_REJECT_OVERLAP",
                "a graph hint cannot be both accepted and rejected",
            )
        )
    if overlay is not None:
        if overlay.schema_version != VNEXT_SCHEMA_VERSION:
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_SCHEMA_MISMATCH",
                    "physical overlay schema version is not the frozen vNext schema",
                    actual=overlay.schema_version,
                    expected=VNEXT_SCHEMA_VERSION,
                )
            )
        all_evidence_occurrences = (
            *(item.id for item in overlay.checkpoints),
            *(item.id for item in overlay.occurrence_coverages),
            *(item.id for item in overlay.compiled_kernels),
            *(item.id for item in overlay.launches),
            *(item.id for item in overlay.instruction_groups),
            *(item.id for item in overlay.control_groups),
            *(item.id for item in overlay.thread_groups),
            *(item.id for item in overlay.lane_mappings),
            *(item.id for item in overlay.transports),
            *(item.id for item in overlay.reductions),
            *(item.id for item in overlay.memory_allocations),
            *(item.id for item in overlay.register_policies),
            *(item.id for item in overlay.occupancy),
            *(item.id for item in overlay.binding_candidates),
            *overlay.unknown_group_ids,
        )
        if duplicate := _duplicate_ids(all_evidence_occurrences):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_PHYSICAL_EVIDENCE_ID",
                    "physical evidence ids must be globally unique",
                    evidence_ids=duplicate,
                )
            )
        all_physical_groups = set(overlay.all_group_ids())
        all_group_occurrences = (
            *(item.id for item in overlay.instruction_groups),
            *(item.id for item in overlay.control_groups),
            *(item.id for item in overlay.thread_groups),
            *overlay.unknown_group_ids,
        )
        if duplicate := _duplicate_ids(all_group_occurrences):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_PHYSICAL_GROUP_ID",
                    "physical group ids must be unique across all group classes",
                    physical_group_ids=duplicate,
                )
            )
        for checkpoint in overlay.checkpoints:
            check(
                checkpoint.id,
                "checkpoint_semantic_region",
                (
                    *checkpoint.covered_semantic_region_ids,
                    *checkpoint.uncovered_semantic_region_ids,
                ),
                regions,
            )
            if overlap := tuple(
                sorted(
                    set(checkpoint.covered_semantic_region_ids)
                    & set(checkpoint.uncovered_semantic_region_ids)
                )
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_CHECKPOINT_COVERAGE_OVERLAP",
                        "checkpoint cannot mark one semantic region covered and uncovered",
                        checkpoint_id=checkpoint.id,
                        semantic_region_ids=overlap,
                    )
                )
        compiled_kernel_ids = {item.id for item in overlay.compiled_kernels}
        for kernel in overlay.compiled_kernels:
            identities = {
                field: value
                for field, value in (
                    ("source_identity", kernel.source_identity),
                    ("binary_identity", kernel.binary_identity),
                    (
                        "compiled_artifact_identity",
                        kernel.compiled_artifact_identity,
                    ),
                )
                if value is not None
            }
            expected_fields_by_source = {
                "generated_cuda": {"source_identity"},
                "binary_metadata": {
                    "binary_identity",
                    "compiled_artifact_identity",
                },
                "runtime_query": {"compiled_artifact_identity"},
            }
            expected_fields = expected_fields_by_source.get(kernel.source.kind)
            if expected_fields is not None and set(identities) != expected_fields:
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_IDENTITY_SOURCE_MISMATCH",
                        "compiled identity fields do not match their provenance kind",
                        compiled_kernel_id=kernel.id,
                        source_kind=kernel.source.kind,
                        identity_fields=tuple(sorted(identities)),
                    )
                )
            elif (
                kernel.source.kind == "generated_cuda"
                and kernel.source.source_ref
                != (f"generated_cuda:{kernel.source_identity}")
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_SOURCE_REF_MISMATCH",
                        "generated source reference does not match source identity",
                        compiled_kernel_id=kernel.id,
                    )
                )
            elif (
                kernel.source.kind == "binary_metadata"
                and kernel.source.source_ref
                != (f"binary_metadata:{kernel.binary_identity}")
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_SOURCE_REF_MISMATCH",
                        "binary source reference does not match binary identity",
                        compiled_kernel_id=kernel.id,
                    )
                )
            elif kernel.source.kind == "runtime_query" and (
                kernel.source.details.get("compiled_artifact_digest")
                != kernel.compiled_artifact_identity
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_SOURCE_REF_MISMATCH",
                        "runtime provenance does not match compiled-artifact identity",
                        compiled_kernel_id=kernel.id,
                    )
                )
            elif kernel.source.kind == "composed_physical":
                field_sources = kernel.source.details.get("field_sources")
                legal_composed_fields = {
                    frozenset({"source_identity", "compiled_artifact_identity"}),
                    frozenset(
                        {
                            "source_identity",
                            "binary_identity",
                            "compiled_artifact_identity",
                        }
                    ),
                }
                if (
                    not isinstance(field_sources, Mapping)
                    or set(field_sources) != set(identities)
                    or frozenset(identities) not in legal_composed_fields
                ):
                    diagnostics.append(
                        _error(
                            "VNEXT_COMPILED_KERNEL_COMPOSED_PROVENANCE_INCOMPLETE",
                            "mixed identities require one exact provenance per field",
                            compiled_kernel_id=kernel.id,
                        )
                    )
                else:
                    owner_checkpoint_ids: set[str] = set()
                    checkpoints_by_id = {
                        checkpoint.id: checkpoint for checkpoint in overlay.checkpoints
                    }
                    expected_composed_ref = (
                        f"composed_physical:{content_digest(field_sources)}"
                    )
                    if kernel.source.source_ref != expected_composed_ref:
                        diagnostics.append(
                            _error(
                                "VNEXT_COMPILED_KERNEL_COMPOSED_SOURCE_REF_MISMATCH",
                                "composed identity source reference must be derived from its exact field provenance",
                                compiled_kernel_id=kernel.id,
                            )
                        )
                    for field, identity in identities.items():
                        child = field_sources[field]
                        allowed_child_kinds = {
                            "source_identity": {"generated_cuda"},
                            "binary_identity": {"binary_metadata"},
                            "compiled_artifact_identity": {
                                "binary_metadata",
                                "runtime_query",
                            },
                        }[field]
                        if (
                            not isinstance(child, Mapping)
                            or child.get("identity") != identity
                            or child.get("kind") not in allowed_child_kinds
                            or type(child.get("checkpoint_id")) is not str
                            or not child.get("source_ref")
                            or not child.get("extractor_id")
                            or not child.get("extractor_version")
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_FIELD_INVALID",
                                    "composed identity provenance is incomplete or inconsistent",
                                    compiled_kernel_id=kernel.id,
                                    identity_field=field,
                                )
                            )
                            continue
                        checkpoint_id = child["checkpoint_id"]
                        checkpoint = checkpoints_by_id.get(checkpoint_id)
                        child_descriptor = (
                            child.get("kind"),
                            child.get("source_ref"),
                            child.get("extractor_id"),
                            child.get("extractor_version"),
                        )
                        if (
                            checkpoint is None
                            or child_descriptor
                            != _physical_source_descriptor(checkpoint.source)
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_OWNER_MISMATCH",
                                    "composed identity field does not match its exact checkpoint owner",
                                    compiled_kernel_id=kernel.id,
                                    identity_field=field,
                                )
                            )
                            continue
                        owner_checkpoint_ids.add(checkpoint_id)
                        expected_ref = (
                            f"generated_cuda:{identity}"
                            if field == "source_identity"
                            else f"binary_metadata:{identity}"
                            if field
                            in {
                                "binary_identity",
                                "compiled_artifact_identity",
                            }
                            and child.get("kind") == "binary_metadata"
                            else None
                        )
                        if (
                            expected_ref is not None
                            and child.get("source_ref") != expected_ref
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_IDENTITY_REF_MISMATCH",
                                    "composed identity value does not match its checkpoint source reference",
                                    compiled_kernel_id=kernel.id,
                                    identity_field=field,
                                )
                            )
                        if child.get("kind") == "runtime_query" and (
                            checkpoint.source.details.get("compiled_artifact_digest")
                            != identity
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_IDENTITY_REF_MISMATCH",
                                    "runtime checkpoint does not own the composed artifact identity",
                                    compiled_kernel_id=kernel.id,
                                    identity_field=field,
                                )
                            )
                    binary_child = field_sources.get("binary_identity")
                    compiled_child = field_sources.get("compiled_artifact_identity")
                    if kernel.binary_identity is not None:
                        if (
                            not isinstance(binary_child, Mapping)
                            or not isinstance(compiled_child, Mapping)
                            or binary_child.get("kind") != "binary_metadata"
                            or compiled_child.get("kind") != "binary_metadata"
                            or binary_child.get("checkpoint_id")
                            != compiled_child.get("checkpoint_id")
                        ):
                            diagnostics.append(
                                _error(
                                    "VNEXT_COMPILED_KERNEL_COMPOSED_ROLE_MISMATCH",
                                    "binary and compiled-artifact identities must share one binary-metadata owner",
                                    compiled_kernel_id=kernel.id,
                                )
                            )
                    elif (
                        not isinstance(compiled_child, Mapping)
                        or compiled_child.get("kind") != "runtime_query"
                    ):
                        diagnostics.append(
                            _error(
                                "VNEXT_COMPILED_KERNEL_COMPOSED_ROLE_MISMATCH",
                                "source plus runtime identity composition requires a runtime-query artifact owner",
                                compiled_kernel_id=kernel.id,
                            )
                        )
                    if len(owner_checkpoint_ids) != 2:
                        diagnostics.append(
                            _error(
                                "VNEXT_COMPILED_KERNEL_COMPOSED_OWNER_COUNT_INVALID",
                                "composed identity requires exactly two distinct checkpoint owners",
                                compiled_kernel_id=kernel.id,
                            )
                        )
            elif expected_fields is None:
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_PROVENANCE_KIND_INVALID",
                        "compiled kernel identity requires generated/binary/runtime/composed provenance",
                        compiled_kernel_id=kernel.id,
                        source_kind=kernel.source.kind,
                    )
                )
            if (
                kernel.binary_identity is not None
                and kernel.compiled_artifact_identity != kernel.binary_identity
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_IDENTITY_CONFLICT",
                        "binary and compiled-artifact identities must agree",
                        compiled_kernel_id=kernel.id,
                    )
                )
            if not _physical_source_owner_ids(kernel.source, overlay.checkpoints):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_KERNEL_IDENTITY_OWNER_MISSING",
                        "compiled identity provenance must match successful checkpoint owners",
                        compiled_kernel_id=kernel.id,
                    )
                )
        physical_sources = (
            *overlay.checkpoints,
            *overlay.occurrence_coverages,
            *overlay.compiled_kernels,
            *overlay.launches,
            *overlay.instruction_groups,
            *overlay.control_groups,
            *overlay.thread_groups,
            *overlay.unknown_groups,
            *overlay.lane_mappings,
            *overlay.transports,
            *overlay.reductions,
            *overlay.memory_allocations,
            *overlay.register_policies,
            *overlay.occupancy,
            *overlay.binding_candidates,
        )
        allowed_physical_sources = {
            "composed_physical",
            "lowering_checkpoint",
            "generated_cuda",
            "binary_metadata",
            "runtime_query",
            "user_assertion",
        }
        for evidence in physical_sources:
            if evidence.source.kind not in allowed_physical_sources:
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_PHYSICAL_PROVENANCE",
                        "physical evidence requires compiler/artifact/runtime-query provenance",
                        evidence_id=evidence.id,
                        source_kind=evidence.source.kind,
                    )
                )
            if not evidence.source.source_ref or not evidence.source.extractor_version:
                diagnostics.append(
                    _error(
                        "VNEXT_UNSOURCED_PHYSICAL_EVIDENCE",
                        "physical evidence requires source reference and extractor version",
                        evidence_id=evidence.id,
                    )
                )
            if not _canonical_composed_physical_source(evidence.source):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPOSED_PHYSICAL_SOURCE_INVALID",
                        "composed physical provenance must have canonical, structured field sources",
                        evidence_id=evidence.id,
                    )
                )
        checkpoint_owned_evidence = (
            *overlay.occurrence_coverages,
            *overlay.launches,
            *overlay.instruction_groups,
            *overlay.control_groups,
            *overlay.thread_groups,
            *overlay.unknown_groups,
            *overlay.lane_mappings,
            *overlay.transports,
            *overlay.reductions,
            *overlay.memory_allocations,
            *overlay.register_policies,
            *overlay.occupancy,
            *overlay.binding_candidates,
        )
        for evidence in checkpoint_owned_evidence:
            if not _physical_source_owner_ids(evidence.source, overlay.checkpoints):
                diagnostics.append(
                    _error(
                        "VNEXT_PHYSICAL_EVIDENCE_OWNER_MISSING",
                        "physical evidence provenance does not match a successful checkpoint owner",
                        evidence_id=evidence.id,
                    )
                )
        for gap in _occurrence_coverage_gaps(bundle):
            if gap == "occurrence_coverage" and overlay.coverage_state != "complete":
                continue
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_OCCURRENCE_COVERAGE_INVALID",
                    "physical executable occurrence coverage is incomplete or inconsistent",
                    gap=gap,
                )
            )
        for gap in _transport_contract_gaps(bundle):
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_TRANSPORT_EVIDENCE_INVALID",
                    "physical transport is not jointly proved by semantic endpoints and an instruction fingerprint",
                    gap=gap,
                )
            )
        for gap in _reduction_contract_gaps(bundle):
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_REDUCTION_EVIDENCE_INVALID",
                    "physical reduction topology is not proved by its operation, fingerprint, and participants",
                    gap=gap,
                )
            )
        for launch in overlay.launches:
            check(
                launch.id,
                "physical_launch_kernel",
                (launch.compiled_kernel_id,),
                compiled_kernel_ids,
            )
        for group in (
            *overlay.instruction_groups,
            *overlay.control_groups,
            *overlay.thread_groups,
        ):
            check(
                group.id,
                "physical_group_kernel",
                (group.compiled_kernel_id,),
                compiled_kernel_ids,
            )
        for group in overlay.unknown_groups:
            check(
                group.id,
                "unknown_group_kernel",
                (group.compiled_kernel_id,),
                compiled_kernel_ids,
            )
        for control_group in overlay.control_groups:
            check(
                control_group.id,
                "paired_physical_control",
                control_group.paired_group_ids,
                all_physical_groups,
            )
        thread_group_ids = {item.id for item in overlay.thread_groups}
        semantic_axis_ids = {item.id for item in tree.axes}
        for lane in overlay.lane_mappings:
            check(
                lane.id,
                "lane_thread_group",
                (lane.thread_group_id,),
                thread_group_ids,
            )
            lane_axis_ids = tuple(axis_id for axis_id, _ in lane.lanes_per_axis)
            check(lane.id, "lane_semantic_axis", lane_axis_ids, semantic_axis_ids)
            if duplicates := _duplicate_ids(lane_axis_ids):
                diagnostics.append(
                    _error(
                        "VNEXT_DUPLICATE_LANE_AXIS",
                        "one physical lane mapping cannot repeat a semantic axis",
                        lane_mapping_id=lane.id,
                        axis_ids=duplicates,
                    )
                )
            if invalid := tuple(
                axis_id
                for axis_id, lane_count in lane.lanes_per_axis
                if not axis_id or axis_id != axis_id.strip() or lane_count <= 0
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_LANE_AXIS_MAPPING",
                        "lane axis ids must be normalized and lane counts positive",
                        lane_mapping_id=lane.id,
                        axis_ids=invalid,
                    )
                )
            if lane.vector_width <= 0:
                diagnostics.append(
                    _error(
                        "VNEXT_INVALID_VECTOR_WIDTH",
                        "physical lane vector width must be positive",
                        lane_mapping_id=lane.id,
                    )
                )
        for transport in overlay.transports:
            check(
                transport.id,
                "transport_semantic",
                transport.semantic_fact_ids,
                semantic_facts,
            )
            check(
                transport.id,
                "transport_physical",
                transport.physical_group_ids,
                all_physical_groups,
            )
        for reduction in overlay.reductions:
            check(
                reduction.id,
                "reduction_operation",
                (reduction.operation_id,),
                operations,
            )
            check(
                reduction.id,
                "reduction_physical",
                reduction.physical_group_ids,
                all_physical_groups,
            )
            check(
                reduction.id,
                "reduction_thread_group",
                reduction.participant_thread_group_ids,
                thread_group_ids,
            )
        allocation_ids = {item.id for item in overlay.memory_allocations}
        buffers = {item.id for item in tree.buffers}
        for allocation in overlay.memory_allocations:
            check(
                allocation.id,
                "allocation_buffer",
                (() if allocation.buffer_id is None else (allocation.buffer_id,)),
                buffers,
            )
            check(
                allocation.id,
                "allocation_reuse",
                allocation.reused_with_allocation_ids,
                allocation_ids,
            )
        for policy in overlay.register_policies:
            check(
                policy.id,
                "register_policy_thread_group",
                (policy.thread_group_id,),
                thread_group_ids,
            )
        for occupancy in overlay.occupancy:
            check(
                occupancy.id,
                "occupancy_kernel",
                (occupancy.compiled_kernel_id,),
                compiled_kernel_ids,
            )
            if occupancy.resident_ctas_per_sm is not None and (
                type(occupancy.resident_ctas_per_sm) is not int
                or occupancy.resident_ctas_per_sm <= 0
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_OCCUPANCY_VALUE_INVALID",
                        "resident CTA occupancy must be a positive exact integer or unknown",
                        occupancy_id=occupancy.id,
                    )
                )
            runtime_owner_ids = {
                checkpoint.id
                for checkpoint in overlay.checkpoints
                if checkpoint.source.kind == "runtime_query"
            }
            occupancy_owner_ids = _physical_source_owner_ids(
                occupancy.source, overlay.checkpoints
            )
            kernel = next(
                (
                    item
                    for item in overlay.compiled_kernels
                    if item.id == occupancy.compiled_kernel_id
                ),
                None,
            )
            runtime_valid = (
                occupancy.source.kind == "runtime_query"
                and bool(occupancy_owner_ids & runtime_owner_ids)
                and kernel is not None
                and occupancy.source.details.get("compiled_artifact_digest")
                == kernel.compiled_artifact_identity
                and occupancy.source.details.get("compiled_kernel_name")
                == kernel.kernel_name
            )
            estimate = occupancy.source.details.get("estimate")
            estimate_valid = (
                occupancy.source.kind == "composed_physical"
                and occupancy.source.extractor_id
                == "adapter.compiled_resource_occupancy"
                and bool(occupancy_owner_ids)
                and isinstance(estimate, Mapping)
                and estimate.get("compiled_kernel_id") == occupancy.compiled_kernel_id
                and kernel is not None
                and occupancy.source.details.get("compiled_artifact_digest")
                == kernel.compiled_artifact_identity
                and occupancy.source.details.get("compiled_kernel_name")
                == kernel.kernel_name
            )
            if not runtime_valid and not estimate_valid:
                diagnostics.append(
                    _error(
                        "VNEXT_OCCUPANCY_RUNTIME_OWNER_INVALID",
                        "compiled occupancy requires a matching runtime query or an auditable compiled-resource estimate",
                        occupancy_id=occupancy.id,
                    )
                )
        for binding in overlay.binding_candidates:
            if binding.kind not in {"candidate", "unknown"}:
                diagnostics.append(
                    _error(
                        "VNEXT_ACCEPTED_BINDING_IN_OVERLAY",
                        "physical overlay may contain only candidate/unknown bindings",
                        binding_id=binding.id,
                        binding_kind=binding.kind,
                    )
                )
            check(
                binding.id,
                "binding_semantic",
                binding.semantic_fact_ids,
                semantic_targets_for_scope(binding.scope),
            )
            check(
                binding.id,
                "binding_physical",
                binding.physical_group_ids,
                physical_targets_for_scope(binding.scope),
            )
            check(
                binding.id,
                "binding_candidate_evidence",
                binding.evidence_ids,
                semantic_facts | derived | raw_physical,
            )
            if not binding.evidence_ids:
                diagnostics.append(
                    _error(
                        "VNEXT_BINDING_CANDIDATE_WITHOUT_EVIDENCE",
                        "physical binding candidate requires input evidence",
                        binding_id=binding.id,
                    )
                )
        completeness_gaps = physical_overlay_completeness_gaps(bundle)
        if overlay.coverage_state == "complete" and completeness_gaps:
            diagnostics.append(
                _error(
                    "VNEXT_FALSE_COMPLETE_PHYSICAL_COVERAGE",
                    "physical coverage cannot be complete with missing/unconsumed evidence",
                    gaps=completeness_gaps,
                )
            )
    constraints = bundle.compiled_constraints
    semantic_dependency_ids = {item.id for item in tree.explicit_dependencies}
    physical_group_ids = set(overlay.all_group_ids()) if overlay is not None else set()
    thread_group_ids = (
        {item.id for item in overlay.thread_groups} if overlay is not None else set()
    )
    if constraints is not None:
        if overlay is None or any(
            not _physical_source_owner_ids(source, overlay.checkpoints)
            for source in constraints.sources
        ):
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_CONSTRAINT_SOURCE_OWNER_MISSING",
                    "compiled constraint provenance must match a successful direct checkpoint owner",
                )
            )
        check(
            "compiled_constraints",
            "compiled_order_input",
            constraints.ordered_input_ids,
            actions | physical_group_ids,
        )
        check(
            "compiled_constraints",
            "compiled_best_effort_input",
            constraints.best_effort_input_ids,
            actions | physical_group_ids,
        )
        check(
            "compiled_constraints",
            "compiled_semantic_dependency",
            constraints.semantic_dependency_ids,
            semantic_dependency_ids,
        )
        check(
            "compiled_constraints",
            "compiled_control",
            constraints.control_fact_ids,
            controls,
        )
        for action_id, thread_group_id in constraints.action_thread_group_assignments:
            check(
                "compiled_constraints",
                "compiled_assignment_action",
                (action_id,),
                actions,
            )
            check(
                "compiled_constraints",
                "compiled_assignment_thread_group",
                (thread_group_id,),
                thread_group_ids,
            )
    resolved = bundle.resolved_schedule
    if resolved is None:
        if bundle.realized_trace is not None:
            diagnostics.append(
                _error(
                    "VNEXT_TRACE_WITHOUT_RESOLVED_GRAPH",
                    "runtime trace phase references require a resolved schedule graph",
                )
            )
        return diagnostics
    if resolved.coverage_state == "complete" and (
        tree.coverage_state != "complete"
        or overlay is None
        or overlay.coverage_state != "complete"
    ):
        diagnostics.append(
            _error(
                "VNEXT_COMPLETE_RESOLUTION_REQUIRES_COMPLETE_INPUTS",
                "complete resolution requires complete semantic and physical inputs",
                semantic_coverage=tree.coverage_state,
                physical_coverage=(
                    "absent" if overlay is None else overlay.coverage_state
                ),
            )
        )
    if resolved.coverage_state == "complete" and (
        resolved.unresolved_action_ids
        or resolved.unresolved_grouping_evidence_ids
        or resolved.unknown_physical_group_ids
        or resolved.unresolved_thread_group_ids
        or resolved.unresolved_binding_candidate_ids
        or resolved.unresolved_carry_fact_ids
        or resolved.unresolved_dependency_evidence_ids
        or resolved.unresolved_graph_hint_ids
        or resolved.unresolved_periodic_loop_ids
        or resolved.unresolved_state_evidence_ids
        or resolved.unresolved_compiled_constraint_ids
        or bundle.unresolved_semantic_fact_ids
        or any(
            item.requested_completion_semantics == "unknown"
            for item in bundle.candidate_actions
        )
        or any(item.payload.status == "unknown" for item in bundle.derived_evidence)
        or any(item.rationale == "unknown" for item in bundle.phase_grouping_evidence)
    ):
        diagnostics.append(
            _error(
                "VNEXT_FALSE_COMPLETE_RESOLVED_COVERAGE",
                "resolved coverage cannot be complete with unresolved semantic/physical facts",
            )
        )
    if resolved.schema_version != VNEXT_SCHEMA_VERSION:
        diagnostics.append(
            _error(
                "VNEXT_RESOLVED_SCHEMA_MISMATCH",
                "resolved graph schema version is not frozen vNext schema",
            )
        )
    if not resolved.resolver_id or not resolved.resolver_version:
        diagnostics.append(
            _error(
                "VNEXT_UNSOURCED_RESOLVED_GRAPH",
                "resolved graph requires resolver identity and version",
            )
        )
    phase_ids = {item.id for item in resolved.phases}
    actor_ids = {item.id for item in resolved.actors}
    actors_by_id = {item.id: item for item in resolved.actors}
    semantic_regions_by_id = {item.id: item for item in tree.regions}
    execution_regions_by_id_for_topology = {
        item.id: item for item in resolved.execution_regions
    }
    semantic_region_owners: dict[str, list[ResolvedExecutionRegion]] = {
        region_id: [] for region_id in semantic_regions_by_id
    }
    for execution_region in resolved.execution_regions:
        for semantic_region_id in execution_region.semantic_region_ids:
            if semantic_region_id in semantic_region_owners:
                semantic_region_owners[semantic_region_id].append(execution_region)
    invalid_semantic_region_coverage = {
        region_id: tuple(item.id for item in owners)
        for region_id, owners in semantic_region_owners.items()
        if len(owners) != 1
    }
    if invalid_semantic_region_coverage:
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_REGION_EXECUTION_COVERAGE",
                "every semantic region must have exactly one execution-region owner",
                region_owners=tuple(sorted(invalid_semantic_region_coverage.items())),
            )
        )
    expected_execution_kind = {
        "kernel": "kernel",
        "sequence": "sequence",
        "loop": "loop",
        "pipelined_loop": "periodic_loop",
        "persistent_loop": "persistent_loop",
        "branch": "branch",
        "actor": "actor",
        "native": "native",
        "operation": "operation",
        "unknown": "unknown",
    }
    unique_semantic_owner = {
        region_id: owners[0]
        for region_id, owners in semantic_region_owners.items()
        if len(owners) == 1
    }
    for semantic_region_id, execution_region in unique_semantic_owner.items():
        semantic_region = semantic_regions_by_id[semantic_region_id]
        if (
            len(execution_region.semantic_region_ids) != 1
            or execution_region.kind != expected_execution_kind[semantic_region.kind]
        ):
            diagnostics.append(
                _error(
                    "VNEXT_SEMANTIC_EXECUTION_REGION_MISMATCH",
                    "semantic-backed execution region must preserve one region and its kind",
                    semantic_region_id=semantic_region_id,
                    execution_region_id=execution_region.id,
                )
            )
        expected_parent_id = (
            None
            if semantic_region.parent_id is None
            or semantic_region.parent_id not in unique_semantic_owner
            else unique_semantic_owner[semantic_region.parent_id].id
        )
        if execution_region.parent_id != expected_parent_id:
            diagnostics.append(
                _error(
                    "VNEXT_SEMANTIC_EXECUTION_PARENT_MISMATCH",
                    "execution-region parent must preserve semantic parent topology",
                    semantic_region_id=semantic_region_id,
                    execution_region_id=execution_region.id,
                    expected_parent_id=expected_parent_id,
                )
            )
        expected_semantic_children = tuple(
            unique_semantic_owner[item].id
            for item in semantic_region.child_ids
            if item in unique_semantic_owner
        )
        actual_semantic_children = tuple(
            child_id
            for child_id in execution_region.child_ids
            if child_id in execution_regions_by_id_for_topology
            and execution_regions_by_id_for_topology[child_id].semantic_region_ids
        )
        if actual_semantic_children != expected_semantic_children:
            diagnostics.append(
                _error(
                    "VNEXT_SEMANTIC_EXECUTION_CHILDREN_MISMATCH",
                    "execution-region children must preserve semantic child topology",
                    semantic_region_id=semantic_region_id,
                    execution_region_id=execution_region.id,
                )
            )
    root_owner = unique_semantic_owner.get(tree.root_region_id)
    if root_owner is not None and resolved.root_execution_region_id != root_owner.id:
        diagnostics.append(
            _error(
                "VNEXT_ROOT_EXECUTION_REGION_MISMATCH",
                "root execution region must own the semantic root",
                expected_region_id=root_owner.id,
                actual_region_id=resolved.root_execution_region_id,
            )
        )
    for execution_region in resolved.execution_regions:
        if execution_region.semantic_region_ids:
            continue
        if (
            execution_region.kind != "physical_only"
            or root_owner is None
            or execution_region.parent_id != root_owner.id
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PHYSICAL_ONLY_REGION",
                    "semantic-free execution regions must be physical-only children of root",
                    execution_region_id=execution_region.id,
                )
            )
    from tilesight_for_tilelang.model.graph.region_projector import project_execution_region_ownership

    expected_region_ownership = project_execution_region_ownership(
        bundle, resolved.phases
    )

    def region_ownership_signature(item: object) -> tuple[object, ...]:
        semantic_region_ids = getattr(item, "semantic_region_ids", None)
        semantic_region_id = (
            item.semantic_region_id
            if semantic_region_ids is None
            else (semantic_region_ids[0] if len(semantic_region_ids) == 1 else None)
        )
        return (
            semantic_region_id,
            tuple(item.phase_ids),
            tuple(item.physical_group_ids),
        )

    expected_region_ownership_counts = Counter(
        region_ownership_signature(item) for item in expected_region_ownership
    )
    actual_region_ownership_counts = Counter(
        region_ownership_signature(item) for item in resolved.execution_regions
    )
    if expected_region_ownership_counts != actual_region_ownership_counts:
        diagnostics.append(
            _error(
                "VNEXT_EXECUTION_REGION_OWNERSHIP_MISMATCH",
                "execution regions must equal the shared phase/physical ownership projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        expected_region_ownership_counts
                        - actual_region_ownership_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_region_ownership_counts
                        - expected_region_ownership_counts
                    ).items()
                ),
            )
        )
    from tilesight_for_tilelang.model.graph.periodic_projector import project_periodic_regions

    periodic_projection = project_periodic_regions(bundle, resolved.phases)
    expected_periodic = periodic_projection.annotations
    execution_region_by_id = {item.id: item for item in resolved.execution_regions}

    def periodic_signature(item: object) -> tuple[object, ...]:
        resolved_region_id = getattr(item, "resolved_region_id", None)
        semantic_region_id = getattr(item, "semantic_region_id", None)
        if resolved_region_id is not None:
            owner = execution_region_by_id.get(resolved_region_id)
            semantic_region_id = (
                owner.semantic_region_ids[0]
                if owner is not None and len(owner.semantic_region_ids) == 1
                else None
            )
        return (
            semantic_region_id,
            tuple(item.semantic_loop_ids),
            item.iterations,
            item.iterations_expr_id,
            item.stages,
            item.boundary_anchor_phase_id,
            tuple(item.selection_evidence_ids),
        )

    expected_periodic_counts = Counter(
        periodic_signature(item) for item in expected_periodic
    )
    actual_periodic_counts = Counter(
        periodic_signature(item) for item in resolved.periodic_annotations
    )
    if expected_periodic_counts != actual_periodic_counts:
        diagnostics.append(
            _error(
                "VNEXT_PERIODIC_PROJECTION_MISMATCH",
                "periodic annotations must equal the shared semantic-loop projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        expected_periodic_counts - actual_periodic_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_periodic_counts - expected_periodic_counts
                    ).items()
                ),
            )
        )
    expected_periodic_regions = {item.semantic_region_id for item in expected_periodic}
    actual_periodic_regions = {
        region.semantic_region_ids[0]
        for region in resolved.execution_regions
        if region.periodic_annotation_id is not None
        and len(region.semantic_region_ids) == 1
    }
    if expected_periodic_regions != actual_periodic_regions:
        diagnostics.append(
            _error(
                "VNEXT_PERIODIC_BACKLINK_PROJECTION_MISMATCH",
                "execution-region periodic backlinks must equal the shared projection",
                expected_regions=tuple(sorted(expected_periodic_regions)),
                actual_regions=tuple(sorted(actual_periodic_regions)),
            )
        )
    if set(resolved.unresolved_periodic_loop_ids) != set(
        periodic_projection.unresolved_loop_ids
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNRESOLVED_PERIODIC_PROJECTION_MISMATCH",
                "unresolved periodic loops must equal the shared projection",
                expected_ids=periodic_projection.unresolved_loop_ids,
                actual_ids=resolved.unresolved_periodic_loop_ids,
            )
        )
    bindings = {item.id for item in resolved.bindings}
    if collisions := tuple(sorted(candidate_bindings & bindings)):
        diagnostics.append(
            _error(
                "VNEXT_BINDING_ID_LAYER_COLLISION",
                "overlay candidates and accepted bindings require distinct IDs",
                binding_ids=collisions,
            )
        )
    compiled_constraint_ids = () if constraints is None else (constraints.id,)
    evidence_ids = (
        semantic_facts
        | derived
        | grouping_evidence
        | physical
        | candidate_bindings
        | hints
        | set(compiled_constraint_ids)
    )
    for label, values in (
        ("phase", tuple(item.id for item in resolved.phases)),
        ("actor", tuple(item.id for item in resolved.actors)),
        ("dependency", tuple(item.id for item in resolved.dependencies)),
        ("state", tuple(item.id for item in resolved.states)),
        ("carry", tuple(item.id for item in resolved.carries)),
        ("pipeline_buffer", tuple(item.id for item in resolved.pipeline_buffers)),
        ("resource_order", tuple(item.id for item in resolved.resource_orders)),
        (
            "compiled_constraint_witness",
            tuple(item.id for item in resolved.compiled_constraint_witnesses),
        ),
        ("binding", tuple(item.id for item in resolved.bindings)),
    ):
        if duplicate := _duplicate_ids(values):
            diagnostics.append(
                _error(
                    "VNEXT_DUPLICATE_RESOLVED_ID",
                    f"resolved {label} ids are not unique",
                    kind=label,
                    ids=duplicate,
                )
            )
    for actor in resolved.actors:
        check(actor.id, "actor_binding", actor.binding_ids, bindings)
        for binding_id in actor.binding_ids:
            binding = next(
                (item for item in resolved.bindings if item.id == binding_id), None
            )
            if binding is not None and binding.scope != "actor":
                diagnostics.append(
                    _error(
                        "VNEXT_ACTOR_BINDING_SCOPE_MISMATCH",
                        "resolved actor may consume only actor-scope bindings",
                        actor_id=actor.id,
                        binding_id=binding_id,
                    )
                )
    actions_by_id = {item.id: item for item in bundle.candidate_actions}
    bindings_by_id = {item.id: item for item in resolved.bindings}
    action_thread_assignments = (
        {} if constraints is None else dict(constraints.action_thread_group_assignments)
    )
    from tilesight_for_tilelang.model.graph.actor_projector import project_phase_actor_bindings

    actor_binding_projection = {
        item.phase_id: item
        for item in project_phase_actor_bindings(
            bundle,
            resolved.phases,
            tuple(item for item in resolved.bindings if item.scope == "actor"),
        )
    }
    from tilesight_for_tilelang.model.graph.phase_projector import project_phase_origins

    phase_origin_projection = {
        item.phase_id: item.semantic_region_ids
        for item in project_phase_origins(bundle, resolved.phases)
    }
    for phase in resolved.phases:
        check(phase.id, "phase_actor", (phase.actor_id,), actor_ids)
        check(phase.id, "phase_region", phase.semantic_region_ids, regions)
        check(phase.id, "phase_action", phase.candidate_action_ids, actions)
        check(
            phase.id,
            "phase_physical",
            phase.physical_group_ids,
            set(overlay.schedulable_group_ids()) if overlay is not None else set(),
        )
        check(phase.id, "phase_binding", phase.binding_ids, bindings)
        check(
            phase.id,
            "phase_grouping_evidence",
            phase.grouping_evidence_ids,
            grouping_evidence,
        )
        if phase.semantic_region_ids != phase_origin_projection[phase.id]:
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_SEMANTIC_ORIGIN_MISMATCH",
                    "phase semantic regions must equal its candidate-action projection",
                    phase_id=phase.id,
                    expected_region_ids=phase_origin_projection[phase.id],
                    actual_region_ids=phase.semantic_region_ids,
                )
            )
        selected_actor = actors_by_id.get(phase.actor_id)
        selected_actor_bindings = tuple(
            bindings_by_id[item]
            for item in (() if selected_actor is None else selected_actor.binding_ids)
            if item in bindings_by_id and bindings_by_id[item].scope == "actor"
        )
        expected_actor = actor_binding_projection[phase.id]
        selected_actor_binding_ids = {item.id for item in selected_actor_bindings}
        # Historical source-only bundles can leave phases generic. A claimed
        # source actor, however, must match the shared semantic proof exactly;
        # it is not a fabricated semantic-to-physical binding.
        historical_unassigned = (
            expected_actor.source_actor_id is not None
            and phase.actor_id == "actor:generic"
            and selected_actor is not None and selected_actor.role == "generic"
            and not selected_actor_binding_ids
        )
        proved_source_actor = (
            expected_actor.source_actor_id is not None
            and phase.actor_id == expected_actor.source_actor_id
            and not selected_actor_binding_ids
        )
        if (selected_actor is not None and selected_actor.role != expected_actor.role
                and not historical_unassigned):
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_ACTOR_ROLE_MISMATCH",
                    "phase actor role must equal the shared actor projection",
                    phase_id=phase.id,
                    actor_id=selected_actor.id,
                    expected_role=expected_actor.role,
                    actual_role=selected_actor.role,
                )
            )
        if expected_actor.binding_id is not None and selected_actor_binding_ids != {
            expected_actor.binding_id
        }:
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_ACTOR_PROJECTION_MISMATCH",
                    "phase actor must preserve the unique binding selected by the shared projector",
                    phase_id=phase.id,
                    expected_binding_id=expected_actor.binding_id,
                    actual_binding_ids=tuple(sorted(selected_actor_binding_ids)),
                )
            )
        if expected_actor.binding_id is None and selected_actor_binding_ids:
            diagnostics.append(
                _error(
                    "VNEXT_NONCANONICAL_PHASE_ACTOR",
                    "phase without a unique applicable actor binding must use the generic actor",
                    phase_id=phase.id,
                    actual_binding_ids=tuple(sorted(selected_actor_binding_ids)),
                )
            )
        if expected_actor.ambiguous:
            if resolved.coverage_state == "complete":
                diagnostics.append(
                    _error(
                        "VNEXT_FALSE_COMPLETE_ACTOR_PROJECTION",
                        "ambiguous phase actor projection requires partial coverage",
                        phase_id=phase.id,
                        binding_ids=expected_actor.applicable_binding_ids,
                    )
                )
            if "VNEXT_PHASE_ACTOR_AMBIGUOUS" not in {
                item.code for item in resolved.diagnostics
            }:
                diagnostics.append(
                    _error(
                        "VNEXT_ACTOR_DIAGNOSTIC_DROPPED",
                        "actor ambiguity must remain explicit in resolved diagnostics",
                        phase_id=phase.id,
                    )
                )
        if selected_actor_bindings:
            actor_semantic_regions = {
                item
                for binding in selected_actor_bindings
                for item in binding.semantic_fact_ids
                if item in regions
            }
            actor_physical_groups = {
                item
                for binding in selected_actor_bindings
                for item in binding.physical_group_ids
            }
            semantic_covers = bool(phase.semantic_region_ids) and all(
                any(
                    actor_region
                    in semantic_region_ancestors(tree.regions, phase_region)
                    for actor_region in actor_semantic_regions
                )
                for phase_region in phase.semantic_region_ids
            )
            assignment_covers = bool(phase.candidate_action_ids) and all(
                action_thread_assignments.get(action_id) in actor_physical_groups
                for action_id in phase.candidate_action_ids
            )
            explicit_covers = bool(phase.candidate_action_ids) and all(
                bool(
                    set(actions_by_id[action_id].candidate_actor_ids).intersection(
                        actor_semantic_regions
                    )
                )
                for action_id in phase.candidate_action_ids
                if action_id in actions_by_id
            )
            if not (semantic_covers or assignment_covers or explicit_covers):
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_ACTOR_OWNERSHIP_MISMATCH",
                        "phase actor must cover every semantic origin or every explicit action assignment",
                        phase_id=phase.id,
                        actor_id=phase.actor_id,
                    )
                )
        elif (selected_actor is not None and selected_actor.role != "generic"
              and not proved_source_actor):
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_ACTOR_WITHOUT_BINDING",
                    "non-generic phase actor requires an accepted binding or exact source-domain proof",
                    phase_id=phase.id,
                    actor_id=phase.actor_id,
                )
            )
        for binding_id in phase.binding_ids:
            binding = bindings_by_id.get(binding_id)
            if binding is not None and binding.scope == "actor":
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_BINDING_SCOPE_MISMATCH",
                        "resolved phase cannot consume an actor-scope binding",
                        phase_id=phase.id,
                        binding_id=binding_id,
                    )
                )
        phase_bindings = tuple(
            bindings_by_id[item]
            for item in phase.binding_ids
            if item in bindings_by_id and bindings_by_id[item].scope != "actor"
        )
        phase_groupings = tuple(
            item
            for item in bundle.phase_grouping_evidence
            if item.id in phase.grouping_evidence_ids
        )
        if any(
            set(item.action_ids) != set(phase.candidate_action_ids)
            for item in phase_groupings
        ):
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_GROUPING_ENDPOINT_MISMATCH",
                    "phase grouping evidence must describe exactly the phase actions",
                    phase_id=phase.id,
                )
            )
        if len(phase.candidate_action_ids) > 1:
            fused_binding = any(
                item.scope == "action"
                and item.kind == "fused"
                and item.confidence > 0.0
                and set(item.semantic_fact_ids) == set(phase.candidate_action_ids)
                for item in phase_bindings
            )
            if not phase_groupings and not fused_binding:
                diagnostics.append(
                    _error(
                        "VNEXT_MULTI_ACTION_PHASE_WITHOUT_GROUPING_EVIDENCE",
                        "multi-action phase requires grouping evidence or fused physical binding",
                        phase_id=phase.id,
                        action_ids=phase.candidate_action_ids,
                    )
                )
        if phase.candidate_action_ids and phase.physical_group_ids:
            action_binding_semantic = {
                item
                for binding in phase_bindings
                if binding.scope == "action"
                for item in binding.semantic_fact_ids
            }
            bound_physical = {
                item
                for binding in phase_bindings
                for item in binding.physical_group_ids
            }
            if missing := tuple(
                sorted(set(phase.candidate_action_ids) - action_binding_semantic)
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_ACTION_WITHOUT_PHYSICAL_BINDING",
                        "each semantic action in a physical phase requires an action binding",
                        phase_id=phase.id,
                        action_ids=missing,
                    )
                )
            if missing := tuple(sorted(set(phase.physical_group_ids) - bound_physical)):
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_PHYSICAL_WITHOUT_SEMANTIC_BINDING",
                        "each physical group in a semantic phase requires a phase binding",
                        phase_id=phase.id,
                        physical_group_ids=missing,
                    )
                )
        phase_action_objects = tuple(
            actions_by_id[item]
            for item in phase.candidate_action_ids
            if item in actions_by_id
        )
        allowed_phase_semantics = {
            "action": set(phase.candidate_action_ids),
            "access": {
                item for action in phase_action_objects for item in action.access_ids
            },
            "control": {
                item for action in phase_action_objects for item in action.control_ids
            },
            "region": set(phase.semantic_region_ids),
        }
        for binding in phase_bindings:
            if binding.scope in allowed_phase_semantics and not set(
                binding.semantic_fact_ids
            ).issubset(allowed_phase_semantics[binding.scope]):
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_BINDING_SEMANTIC_MISMATCH",
                        "phase binding semantic endpoints must belong to the phase",
                        phase_id=phase.id,
                        binding_id=binding.id,
                    )
                )
            phase_physical_ids = set(phase.physical_group_ids)
            binding_physical_ids = set(binding.physical_group_ids)
            physical_relation_valid = (
                bool(phase_physical_ids)
                and phase_physical_ids.issubset(binding_physical_ids)
                if binding.kind == "split"
                else binding_physical_ids.issubset(phase_physical_ids)
            )
            if not physical_relation_valid:
                diagnostics.append(
                    _error(
                        "VNEXT_PHASE_BINDING_PHYSICAL_MISMATCH",
                        "exact/fused binding endpoints must belong to one phase; "
                        "a split phase must own a non-empty endpoint subset",
                        phase_id=phase.id,
                        binding_id=binding.id,
                    )
                )
    for binding in resolved.bindings:
        if binding.kind not in {"exact", "split", "fused"}:
            diagnostics.append(
                _error(
                    "VNEXT_UNACCEPTED_BINDING_IN_RESOLVED_GRAPH",
                    "resolved graph may contain only accepted exact/split/fused bindings",
                    binding_id=binding.id,
                    binding_kind=binding.kind,
                )
            )
        elif binding.confidence <= 0.0:
            diagnostics.append(
                _error(
                    "VNEXT_NONPOSITIVE_ACCEPTED_BINDING_CONFIDENCE",
                    "accepted exact/split/fused binding requires positive confidence",
                    binding_id=binding.id,
                )
            )
        expected_kind = (
            "exact"
            if len(binding.semantic_fact_ids) == len(binding.physical_group_ids) == 1
            else "split"
            if len(binding.semantic_fact_ids) == 1
            and len(binding.physical_group_ids) > 1
            else "fused"
            if len(binding.semantic_fact_ids) > 1
            and len(binding.physical_group_ids) == 1
            else None
        )
        if binding.kind != expected_kind:
            diagnostics.append(
                _error(
                    "VNEXT_BINDING_KIND_ENDPOINT_ARITY_MISMATCH",
                    "accepted binding kind must match its independently proven endpoint arity",
                    binding_id=binding.id,
                    binding_kind=binding.kind,
                    expected_kind=expected_kind,
                )
            )
        check(
            binding.id,
            "resolved_binding_semantic",
            binding.semantic_fact_ids,
            semantic_targets_for_scope(binding.scope),
        )
        check(
            binding.id,
            "resolved_binding_physical",
            binding.physical_group_ids,
            physical_targets_for_scope(binding.scope),
        )
        check(
            binding.id,
            "resolved_binding_evidence",
            binding.evidence_ids,
            evidence_ids,
        )
        if not 0.0 <= binding.confidence <= 1.0:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_BINDING_CONFIDENCE",
                    "resolved binding confidence must be in [0, 1]",
                    binding_id=binding.id,
                )
            )
        if binding.source.kind != "compiled_fact" or not binding.evidence_ids:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PHYSICAL_PROVENANCE",
                    "resolved binding requires resolver provenance and input evidence",
                    binding_id=binding.id,
                    source_kind=binding.source.kind,
                )
            )
        cited_candidate_ids = set(binding.evidence_ids) & candidate_bindings
        if not cited_candidate_ids:
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_BINDING_WITHOUT_CANDIDATE",
                    "accepted binding must cite at least one overlay binding candidate",
                    binding_id=binding.id,
                )
            )
        elif overlay is not None:
            candidates_by_id = {item.id: item for item in overlay.binding_candidates}
            cited = tuple(candidates_by_id[item] for item in cited_candidate_ids)
            if any(
                item.kind != "candidate" or item.confidence <= 0.0 for item in cited
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_ACCEPTED_BINDING_FROM_UNKNOWN_CANDIDATE",
                        "accepted binding may cite only positive binding candidates",
                        binding_id=binding.id,
                        candidate_ids=tuple(sorted(cited_candidate_ids)),
                    )
                )
            semantic_union = {
                fact_id for item in cited for fact_id in item.semantic_fact_ids
            }
            physical_union = {
                fact_id for item in cited for fact_id in item.physical_group_ids
            }
            if any(item.scope != binding.scope for item in cited):
                diagnostics.append(
                    _error(
                        "VNEXT_BINDING_CANDIDATE_SCOPE_MISMATCH",
                        "accepted binding scope must match every cited candidate",
                        binding_id=binding.id,
                        candidate_ids=tuple(sorted(cited_candidate_ids)),
                    )
                )
            if semantic_union != set(
                binding.semantic_fact_ids
            ) or physical_union != set(binding.physical_group_ids):
                diagnostics.append(
                    _error(
                        "VNEXT_BINDING_CANDIDATE_ENDPOINT_MISMATCH",
                        "accepted binding endpoints must equal the union of cited candidates",
                        binding_id=binding.id,
                        candidate_ids=tuple(sorted(cited_candidate_ids)),
                    )
                )
            if not any(
                set(item.semantic_fact_ids) == set(binding.semantic_fact_ids)
                and set(item.physical_group_ids) == set(binding.physical_group_ids)
                for item in cited
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_BINDING_JOINT_WITNESS_MISSING",
                        "accepted binding requires one candidate that independently proves its full relation",
                        binding_id=binding.id,
                        candidate_ids=tuple(sorted(cited_candidate_ids)),
                    )
                )
    physical_groups = (
        set(overlay.schedulable_group_ids()) if overlay is not None else set()
    )
    for region in resolved.execution_regions:
        check(
            region.id,
            "resolved_region_physical",
            region.physical_group_ids,
            physical_groups,
        )
    phases_by_id = {item.id: item for item in resolved.phases}
    explicit_dependencies_by_id = {item.id: item for item in tree.explicit_dependencies}
    derived_dependencies_by_id = {
        item.id: item.payload
        for item in bundle.derived_evidence
        if type(item.payload) is DependencyDerivationEvidence
    }
    accesses_by_id = {item.id: item for item in tree.accesses}
    buffers_by_id = {item.id: item for item in tree.buffers}
    from tilesight_for_tilelang.model.graph.partition import infer_warp_specialized_partitions

    thread_partitions = infer_warp_specialized_partitions(tree)

    def access_thread_owners(region_ids: tuple[str, ...]) -> set[str]:
        return {
            p.actor_key for region_id in region_ids for p in thread_partitions
            if p.region_id in semantic_region_ancestors(tree.regions, region_id)
        }
    candidate_action_order = {
        item.id: index for index, item in enumerate(bundle.candidate_actions)
    }
    candidate_actions_by_access: dict[str, tuple[object, ...]] = {
        access.id: tuple(
            action
            for action in bundle.candidate_actions
            if access.id in action.access_ids
        )
        for access in tree.accesses
    }
    from tilesight_for_tilelang.model.graph.access_relations import AccessRelationIndex, AccessUseIndex

    access_uses = AccessUseIndex(tree)
    access_region_ids = {a.id: access_uses.regions(a.id) for a in tree.accesses}
    access_relations = AccessRelationIndex(tree, access_uses)
    controls_by_id = {item.id: item for item in tree.controls}
    physical_controls_by_id = (
        {item.id: item for item in overlay.control_groups}
        if overlay is not None
        else {}
    )

    def phase_semantic_ids(phase_id: str) -> set[str]:
        phase = phases_by_id.get(phase_id)
        if phase is None:
            return set()
        # Ownership is intentionally narrower than PhaseFactView relevance:
        # referenced buffers/expressions and enclosing context are not owners.
        from tilesight_for_tilelang.model.queries.phases import direct_phase_semantic_ids

        return set(direct_phase_semantic_ids(bundle, phase))

    def access_dependency_is_proven(dependency: ResolvedDependency) -> bool:
        if dependency.kind == "loop_carried":
            return False
        evidence_accesses = tuple(
            accesses_by_id[item]
            for item in dependency.evidence_ids
            if item in accesses_by_id
        )
        if not evidence_accesses:
            return False
        source_ids = phase_semantic_ids(dependency.source_phase_id)
        target_ids = phase_semantic_ids(dependency.target_phase_id)
        source_accesses = tuple(
            item for item in evidence_accesses if item.id in source_ids
        )
        target_accesses = tuple(
            item for item in evidence_accesses if item.id in target_ids
        )
        if not source_accesses or not target_accesses:
            return False
        source_modes: set[str]
        target_modes: set[str]
        if dependency.kind == "read_after_write":
            source_modes = {"write", "read_write", "atomic"}
            target_modes = {"read", "read_write", "atomic"}
        elif dependency.kind == "write_after_read":
            source_modes = {"read", "read_write", "atomic"}
            target_modes = {"write", "read_write", "atomic"}
        elif dependency.kind == "write_after_write":
            source_modes = target_modes = {"write", "read_write", "atomic"}
        else:
            return False

        def access_order_is_proven(source: object, target: object) -> bool:
            source_regions = access_region_ids[source.id]
            target_regions = access_region_ids[target.id]
            buffer = buffers_by_id.get(source.buffer_id)
            source_owners = access_thread_owners(source_regions)
            target_owners = access_thread_owners(target_regions)
            if (
                buffer is not None
                and buffer.scope in {"shared", "dynamic_shared", "tensor_memory"}
                and source.access_kind in {"write", "read_write", "atomic"}
                and target.access_kind in {"read", "read_write", "atomic"}
                and len(source_owners) == len(target_owners) == 1
                and source_owners != target_owners
            ):
                return True
            if len(source_regions) == 1 and len(target_regions) == 1:
                if semantic_region_precedes(
                    tree.regions, source_regions[0], target_regions[0]
                ):
                    return True
                source_ancestors = semantic_region_ancestors(
                    tree.regions, source_regions[0]
                )
                target_ancestors = semantic_region_ancestors(
                    tree.regions, target_regions[0]
                )
                if (
                    source_regions[0] in target_ancestors
                    or target_regions[0] in source_ancestors
                ):
                    preorder = semantic_region_preorder(
                        tree.regions, tree.root_region_id
                    )
                    source_index = preorder.get(source_regions[0])
                    target_index = preorder.get(target_regions[0])
                    if (
                        source_index is not None
                        and target_index is not None
                        and source_index != target_index
                    ):
                        return source_index < target_index
                return False
            # Some access facts are deliberately shared by several semantic
            # operations, so they have no unique region owner.  Candidate
            # actions retain the exact imperative TIR visitor order and their
            # direct phase ownership.  This is the same fallback proof used by
            # dependency_projector; keeping it here makes the postcondition
            # validate the projector's single source of truth.
            source_actions = tuple(
                action
                for action in candidate_actions_by_access[source.id]
                if action.id
                in (() if source_phase is None else source_phase.candidate_action_ids)
            )
            target_actions = tuple(
                action
                for action in candidate_actions_by_access[target.id]
                if action.id
                in (() if target_phase is None else target_phase.candidate_action_ids)
            )
            return any(
                candidate_action_order[left.id] < candidate_action_order[right.id]
                for left in source_actions
                for right in target_actions
            )

        return any(
            source.buffer_id == target.buffer_id
            and access_relations.compare(source.id, target.id).relation != "disjoint"
            and source.access_kind in source_modes
            and target.access_kind in target_modes
            and access_order_is_proven(source, target)
            for source in source_accesses
            for target in target_accesses
        )

    semantic_control_kinds = {
        "barrier": {"barrier", "control"},
        "sync": {"barrier", "control"},
        "token": {"token", "control"},
        "commit": {"token", "control", "program_order"},
        "wait": {"token", "control", "program_order"},
        "fence": {"control", "program_order"},
        "conditional_branch": {"control", "program_order"},
        "persistent_break": {"control", "program_order"},
        "loop_control": {"control", "program_order"},
        "unknown_control": set(),
    }
    physical_control_kinds = {
        "barrier": {"barrier", "control"},
        "sync": {"barrier", "control"},
        "token": {"token", "control"},
        "commit": {"token", "control", "program_order"},
        "wait": {"token", "control", "program_order"},
        "fence": {"control", "program_order"},
        "branch": {"control", "program_order"},
        "loop": {"control", "program_order"},
    }
    execution_regions_by_id = {item.id: item for item in resolved.execution_regions}
    phase_region_owner = {
        phase_id: region.id
        for region in resolved.execution_regions
        for phase_id in region.phase_ids
    }

    def region_subtree_phase_ids(region_id: str) -> set[str]:
        result: set[str] = set()
        pending = [region_id]
        visited: set[str] = set()
        while pending:
            current_id = pending.pop()
            if current_id in visited:
                continue
            visited.add(current_id)
            current = execution_regions_by_id.get(current_id)
            if current is None:
                continue
            result.update(current.phase_ids)
            pending.extend(current.child_ids)
        return result

    def region_subtree_physical_groups(region_id: str) -> set[str]:
        return {
            physical_id
            for phase_id in region_subtree_phase_ids(region_id)
            for physical_id in (
                ()
                if phases_by_id.get(phase_id) is None
                else phases_by_id[phase_id].physical_group_ids
            )
        }

    semantic_loop_region_ids = {item.region_id for item in tree.loops}
    physical_loop_group_ids = {
        item.id for item in physical_controls_by_id.values() if item.kind == "loop"
    }
    verified_loop_region_ids = {
        region.id
        for region in resolved.execution_regions
        if region.kind in {"loop", "periodic_loop", "persistent_loop"}
        and (
            set(region.semantic_region_ids) & semantic_loop_region_ids
            or (
                set(region.physical_group_ids)
                & physical_loop_group_ids
                & region_subtree_physical_groups(region.id)
            )
        )
    }
    for region in resolved.execution_regions:
        if (
            region.kind in {"loop", "periodic_loop", "persistent_loop"}
            and region.id not in verified_loop_region_ids
        ):
            diagnostics.append(
                _error(
                    "VNEXT_UNGROUNDED_RESOLVED_LOOP_REGION",
                    "resolved loop region requires a semantic-loop region or compiled loop-control origin",
                    region_id=region.id,
                )
            )

    def enclosing_loop_regions(phase_id: str) -> set[str]:
        result: set[str] = set()
        current_id = phase_region_owner.get(phase_id)
        visited: set[str] = set()
        while current_id is not None and current_id not in visited:
            visited.add(current_id)
            region = execution_regions_by_id.get(current_id)
            if region is None:
                break
            if region.id in verified_loop_region_ids:
                result.add(region.id)
            current_id = region.parent_id
        return result

    for dependency in resolved.dependencies:
        check(
            dependency.id,
            "dependency_phase",
            (dependency.source_phase_id, dependency.target_phase_id),
            phase_ids,
        )
        check(
            dependency.id, "dependency_evidence", dependency.evidence_ids, evidence_ids
        )
        source_semantics = phase_semantic_ids(dependency.source_phase_id)
        target_semantics = phase_semantic_ids(dependency.target_phase_id)
        source_phase = phases_by_id.get(dependency.source_phase_id)
        target_phase = phases_by_id.get(dependency.target_phase_id)
        source_physical = set(
            () if source_phase is None else source_phase.physical_group_ids
        )
        target_physical = set(
            () if target_phase is None else target_phase.physical_group_ids
        )
        proof_ids = set(
            explicit_dependencies_by_id
            | derived_dependencies_by_id
            | accesses_by_id
            | controls_by_id
            | physical_controls_by_id
        )
        invalid_proof_ids = set(dependency.evidence_ids) - proof_ids
        proof_valid = False
        for evidence_id in dependency.evidence_ids:
            explicit = explicit_dependencies_by_id.get(evidence_id)
            if explicit is not None and (
                explicit.kind == dependency.kind
                and explicit.iteration_distance == dependency.iteration_distance
                and explicit.source_fact_id in source_semantics
                and explicit.target_fact_id in target_semantics
            ):
                proof_valid = True
            derived_dependency = derived_dependencies_by_id.get(evidence_id)
            if derived_dependency is not None and (
                derived_dependency.status == "exact"
                and derived_dependency.dependency_kind == dependency.kind
                and derived_dependency.iteration_distance
                == dependency.iteration_distance
                and set(derived_dependency.source_fact_ids).issubset(source_semantics)
                and set(derived_dependency.target_fact_ids).issubset(target_semantics)
            ):
                proof_valid = True
            control = controls_by_id.get(evidence_id)
            if control is not None and (
                dependency.kind in semantic_control_kinds[control.kind]
                and (
                    (
                        control.id in source_semantics
                        and bool(set(control.paired_control_ids) & target_semantics)
                    )
                    or (
                        control.id in target_semantics
                        and bool(set(control.paired_control_ids) & source_semantics)
                    )
                )
            ):
                proof_valid = True
            physical_control = physical_controls_by_id.get(evidence_id)
            if physical_control is not None and (
                dependency.kind in physical_control_kinds[physical_control.kind]
                and physical_control.id in source_physical
                and any(
                    paired in target_physical
                    for paired in physical_control.paired_group_ids
                )
            ):
                proof_valid = True
        proof_valid = proof_valid or access_dependency_is_proven(dependency)
        if dependency.kind == "loop_carried" and not (
            enclosing_loop_regions(dependency.source_phase_id)
            & enclosing_loop_regions(dependency.target_phase_id)
        ):
            proof_valid = False
        if invalid_proof_ids or not proof_valid:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_DEPENDENCY_PROOF",
                    "dependency evidence must prove kind, endpoints, phases, and distance",
                    dependency_id=dependency.id,
                    invalid_evidence_ids=tuple(sorted(invalid_proof_ids)),
                )
            )
    typed_dependency_evidence_ids = set(explicit_dependencies_by_id) | set(
        derived_dependencies_by_id
    )
    resolved_typed_dependency_evidence_ids = {
        evidence_id
        for dependency in resolved.dependencies
        for evidence_id in dependency.evidence_ids
        if evidence_id in typed_dependency_evidence_ids
    }
    unresolved_typed_dependency_evidence_ids = set(
        resolved.unresolved_dependency_evidence_ids
    )
    consumed_internal_dependency_evidence_ids = set(
        resolved.consumed_internal_dependency_evidence_ids
    )
    if overlap := tuple(
        sorted(
            resolved_typed_dependency_evidence_ids
            & unresolved_typed_dependency_evidence_ids
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_DEPENDENCY_RESOLUTION_OVERLAP",
                "typed dependency evidence cannot be both resolved and unresolved",
                dependency_evidence_ids=overlap,
            )
        )
    if overlap := tuple(
        sorted(
            consumed_internal_dependency_evidence_ids
            & (
                resolved_typed_dependency_evidence_ids
                | unresolved_typed_dependency_evidence_ids
            )
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_INTERNAL_DEPENDENCY_RESOLUTION_OVERLAP",
                "internal dependency evidence cannot also be resolved or unresolved",
                dependency_evidence_ids=overlap,
            )
        )
    if missing := tuple(
        sorted(
            typed_dependency_evidence_ids
            - resolved_typed_dependency_evidence_ids
            - consumed_internal_dependency_evidence_ids
            - unresolved_typed_dependency_evidence_ids
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNACCOUNTED_TYPED_DEPENDENCY",
                "every typed dependency must resolve to an edge or remain explicit",
                dependency_evidence_ids=missing,
            )
        )
    if extra := tuple(
        sorted(unresolved_typed_dependency_evidence_ids - typed_dependency_evidence_ids)
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_UNRESOLVED_DEPENDENCY",
                "unresolved dependency ids must reference typed dependency evidence",
                dependency_evidence_ids=extra,
            )
        )
    if extra := tuple(
        sorted(
            consumed_internal_dependency_evidence_ids - typed_dependency_evidence_ids
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_INTERNAL_DEPENDENCY",
                "internal dependency ids must reference typed dependency evidence",
                dependency_evidence_ids=extra,
            )
        )
    for evidence_id in sorted(consumed_internal_dependency_evidence_ids):
        explicit = explicit_dependencies_by_id.get(evidence_id)
        derived_dependency = derived_dependencies_by_id.get(evidence_id)
        internal_proven = any(
            (
                explicit is not None
                and explicit.source_fact_id in phase_semantic_ids(phase_id)
                and explicit.target_fact_id in phase_semantic_ids(phase_id)
            )
            or (
                derived_dependency is not None
                and derived_dependency.status == "exact"
                and set(derived_dependency.source_fact_ids).issubset(
                    phase_semantic_ids(phase_id)
                )
                and set(derived_dependency.target_fact_ids).issubset(
                    phase_semantic_ids(phase_id)
                )
            )
            for phase_id in phase_ids
        )
        if not internal_proven:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_INTERNAL_DEPENDENCY_PROOF",
                    "internal dependency endpoints must share a direct phase owner",
                    dependency_evidence_id=evidence_id,
                )
            )
    # Re-run the one shared, pure dependency projector as a postcondition.
    # Existing-edge proof alone is insufficient: without this conservation
    # check a consumer could delete a required RAW/control edge and still
    # present a structurally valid, falsely complete graph.
    from tilesight_for_tilelang.model.graph.dependency_projector import project_dependencies, project_pipeline_buffers

    dependency_projection = project_dependencies(bundle, resolved.phases)
    required_dependencies = dependency_projection.dependencies
    required_dependency_diagnostics = dependency_projection.diagnostics
    required_internal_dependency_ids = (
        dependency_projection.consumed_internal_evidence_ids
    )
    required_unresolved_dependency_ids = dependency_projection.unresolved_evidence_ids

    def dependency_signature(item: object) -> tuple[object, ...]:
        return (
            item.source_phase_id,
            item.target_phase_id,
            item.kind,
            item.iteration_distance,
            tuple(sorted(item.evidence_ids)),
        )

    required_dependency_counts = Counter(
        dependency_signature(item) for item in required_dependencies
    )
    actual_dependency_counts = Counter(
        dependency_signature(item) for item in resolved.dependencies
    )
    missing_required_edges = tuple(
        (signature, count)
        for signature, count in (
            required_dependency_counts - actual_dependency_counts
        ).items()
    )
    if missing_required_edges:
        diagnostics.append(
            _error(
                "VNEXT_REQUIRED_DEPENDENCY_DROPPED",
                "resolved graph must conserve every dependency proven by the shared projector",
                dependency_edges=missing_required_edges,
            )
        )
    unexpected_dependency_edges = tuple(
        (signature, count)
        for signature, count in (
            actual_dependency_counts - required_dependency_counts
        ).items()
    )
    if unexpected_dependency_edges:
        diagnostics.append(
            _error(
                "VNEXT_NONCANONICAL_DEPENDENCY_SET",
                "resolved dependencies must equal the canonical shared projection",
                dependency_edges=unexpected_dependency_edges,
            )
        )
    if set(required_internal_dependency_ids) != set(
        resolved.consumed_internal_dependency_evidence_ids
    ):
        diagnostics.append(
            _error(
                "VNEXT_INTERNAL_DEPENDENCY_PROJECTION_MISMATCH",
                "internal dependency accounting must match the shared projector",
                expected_ids=required_internal_dependency_ids,
                actual_ids=resolved.consumed_internal_dependency_evidence_ids,
            )
        )
    if set(required_unresolved_dependency_ids) != set(
        resolved.unresolved_dependency_evidence_ids
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNRESOLVED_DEPENDENCY_PROJECTION_MISMATCH",
                "unresolved dependency accounting must match the shared projector",
                expected_ids=required_unresolved_dependency_ids,
                actual_ids=resolved.unresolved_dependency_evidence_ids,
            )
        )
    required_diagnostic_codes = {item.code for item in required_dependency_diagnostics}
    actual_diagnostic_codes = {item.code for item in resolved.diagnostics}
    if missing_codes := tuple(
        sorted(required_diagnostic_codes - actual_diagnostic_codes)
    ):
        diagnostics.append(
            _error(
                "VNEXT_DEPENDENCY_DIAGNOSTIC_DROPPED",
                "dependency projection diagnostics must remain auditable",
                diagnostic_codes=missing_codes,
            )
        )
    if resolved.coverage_state == "complete" and required_dependency_diagnostics:
        diagnostics.append(
            _error(
                "VNEXT_FALSE_COMPLETE_DEPENDENCY_PROJECTION",
                "resolved coverage cannot be complete while dependency projection has unresolved relations",
                diagnostic_codes=tuple(
                    sorted(item.code for item in required_dependency_diagnostics)
                ),
            )
        )
    zero_distance_adjacency: dict[str, set[str]] = {
        phase_id: set() for phase_id in phase_ids
    }
    zero_distance_indegree = {phase_id: 0 for phase_id in phase_ids}
    for dependency in resolved.dependencies:
        if (
            dependency.iteration_distance != 0
            or dependency.source_phase_id not in phase_ids
            or dependency.target_phase_id not in phase_ids
            or dependency.target_phase_id
            in zero_distance_adjacency[dependency.source_phase_id]
        ):
            continue
        zero_distance_adjacency[dependency.source_phase_id].add(
            dependency.target_phase_id
        )
        zero_distance_indegree[dependency.target_phase_id] += 1
    ready = [
        phase_id for phase_id, degree in zero_distance_indegree.items() if degree == 0
    ]
    visited_count = 0
    while ready:
        phase_id = ready.pop()
        visited_count += 1
        for target_id in zero_distance_adjacency[phase_id]:
            zero_distance_indegree[target_id] -= 1
            if zero_distance_indegree[target_id] == 0:
                ready.append(target_id)
    if visited_count != len(phase_ids):
        diagnostics.append(
            _error(
                "VNEXT_ZERO_DISTANCE_DEPENDENCY_CYCLE",
                "same-iteration resolved dependency graph must be acyclic",
                phase_ids=tuple(
                    sorted(
                        phase_id
                        for phase_id, degree in zero_distance_indegree.items()
                        if degree > 0
                    )
                ),
            )
        )
    execution_region_ids = {item.id for item in resolved.execution_regions}
    state_ids = {item.id for item in resolved.states}
    buffers = {item.id for item in tree.buffers}
    dependency_ids = {item.id for item in resolved.dependencies}
    dependencies_by_id = {item.id: item for item in resolved.dependencies}
    semantic_carries_by_id = {item.id: item for item in tree.carries}
    semantic_loops_by_id = {item.id: item for item in tree.loops}
    derived_states_by_id = {
        item.id: item.payload
        for item in bundle.derived_evidence
        if type(item.payload) is StateDerivationEvidence
    }
    for state in resolved.states:
        check(state.id, "state_region", (state.region_id,), execution_region_ids)
        check(state.id, "state_phase", state.phase_ids, phase_ids)
        check(state.id, "state_semantic", state.semantic_fact_ids, semantic_facts)
        check(state.id, "state_evidence", state.evidence_ids, evidence_ids)
        state_phase_semantics = {
            fact_id
            for phase_id in state.phase_ids
            for fact_id in phase_semantic_ids(phase_id)
        }
        if not set(state.semantic_fact_ids).issubset(state_phase_semantics):
            diagnostics.append(
                _error(
                    "VNEXT_STATE_PHASE_SEMANTIC_MISMATCH",
                    "resolved state facts must belong to its owning phases",
                    state_id=state.id,
                )
            )
        if not set(state.phase_ids).issubset(region_subtree_phase_ids(state.region_id)):
            diagnostics.append(
                _error(
                    "VNEXT_STATE_REGION_PHASE_MISMATCH",
                    "resolved state phases must belong to the state region subtree",
                    state_id=state.id,
                )
            )
        state_proven = False
        for evidence_id in state.evidence_ids:
            payload = derived_states_by_id.get(evidence_id)
            if (
                payload is not None
                and payload.status == "exact"
                and set(payload.state_access_ids) == set(state.semantic_fact_ids)
            ):
                common_state_loops = set.intersection(
                    *(enclosing_loop_regions(phase_id) for phase_id in state.phase_ids)
                )
                loop_binding_valid = all(
                    semantic_loop_id in semantic_loops_by_id
                    and any(
                        semantic_loops_by_id[semantic_loop_id].region_id
                        in execution_regions_by_id[region_id].semantic_region_ids
                        for region_id in common_state_loops
                    )
                    for semantic_loop_id in payload.semantic_loop_ids
                )
                if loop_binding_valid:
                    state_proven = True
            semantic_carry = semantic_carries_by_id.get(evidence_id)
            if semantic_carry is not None and set(
                semantic_carry.state_access_ids
            ) == set(state.semantic_fact_ids):
                semantic_loop = semantic_loops_by_id.get(semantic_carry.loop_id)
                common_state_loops = set.intersection(
                    *(enclosing_loop_regions(phase_id) for phase_id in state.phase_ids)
                )
                if semantic_loop is not None and any(
                    semantic_loop.region_id
                    in execution_regions_by_id[region_id].semantic_region_ids
                    for region_id in common_state_loops
                ):
                    state_proven = True
        if not state_proven:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_STATE_PROOF",
                    "resolved state requires typed state-derivation or semantic-carry proof",
                    state_id=state.id,
                )
            )
    from tilesight_for_tilelang.model.graph.state_projector import project_derived_states

    state_projection = project_derived_states(bundle, resolved.phases)
    resolved_derived_state_ids = {
        evidence_id
        for state in resolved.states
        for evidence_id in state.evidence_ids
        if evidence_id in derived_states_by_id
    }
    unresolved_derived_state_ids = set(resolved.unresolved_state_evidence_ids)
    if overlap := tuple(
        sorted(resolved_derived_state_ids & unresolved_derived_state_ids)
    ):
        diagnostics.append(
            _error(
                "VNEXT_STATE_EVIDENCE_RESOLUTION_OVERLAP",
                "derived state evidence cannot be both resolved and unresolved",
                evidence_ids=overlap,
            )
        )
    expected_resolved_state_ids = {item.evidence_id for item in state_projection.states}
    if resolved_derived_state_ids != expected_resolved_state_ids:
        diagnostics.append(
            _error(
                "VNEXT_DERIVED_STATE_PROJECTION_MISMATCH",
                "resolved derived-state evidence must equal the shared projection",
                expected_ids=tuple(sorted(expected_resolved_state_ids)),
                actual_ids=tuple(sorted(resolved_derived_state_ids)),
            )
        )
    if unresolved_derived_state_ids != set(state_projection.unresolved_evidence_ids):
        diagnostics.append(
            _error(
                "VNEXT_UNRESOLVED_STATE_PROJECTION_MISMATCH",
                "unresolved state evidence must equal the shared projection",
                expected_ids=state_projection.unresolved_evidence_ids,
                actual_ids=resolved.unresolved_state_evidence_ids,
            )
        )
    for projected in state_projection.states:
        expected_region = unique_semantic_owner.get(projected.semantic_region_id)
        matches = tuple(
            state
            for state in resolved.states
            if projected.evidence_id in state.evidence_ids
            and expected_region is not None
            and state.region_id == expected_region.id
            and set(state.phase_ids) == set(projected.phase_ids)
            and set(state.semantic_fact_ids) == set(projected.semantic_fact_ids)
        )
        if len(matches) != 1:
            diagnostics.append(
                _error(
                    "VNEXT_DERIVED_STATE_ENDPOINT_MISMATCH",
                    "derived state evidence must map to one state with canonical region, phases, and accesses",
                    evidence_id=projected.evidence_id,
                )
            )
    for carry in resolved.carries:
        check(carry.id, "carry_state", (carry.state_id,), state_ids)
        check(
            carry.id,
            "carry_phase",
            (carry.source_phase_id, carry.target_phase_id),
            phase_ids,
        )
        check(
            carry.id,
            "carry_evidence",
            carry.evidence_ids,
            evidence_ids | dependency_ids,
        )
        if carry.iteration_distance <= 0:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_RESOLVED_CARRY_DISTANCE",
                    "resolved carry iteration distance must be positive",
                    carry_id=carry.id,
                )
            )
        state = next(
            (item for item in resolved.states if item.id == carry.state_id), None
        )
        if state is None or not {
            carry.source_phase_id,
            carry.target_phase_id,
        }.issubset(set(state.phase_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_CARRY_STATE_PHASE_MISMATCH",
                    "carry endpoints must belong to the referenced state phases",
                    carry_id=carry.id,
                )
            )
        carry_proven = False
        for evidence_id in carry.evidence_ids:
            semantic_carry = semantic_carries_by_id.get(evidence_id)
            semantic_loop = (
                None
                if semantic_carry is None
                else semantic_loops_by_id.get(semantic_carry.loop_id)
            )
            common_loop_regions = enclosing_loop_regions(
                carry.source_phase_id
            ) & enclosing_loop_regions(carry.target_phase_id)
            matching_resolved_loop = semantic_loop is not None and any(
                semantic_loop.region_id
                in execution_regions_by_id[region_id].semantic_region_ids
                for region_id in common_loop_regions
            )
            accesses_inside_semantic_loop = (
                semantic_loop is not None
                and semantic_carry is not None
                and all(
                    access_id in access_region_ids
                    and len(access_region_ids[access_id]) == 1
                    and region_is_within(
                        access_region_ids[access_id][0], semantic_loop.region_id
                    )
                    for access_id in semantic_carry.state_access_ids
                )
            )
            source_write_buffers = {
                accesses_by_id[access_id].buffer_id
                for access_id in (
                    () if semantic_carry is None else semantic_carry.state_access_ids
                )
                if access_id in accesses_by_id
                and access_id in phase_semantic_ids(carry.source_phase_id)
                and accesses_by_id[access_id].access_kind
                in {"write", "read_write", "atomic"}
            }
            target_read_buffers = {
                accesses_by_id[access_id].buffer_id
                for access_id in (
                    () if semantic_carry is None else semantic_carry.state_access_ids
                )
                if access_id in accesses_by_id
                and access_id in phase_semantic_ids(carry.target_phase_id)
                and accesses_by_id[access_id].access_kind
                in {"read", "read_write", "atomic"}
            }
            endpoint_accesses_match = bool(source_write_buffers & target_read_buffers)
            endpoint_controls_match = (
                semantic_carry is not None
                and (
                    semantic_carry.source_control_id is None
                    or semantic_carry.source_control_id
                    in phase_semantic_ids(carry.source_phase_id)
                )
                and (
                    semantic_carry.target_control_id is None
                    or semantic_carry.target_control_id
                    in phase_semantic_ids(carry.target_phase_id)
                )
            )
            if (
                semantic_carry is not None
                and state is not None
                and semantic_carry.iteration_distance == carry.iteration_distance
                and set(semantic_carry.state_access_ids).issubset(
                    set(state.semantic_fact_ids)
                )
                and matching_resolved_loop
                and accesses_inside_semantic_loop
                and endpoint_accesses_match
                and endpoint_controls_match
            ):
                carry_proven = True
        if not (
            carry_proven
            and enclosing_loop_regions(carry.source_phase_id)
            & enclosing_loop_regions(carry.target_phase_id)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_CARRY_PROOF",
                    "resolved carry requires matching typed semantic state-carry proof in a verified loop",
                    carry_id=carry.id,
                )
            )
    unresolved_carry_ids = set(resolved.unresolved_carry_fact_ids)
    semantic_carry_ids = set(semantic_carries_by_id)
    resolved_carry_ids = {
        evidence_id
        for carry in resolved.carries
        for evidence_id in carry.evidence_ids
        if evidence_id in semantic_carry_ids
    }
    if overlap := tuple(sorted(resolved_carry_ids & unresolved_carry_ids)):
        diagnostics.append(
            _error(
                "VNEXT_CARRY_RESOLUTION_OVERLAP",
                "semantic carry cannot be both resolved and unresolved",
                carry_fact_ids=overlap,
            )
        )
    if missing := tuple(
        sorted(semantic_carry_ids - resolved_carry_ids - unresolved_carry_ids)
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNACCOUNTED_SEMANTIC_CARRY",
                "every semantic carry must resolve to edges or remain explicit",
                carry_fact_ids=missing,
            )
        )
    if extra := tuple(sorted(unresolved_carry_ids - semantic_carry_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_UNRESOLVED_CARRY",
                "unresolved carry ids must reference semantic carry facts",
                carry_fact_ids=extra,
            )
        )
    for semantic_carry_id in sorted(resolved_carry_ids):
        semantic_carry = semantic_carries_by_id[semantic_carry_id]
        related = tuple(
            carry
            for carry in resolved.carries
            if semantic_carry_id in carry.evidence_ids
        )
        covered_source_access_ids = {
            access_id
            for carry in related
            for access_id in semantic_carry.source_write_access_ids
            if access_id in phase_semantic_ids(carry.source_phase_id)
        }
        covered_target_access_ids = {
            access_id
            for carry in related
            for access_id in semantic_carry.target_read_access_ids
            if access_id in phase_semantic_ids(carry.target_phase_id)
        }
        if covered_source_access_ids != set(
            semantic_carry.source_write_access_ids
        ) or covered_target_access_ids != set(semantic_carry.target_read_access_ids):
            diagnostics.append(
                _error(
                    "VNEXT_SEMANTIC_CARRY_ENDPOINTS_DROPPED",
                    "resolved carry edges must conserve every typed source and target endpoint",
                    carry_fact_id=semantic_carry_id,
                    covered_source_access_ids=tuple(sorted(covered_source_access_ids)),
                    covered_target_access_ids=tuple(sorted(covered_target_access_ids)),
                )
            )
    from tilesight_for_tilelang.model.graph.state_projector import project_semantic_carries

    semantic_carry_projection = project_semantic_carries(bundle, resolved.phases)
    semantic_carry_fact_ids = {item.id for item in tree.carries}

    def expected_semantic_state_signature(item: object) -> tuple[object, ...]:
        return (
            item.carry_fact_id,
            item.semantic_region_id,
            tuple(item.phase_ids),
            tuple(item.semantic_fact_ids),
        )

    def actual_semantic_state_signatures(
        item: object,
    ) -> tuple[tuple[object, ...], ...]:
        owner = execution_regions_by_id.get(item.region_id)
        semantic_region_id = (
            owner.semantic_region_ids[0]
            if owner is not None and len(owner.semantic_region_ids) == 1
            else None
        )
        carry_evidence_ids = tuple(
            evidence_id
            for evidence_id in item.evidence_ids
            if evidence_id in semantic_carry_fact_ids
        )
        return tuple(
            (
                evidence_id,
                semantic_region_id,
                tuple(item.phase_ids),
                tuple(item.semantic_fact_ids),
            )
            for evidence_id in carry_evidence_ids
        )

    expected_semantic_state_counts = Counter(
        expected_semantic_state_signature(item)
        for item in semantic_carry_projection.states
    )
    actual_semantic_state_counts = Counter(
        signature
        for state in resolved.states
        for signature in actual_semantic_state_signatures(state)
    )
    if expected_semantic_state_counts != actual_semantic_state_counts:
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_STATE_PROJECTION_MISMATCH",
                "semantic-carry-backed states must equal the shared projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        expected_semantic_state_counts - actual_semantic_state_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_semantic_state_counts - expected_semantic_state_counts
                    ).items()
                ),
            )
        )
    states_by_id = {item.id: item for item in resolved.states}

    def semantic_carry_signature(
        carry_fact_id: str,
        source_phase_id: str,
        target_phase_id: str,
        iteration_distance: int,
        state_matches: bool,
    ) -> tuple[object, ...]:
        return (
            carry_fact_id,
            source_phase_id,
            target_phase_id,
            iteration_distance,
            state_matches,
        )

    expected_semantic_carry_counts = Counter(
        semantic_carry_signature(
            item.carry_fact_id,
            item.source_phase_id,
            item.target_phase_id,
            item.iteration_distance,
            True,
        )
        for item in semantic_carry_projection.carries
    )
    actual_semantic_carry_counts = Counter(
        semantic_carry_signature(
            evidence_id,
            carry.source_phase_id,
            carry.target_phase_id,
            carry.iteration_distance,
            evidence_id
            in getattr(states_by_id.get(carry.state_id), "evidence_ids", ()),
        )
        for carry in resolved.carries
        for evidence_id in carry.evidence_ids
        if evidence_id in semantic_carry_fact_ids
    )
    if expected_semantic_carry_counts != actual_semantic_carry_counts:
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_CARRY_PROJECTION_MISMATCH",
                "semantic carry edges must equal the shared endpoint projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        expected_semantic_carry_counts - actual_semantic_carry_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_semantic_carry_counts - expected_semantic_carry_counts
                    ).items()
                ),
            )
        )
    for buffer in resolved.pipeline_buffers:
        check(
            buffer.id, "pipeline_buffer_semantic", buffer.semantic_buffer_ids, buffers
        )
        check(
            buffer.id,
            "pipeline_buffer_phase",
            (*buffer.producer_phase_ids, *buffer.consumer_phase_ids),
            phase_ids,
        )
        check(buffer.id, "pipeline_buffer_evidence", buffer.evidence_ids, evidence_ids)
        evidence_accesses = tuple(
            accesses_by_id[item]
            for item in buffer.evidence_ids
            if item in accesses_by_id
        )
        producer_proven = all(
            any(
                access.buffer_id == buffer_id
                and access.id in phase_semantic_ids(phase_id)
                and access.access_kind in {"write", "read_write", "atomic"}
                for access in evidence_accesses
            )
            for phase_id in buffer.producer_phase_ids
            for buffer_id in buffer.semantic_buffer_ids
        )
        consumer_proven = all(
            any(
                access.buffer_id == buffer_id
                and access.id in phase_semantic_ids(phase_id)
                and access.access_kind in {"read", "read_write", "atomic"}
                for access in evidence_accesses
            )
            for phase_id in buffer.consumer_phase_ids
            for buffer_id in buffer.semantic_buffer_ids
        )
        if not producer_proven or not consumer_proven:
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PIPELINE_BUFFER_PROOF",
                    "pipeline buffer evidence must prove producer writes and consumer reads",
                    pipeline_buffer_id=buffer.id,
                )
            )
    required_pipeline_buffers = project_pipeline_buffers(
        bundle, resolved.phases, resolved.dependencies
    )

    def pipeline_signature(item: object) -> tuple[object, ...]:
        return (
            tuple(sorted(item.semantic_buffer_ids)),
            tuple(sorted(item.producer_phase_ids)),
            tuple(sorted(item.consumer_phase_ids)),
            item.capacity,
            tuple(sorted(item.evidence_ids)),
        )

    required_pipeline_counts = Counter(
        pipeline_signature(item) for item in required_pipeline_buffers
    )
    actual_pipeline_counts = Counter(
        pipeline_signature(item) for item in resolved.pipeline_buffers
    )
    missing_pipeline_buffers = tuple(
        (signature, count)
        for signature, count in (
            required_pipeline_counts - actual_pipeline_counts
        ).items()
    )
    if missing_pipeline_buffers:
        diagnostics.append(
            _error(
                "VNEXT_REQUIRED_PIPELINE_BUFFER_DROPPED",
                "resolved graph must conserve every pipeline buffer proven by shared RAW projection",
                pipeline_buffers=missing_pipeline_buffers,
            )
        )
    unexpected_pipeline_buffers = tuple(
        (signature, count)
        for signature, count in (
            actual_pipeline_counts - required_pipeline_counts
        ).items()
    )
    if unexpected_pipeline_buffers:
        diagnostics.append(
            _error(
                "VNEXT_NONCANONICAL_PIPELINE_BUFFER_SET",
                "resolved pipeline buffers must equal the canonical shared projection",
                pipeline_buffers=unexpected_pipeline_buffers,
            )
        )
    for order in resolved.resource_orders:
        check(order.id, "resource_order_phase", order.phase_ids, phase_ids)
        check(order.id, "resource_order_evidence", order.evidence_ids, evidence_ids)
    from tilesight_for_tilelang.model.graph.hint_projector import project_graph_hints

    hint_projection = project_graph_hints(bundle, resolved.phases)

    def resource_order_signature(item: object) -> tuple[object, ...]:
        return (
            item.resource,
            tuple(item.phase_ids),
            item.policy,
            tuple(
                sorted(
                    (item.hint_id,) if hasattr(item, "hint_id") else item.evidence_ids
                )
            ),
        )

    required_resource_order_counts = Counter(
        resource_order_signature(item) for item in hint_projection.resource_orders
    )
    actual_resource_order_counts = Counter(
        resource_order_signature(item) for item in resolved.resource_orders
    )
    if required_resource_order_counts != actual_resource_order_counts:
        diagnostics.append(
            _error(
                "VNEXT_RESOURCE_ORDER_PROJECTION_MISMATCH",
                "resolved resource orders must equal the accepted-hint projection",
                missing=tuple(
                    (item, count)
                    for item, count in (
                        required_resource_order_counts - actual_resource_order_counts
                    ).items()
                ),
                unexpected=tuple(
                    (item, count)
                    for item, count in (
                        actual_resource_order_counts - required_resource_order_counts
                    ).items()
                ),
            )
        )
    if set(resolved.unresolved_graph_hint_ids) != set(
        hint_projection.unresolved_hint_ids
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNRESOLVED_GRAPH_HINT_PROJECTION_MISMATCH",
                "unresolved graph hints must equal the shared hint projection",
                expected_ids=hint_projection.unresolved_hint_ids,
                actual_ids=resolved.unresolved_graph_hint_ids,
            )
        )
    periodic_hint_evidence = {
        evidence_id
        for annotation in resolved.periodic_annotations
        for evidence_id in annotation.selection_evidence_ids
    }
    if missing := tuple(
        sorted(set(hint_projection.consumed_periodic_hint_ids) - periodic_hint_evidence)
    ):
        diagnostics.append(
            _error(
                "VNEXT_PERIODIC_HINT_DROPPED",
                "resolved periodic annotations must conserve applicable periodic hints",
                hint_ids=missing,
            )
        )
    phase_binding_owners = {
        binding_id: phase.id
        for phase in resolved.phases
        for binding_id in phase.binding_ids
    }
    actor_binding_owners = {
        binding_id: actor.id
        for actor in resolved.actors
        for binding_id in actor.binding_ids
    }
    phase_actor_ids = {phase.id: phase.actor_id for phase in resolved.phases}
    for witness in resolved.compiled_constraint_witnesses:
        check(
            witness.id,
            "compiled_witness_constraint",
            (witness.compiled_constraint_id,),
            set(compiled_constraint_ids),
        )
        check(witness.id, "compiled_witness_phase", witness.phase_ids, phase_ids)
        check(
            witness.id,
            "compiled_witness_dependency",
            witness.supporting_dependency_ids,
            dependency_ids,
        )
        check(
            witness.id,
            "compiled_witness_binding",
            witness.supporting_binding_ids,
            bindings,
        )
        witness_phase_ids = set(witness.phase_ids)
        for dependency_id in witness.supporting_dependency_ids:
            dependency = dependencies_by_id.get(dependency_id)
            if dependency is not None and not {
                dependency.source_phase_id,
                dependency.target_phase_id,
            }.issubset(witness_phase_ids):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_WITNESS_DEPENDENCY_MISMATCH",
                        "witness dependencies must connect witness phases",
                        witness_id=witness.id,
                        dependency_id=dependency_id,
                    )
                )
        witness_actor_ids = {
            phase_actor_ids[item]
            for item in witness_phase_ids
            if item in phase_actor_ids
        }
        for binding_id in witness.supporting_binding_ids:
            if (
                phase_binding_owners.get(binding_id) not in witness_phase_ids
                and actor_binding_owners.get(binding_id) not in witness_actor_ids
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_WITNESS_BINDING_MISMATCH",
                        "witness bindings must belong to witness phases or actors",
                        witness_id=witness.id,
                        binding_id=binding_id,
                    )
                )
    if constraints is not None:
        constraint_witnesses = tuple(
            item
            for item in resolved.compiled_constraint_witnesses
            if constraints.id == item.compiled_constraint_id
        )
        unresolved_constraint = (
            constraints.id in resolved.unresolved_compiled_constraint_ids
        )
        if constraint_witnesses and unresolved_constraint:
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_CONSTRAINT_RESOLUTION_OVERLAP",
                    "compiled constraint cannot be both witnessed and unresolved",
                    constraint_id=constraints.id,
                )
            )
        if len(constraint_witnesses) != 1 and not unresolved_constraint:
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_CONSTRAINT_NOT_RESOLVED",
                    "compiled schedule constraints require exactly one resolved witness",
                    constraint_id=constraints.id,
                    witness_count=len(constraint_witnesses),
                )
            )
        if len(constraint_witnesses) == 1:
            witness = constraint_witnesses[0]
            constrained_inputs = set(
                constraints.ordered_input_ids or constraints.best_effort_input_ids
            )
            assigned_thread_groups = {
                thread_group_id
                for _, thread_group_id in constraints.action_thread_group_assignments
            }
            relevant_binding_support = any(
                binding_id in bindings_by_id
                and bool(
                    constrained_inputs.intersection(
                        {
                            *bindings_by_id[binding_id].semantic_fact_ids,
                            *bindings_by_id[binding_id].physical_group_ids,
                        }
                    )
                    or assigned_thread_groups.intersection(
                        bindings_by_id[binding_id].physical_group_ids
                    )
                )
                for binding_id in witness.supporting_binding_ids
            )
            direct_physical_support = bool(constrained_inputs) and all(
                input_id in physical_group_ids
                and sum(
                    input_id in phase.physical_group_ids for phase in resolved.phases
                )
                == 1
                for input_id in constrained_inputs
            )
            if (
                not witness.supporting_dependency_ids
                and not relevant_binding_support
                and not direct_physical_support
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_WITNESS_UNRELATED_SUPPORT",
                        "compiled witness support must trace to constrained inputs "
                        "through dependencies, bindings, or direct physical phase ownership",
                        constraint_id=constraints.id,
                        witness_id=witness.id,
                    )
                )
        if constraints.order_policy == "fixed" and not unresolved_constraint:
            ordered_phases: list[str] = []
            for input_id in constraints.ordered_input_ids:
                owners = tuple(
                    phase.id
                    for phase in resolved.phases
                    if input_id in phase.candidate_action_ids
                    or input_id in phase.physical_group_ids
                )
                if len(owners) != 1:
                    diagnostics.append(
                        _error(
                            "VNEXT_COMPILED_INPUT_PHASE_AMBIGUOUS",
                            "each fixed compiled input must map to exactly one phase",
                            constraint_id=constraints.id,
                            input_id=input_id,
                            phase_ids=owners,
                        )
                    )
                    continue
                if not ordered_phases or ordered_phases[-1] != owners[0]:
                    ordered_phases.append(owners[0])
            if len(constraint_witnesses) == 1 and (
                constraint_witnesses[0].outcome != "preserved"
                or constraint_witnesses[0].phase_ids != tuple(ordered_phases)
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_FIXED_ORDER_NOT_PRESERVED",
                        "resolved witness must preserve fixed compiled input order",
                        constraint_id=constraints.id,
                        expected_phase_ids=tuple(ordered_phases),
                    )
                )
        elif len(constraint_witnesses) == 1 and not unresolved_constraint:
            expected_phase_ids = {
                phase.id
                for phase in resolved.phases
                for input_id in constraints.best_effort_input_ids
                if input_id in phase.candidate_action_ids
                or input_id in phase.physical_group_ids
            }
            mapped_input_ids = {
                input_id
                for phase in resolved.phases
                for input_id in constraints.best_effort_input_ids
                if input_id in phase.candidate_action_ids
                or input_id in phase.physical_group_ids
            }
            if mapped_input_ids != set(constraints.best_effort_input_ids):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_INPUT_PHASE_AMBIGUOUS",
                        "each best-effort input must map to a resolved phase",
                        constraint_id=constraints.id,
                    )
                )
            if (
                constraint_witnesses[0].outcome != "selected"
                or set(constraint_witnesses[0].phase_ids) != expected_phase_ids
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_BEST_EFFORT_POLICY_MISMATCH",
                        "best-effort witness must select exactly the constrained phases",
                        constraint_id=constraints.id,
                        expected_phase_ids=tuple(sorted(expected_phase_ids)),
                    )
                )
        dependency_evidence = {
            item
            for dependency in resolved.dependencies
            for item in dependency.evidence_ids
        }
        if not unresolved_constraint and (
            missing := tuple(
                sorted(set(constraints.semantic_dependency_ids) - dependency_evidence)
            )
        ):
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_DEPENDENCY_NOT_RESOLVED",
                    "compiled semantic dependencies must remain in resolved dependencies",
                    constraint_id=constraints.id,
                    dependency_ids=missing,
                )
            )
        bound_control_ids = {
            fact_id
            for binding in resolved.bindings
            if binding.scope == "control"
            for fact_id in binding.semantic_fact_ids
        }
        if not unresolved_constraint and (
            missing := tuple(
                sorted(
                    set(constraints.control_fact_ids)
                    - (dependency_evidence | bound_control_ids)
                )
            )
        ):
            diagnostics.append(
                _error(
                    "VNEXT_COMPILED_CONTROL_NOT_RESOLVED",
                    "compiled control constraints must remain in dependencies or bindings",
                    constraint_id=constraints.id,
                    control_ids=missing,
                )
            )
        actors_by_id = {item.id: item for item in resolved.actors}
        for action_id, thread_group_id in constraints.action_thread_group_assignments:
            action_phases = tuple(
                phase
                for phase in resolved.phases
                if action_id in phase.candidate_action_ids
            )
            assigned_thread_groups: set[str] = set()
            for phase in action_phases:
                actor = actors_by_id.get(phase.actor_id)
                if actor is None:
                    continue
                assigned_thread_groups.update(
                    group_id
                    for binding_id in actor.binding_ids
                    if binding_id in bindings_by_id
                    and bindings_by_id[binding_id].scope == "actor"
                    for group_id in bindings_by_id[binding_id].physical_group_ids
                )
            assignment_preserved = thread_group_id in assigned_thread_groups
            if not assignment_preserved:
                diagnostics.append(
                    _error(
                        "VNEXT_COMPILED_THREAD_ASSIGNMENT_NOT_RESOLVED",
                        "compiled action/thread assignment must bind the owning phase actor",
                        constraint_id=constraints.id,
                        action_id=action_id,
                        thread_group_id=thread_group_id,
                    )
                )
    known_compiled_constraint_ids = set() if constraints is None else {constraints.id}
    if extra := tuple(
        sorted(
            set(resolved.unresolved_compiled_constraint_ids)
            - known_compiled_constraint_ids
        )
    ):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_UNRESOLVED_COMPILED_CONSTRAINT",
                "unresolved compiled constraint ids must reference input constraints",
                constraint_ids=extra,
            )
        )
    for periodic in resolved.periodic_annotations:
        check(
            periodic.id,
            "periodic_semantic_loop",
            periodic.semantic_loop_ids,
            {item.id for item in tree.loops},
        )
        check(
            periodic.id,
            "periodic_iterations_expression",
            (
                ()
                if periodic.iterations_expr_id is None
                else (periodic.iterations_expr_id,)
            ),
            {item.id for item in tree.expressions},
        )
        check(
            periodic.id,
            "periodic_boundary_anchor",
            (
                ()
                if periodic.boundary_anchor_phase_id is None
                else (periodic.boundary_anchor_phase_id,)
            ),
            phase_ids,
        )
        check(
            periodic.id,
            "periodic_selection_evidence",
            periodic.selection_evidence_ids,
            evidence_ids,
        )
        periodic_region = next(
            (
                item
                for item in resolved.execution_regions
                if item.id == periodic.resolved_region_id
            ),
            None,
        )
        iteration_expression = next(
            (
                item
                for item in tree.expressions
                if item.id == periodic.iterations_expr_id
            ),
            None,
        )
        if iteration_expression is not None and not (
            iteration_expression.root_kind == "value"
            and iteration_expression.dtype.lower().startswith(("int", "uint"))
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INVALID_PERIODIC_ITERATION_EXPRESSION",
                    "periodic iteration count must be an integer value expression",
                    annotation_id=periodic.id,
                    expression_id=iteration_expression.id,
                )
            )
        if resolved.coverage_state == "complete" and (
            not periodic.semantic_loop_ids
            or periodic.stages is None
            or periodic.boundary_anchor_phase_id is None
            or not periodic.selection_evidence_ids
        ):
            diagnostics.append(
                _error(
                    "VNEXT_INCOMPLETE_PERIODIC_ANNOTATION",
                    "complete periodic resolution requires semantic loop, stages, anchor, and evidence",
                    annotation_id=periodic.id,
                )
            )
        semantic_loops = tuple(
            item for item in tree.loops if item.id in periodic.semantic_loop_ids
        )
        if semantic_loops:
            loop_kinds = {item.loop_kind for item in semantic_loops}
            if loop_kinds == {"persistent"}:
                if (
                    periodic.iterations is not None
                    or periodic.iterations_expr_id is not None
                ):
                    diagnostics.append(
                        _error(
                            "VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH",
                            "persistent periodic annotation must keep its dynamic execution domain",
                            annotation_id=periodic.id,
                        )
                    )
            elif periodic.iterations is None and periodic.iterations_expr_id is None:
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH",
                        "finite/pipelined periodic annotation requires the authoritative iteration count",
                        annotation_id=periodic.id,
                    )
                )
            elif periodic.iterations is not None:
                loop_counts = tuple(item.trip_count for item in semantic_loops)
                if any(item is None for item in loop_counts) or any(
                    item != periodic.iterations for item in loop_counts
                ):
                    diagnostics.append(
                        _error(
                            "VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH",
                            "periodic iterations must equal every authoritative semantic loop count",
                            annotation_id=periodic.id,
                        )
                    )
            elif periodic.iterations_expr_id is not None:
                loop_count_exprs = tuple(
                    item.trip_count_expr_id for item in semantic_loops
                )
                if any(item is None for item in loop_count_exprs) or any(
                    item != periodic.iterations_expr_id for item in loop_count_exprs
                ):
                    diagnostics.append(
                        _error(
                            "VNEXT_PERIODIC_ITERATION_SEMANTIC_MISMATCH",
                            "periodic iteration expression must equal every semantic loop expression",
                            annotation_id=periodic.id,
                        )
                    )
            if any(
                item.pipeline_stages is not None
                and item.pipeline_stages != periodic.stages
                for item in semantic_loops
            ):
                diagnostics.append(
                    _error(
                        "VNEXT_PERIODIC_STAGE_SEMANTIC_MISMATCH",
                        "periodic stages must equal every authoritative semantic loop stage count",
                        annotation_id=periodic.id,
                    )
                )
        anchor_inside = False
        if (
            periodic.boundary_anchor_phase_id is not None
            and periodic_region is not None
        ):
            anchor_region = next(
                (
                    item
                    for item in resolved.execution_regions
                    if periodic.boundary_anchor_phase_id in item.phase_ids
                ),
                None,
            )
            current = anchor_region
            while current is not None:
                if current.id == periodic_region.id:
                    anchor_inside = True
                    break
                current = next(
                    (
                        item
                        for item in resolved.execution_regions
                        if item.id == current.parent_id
                    ),
                    None,
                )
        if (
            periodic.boundary_anchor_phase_id is not None
            and periodic_region is not None
            and not anchor_inside
        ):
            diagnostics.append(
                _error(
                    "VNEXT_PERIODIC_ANCHOR_OUTSIDE_REGION",
                    "periodic boundary anchor must belong to the annotated region",
                    annotation_id=periodic.id,
                    phase_id=periodic.boundary_anchor_phase_id,
                )
            )
    if bundle.realized_trace is not None:
        observed_phase_ids = tuple(
            item[0] for item in bundle.realized_trace.observed_interleaving
        )
        check(
            "realized_trace",
            "trace_phase",
            observed_phase_ids,
            phase_ids,
        )
        if (
            bundle.realized_trace.coverage_state == "complete"
            and set(observed_phase_ids) != phase_ids
        ):
            diagnostics.append(
                _error(
                    "VNEXT_FALSE_COMPLETE_REALIZED_TRACE",
                    "complete realized trace must observe every resolved phase",
                    observed_phase_ids=tuple(sorted(set(observed_phase_ids))),
                    resolved_phase_ids=tuple(sorted(phase_ids)),
                )
            )
    return diagnostics
