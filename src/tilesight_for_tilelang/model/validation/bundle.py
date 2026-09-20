"""Canonical model validation bundle definitions."""
from __future__ import annotations

from tilesight_for_tilelang.contracts.core import Diagnostic
from tilesight_for_tilelang.contracts.schema.bundle import AnalysisPlanBundle
from tilesight_for_tilelang.contracts.schema.common import CoverageState
from tilesight_for_tilelang.contracts.schema.common import PostconditionReport
from tilesight_for_tilelang.contracts.schema.common import _collect_type_errors
from tilesight_for_tilelang.contracts.schema.common import _duplicate_ids
from tilesight_for_tilelang.contracts.schema.common import _error
from tilesight_for_tilelang.contracts.schema.common import _invalid_identity_paths
from tilesight_for_tilelang.contracts.schema.validation import validate_domain_layout_physical_separation
from tilesight_for_tilelang.contracts.schema.validation import validate_kernel_plan_purity
from tilesight_for_tilelang.contracts.schema.validation import validate_no_topology_duplication
from tilesight_for_tilelang.model.validation.resolution import _validate_resolution_references


def validate_graph_completeness(bundle: AnalysisPlanBundle) -> PostconditionReport:
    """Conserve semantic actions and physical execution groups in resolution."""

    semantic_report = validate_kernel_plan_purity(bundle.semantic)
    if not semantic_report.valid:
        return semantic_report
    return _validate_graph_completeness(bundle)


def _validate_graph_completeness(bundle: AnalysisPlanBundle) -> PostconditionReport:
    """Validate resolution only after semantic references and cycles are checked."""

    diagnostics: list[Diagnostic] = []
    resolved = bundle.resolved_schedule
    executable_fact_ids = {
        *(item.id for item in bundle.semantic.operations),
        *(item.id for item in bundle.semantic.controls),
        *(item.id for item in bundle.semantic.regions if item.kind == "unknown"),
    }
    opaque_executable_ids = {
        fact_id
        for disposition in bundle.semantic.dispositions
        if disposition.state == "opaque_executable"
        for fact_id in disposition.fact_ids
        if fact_id in executable_fact_ids
    }
    semantic_schedulable_ids = {
        *(item.id for item in bundle.semantic.operations),
        *(item.id for item in bundle.semantic.controls),
        *(item.id for item in bundle.semantic.accesses),
        *opaque_executable_ids,
    }
    candidate_semantic_occurrences = tuple(
        fact_id
        for action in bundle.candidate_actions
        for fact_id in (
            *action.operation_ids,
            *action.control_ids,
            *action.access_ids,
            *(
                item
                for item in action.semantic_region_ids
                if item in opaque_executable_ids
            ),
        )
    )
    candidate_semantic_ids = set(candidate_semantic_occurrences)
    if duplicates := _duplicate_ids(candidate_semantic_occurrences):
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_FACT_IN_MULTIPLE_ACTIONS",
                "one executable semantic fact cannot belong to multiple candidate actions",
                fact_ids=duplicates,
            )
        )
    unresolved_semantic_ids = set(bundle.unresolved_semantic_fact_ids)
    if overlap := tuple(sorted(candidate_semantic_ids & unresolved_semantic_ids)):
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_ACTION_CLASSIFICATION_OVERLAP",
                "semantic facts cannot be both candidate-backed and unresolved",
                fact_ids=overlap,
            )
        )
    accounted_semantic_ids = candidate_semantic_ids | unresolved_semantic_ids
    if missing := tuple(sorted(semantic_schedulable_ids - accounted_semantic_ids)):
        diagnostics.append(
            _error(
                "VNEXT_SEMANTIC_FACT_WITHOUT_ACTION",
                "semantic operation/control/access has no candidate action or unresolved record",
                fact_ids=missing,
            )
        )
    if extra := tuple(sorted(accounted_semantic_ids - semantic_schedulable_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_SEMANTIC_ACTION_FACT",
                "candidate/unresolved classification references non-schedulable facts",
                fact_ids=extra,
            )
        )
    if resolved is None:
        diagnostics.extend(_validate_resolution_references(bundle))
        return PostconditionReport(
            not diagnostics,
            tuple(diagnostics),
            "partial" if not diagnostics else "failed",
        )
    action_ids = {item.id for item in bundle.candidate_actions}
    consumed_actions = set(resolved.consumed_action_ids)
    unresolved_actions = set(resolved.unresolved_action_ids)
    if overlap := tuple(sorted(consumed_actions & unresolved_actions)):
        diagnostics.append(
            _error(
                "VNEXT_ACTION_RESOLUTION_OVERLAP",
                "actions cannot be both consumed and unresolved",
                action_ids=overlap,
            )
        )
    accounted_actions = consumed_actions | unresolved_actions
    if missing := tuple(sorted(action_ids - accounted_actions)):
        diagnostics.append(
            _error(
                "VNEXT_UNACCOUNTED_ACTION",
                "candidate schedule actions disappeared during resolution",
                action_ids=missing,
            )
        )
    if extra := tuple(sorted(accounted_actions - action_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_ACCOUNTED_ACTION",
                "resolved graph accounts for unknown candidate actions",
                action_ids=extra,
            )
        )
    phase_actions = {
        item for phase in resolved.phases for item in phase.candidate_action_ids
    }
    if mismatch := tuple(sorted(consumed_actions ^ phase_actions)):
        diagnostics.append(
            _error(
                "VNEXT_PHASE_ACTION_COVERAGE_MISMATCH",
                "consumed actions must appear in at least one resolved phase",
                action_ids=mismatch,
            )
        )
    duplicate_phase_actions = _duplicate_ids(
        tuple(item for phase in resolved.phases for item in phase.candidate_action_ids)
    )
    bindings_by_id = {item.id: item for item in resolved.bindings}

    def action_has_valid_split_partition(action_id: str) -> bool:
        owners = tuple(
            phase
            for phase in resolved.phases
            if action_id in phase.candidate_action_ids
        )
        if len(owners) < 2:
            return False
        shared_split_ids = set.intersection(
            *(
                {
                    binding_id
                    for binding_id in phase.binding_ids
                    if binding_id in bindings_by_id
                    and bindings_by_id[binding_id].scope == "action"
                    and bindings_by_id[binding_id].kind == "split"
                    and bindings_by_id[binding_id].semantic_fact_ids == (action_id,)
                }
                for phase in owners
            )
        )
        if len(shared_split_ids) != 1:
            return False
        binding = bindings_by_id[next(iter(shared_split_ids))]
        endpoint_sets = tuple(
            set(phase.physical_group_ids) & set(binding.physical_group_ids)
            for phase in owners
        )
        return (
            all(endpoint_sets)
            and not any(
                left & right
                for index, left in enumerate(endpoint_sets)
                for right in endpoint_sets[index + 1 :]
            )
            and set().union(*endpoint_sets) == set(binding.physical_group_ids)
        )

    invalid_duplicate_actions = tuple(
        action_id
        for action_id in duplicate_phase_actions
        if not action_has_valid_split_partition(action_id)
    )
    if invalid_duplicate_actions:
        diagnostics.append(
            _error(
                "VNEXT_ACTION_CONSUMED_MULTIPLE_TIMES",
                "candidate action may span multiple phases only through one exact split partition",
                action_ids=invalid_duplicate_actions,
            )
        )
    grouping_ids = {item.id for item in bundle.phase_grouping_evidence}
    consumed_groupings = set(resolved.consumed_grouping_evidence_ids)
    unresolved_groupings = set(resolved.unresolved_grouping_evidence_ids)
    if overlap := tuple(sorted(consumed_groupings & unresolved_groupings)):
        diagnostics.append(
            _error(
                "VNEXT_GROUPING_EVIDENCE_RESOLUTION_OVERLAP",
                "phase grouping evidence cannot be both consumed and unresolved",
                grouping_evidence_ids=overlap,
            )
        )
    accounted_groupings = consumed_groupings | unresolved_groupings
    if missing := tuple(sorted(grouping_ids - accounted_groupings)):
        diagnostics.append(
            _error(
                "VNEXT_UNACCOUNTED_GROUPING_EVIDENCE",
                "phase grouping evidence must be consumed or explicitly unresolved",
                grouping_evidence_ids=missing,
            )
        )
    if extra := tuple(sorted(accounted_groupings - grouping_ids)):
        diagnostics.append(
            _error(
                "VNEXT_UNKNOWN_ACCOUNTED_GROUPING_EVIDENCE",
                "resolved graph accounts for unknown phase grouping evidence",
                grouping_evidence_ids=extra,
            )
        )
    phase_grouping_occurrences = tuple(
        item for phase in resolved.phases for item in phase.grouping_evidence_ids
    )
    if mismatch := tuple(sorted(consumed_groupings ^ set(phase_grouping_occurrences))):
        diagnostics.append(
            _error(
                "VNEXT_PHASE_GROUPING_COVERAGE_MISMATCH",
                "consumed grouping evidence must appear in exactly one phase",
                grouping_evidence_ids=mismatch,
            )
        )
    if duplicates := _duplicate_ids(phase_grouping_occurrences):
        diagnostics.append(
            _error(
                "VNEXT_GROUPING_EVIDENCE_CONSUMED_MULTIPLE_TIMES",
                "phase grouping evidence cannot belong to multiple phases",
                grouping_evidence_ids=duplicates,
            )
        )
    overlay = bundle.physical_overlay
    if overlay is not None:
        candidate_binding_ids = {item.id for item in overlay.binding_candidates}
        accepted_candidate_refs = {
            evidence_id
            for binding in resolved.bindings
            for evidence_id in binding.evidence_ids
            if evidence_id in candidate_binding_ids
        }
        accepted_candidate_occurrences = tuple(
            evidence_id
            for binding in resolved.bindings
            for evidence_id in binding.evidence_ids
            if evidence_id in candidate_binding_ids
        )
        if duplicates := _duplicate_ids(accepted_candidate_occurrences):
            diagnostics.append(
                _error(
                    "VNEXT_BINDING_CANDIDATE_CONSUMED_MULTIPLE_TIMES",
                    "each binding candidate must be consumed by exactly one accepted binding",
                    binding_ids=duplicates,
                )
            )
        unresolved_candidate_bindings = set(resolved.unresolved_binding_candidate_ids)
        if overlap := tuple(
            sorted(accepted_candidate_refs & unresolved_candidate_bindings)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_BINDING_CANDIDATE_RESOLUTION_OVERLAP",
                    "binding candidate cannot be both accepted and unresolved",
                    binding_ids=overlap,
                )
            )
        accounted_candidate_bindings = (
            accepted_candidate_refs | unresolved_candidate_bindings
        )
        if missing := tuple(
            sorted(candidate_binding_ids - accounted_candidate_bindings)
        ):
            diagnostics.append(
                _error(
                    "VNEXT_UNACCOUNTED_BINDING_CANDIDATE",
                    "overlay binding candidates must be accepted or explicitly unresolved",
                    binding_ids=missing,
                )
            )
        if extra := tuple(sorted(accounted_candidate_bindings - candidate_binding_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_UNKNOWN_ACCOUNTED_BINDING_CANDIDATE",
                    "resolved graph accounts for unknown binding candidates",
                    binding_ids=extra,
                )
            )
        resolved_binding_occurrences = tuple(
            binding_id for actor in resolved.actors for binding_id in actor.binding_ids
        ) + tuple(
            binding_id for phase in resolved.phases for binding_id in phase.binding_ids
        )
        resolved_binding_ids = {item.id for item in resolved.bindings}
        if missing := tuple(
            sorted(resolved_binding_ids - set(resolved_binding_occurrences))
        ):
            diagnostics.append(
                _error(
                    "VNEXT_UNCONSUMED_RESOLVED_BINDING",
                    "accepted bindings must be consumed by an actor or phase",
                    binding_ids=missing,
                )
            )
        duplicate_bindings = _duplicate_ids(resolved_binding_occurrences)
        invalid_duplicate_bindings: list[str] = []
        for binding_id in duplicate_bindings:
            binding = next(
                (item for item in resolved.bindings if item.id == binding_id), None
            )
            phase_owners = tuple(
                phase for phase in resolved.phases if binding_id in phase.binding_ids
            )
            actor_owners = tuple(
                actor for actor in resolved.actors if binding_id in actor.binding_ids
            )
            endpoint_sets = tuple(
                set(phase.physical_group_ids)
                & set(() if binding is None else binding.physical_group_ids)
                for phase in phase_owners
            )
            valid_split_partition = (
                binding is not None
                and binding.kind == "split"
                and binding.scope != "actor"
                and len(phase_owners) >= 2
                and not actor_owners
                and all(endpoint_sets)
                and not any(
                    left & right
                    for index, left in enumerate(endpoint_sets)
                    for right in endpoint_sets[index + 1 :]
                )
                and set().union(*endpoint_sets) == set(binding.physical_group_ids)
            )
            if not valid_split_partition:
                invalid_duplicate_bindings.append(binding_id)
        if invalid_duplicate_bindings:
            diagnostics.append(
                _error(
                    "VNEXT_RESOLVED_BINDING_CONSUMED_MULTIPLE_TIMES",
                    "only a non-actor split binding may have multiple phase owners, "
                    "and those owners must exactly partition its physical endpoints",
                    binding_ids=tuple(invalid_duplicate_bindings),
                )
            )
        physical_ids = set(overlay.schedulable_group_ids())
        consumed_physical = set(resolved.consumed_physical_group_ids)
        unknown_physical = set(resolved.unknown_physical_group_ids)
        if overlap := tuple(sorted(consumed_physical & unknown_physical)):
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_RESOLUTION_OVERLAP",
                    "physical groups cannot be both consumed and unknown",
                    physical_group_ids=overlap,
                )
            )
        accounted_physical = consumed_physical | unknown_physical
        if missing := tuple(sorted(physical_ids - accounted_physical)):
            diagnostics.append(
                _error(
                    "VNEXT_UNACCOUNTED_PHYSICAL_GROUP",
                    "physical execution/control groups disappeared during resolution",
                    physical_group_ids=missing,
                )
            )
        if extra := tuple(sorted(accounted_physical - physical_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_UNKNOWN_ACCOUNTED_PHYSICAL_GROUP",
                    "resolved graph accounts for unknown physical groups",
                    physical_group_ids=extra,
                )
            )
        phase_physical = {
            item for phase in resolved.phases for item in phase.physical_group_ids
        }
        if mismatch := tuple(sorted(consumed_physical ^ phase_physical)):
            diagnostics.append(
                _error(
                    "VNEXT_PHASE_PHYSICAL_COVERAGE_MISMATCH",
                    "consumed physical groups must appear in a resolved phase",
                    physical_group_ids=mismatch,
                )
            )
        duplicate_phase_physical = _duplicate_ids(
            tuple(
                item for phase in resolved.phases for item in phase.physical_group_ids
            )
        )
        if duplicate_phase_physical:
            diagnostics.append(
                _error(
                    "VNEXT_PHYSICAL_GROUP_CONSUMED_MULTIPLE_TIMES",
                    "physical group appears in multiple resolved phases",
                    physical_group_ids=duplicate_phase_physical,
                )
            )
        thread_group_ids = {item.id for item in overlay.thread_groups}
        bindings_by_id = {item.id: item for item in resolved.bindings}
        actor_binding_occurrences = tuple(
            binding_id for actor in resolved.actors for binding_id in actor.binding_ids
        )
        if duplicates := _duplicate_ids(actor_binding_occurrences):
            diagnostics.append(
                _error(
                    "VNEXT_ACTOR_BINDING_CONSUMED_MULTIPLE_TIMES",
                    "accepted actor binding cannot belong to multiple actors",
                    binding_ids=duplicates,
                )
            )
        bound_thread_groups = {
            group_id
            for binding_id in actor_binding_occurrences
            if binding_id in bindings_by_id
            and bindings_by_id[binding_id].scope == "actor"
            for group_id in bindings_by_id[binding_id].physical_group_ids
            if group_id in thread_group_ids
        }
        unresolved_thread_groups = set(resolved.unresolved_thread_group_ids)
        if overlap := tuple(sorted(bound_thread_groups & unresolved_thread_groups)):
            diagnostics.append(
                _error(
                    "VNEXT_THREAD_GROUP_RESOLUTION_OVERLAP",
                    "thread group cannot be both actor-bound and unresolved",
                    thread_group_ids=overlap,
                )
            )
        accounted_thread_groups = bound_thread_groups | unresolved_thread_groups
        if missing := tuple(sorted(thread_group_ids - accounted_thread_groups)):
            diagnostics.append(
                _error(
                    "VNEXT_UNACCOUNTED_THREAD_GROUP",
                    "physical thread groups require actor binding or explicit unresolved state",
                    thread_group_ids=missing,
                )
            )
        if extra := tuple(sorted(accounted_thread_groups - thread_group_ids)):
            diagnostics.append(
                _error(
                    "VNEXT_UNKNOWN_ACCOUNTED_THREAD_GROUP",
                    "resolved graph accounts for unknown thread groups",
                    thread_group_ids=extra,
                )
            )
    diagnostics.extend(_validate_resolution_references(bundle))
    return PostconditionReport(
        not diagnostics,
        tuple(diagnostics),
        resolved.coverage_state if not diagnostics else "failed",
    )


def validate_vnext_bundle(bundle: AnalysisPlanBundle) -> PostconditionReport:
    type_errors = _collect_type_errors(bundle, AnalysisPlanBundle, "bundle")
    if type_errors:
        diagnostic = _error(
            "VNEXT_PARENT_FIELD_TYPE_MISMATCH",
            "bundle fields do not match their frozen dataclass annotations",
            field_paths=tuple(sorted(set(type_errors))),
        )
        return PostconditionReport(False, (diagnostic,), "failed")
    invalid_identity_paths = _invalid_identity_paths(bundle, "bundle")
    identity_report = PostconditionReport(
        not invalid_identity_paths,
        (
            ()
            if not invalid_identity_paths
            else (
                _error(
                    "VNEXT_INVALID_IDENTITY",
                    "contract identities must be non-empty and whitespace-normalized",
                    field_paths=invalid_identity_paths,
                ),
            )
        ),
        "complete" if not invalid_identity_paths else "failed",
    )
    semantic_report = validate_kernel_plan_purity(bundle.semantic)
    reports = (
        identity_report,
        semantic_report,
        validate_no_topology_duplication(bundle.semantic, bundle.resolved_schedule),
        validate_domain_layout_physical_separation(
            bundle.semantic, bundle.physical_overlay
        ),
        *((_validate_graph_completeness(bundle),) if semantic_report.valid else ()),
    )
    embedded_diagnostics = (
        *bundle.semantic.diagnostics,
        *bundle.accepted_hints.diagnostics,
        *(
            ()
            if bundle.physical_overlay is None
            else bundle.physical_overlay.diagnostics
        ),
        *(
            ()
            if bundle.resolved_schedule is None
            else bundle.resolved_schedule.diagnostics
        ),
    )
    diagnostics = (
        *embedded_diagnostics,
        *(item for report in reports for item in report.diagnostics),
    )
    states = tuple(report.effective_coverage_state for report in reports)
    has_error = any(item.severity == "error" for item in diagnostics)
    if "failed" in states and not has_error:
        diagnostics = (
            *diagnostics,
            _error(
                "VNEXT_FAILED_INPUT_COVERAGE",
                "an input stage declared failed coverage without an error diagnostic",
            ),
        )
        has_error = True
    effective: CoverageState = (
        "failed"
        if has_error or "failed" in states
        else "partial"
        if "partial" in states
        else "complete"
    )
    return PostconditionReport(
        not has_error and effective != "failed", diagnostics, effective
    )


def require_valid_vnext_bundle(bundle: AnalysisPlanBundle) -> None:
    report = validate_vnext_bundle(bundle)
    if report.valid:
        return
    ordered = tuple(
        sorted(
            report.diagnostics,
            key=lambda diagnostic: diagnostic.severity != "error",
        )
    )
    message = "; ".join(
        (
            f"{diagnostic.code}: {diagnostic.message} "
            f"(details={dict(diagnostic.details)!r})"
            if diagnostic.severity == "error" and diagnostic.details
            else f"{diagnostic.code}: {diagnostic.message}"
        )
        for diagnostic in ordered
    )
    raise ValueError(f"invalid vNext plan bundle: {message}")
