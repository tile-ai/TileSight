"""Canonical readiness contracts for semantic work and model input."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

from dataclasses import dataclass, replace

from hashlib import sha256

from math import isfinite

from types import MappingProxyType

from typing import Any, Literal

from .policies import ERROR_CODES, PROBE_BY_SCOPE, RESULT_AXES

from ..core import Diagnostic

from .common import LoweringScope, NumericScope, ReadinessState, SemanticStatus, WorkStatus, TopologyStatus, LaunchStatus, CostStatus, ExecutionStatus, WorkFamily, JsonFields, _require_id, _require_official_id, _require_choice, _require_unique, _freeze_json, _freeze_fields, _field_keys, _STATIC_READINESS_FLAGS
from .facts import DimensionProvenance, FieldProvenance, WorkEvidence, LogicalWorkSpec, AccessProjectionSet, SynchronizationWork, WorkFacet, InterpretedWork, PhaseWorkProjection, WorkAxisOwnership, WorkDomainOwnership, PhaseTopologyCostContext, LoweringEvidenceRecord, LoweringEvidence
from .topology import TopologySummary, SemanticAnalysisReport, ActorAssignment, CostBindingDescriptor, ResourceOrderBinding, PipelineReleaseRequirement, PipelineReleaseBinding, MultiplicityMirror, MultiplicityLedgerEntry, MultiplicityLedger, LaunchModelBinding, LaunchTopologyBinding, SmallTileLatencyBinding, SearchConfigBinding, ResidentFixedOrderBinding, ResidentScheduleBinding, NativeExecutionBinding
from .requests import _CALIBRATION_TARGETS, _calibration_value_valid, CalibrationSlot, CalibrationBinding, LoweringRequestTemplate, LoweringRequest, CalibrationRequirement, NonExecutableIRSummary, StructuralProbeReceipt, _closure_digest, StaticClosureReceipt, TileSightReadinessReport, TileSightReadinessSuite, ReadinessFacts

def _blocker(code: str, message: str, *, category: str = "unsupported") -> Diagnostic:
    return Diagnostic(
        code=code,
        severity="error",
        message=message,
        category=category,
        stage="tilesight_readiness",
        boundary="adapter.lowering.readiness",
    )


def _readiness_closure_issues(facts: ReadinessFacts) -> tuple[str, ...]:
    phases = set(facts.selected_phase_ids)
    issues: list[str] = []
    actor_owners: dict[str, list[str]] = {}
    for actor in facts.actor_assignments:
        for phase in actor.phase_ids:
            actor_owners.setdefault(phase, []).append(actor.actor_id)
    if set(actor_owners) != phases or any(
        len(owners) != 1 for owners in actor_owners.values()
    ):
        issues.append("modeling actors do not cover each selected phase exactly once")
    binding_by_phase = {item.phase_id: item for item in facts.cost_bindings}
    if (
        len(binding_by_phase) != len(facts.cost_bindings)
        or set(binding_by_phase) != phases
    ):
        issues.append(
            "component bindings do not cover each selected phase exactly once"
        )
    requirement_by_phase = {
        item.phase_id: item for item in facts.calibration_requirements
    }
    if (
        len(requirement_by_phase) != len(facts.calibration_requirements)
        or set(requirement_by_phase) != phases
    ):
        issues.append("calibration requirements do not cover selected phases exactly")
    for phase in sorted(set(binding_by_phase) & set(requirement_by_phase)):
        binding = binding_by_phase[phase]
        requirement = requirement_by_phase[phase]
        if (
            requirement.component_id != binding.component_id
            or requirement.calibration_key_fields != binding.calibration_key_fields
            or requirement.logical_resources != binding.logical_resources
            or requirement.context_fields != binding.context_fields
        ):
            issues.append(
                f"calibration requirement disagrees with component for {phase}"
            )
    expected_resources: dict[str, set[str]] = {}
    for binding in facts.cost_bindings:
        for resource in binding.logical_resources:
            expected_resources.setdefault(resource, set()).add(binding.phase_id)
    observed_orders = {item.resource: item for item in facts.resource_orders}
    if len(observed_orders) != len(facts.resource_orders) or (
        set(observed_orders) != set(expected_resources)
    ):
        issues.append("resource-order sequences differ from component resources")
    for resource in sorted(set(observed_orders) & set(expected_resources)):
        order = observed_orders[resource].phase_ids
        if len(order) != len(set(order)) or set(order) != expected_resources[resource]:
            issues.append(f"resource order {resource} does not exactly cover its users")
    summary = facts.non_executable_summary
    if summary is not None:
        if summary.phase_count != len(facts.selected_phase_ids):
            issues.append("summary phase count differs from selected phase IDs")
        if summary.actor_count != len(facts.actor_assignments):
            issues.append("summary actor count differs from actor assignments")
        if summary.dependency_count != len(facts.dependency_ids):
            issues.append("summary dependency count differs from dependency IDs")
        if summary.carry_count != len(facts.carry_ids):
            issues.append("summary carry count differs from carry IDs")
        if summary.pipeline_buffer_count != len(facts.pipeline_buffer_ids):
            issues.append("summary pipeline count differs from pipeline IDs")
        if summary.resource_sequence_count != len(facts.resource_orders):
            issues.append("summary resource count differs from resource orders")
        if summary.multiplicity_entry_count != len(facts.multiplicity_entry_ids):
            issues.append("summary multiplicity count differs from multiplicity IDs")
    return tuple(issues)


def _static_closure_receipt(facts: ReadinessFacts) -> StaticClosureReceipt:
    summary = facts.non_executable_summary
    if summary is None:  # pragma: no cover - guarded by readiness
        raise ValueError("static closure receipt requires a summary")
    actor_coverage = tuple(
        sorted(
            (
                (
                    item.actor_id,
                    item.role,
                    item.phase_ids,
                    item.sequence,
                    item.execution_scope,
                )
                for item in facts.actor_assignments
            ),
            key=lambda item: item[0],
        )
    )
    binding_by_phase = {item.phase_id: item for item in facts.cost_bindings}
    component_coverage = tuple(
        (
            item.phase_id,
            item.component_id,
            item.accepted_work_schema,
            item.logical_resources,
            item.calibration_key_fields,
            item.context_fields,
            item.conflict_policy,
            item.composition_policy,
        )
        for item in (binding_by_phase[phase] for phase in facts.selected_phase_ids)
    )
    resource_order_coverage = tuple(
        sorted(
            (
                (item.resource, item.phase_ids, item.evidence_ids)
                for item in facts.resource_orders
            ),
            key=lambda item: item[0],
        )
    )
    payload = (
        "semantic-lowering-closure/v1",
        facts.selected_phase_ids,
        actor_coverage,
        component_coverage,
        resource_order_coverage,
        tuple(sorted(facts.dependency_ids)),
        tuple(sorted(facts.carry_ids)),
        tuple(sorted(facts.pipeline_buffer_ids)),
        tuple(sorted(facts.multiplicity_entry_ids)),
        summary.structure_fingerprint,
    )
    return StaticClosureReceipt(
        schema_version="semantic-lowering-closure/v1",
        selected_phase_ids=facts.selected_phase_ids,
        actor_coverage=actor_coverage,
        component_coverage=component_coverage,
        resource_order_coverage=resource_order_coverage,
        dependency_ids=tuple(sorted(facts.dependency_ids)),
        carry_ids=tuple(sorted(facts.carry_ids)),
        pipeline_buffer_ids=tuple(sorted(facts.pipeline_buffer_ids)),
        multiplicity_entry_ids=tuple(sorted(facts.multiplicity_entry_ids)),
        actor_count=len(facts.actor_assignments),
        dependency_count=len(facts.dependency_ids),
        carry_count=len(facts.carry_ids),
        pipeline_buffer_count=len(facts.pipeline_buffer_ids),
        resource_sequence_count=len(facts.resource_orders),
        multiplicity_entry_count=len(facts.multiplicity_entry_ids),
        structure_fingerprint=summary.structure_fingerprint,
        closure_digest=_closure_digest(payload),
    )


def validate_tilesight_readiness(
    *, request_id: str, facts: ReadinessFacts
) -> TileSightReadinessReport:
    """Derive readiness without consulting calibration payloads or Timing."""

    blockers = list(facts.blockers)
    failed = (
        "failed" in {facts.semantic_status, facts.work_status, facts.topology_status}
        or facts.static_assembly_status == "failed"
        or facts.official_probe_status == "failed"
    )
    if facts.semantic_status != "complete":
        blockers.append(
            _blocker("DAG_READINESS_SEMANTIC", "semantic facts are incomplete")
        )
    if facts.work_status != "complete":
        blockers.append(
            _blocker("DAG_READINESS_WORK", "Work interpretation is incomplete")
        )
    if facts.topology_status != "complete":
        blockers.append(_blocker("DAG_READINESS_TOPOLOGY", "topology is incomplete"))
    closure_issues = _readiness_closure_issues(facts)
    if closure_issues:
        failed = True
        blockers.extend(
            _blocker("DAG_READINESS_CLOSURE", issue, category="internal")
            for issue in closure_issues
        )
    for name in _STATIC_READINESS_FLAGS:
        if not getattr(facts, name):
            blockers.append(_blocker("DAG_READINESS_STATIC_FIELD", f"{name} is false"))
    template = facts.request_template
    if template is None:
        blockers.append(
            _blocker("DAG_READINESS_REQUEST", "request template is missing")
        )
    else:
        if template.launch_binding is None:
            blockers.append(
                _blocker("DAG_READINESS_LAUNCH", "launch binding is missing")
            )
        else:
            blockers.extend(
                _blocker("DAG_READINESS_LAUNCH", f"launch.{name} is missing")
                for name in template.launch_binding.missing_required_fields()
            )
            blockers.extend(
                _blocker("DAG_READINESS_LAUNCH", issue)
                for issue in template.launch_binding.provenance_issues(template.scope)
            )
            if any(
                type(extent) is not int
                for grid in (
                    template.launch_binding.work_grid,
                    template.launch_binding.physical_grid,
                )
                if grid is not None
                for extent in grid
            ):
                blockers.append(
                    _blocker(
                        "DAG_READINESS_LAUNCH",
                        "official lowering requires concrete launch grids",
                    )
                )
        if template.scope == "full_native":
            if template.native_execution is None:
                blockers.append(
                    _blocker(
                        "DAG_READINESS_EXECUTION", "native execution binding is missing"
                    )
                )
            else:
                blockers.extend(
                    _blocker(
                        "DAG_READINESS_EXECUTION",
                        f"native_execution.{name} is missing",
                    )
                    for name in template.native_execution.missing_required_fields(
                        tuple(item.target_path for item in template.calibration_slots)
                    )
                )
                if template.launch_binding is not None:
                    blockers.extend(
                        _blocker("DAG_READINESS_EXECUTION", issue)
                        for issue in template.native_execution.compatibility_issues(
                            template.launch_binding
                        )
                    )
        expected_probe = PROBE_BY_SCOPE[template.scope]
        if facts.static_assembly_status != "passed":
            blockers.append(
                _blocker("DAG_READINESS_ASSEMBLY", "static assembly has not passed")
            )
        if facts.official_probe_status != expected_probe:
            blockers.append(
                _blocker(
                    "DAG_READINESS_PROBE",
                    "scope-specific official probe has not passed",
                )
            )
        if facts.probe_receipt is None:
            blockers.append(_blocker("DAG_READINESS_PROBE", "probe receipt is missing"))
        if facts.non_executable_summary is None:
            blockers.append(
                _blocker("DAG_READINESS_SUMMARY", "non-executable summary is missing")
            )
        expected_regions = (
            template.periodic_region_ids
            if template.scope == "periodic_dag"
            else (template.root_region_id,)
        )
        consistency_issues: list[str] = []
        if request_id != template.request_id:
            consistency_issues.append("validator request_id differs from the request")
        if facts.selected_region_ids != expected_regions:
            consistency_issues.append("selected regions differ from the request")
        if facts.non_executable_summary is not None:
            if facts.non_executable_summary.scope != template.scope:
                consistency_issues.append("summary scope differs from the request")
            if facts.non_executable_summary.selected_region_ids != expected_regions:
                consistency_issues.append("summary regions differ from the request")
        if facts.probe_receipt is not None:
            if facts.probe_receipt.scope != template.scope:
                consistency_issues.append("probe scope differs from the request")
            if facts.non_executable_summary is not None and (
                facts.probe_receipt.structure_fingerprint
                != facts.non_executable_summary.structure_fingerprint
            ):
                consistency_issues.append("probe fingerprint differs from the summary")
            if facts.non_executable_summary is not None and (
                facts.probe_receipt.phase_count
                != facts.non_executable_summary.phase_count
            ):
                consistency_issues.append("probe phase count differs from the summary")
        if consistency_issues:
            failed = True
            blockers.extend(
                _blocker("DAG_READINESS_INTERNAL_MISMATCH", issue, category="internal")
                for issue in consistency_issues
            )
    if not facts.calibration_requirements:
        blockers.append(
            _blocker("DAG_READINESS_COMPONENT", "calibration requirements are missing")
        )

    probe_ran = facts.official_probe_status in set(PROBE_BY_SCOPE.values())
    if blockers and probe_ran:
        blockers.append(
            _blocker(
                "DAG_READINESS_PROBE_PRECONDITION",
                "official probe ran before static readiness was complete",
                category="internal",
            )
        )

    if blockers:
        return TileSightReadinessReport(
            request_id=request_id,
            readiness="failed" if failed else "not_ready",
            request_template=template,
            requested_scope=None if template is None else template.scope,
            selected_region_ids=facts.selected_region_ids,
            static_assembly_status=facts.static_assembly_status,
            official_probe_status=(
                "failed" if facts.official_probe_status == "failed" else "not_run"
            ),
            calibration_requirements=facts.calibration_requirements,
            non_executable_summary=facts.non_executable_summary,
            probe_receipt=None,
            static_closure_receipt=None,
            evidence=facts.evidence,
            blockers=tuple(blockers),
        )
    requirement_by_phase = {
        item.phase_id: item for item in facts.calibration_requirements
    }
    canonical_requirements = tuple(
        requirement_by_phase[phase] for phase in facts.selected_phase_ids
    )
    return TileSightReadinessReport(
        request_id=request_id,
        readiness="complete_except_cost",
        request_template=template,
        requested_scope=template.scope,
        selected_region_ids=facts.selected_region_ids,
        static_assembly_status="passed",
        official_probe_status=PROBE_BY_SCOPE[template.scope],
        calibration_requirements=canonical_requirements,
        non_executable_summary=facts.non_executable_summary,
        probe_receipt=facts.probe_receipt,
        static_closure_receipt=_static_closure_receipt(facts),
        evidence=facts.evidence,
        blockers=(),
    )

