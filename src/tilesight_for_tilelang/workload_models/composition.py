"""Bind component calibrations and compose phase-local TileSight timings."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ..calibration_registry import CalibrationManifest, CalibrationRegistry
from ..contracts import content_digest
from ..costs import (
    CostCoverageEntry,
    CostCoverageReport,
    PhaseCost,
    PlanWaveContext,
    ResourceCost,
)
from ..facts import AnalysisFactView
from ..models import AnalysisPlanBundle, Diagnostic, SchedulePhasePlan
from .contracts import (
    BindingCandidate,
    CalibrationApplicability,
    CompatibilityConstraints,
    ComponentAnalysisRecord,
    CostEvidence,
    CostProposal,
    WaveExecutionContext,
    WorkloadExecutionKey,
)
from .registry import WorkloadModelRegistry


@dataclass(frozen=True)
class CalibrationMatchRecord:
    component_schema: str
    implementation_id: str
    candidate_id: str
    workload_key_digest: str
    status: Literal["exact", "interpolated", "missing"]
    reason: str
    entry_id: str | None = None
    calibration_schema: str | None = None
    calibration_entry_digest: str | None = None
    payload_digest: str | None = None


@dataclass(frozen=True)
class CostBindingPlan:
    facts_digest: str
    component_registry_digest: str
    calibration_pack_id: str
    calibration_manifest_digest: str
    wave: WaveExecutionContext
    component_records: tuple[ComponentAnalysisRecord, ...]
    matches: tuple[CalibrationMatchRecord, ...]
    proposals: tuple[CostProposal, ...]
    diagnostics: tuple[Diagnostic, ...] = ()


@dataclass(frozen=True)
class PhaseCompositionRecord:
    phase_id: str
    status: Literal["resolved", "fallback", "unresolved", "conflict"]
    selected_evidence_ids: tuple[str, ...] = ()
    ignored_evidence_ids: tuple[str, ...] = ()
    fidelity: str = "unknown"
    diagnostics: tuple[Diagnostic, ...] = ()


@dataclass(frozen=True)
class CostCompositionReport:
    facts_digest: str
    records: tuple[PhaseCompositionRecord, ...]
    diagnostics: tuple[Diagnostic, ...] = ()


@dataclass(frozen=True)
class _CandidateAnalysis:
    component: Any = field(compare=False, repr=False)
    implementation_id: str
    candidate: BindingCandidate
    key: WorkloadExecutionKey


@dataclass
class _AuditSink:
    bindings: list[CostBindingPlan] = field(default_factory=list)
    compositions: list[CostCompositionReport] = field(default_factory=list)


def _entry_digest(entry: Any) -> str:
    return content_digest(
        {
            "entry_id": entry.entry_id,
            "component_schema": entry.component_schema,
            "calibration_schema": entry.calibration_schema,
            "key": entry.key,
            "payload_digest": entry.payload_digest,
            "applicability": entry.applicability,
            "projection": entry.projection,
        }
    )


def _wave_context(context: PlanWaveContext) -> WaveExecutionContext:
    wave_kind = context.wave_kind
    if wave_kind not in ("full", "tail", "underfilled"):
        wave_kind = "underfilled"
    return WaveExecutionContext(
        wave_kind=wave_kind,
        wave_index=0,
        physical_sm_count=context.physical_sm_count,
        active_physical_sms=context.active_physical_sms,
        resident_ctas_per_sm=context.resident_work_units_per_slot,
        active_ctas=context.active_logical_slots,
        work_units=context.work_units,
        extensions={"topology": context.topology},
    )


def _actual_applicability(
    base: CalibrationApplicability,
    wave: WaveExecutionContext,
    component_version: str,
) -> CalibrationApplicability:
    compatibility = base.compatibility
    return CalibrationApplicability(
        target_kind=base.target_kind,
        target_arch=base.target_arch,
        sm_clock_mhz=base.sm_clock_mhz,
        sm_clock_tolerance_mhz=base.sm_clock_tolerance_mhz,
        memory_clock_mhz=base.memory_clock_mhz,
        clock_lock_state=base.clock_lock_state,
        power_limit_w=base.power_limit_w,
        resident_ctas_per_sm=wave.resident_ctas_per_sm,
        wave_kind=wave.wave_kind,
        active_ctas=wave.active_ctas,
        compatibility=CompatibilityConstraints(
            adapter_versions=compatibility.adapter_versions,
            tilelang_versions=compatibility.tilelang_versions,
            cuda_versions=compatibility.cuda_versions,
            component_versions=(component_version,),
        ),
        extensions=base.extensions,
    )


class CostComposer:
    """Select evidence deterministically and assemble one ``PhaseCost`` at a time."""

    _SOURCE_RANK = {
        "user_override": 5,
        "measured": 4,
        "projected": 3,
        "capacity": 2,
        "fallback": 1,
    }

    @classmethod
    def _select(
        cls,
        phase_id: str,
        evidence: tuple[CostEvidence, ...],
    ) -> tuple[tuple[CostEvidence, ...], tuple[CostEvidence, ...], tuple[Diagnostic, ...]]:
        grouped: dict[tuple[str, str | None], list[CostEvidence]] = {}
        for item in evidence:
            if phase_id not in item.target_phase_ids:
                continue
            grouped.setdefault((item.timing_component, item.resource), []).append(item)
        selected: list[CostEvidence] = []
        ignored: list[CostEvidence] = []
        diagnostics: list[Diagnostic] = []
        for identity, values in sorted(grouped.items(), key=lambda item: str(item[0])):
            best_rank = max((item.priority, cls._SOURCE_RANK[item.source_kind]) for item in values)
            best = tuple(
                item
                for item in values
                if (item.priority, cls._SOURCE_RANK[item.source_kind]) == best_rank
            )
            if len(best) > 1 and len({item.value_s for item in best}) > 1:
                diagnostics.append(
                    Diagnostic(
                        "COST_EVIDENCE_CONFLICT",
                        "error",
                        f"equal-priority cost evidence conflicts for phase {phase_id}",
                        category="internal",
                        stage="model",
                        details={
                            "timing_component": identity[0],
                            "resource": identity[1],
                            "evidence_ids": tuple(item.evidence_id for item in best),
                        },
                    )
                )
                ignored.extend(values)
                continue
            winner = sorted(best, key=lambda item: item.evidence_id)[0]
            selected.append(winner)
            ignored.extend(item for item in values if item is not winner)
        return tuple(selected), tuple(ignored), tuple(diagnostics)

    @classmethod
    def compose_phase(
        cls,
        phase: SchedulePhasePlan,
        evidence: tuple[CostEvidence, ...],
    ) -> tuple[PhaseCost | None, PhaseCompositionRecord]:
        selected, ignored, diagnostics = cls._select(phase.id, evidence)
        if diagnostics:
            return None, PhaseCompositionRecord(
                phase.id,
                "conflict",
                ignored_evidence_ids=tuple(item.evidence_id for item in ignored),
                diagnostics=diagnostics,
            )
        if not selected:
            return None, PhaseCompositionRecord(phase.id, "unresolved")
        latency_values = [
            item.value_s for item in selected if item.timing_component == "completion_latency"
        ]
        services = {
            item.resource: item
            for item in selected
            if item.timing_component == "resource_service"
        }
        offsets = {
            item.resource: item.value_s
            for item in selected
            if item.timing_component == "resource_offset"
        }
        resources = tuple(
            ResourceCost(resource, item.value_s, offsets.get(resource, 0.0))
            for resource, item in sorted(services.items())
        )
        resource_end = max(
            (item.offset_s + item.service_time_s for item in resources),
            default=0.0,
        )
        latency = max((*latency_values, resource_end), default=0.0)
        if latency <= 0.0:
            return None, PhaseCompositionRecord(phase.id, "unresolved")
        source_kinds = {item.source_kind for item in selected}
        if source_kinds == {"capacity"}:
            fidelity = "resource_capacity_bound"
        elif "capacity" in source_kinds or len(source_kinds) > 1:
            fidelity = "mixed_evidence"
        else:
            fidelity = "exact_workload"
        cost = PhaseCost(
            latency,
            resources,
            fidelity=fidelity,
            source="component evidence",
            metadata={
                "evidence_ids": tuple(item.evidence_id for item in selected),
                "workload_key_digests": tuple(
                    sorted({item.workload_key_digest for item in selected if item.workload_key_digest})
                ),
                "calibration_entry_digests": tuple(
                    sorted({item.calibration_entry_digest for item in selected if item.calibration_entry_digest})
                ),
                "payload_digests": tuple(
                    sorted({item.payload_digest for item in selected if item.payload_digest})
                ),
            },
        )
        return cost, PhaseCompositionRecord(
            phase.id,
            "resolved",
            selected_evidence_ids=tuple(item.evidence_id for item in selected),
            ignored_evidence_ids=tuple(item.evidence_id for item in ignored),
            fidelity=fidelity,
        )


class ContextualCompositeCostOracle:
    """Wave-bound oracle produced from one facts/component/pack snapshot."""

    def __init__(
        self,
        bundle: AnalysisPlanBundle,
        component_registry: WorkloadModelRegistry,
        calibration_registry: CalibrationRegistry,
        calibration_pack: CalibrationManifest,
        applicability: CalibrationApplicability,
        *,
        fallback_oracle: Any | None = None,
        _analyses: tuple[_CandidateAnalysis, ...] | None = None,
        _context: PlanWaveContext | None = None,
        _costs: dict[str, PhaseCost] | None = None,
        _binding_plan: CostBindingPlan | None = None,
        _composition_report: CostCompositionReport | None = None,
        _audit_sink: _AuditSink | None = None,
    ) -> None:
        self.bundle = bundle
        self.component_registry = component_registry
        self.calibration_registry = calibration_registry
        self.calibration_pack = calibration_pack
        self.applicability = applicability
        self.fallback_oracle = fallback_oracle
        self.context = _context
        self._costs = _costs or {}
        self.binding_plan = _binding_plan
        self.composition_report = _composition_report
        self.audit_sink = _audit_sink or _AuditSink()
        self._analyses = _analyses if _analyses is not None else self._find_candidates()
        self._reference_oracle: ContextualCompositeCostOracle | None = None

    def _find_candidates(self) -> tuple[_CandidateAnalysis, ...]:
        facts = AnalysisFactView(self.bundle)
        analyses: list[_CandidateAnalysis] = []
        schemas = tuple(sorted({item.schema_id for item in self.component_registry.registrations()}))
        for schema in schemas:
            component = self.component_registry.resolve(schema)
            registration = self.component_registry.resolve_registration(schema)
            for candidate in component.find_candidates(facts):
                analyses.append(
                    _CandidateAnalysis(
                        component,
                        registration.implementation_id,
                        candidate,
                        component.build_key(candidate),
                    )
                )
        return tuple(sorted(analyses, key=lambda item: (item.candidate.component_schema, item.candidate.candidate_id)))

    @property
    def latest_binding_plan(self) -> CostBindingPlan | None:
        return self.audit_sink.bindings[-1] if self.audit_sink.bindings else self.binding_plan

    @property
    def latest_composition_report(self) -> CostCompositionReport | None:
        return self.audit_sink.compositions[-1] if self.audit_sink.compositions else self.composition_report

    def bind_context(self, context: PlanWaveContext) -> "ContextualCompositeCostOracle":
        wave = _wave_context(context)
        proposals: list[CostProposal] = []
        matches: list[CalibrationMatchRecord] = []
        records: list[ComponentAnalysisRecord] = []
        diagnostics: list[Diagnostic] = []
        for analysis in self._analyses:
            actual = _actual_applicability(
                self.applicability,
                wave,
                analysis.component.schema_version,
            )
            match = self.calibration_registry.match_workload(
                self.calibration_pack,
                analysis.candidate.component_schema,
                analysis.key,
                actual,
            )
            entry = match.entry
            entry_digest = None if entry is None else _entry_digest(entry)
            matches.append(
                CalibrationMatchRecord(
                    analysis.candidate.component_schema,
                    analysis.implementation_id,
                    analysis.candidate.candidate_id,
                    analysis.key.digest,
                    match.status,
                    match.reason,
                    None if entry is None else entry.entry_id,
                    None if entry is None else entry.calibration_schema,
                    entry_digest,
                    None if entry is None else entry.payload_digest,
                )
            )
            resolved_evidence: tuple[CostEvidence, ...] = ()
            if entry is not None:
                registration = self.component_registry.resolve_registration(
                    analysis.candidate.component_schema,
                    calibration_schema=entry.calibration_schema,
                    implementation_id=analysis.implementation_id,
                )
                if entry.calibration_schema not in registration.calibration_schemas:
                    raise ValueError("component registration rejected matched calibration schema")
                observation = analysis.component.decode_calibration(entry)
                proposal = analysis.component.resolve(analysis.candidate, observation, wave)
                resolved_evidence = tuple(
                    replace(
                        item,
                        workload_key_digest=analysis.key.digest,
                        calibration_entry_digest=entry_digest,
                    )
                    for item in proposal.evidence
                )
                proposal = replace(proposal, evidence=resolved_evidence)
                proposals.append(proposal)
            records.append(
                ComponentAnalysisRecord(
                    analysis.candidate.component_schema,
                    analysis.implementation_id,
                    self.bundle.facts_digest,
                    (analysis.candidate.candidate_id,),
                    analysis.candidate.consumed_fact_refs,
                    (analysis.key.digest,),
                    (() if entry_digest is None else (entry_digest,)),
                    tuple(item.evidence_id for item in resolved_evidence),
                    analysis.candidate.diagnostics,
                )
            )
        evidence = tuple(item for proposal in proposals for item in proposal.evidence)
        costs: dict[str, PhaseCost] = {}
        composition_records: list[PhaseCompositionRecord] = []
        for phase in _all_phases(self.bundle):
            cost, record = CostComposer.compose_phase(phase, evidence)
            if cost is None and self.fallback_oracle is not None:
                fallback = (
                    self.fallback_oracle.bind_context(context)
                    if callable(getattr(self.fallback_oracle, "bind_context", None))
                    else self.fallback_oracle
                )
                cost = fallback.try_resolve(phase)
                if cost is not None:
                    record = replace(record, status="fallback", fidelity=cost.fidelity)
            if cost is not None:
                costs[phase.id] = cost
            composition_records.append(record)
        binding = CostBindingPlan(
            self.bundle.facts_digest,
            self.component_registry.snapshot_digest,
            self.calibration_pack.pack_id,
            self.calibration_pack.manifest_digest,
            wave,
            tuple(records),
            tuple(matches),
            tuple(proposals),
            tuple(diagnostics),
        )
        composition = CostCompositionReport(
            self.bundle.facts_digest,
            tuple(composition_records),
            tuple(diagnostics),
        )
        self.audit_sink.bindings.append(binding)
        self.audit_sink.compositions.append(composition)
        return ContextualCompositeCostOracle(
            self.bundle,
            self.component_registry,
            self.calibration_registry,
            self.calibration_pack,
            self.applicability,
            fallback_oracle=self.fallback_oracle,
            _analyses=self._analyses,
            _context=context,
            _costs=costs,
            _binding_plan=binding,
            _composition_report=composition,
            _audit_sink=self.audit_sink,
        )

    def try_resolve(self, phase: SchedulePhasePlan) -> PhaseCost | None:
        if self.context is None:
            reference = self._bind_reference_full_wave()
            return None if reference is None else reference.try_resolve(phase)
        return self._costs.get(phase.id)

    def resolve(self, phase: SchedulePhasePlan) -> PhaseCost:
        value = self.try_resolve(phase)
        if value is None:
            state = "before wave context binding" if self.context is None else "for the bound wave"
            raise KeyError(f"no composed cost for phase {phase.id!r} {state}")
        return value

    def coverage(self, phases: tuple[SchedulePhasePlan, ...]) -> Any:
        if self.context is None:
            return {
                "status": "context_deferred",
                "candidate_count": len(self._analyses),
                "facts_digest": self.bundle.facts_digest,
            }
        entries = tuple(
            CostCoverageEntry(
                phase.id,
                phase.work.engine,
                phase.work.kind,
                (
                    "unresolved"
                    if phase.id not in self._costs
                    else _coverage_status_for_cost(self._costs[phase.id])
                ),
                None if phase.id not in self._costs else self._costs[phase.id].source,
                "no component evidence or permitted fallback" if phase.id not in self._costs else None,
            )
            for phase in phases
        )
        return CostCoverageReport(entries)

    def _bind_reference_full_wave(self) -> "ContextualCompositeCostOracle | None":
        if self._reference_oracle is not None:
            return self._reference_oracle
        domains = {
            (
                entry.applicability.active_ctas,
                entry.applicability.resident_ctas_per_sm,
            )
            for entry in self.calibration_pack.entries
            if entry.applicability is not None
            and entry.applicability.wave_kind == "full"
            and entry.applicability.active_ctas is not None
            and entry.applicability.resident_ctas_per_sm is not None
        }
        if len(domains) != 1:
            return None
        active_ctas, residency = next(iter(domains))
        if active_ctas % residency:
            return None
        physical_sms = active_ctas // residency
        self._reference_oracle = self.bind_context(
            PlanWaveContext(
                "full",
                physical_sms,
                active_ctas,
                physical_sms,
                active_ctas,
                residency,
                active_ctas,
                {"kind": "calibration_reference"},
            )
        )
        return self._reference_oracle


def _coverage_status_for_cost(cost: PhaseCost) -> str:
    if cost.fidelity == "mixed_evidence":
        return "mixed_evidence"
    if cost.fidelity in ("exact_workload", "resource_capacity_bound", "synthetic_contract"):
        return cost.fidelity
    return "unresolved"


def _all_phases(bundle: AnalysisPlanBundle) -> tuple[SchedulePhasePlan, ...]:
    if bundle.schedule is None:
        return ()
    return tuple(
        phase
        for loop in bundle.schedule.periodic_loops
        for phase in loop.phases
    ) + tuple(bundle.schedule.standalone_phases)


__all__ = [
    "CalibrationMatchRecord",
    "ContextualCompositeCostOracle",
    "CostBindingPlan",
    "CostComposer",
    "CostCompositionReport",
    "PhaseCompositionRecord",
]
