"""Canonical contracts schema bundle definitions."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.schema.common import _deep_immutable
from tilesight_for_tilelang.contracts.schema.common import _duplicate_ids
from tilesight_for_tilelang.contracts.schema.common import _require_instance_tuple
from tilesight_for_tilelang.contracts.schema.graph import AcceptedGraphConstructionHints
from tilesight_for_tilelang.contracts.schema.graph import CandidateScheduleAction
from tilesight_for_tilelang.contracts.schema.graph import DerivedEvidenceRecord
from tilesight_for_tilelang.contracts.schema.graph import PhaseGroupingEvidence
from tilesight_for_tilelang.contracts.schema.graph import ResolvedScheduleGraph
from tilesight_for_tilelang.contracts.schema.physical import CompiledScheduleConstraints
from tilesight_for_tilelang.contracts.schema.physical import PhysicalExecutionOverlay
from tilesight_for_tilelang.contracts.schema.physical import RealizedExecutionTrace
from tilesight_for_tilelang.contracts.schema.semantic import KernelPlan
from tilesight_for_tilelang.contracts.schema.execution import DeviceExecutionContext, KernelExecutionSelection


@dataclass(frozen=True)
class AnalysisPlanBundle:
    """The final vNext bundle contract, not a parallel profiling pipeline."""

    semantic: KernelPlan
    derived_evidence: tuple[DerivedEvidenceRecord, ...] = ()
    candidate_actions: tuple[CandidateScheduleAction, ...] = ()
    phase_grouping_evidence: tuple[PhaseGroupingEvidence, ...] = ()
    unresolved_semantic_fact_ids: tuple[str, ...] = ()
    accepted_hints: AcceptedGraphConstructionHints = field(
        default_factory=AcceptedGraphConstructionHints
    )
    physical_overlay: PhysicalExecutionOverlay | None = None
    compiled_constraints: CompiledScheduleConstraints | None = None
    resolved_schedule: ResolvedScheduleGraph | None = None
    realized_trace: RealizedExecutionTrace | None = None
    device_execution: DeviceExecutionContext | None = None
    execution_selection: KernelExecutionSelection | None = None
    facts_digest: str = field(init=False)

    def __post_init__(self) -> None:
        from tilesight_for_tilelang.contracts import content_digest
        from tilesight_for_tilelang.contracts.codec.serialization import to_jsonable

        for name in (
            "semantic",
            "derived_evidence",
            "candidate_actions",
            "phase_grouping_evidence",
            "unresolved_semantic_fact_ids",
            "accepted_hints",
            "physical_overlay",
            "compiled_constraints",
            "resolved_schedule",
            "realized_trace",
            "device_execution",
            "execution_selection",
        ):
            object.__setattr__(self, name, _deep_immutable(getattr(self, name)))
        if type(self.semantic) is not KernelPlan:
            raise TypeError("AnalysisPlanBundle.semantic must be KernelPlan")
        selection = self.execution_selection
        if selection is not None:
            if type(selection) is not KernelExecutionSelection:
                raise TypeError("execution_selection must be KernelExecutionSelection")
            if (selection.source_kernel_id != self.semantic.kernel_id or self.semantic.launch is None
                    or selection.source_launch_id != self.semantic.launch.id):
                raise ValueError("execution selection belongs to another logical launch")
            if (selection.status == "adopted") != (self.device_execution is not None):
                raise ValueError("device context presence differs from execution selection")
        if self.device_execution is not None:
            if type(self.device_execution) is not DeviceExecutionContext:
                raise TypeError("device_execution must be DeviceExecutionContext")
            if (self.device_execution.source_kernel_id != self.semantic.kernel_id
                    or self.semantic.launch is None
                    or self.device_execution.source_launch_id != self.semantic.launch.id):
                raise ValueError("device environment belongs to a different source kernel/launch")
        _require_instance_tuple(
            "AnalysisPlanBundle.derived_evidence",
            self.derived_evidence,
            DerivedEvidenceRecord,
        )
        _require_instance_tuple(
            "AnalysisPlanBundle.candidate_actions",
            self.candidate_actions,
            CandidateScheduleAction,
        )
        _require_instance_tuple(
            "AnalysisPlanBundle.phase_grouping_evidence",
            self.phase_grouping_evidence,
            PhaseGroupingEvidence,
        )
        if _duplicate_ids(self.unresolved_semantic_fact_ids):
            raise ValueError("unresolved semantic fact ids must be unique")
        if type(self.accepted_hints) is not AcceptedGraphConstructionHints:
            raise TypeError(
                "AnalysisPlanBundle.accepted_hints must be AcceptedGraphConstructionHints"
            )
        if (
            self.physical_overlay is not None
            and type(self.physical_overlay) is not PhysicalExecutionOverlay
        ):
            raise TypeError(
                "AnalysisPlanBundle.physical_overlay must be PhysicalExecutionOverlay or None"
            )
        if (
            self.compiled_constraints is not None
            and type(self.compiled_constraints) is not CompiledScheduleConstraints
        ):
            raise TypeError(
                "AnalysisPlanBundle.compiled_constraints must be CompiledScheduleConstraints or None"
            )
        if (
            self.resolved_schedule is not None
            and type(self.resolved_schedule) is not ResolvedScheduleGraph
        ):
            raise TypeError(
                "AnalysisPlanBundle.resolved_schedule must be ResolvedScheduleGraph or None"
            )
        if (
            self.realized_trace is not None
            and type(self.realized_trace) is not RealizedExecutionTrace
        ):
            raise TypeError(
                "AnalysisPlanBundle.realized_trace must be RealizedExecutionTrace or None"
            )
        semantic = replace(self.semantic, diagnostics=())
        hints = replace(self.accepted_hints, diagnostics=())
        physical = (
            None
            if self.physical_overlay is None
            else replace(self.physical_overlay, diagnostics=())
        )
        resolved = (
            None
            if self.resolved_schedule is None
            else replace(self.resolved_schedule, diagnostics=())
        )
        object.__setattr__(
            self,
            "facts_digest",
            content_digest(
                to_jsonable(
                    {
                        "semantic": semantic,
                        "derived_evidence": self.derived_evidence,
                        "candidate_actions": self.candidate_actions,
                        "phase_grouping_evidence": self.phase_grouping_evidence,
                        "unresolved_semantic_fact_ids": self.unresolved_semantic_fact_ids,
                        "accepted_hints": hints,
                        "physical_overlay": physical,
                        "compiled_constraints": self.compiled_constraints,
                        "resolved_schedule": resolved,
                        "realized_trace": self.realized_trace,
                        **({"device_execution": self.device_execution} if self.device_execution is not None else {}),
                        **({"execution_selection": self.execution_selection} if self.execution_selection is not None else {}),
                    }
                )
            ),
        )
