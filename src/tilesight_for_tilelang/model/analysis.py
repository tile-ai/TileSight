"""Pure Python/TIR construction of the model-facing source DAG.

The existing vNext semantic tree and resolved schedule remain the only fact
owners.  ``SourceDAG`` is a small assessment/view: it states whether those
facts are sufficient for source-level modeling while deliberately ignoring
the absence of generated-CUDA physical evidence.
"""

from __future__ import annotations

from tilesight_for_tilelang.contracts.source.assessment import (SourceDAGStatus, PeriodicReadinessStatus, SourceDAGAssessment, PeriodicReadiness)
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.high_ir import HighIRSourceEvidence
from tilesight_for_tilelang.model.frontend.normalization import SourceNormalizationEvidence, normalize_source_ir
from tilesight_for_tilelang.model.frontend.semantic import analyze_semantic_primfunc_vnext
from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle
from tilesight_for_tilelang.vnext_schema import AnalysisPlanBundle, ResolvedScheduleGraph







@dataclass(frozen=True)
class SourceDAG:
    """Runtime wrapper around the canonical vNext bundle and schedule graph."""

    bundle: AnalysisPlanBundle
    assessment: SourceDAGAssessment
    periodic_readiness: PeriodicReadiness
    snapshot: Any
    census: Any
    normalization: SourceNormalizationEvidence | None = None
    quantity_context: Any | None = None
    observed_inputs: Any | None = None
    source_evidence: HighIRSourceEvidence | None = None

    @cached_property
    def observable_work(self):
        """Shared chargeable-work selection; replacing the DAG invalidates it."""
        from tilesight_for_tilelang.model.queries.observable_work import analyze_observable_work
        return analyze_observable_work(self.bundle.semantic)

    @property
    def graph(self) -> ResolvedScheduleGraph:
        graph = self.bundle.resolved_schedule
        assert graph is not None
        return graph


def assess_source_dag(bundle: AnalysisPlanBundle) -> SourceDAGAssessment:
    """Assess only facts that can and must be established from Python/TIR."""

    graph = bundle.resolved_schedule
    if graph is None:
        raise ValueError("source DAG assessment requires a resolved schedule")
    if bundle.physical_overlay is not None or bundle.compiled_constraints is not None:
        raise ValueError(
            "source DAG assessment does not accept compiled physical facts"
        )

    reasons: set[str] = set()
    if bundle.semantic.coverage_state != "complete":
        reasons.add("semantic_facts_partial")
    if bundle.unresolved_semantic_fact_ids:
        reasons.add("unresolved_semantic_facts")
    if not graph.phases:
        reasons.add("no_phases")
    persistent_loop_ids = {item.id for item in bundle.semantic.loops if item.persistent}
    for name, values in (
        ("unresolved_actions", graph.unresolved_action_ids),
        ("unresolved_phase_grouping", graph.unresolved_grouping_evidence_ids),
        ("unresolved_dependency", graph.unresolved_dependency_evidence_ids),
        (
            "unresolved_periodic_loop",
            tuple(
                item
                for item in graph.unresolved_periodic_loop_ids
                if item not in persistent_loop_ids
            ),
        ),
        ("unresolved_carry", graph.unresolved_carry_fact_ids),
        ("unresolved_state", graph.unresolved_state_evidence_ids),
        ("unresolved_graph_hint", graph.unresolved_graph_hint_ids),
    ):
        if values:
            reasons.add(name)
    if any(
        action.requested_completion_semantics == "unknown"
        for action in bundle.candidate_actions
    ):
        reasons.add("unknown_completion_semantics")
    if any(
        diagnostic.code == "VNEXT_PHASE_ACTOR_AMBIGUOUS"
        for diagnostic in graph.diagnostics
    ):
        reasons.add("ambiguous_phase_actor")
    if any(
        diagnostic.code
        in {
            "VNEXT_ACCESS_ORDER_UNRESOLVED",
            "VNEXT_TYPED_DEPENDENCY_UNRESOLVED",
            "VNEXT_TYPED_DEPENDENCY_EVIDENCE_INCOMPLETE",
        }
        for diagnostic in graph.diagnostics
    ):
        reasons.add("unresolved_dependency_order")

    encoded = encode_analysis_plan_bundle(bundle)
    return SourceDAGAssessment(
        status="partial" if reasons else "complete",
        blocking_reasons=tuple(sorted(reasons)),
        intentionally_absent_physical_facts=(
            "compiled_launch_bounds",
            "physical_thread_groups",
            "register_allocation",
            "occupancy",
            "generated_instruction_order",
        ),
        phase_count=len(graph.phases),
        dependency_count=len(graph.dependencies),
        carry_count=len(graph.carries),
        pipeline_buffer_count=len(graph.pipeline_buffers),
        periodic_region_count=len(graph.periodic_annotations),
        bundle_digest=content_digest(encoded),
    )


def assess_periodic_readiness(bundle: AnalysisPlanBundle) -> PeriodicReadiness:
    """Assess periodic scheduling without changing tree completeness."""

    graph = bundle.resolved_schedule
    if graph is None:
        raise ValueError("periodic readiness requires a resolved schedule")
    annotations = tuple(item.id for item in graph.periodic_annotations)
    persistent_loop_ids = {item.id for item in bundle.semantic.loops if item.persistent}
    unresolved = tuple(
        item
        for item in graph.unresolved_periodic_loop_ids
        if item not in persistent_loop_ids
    )
    if unresolved:
        return PeriodicReadiness(
            "unsupported",
            annotations,
            tuple(f"unresolved_periodic_loop:{item}" for item in unresolved),
        )
    if not annotations:
        return PeriodicReadiness("not_applicable", ())
    return PeriodicReadiness("complete", annotations)


def build_source_dag(
    prim_func: Any,
    *,
    kernel_id: str,
    target_arch: str = "sm_90a",
    specialization: dict[str, Any] | None = None,
    source_ref: str | None = None,
    tilelang_commit: str | None = None,
    extern_mode: Literal["audit", "strict"] = "audit",
) -> SourceDAG:
    """Build a source-only DAG without compiler, device, or cost dependencies."""

    from tilesight_for_tilelang.model.graph.resolve import resolve_schedule

    prim_func, normalization = normalize_source_ir(prim_func)
    snapshot, census, bundle = analyze_semantic_primfunc_vnext(
        prim_func,
        kernel_id=kernel_id,
        target_arch=target_arch,
        specialization=specialization,
        source_ref=source_ref,
        tilelang_commit=tilelang_commit,
        extern_mode=extern_mode,
    )
    resolved = resolve_schedule(bundle)
    return SourceDAG(
        bundle=resolved,
        assessment=assess_source_dag(resolved),
        periodic_readiness=assess_periodic_readiness(resolved),
        snapshot=snapshot,
        census=census,
        normalization=normalization,
    )


__all__ = [
    "PeriodicReadiness",
    "SourceDAG",
    "SourceDAGAssessment",
    "assess_periodic_readiness",
    "assess_source_dag",
    "build_source_dag",
]
