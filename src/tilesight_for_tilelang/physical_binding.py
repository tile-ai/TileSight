"""Associate schedule phases with compiler-emitted physical entities."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .facts import AnalysisFactView
from .models import (
    ActorDomainPlan,
    AnalysisPlanBundle,
    Diagnostic,
    FactSource,
    PhasePhysicalBinding,
    PhysicalInstructionGroupPlan,
    PhysicalThreadGroupPlan,
    SourceReferencePlan,
)


def _source_reference(source: FactSource) -> SourceReferencePlan:
    details = source.details
    return SourceReferencePlan(
        kind=source.kind,
        artifact_digest=(
            str(details["artifact_digest"])
            if details.get("artifact_digest") is not None
            else None
        ),
        source_path=source.source_ref,
        line_start=(int(details["line_start"]) if details.get("line_start") else None),
        line_end=(int(details["line_end"]) if details.get("line_end") else None),
        details={
            key: value
            for key, value in details.items()
            if key not in {"artifact_digest", "line_start", "line_end"}
        },
    )


def _semantic_reference(bundle: AnalysisPlanBundle, phase: Any) -> SourceReferencePlan:
    return SourceReferencePlan(
        kind="semantic_tir",
        artifact_digest=bundle.semantic.provenance.structural_hash,
        symbol=bundle.semantic.kernel_id,
        source_path=phase.source_path,
    )


def _thread_group_id(group: PhysicalThreadGroupPlan, index: int) -> str:
    return group.stable_id or f"thread_group:{group.role}:{index}"


def _instruction_group_id(group: PhysicalInstructionGroupPlan, index: int) -> str:
    return group.stable_id or (
        f"instruction_group:{group.operation}:{group.operand_mode}:"
        f"{group.instruction_shape}:{index}"
    )


def _actor_domain(
    actor: Any,
    thread_groups: tuple[tuple[int, PhysicalThreadGroupPlan], ...],
) -> tuple[ActorDomainPlan, tuple[str, ...], tuple[SourceReferencePlan, ...], bool]:
    matches = tuple(item for item in thread_groups if item[1].role == actor.role)
    if len(matches) == 1:
        index, group = matches[0]
        if actor.execution_scope == "warpgroup" and group.warps >= 4:
            actor_count = max(1, group.warps // 4)
        else:
            actor_count = 1
        roles = (
            (actor.role,)
            if actor_count == 1
            else tuple(f"{actor.role}_{item}" for item in range(actor_count))
        )
        return (
            ActorDomainPlan(
                execution_scope=(
                    actor.execution_scope
                    if actor.execution_scope in {"thread", "warp", "warpgroup", "cta", "cluster"}
                    else "unknown"
                ),
                actor_count=actor_count,
                roles=roles,
                partition_kind=(
                    "producer_consumer_split"
                    if actor.role in {"producer", "consumer"}
                    else "uniform"
                ),
            ),
            (_thread_group_id(group, index),),
            (_source_reference(group.source),),
            True,
        )

    domain = actor.execution_domain
    actor_count = domain.instances_per_cta if domain is not None else 1
    return (
        ActorDomainPlan(
            execution_scope=(
                actor.execution_scope
                if actor.execution_scope in {"thread", "warp", "warpgroup", "cta", "cluster"}
                else "unknown"
            ),
            actor_count=actor_count,
            roles=(actor.role,) if actor_count == 1 else (),
            partition_kind="schedule_only",
        ),
        tuple(_thread_group_id(group, index) for index, group in matches),
        tuple(_source_reference(group.source) for _index, group in matches),
        False,
    )


def _instruction_compatible(phase: Any, group: PhysicalInstructionGroupPlan) -> bool:
    if phase.work.engine != "tensor" or group.operation != "wgmma":
        return False
    attributes = phase.work.attributes
    if attributes.get("operand_mode") != group.operand_mode:
        return False
    if str(attributes.get("input_dtype", "")).lower() not in group.input_dtypes:
        return False
    if str(attributes.get("accumulator_dtype", "")).lower() != group.accumulator_dtype:
        return False
    shape = attributes.get("shape")
    if not isinstance(shape, (tuple, list)) or len(shape) != 3:
        return False
    return all(int(tile) % int(instruction) == 0 for tile, instruction in zip(shape, group.instruction_shape))


def bind_schedule_phases_to_physical(bundle: AnalysisPlanBundle) -> AnalysisPlanBundle:
    """Return ``bundle`` with evidence-backed phase/physical associations.

    Only facts already present in the bundle are used.  Missing or ambiguous
    physical structure remains explicit and never turns into an exact binding.
    """

    if bundle.schedule is None or bundle.physical is None:
        return bundle
    if bundle.phase_bindings:
        return bundle

    facts = AnalysisFactView(bundle)
    thread_groups = tuple(enumerate(bundle.physical.thread_groups))
    instruction_groups = tuple(enumerate(bundle.physical.instruction_groups))
    bindings: list[PhasePhysicalBinding] = []

    for phase in facts.phases():
        if phase.work.engine not in {"tensor", "tma"}:
            continue
        actor = facts.actor_for_phase(phase.id)
        if actor is None:
            continue
        domain, physical_ids, evidence, actor_exact = _actor_domain(actor, thread_groups)
        diagnostics: list[Diagnostic] = []
        instruction_matches: tuple[tuple[int, PhysicalInstructionGroupPlan], ...] = ()
        if phase.work.engine == "tensor":
            instruction_matches = tuple(
                item
                for item in instruction_groups
                if _instruction_compatible(phase, item[1])
            )
            physical_ids += tuple(
                _instruction_group_id(group, index)
                for index, group in instruction_matches
            )
            evidence += tuple(
                _source_reference(group.source)
                for _index, group in instruction_matches
            )
            if len(instruction_matches) != 1:
                diagnostics.append(
                    Diagnostic(
                        "PHYSICAL_INSTRUCTION_ASSOCIATION_AMBIGUOUS",
                        "warning",
                        "tensor phase did not match exactly one physical instruction fingerprint",
                        details={
                            "phase_id": phase.id,
                            "candidate_ids": tuple(
                                _instruction_group_id(group, index)
                                for index, group in instruction_matches
                            ),
                        },
                        stage="physical",
                    )
                )
        exact = actor_exact and (
            phase.work.engine == "tma" or len(instruction_matches) == 1
        )
        if not actor_exact:
            diagnostics.append(
                Diagnostic(
                    "PHYSICAL_ACTOR_ASSOCIATION_PARTIAL",
                    "warning",
                    "schedule actor did not match exactly one compiled thread group",
                    details={"phase_id": phase.id, "actor_id": actor.id},
                    stage="physical",
                )
            )
        bindings.append(
            PhasePhysicalBinding(
                phase_id=phase.id,
                physical_op_ids=physical_ids,
                actor_domain=domain,
                evidence=(_semantic_reference(bundle, phase), *evidence),
                confidence=(
                    "exact"
                    if exact
                    else "ambiguous"
                    if len(instruction_matches) > 1
                    else "partial"
                ),
                diagnostics=tuple(diagnostics),
            )
        )
    return replace(bundle, phase_bindings=tuple(bindings))


__all__ = ["bind_schedule_phases_to_physical"]
