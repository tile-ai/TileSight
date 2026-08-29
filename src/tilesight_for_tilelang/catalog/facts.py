"""Versioned canonical fact-kind vocabulary used by catalog contracts."""

from __future__ import annotations

# The vocabulary is deliberately finite.  Descriptors import plain strings so
# snapshots remain readable, while the completeness gate rejects spellings not
# registered here.  Adding an independent kind is a catalog-schema minor
# change; changing a kind's meaning requires a new identity.
STAGE_A_FACT_KINDS = frozenset(
    {
        "catalog.registry",
        "census.occurrence",
        "checkpoint.binary_metadata",
        "checkpoint.explicit",
        "checkpoint.runtime_query",
        "diagnostic.catalog",
        "diagnostic.vnext",
        "physical.binding_candidate",
        "physical.checkpoint",
        "physical.compiled_kernel",
        "physical.control_group",
        "physical.group",
        "physical.instruction_group",
        "physical.launch",
        "physical.memory",
        "physical.occupancy",
        "physical.occupancy_constraint",
        "physical.occurrence_coverage",
        "physical.reduction",
        "physical.register_policy",
        "physical.registers",
        "physical.thread_group",
        "physical.transport",
        "schedule.carry",
        "schedule.dependency",
        "schedule.execution_region",
        "schedule.internal_dependency",
        "schedule.periodic_annotation",
        "schedule.phase_origin",
        "schedule.resolved_graph",
        "schedule.resolved_phase",
        "schedule.state",
        "semantic.access",
        "semantic.candidate_action",
        "semantic.control",
        "semantic.dependency",
        "semantic.ir_snapshot",
        "semantic.logical_domain",
        "semantic.loop",
        "semantic.mma_lowering_policy",
        "semantic.occurrence_disposition",
        "semantic.operation",
        "semantic.operation.contraction",
        "semantic.operation.copy",
        "semantic.operation.fill",
        "semantic.operation.reduction",
        "semantic.primfunc",
        "semantic.region",
        "semantic.state_carry",
        "semantic.transport_intent",
    }
)


def fact_kind_compatible(required: str, available: str) -> bool:
    """Return whether an exact or more-specific available fact satisfies a use."""

    return required == available or available.startswith(f"{required}.")


__all__ = ["STAGE_A_FACT_KINDS", "fact_kind_compatible"]
