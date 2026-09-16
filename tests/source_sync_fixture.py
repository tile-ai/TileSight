"""Typed empty synchronization input for isolated cost-contract tests."""

from tilesight_for_tilelang.contracts.source.synchronization import (
    ActorThreadDomain,
    SourceSynchronizationPlan,
    validate_synchronization_plan,
)


def empty_source_synchronization():
    """One source thread domain, no asynchronous actions or event workload."""
    plan = SourceSynchronizationPlan(
        semantic_digest="empty-semantic",
        bound_schedule_digest="empty-schedule",
        cta_coordinates=(),
        finite_expansion_complete=True,
        contracts=(),
        actor_domains=(ActorThreadDomain("actor:generic", (), ((),), ()),),
        actions=(),
        events=(),
        generations=(),
        constraints=(),
        fact_dispositions=(),
        unresolved=(),
        assumptions=(),
        synchronization_status="complete",
    )
    validate_synchronization_plan(plan)
    return plan
