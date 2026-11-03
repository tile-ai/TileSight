"""Shared orchestration for converting solved WS scopes into periodic timing plans.

This module owns only pass wiring.  The individual workload, dependency, and timing
projectors remain the authorities for their respective semantics.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class WSProjectionStage:
    analysis: object
    counts: tuple
    ledgers: tuple
    averages: dict
    timings: tuple


def project_ws_pipeline(work, execution, analysis):
    """Bind WS workload and produce the projections consumed by P2 output assembly."""
    from ..workload.ws_counts import project_ws_counts
    from ..workload.ws_counts.means import prepare_average_work
    from ..workload.ws_ledger import project_ws_work
    from .binding import attach_workload
    from .timing import project_timing

    counts = tuple(project_ws_counts(work, execution))
    ledgers = tuple(project_ws_work(work, execution))
    scopes = {scope.scope_id: scope for scope in execution.ws_scopes}
    ledger_by_scope = {ledger.scope_id: ledger for ledger in ledgers}
    averages = {
        count.scope_id: prepare_average_work(
            scopes[count.scope_id], count, ledger_by_scope[count.scope_id]
        )
        for count in counts
    }
    bound = replace(
        analysis,
        ws_plans=tuple(
            attach_workload(
                plan,
                scopes[plan.scope_id],
                ledger_by_scope[plan.scope_id],
                averages[plan.scope_id],
            )
            for plan in analysis.ws_plans
        ),
    )
    timings = tuple(
        project_timing(plan, ledger_by_scope[plan.scope_id], work, execution)
        for plan in bound.ws_plans
    )
    return WSProjectionStage(bound, counts, ledgers, averages, timings)
