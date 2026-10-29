"""Partial WS solver reports never imply Program/latency readiness."""
from ....progress import fact
from ...participant_domains import participant_report


def ws_dependency_report(plan):
    event_refs = {}
    for event in plan.events:
        event_refs.setdefault(event.endpoint_ref, []).append(event.event_id)
    return fact(dict(scope_id=plan.scope_id, execution_status='partial',
        stages=dict(plan.stages), backend_readiness=plan.backend_readiness,
        rounds=plan.rounds, endpoints=[dict(endpoint_id=e.endpoint_id,
            source_work_ref=e.source_work_ref, role_ref=e.role_ref,
            node_ref=e.node_ref, loop_refs=e.loop_refs, disposition=e.disposition,
            event_refs=event_refs.get(e.endpoint_id, []), expression_path=e.operation.site.expression_path,
            participants=participant_report(e.operation.participants) if e.operation.participants else None,
            predicate_ref=e.endpoint_id, predicates=[dict(expression=None if x is None else str(x),
                polarity=p, occurrence=o, kind=k) for x,p,o,k in e.operation.predicates],
            operand_guards=[dict(kind=g.kind,path=g.path,polarity=g.polarity,
                expression=None if g.effective_expression is None else str(g.effective_expression),
                status=g.status,reasons=g.reasons) for g in e.operation.operand_guards]) for e in plan.endpoints],
        events=[dict(event_id=e.event_id, endpoint_ref=e.endpoint_ref,
            source_work_ref=e.source.source_work_ref, role_ref=e.role_ref,
            loop_refs=e.loop_refs, disposition=e.disposition,
            event_names=['start', 'done'], partition_kind=e.partition_kind,
            participants=participant_report(e.participants) if e.participants else None,
            participation_fraction=e.participation_fraction,
            allocation_basis='per_thread_counts_only; not_tile_work_or_timing',
            guard_owner=e.endpoint_ref, guard_domain='event_participant_subdomain',
            timing_identity='independent; never_merge_by_source_work') for e in plan.events],
        relations=plan.relations, boundary_relations=plan.boundaries,
        diagnostics=plan.diagnostics, inherited_diagnostics=plan.prepared.diagnostics,
        semantics='issue_and_expression_order_only; data_and_barrier_generation_solving_not_run'))
