"""Partial WS solver reports never imply Program/latency readiness."""
from ....progress import fact
from ...participant_domains import participant_report


def ws_dependency_report(plan):
    return fact(dict(scope_id=plan.scope_id, execution_status='partial',
        stages=dict(plan.stages), backend_readiness=plan.backend_readiness,
        rounds=plan.rounds, endpoints=[dict(endpoint_id=e.endpoint_id,
            source_work_ref=e.source_work_ref, role_ref=e.role_ref,
            node_ref=e.node_ref, loop_refs=e.loop_refs, disposition=e.disposition,
            event_names=['start','done'], expression_path=e.operation.site.expression_path,
            participants=participant_report(e.operation.participants) if e.operation.participants else None,
            predicate_ref=e.endpoint_id, predicates=[dict(expression=None if x is None else str(x),
                polarity=p, occurrence=o, kind=k) for x,p,o,k in e.operation.predicates],
            operand_guards=[dict(kind=g.kind,path=g.path,polarity=g.polarity,
                expression=None if g.effective_expression is None else str(g.effective_expression),
                status=g.status,reasons=g.reasons) for g in e.operation.operand_guards]) for e in plan.endpoints],
        relations=plan.relations, boundary_relations=plan.boundaries,
        diagnostics=plan.diagnostics, inherited_diagnostics=plan.prepared.diagnostics,
        semantics='issue_and_expression_order_only; data_and_barrier_generation_solving_not_run'))
