"""Partial WS solver reports never imply Program/latency readiness."""
from ....progress import fact
from ...participant_domains import participant_report
from .barriers.reporting import barrier_report


def ws_dependency_report(plan):
    normalization = plan.persistent_normalization
    event_refs = {}
    for event in plan.events:
        event_refs.setdefault(event.endpoint_ref, []).append(event.event_id)
    return fact(dict(scope_id=plan.scope_id, execution_status='complete' if not plan.diagnostics and not plan.prepared.diagnostics else 'partial',
        stages=dict(plan.stages), backend_readiness=plan.backend_readiness,
        workload_binding=None if plan.workload_binding is None else dict(
            average_enabled=plan.workload_binding.average.enabled,
            average_status=plan.workload_binding.average.status,
            average_issues=plan.workload_binding.average.issues,
            operations=plan.workload_binding.average.operations, links=plan.workload_binding.links,
            issues=plan.workload_binding.issues, quantity_domain='per_owner_task'),
        persistent_preparation=None if normalization is None else dict(
            status=normalization.status,
            consumed='exact_task_scope' if normalization.status=='prepared' else 'original_scope_with_local_gap',
            operation_instances=normalization.operation_instances,
            loop_instances=normalization.loop_instances, task_axes=normalization.task_axes,
            diagnostics=normalization.diagnostics, retired_diagnostics=normalization.retired_diagnostics,
            protocol_policy='one_scope; continuous_integer_generations; no_workload_scaling'),
        rounds=plan.rounds, event_domains=plan.event_domains,
        event_domain_policy='P2 occurrence products; possible reads are not workload invocation counts',
        endpoints=[dict(endpoint_id=e.endpoint_id,
            source_work_ref=e.source_work_ref, work_ownership=e.work_ownership,
            issue_completion=e.issue_completion, role_ref=e.role_ref,
            node_ref=e.node_ref, loop_refs=e.loop_refs, disposition=e.disposition,
            event_refs=event_refs.get(e.endpoint_id, []), expression_path=e.operation.site.expression_path,
            participants=participant_report(e.operation.participants) if e.operation.participants else None,
            predicate_ref=e.endpoint_id, predicates=[dict(expression=None if x is None else str(x),
                polarity=p, occurrence=o, kind=k) for x,p,o,k in e.operation.predicates],
            operand_guards=[dict(kind=g.kind,path=g.path,polarity=g.polarity,
                expression=None if g.effective_expression is None else str(g.effective_expression),
                status=g.status,reasons=g.reasons) for g in e.operation.operand_guards]) for e in plan.endpoints],
        events=[dict(event_id=e.event_id, endpoint_ref=e.endpoint_ref,
            source_work_ref=e.source.source_work_ref, work_ownership=e.source.work_ownership, role_ref=e.role_ref,
            loop_refs=e.loop_refs, disposition=e.disposition,
            event_names=['start', 'done'], partition_kind=e.partition_kind,
            participants=participant_report(e.participants) if e.participants else None,
            participation_fraction=e.participation_fraction,
            allocation_basis='per_thread_counts_only; not_tile_work_or_timing',
            guard_owner=e.endpoint_ref, guard_domain='event_participant_subdomain',
            timing_identity='independent; never_merge_by_source_work') for e in plan.events],
        tile_copy_completion_sets=[dict(endpoint_ref=identity,
            events=refs, completion='all_events_done', work_ownership='source_operation_once',
            access_policy='declared_tile_region; conservative_participant_union',
            timing_allocation='not_assigned_by_dependency_pass')
            for identity,refs in event_refs.items() if any(e.endpoint_ref==identity and
                e.partition_kind=='tile_copy_participant' for e in plan.events)],
        relations=plan.relations, boundary_relations=plan.boundaries,
        protocol_relations=plan.protocol_relations, barrier_flips=plan.flips,
        initial_satisfactions=plan.initial_satisfactions,
        protocol_actions=[dict(event_id=a.occurrence.event.event_id,kind=a.kind,
            barrier=a.key,threshold=a.threshold,phase=a.phase,generations=a.rank,
            loop_ref=a.occurrence.loop,coordinates=a.occurrence.coordinates,
            participants=a.cell,arrival_weight=a.weight if a.kind in ('arrival','async_arrival','arrive_wait') else 0,
            contribution_basis='elected_leader' if a.contribution_weight is not None else 'executing_threads')
            for a in plan.protocol_actions],
        barrier_state=barrier_report(plan.barrier_result),
        diagnostics=plan.diagnostics, inherited_diagnostics=plan.prepared.diagnostics, assumptions=plan.assumptions,
        semantics='independent_thread_events; explicit_finite_coordinate_and_barrier_generation_maps'))
