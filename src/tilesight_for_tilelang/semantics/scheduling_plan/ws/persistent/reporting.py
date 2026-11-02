"""Serialize candidates without implying normalization or P2 acceptance."""


def candidates_report(candidates, protocol_report=lambda p: dict(operation_ref=p.operation_ref,issues=p.issues)):
    def expr(x):
        return None if x is None else str(x)
    def guards(values):
        return [dict(occurrence=p, polarity=polarity, kind=kind, expression=expr(e))
                for p, polarity, kind, e in values]
    return [dict(candidate_id=c.candidate_id, handoff_group_ref=c.handoff_group_ref,
        status=c.status, issues=c.issues, association_indices=c.association_indices,
        task_correspondence=c.task_correspondence, template_state=c.template_state,
        workload_state=c.workload_state, protocol_state=c.protocol_state,
        task_query_state=c.task_query_state,
        query_domains=[dict(fact_id=identity,loop_source=source,outer_coordinates=coordinates,
                            minimum=minimum,extent=extent)
                       for identity,source,coordinates,minimum,extent in c.query_domains],
        task_protocols=[dict(task_ref=task.task_ref,role_ref=task.role_ref,
            coordinates=task.coordinates,inner_minimum=task.inner_minimum,inner_extent=task.inner_extent,
            status=task.status,semantics='task_bound_operands; execution_guards_retained; generations_not_solved',
            operations=[dict(operation_ref=ref,source_work_ref=source,
                predicates=[dict(expression=expr(e),polarity=p,occurrence=n,kind=k) for e,p,n,k in predicates])
                for ref,source,predicates in task.operation_contexts],
            protocols=[protocol_report(p) for p in task.protocols],
            consumed_domains=list(dict.fromkeys(d for p in task.protocols for s in p.scalars
                if s.query is not None for d in s.query.loop_domain_facts))) for task in c.task_protocols],
        domains=[dict(role_ref=d.role_ref, axis_occurrences=d.axis_occurrences,
            axis_populations=[vars(p) for p in d.axis_populations],
            instances=[vars(i) for i in d.instances], status=d.status,
            active_task_count=d.active_task_count, total_inner_rounds=d.total_inner_rounds,
            inner_round_count_mean=d.inner_round_count_mean,
            inner_count_nonuniform=d.inner_count_nonuniform, enumeration_limit=d.enumeration_limit,
            counting_basis='selected_CTA_task_domains; not_workload_or_protocol_credits') for d in c.domains],
        solver_input_changed=False,
        order_semantics='source_region_order; conditions_and_participants_retained',
        roles=[dict(role_ref=r.role_ref, source_role_ref=r.source_role_ref,
            task_axes=[dict(occurrence=a.occurrence, source_ref=a.source_ref,
                prepared_loop_ref=a.prepared_loop_ref, variable=expr(a.variable),
                minimum=expr(a.minimum), extent=expr(a.extent)) for a in r.task_axes],
            inner_loop_ref=r.inner_loop_ref, inner_occurrence=r.inner_occurrence,
            regions=[dict(occurrence=x.occurrence, kind=x.kind, phase=x.phase,
                operation_refs=x.operation_refs, repeat_axes=x.repeat_axes,
                condition_path=guards(x.condition_path)) for x in r.regions],
            task_conditions=guards(r.task_conditions),
            setup_refs=r.setup_refs, finalization_refs=r.finalization_refs)
            for r in c.roles]) for c in candidates]
