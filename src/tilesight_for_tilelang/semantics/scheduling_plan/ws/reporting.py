"""Pure WS preparation report with source-order and coordinate semantics."""
from ....progress import fact
from ...scoped_context import loop_domain_report
from ...participant_domains import participant_report
from ...access_descriptions import access_inventory_report


def ws_prepared_report(scope):
    from .persistent.reporting import candidates_report
    normalized=scope.persistent_normalization
    def guard(g):
        return dict(kind=g.kind,operand=g.operand,path=g.path,polarity=g.polarity,
            original_expression=None if g.original_expression is None else str(g.original_expression),
            query_status=None if g.query is None else g.query.status,
            use_id=None if g.query is None else g.query.request.use_id,
            modeling=('potential_value_and_read_union; not_definite_execution'
                      if g.status=='conservative_union' else None),
            expression=None if g.expression is None else str(g.expression),
            effective_expression=None if g.effective_expression is None else str(g.effective_expression),
            status=g.status,reasons=g.reasons)
    def scalar(s):
        return dict(path=s.path, original=str(s.original),
                    value=None if s.value is None else str(s.value), status=s.status,
                    reasons=s.reasons, use_id=None if s.query is None else s.query.request.use_id,
                    publications=[] if s.query is None else [dict(vars(p), source=p.source.node_id)
                                                            for p in s.query.publications])
    def protocol(p):
        return dict(operation_ref=p.operation_ref, call_name=p.call_name,
        activation=p.activation, implicit_commits=p.implicit_commits,
        election=p.election, arrival_rule=p.arrival_rule, scalars=[scalar(s) for s in p.scalars],
        addresses=[dict(path=path, storage_ref=a.storage_ref, view_ref=a.view_ref,
            indices=[scalar(s) for s in a.indices], strides=[str(x) for x in a.strides],
            element_offset=str(a.element_offset), shape=[str(x) for x in a.shape])
            for path,a in p.addresses], issues=p.issues,
        resources=[dict(path=path,storage_ref=ref,expression=str(expr))
                   for path,ref,expr in p.resources])
    protocols = [protocol(p) for p in scope.protocol_inputs]
    def tree(n):
        return dict(node_id=n.node_id, kind=n.kind, occurrence=n.occurrence,
            bindings=fact(n.bindings),
            role_ref=n.role_ref, loop_ref=n.loop_ref, activation=n.activation,
            loop=None if n.original.loop is None else loop_domain_report(n.original.loop),
            condition=None if n.condition is None else str(n.condition), condition_kind=n.condition_kind,
            operations=n.operations, operation_order='expression_inventory_not_issue_order',
            children=[dict(role=r,node=tree(c)) for r,c in n.children])
    rows = []
    for op, access in zip(scope.operations, access_inventory_report(tuple(o.site for o in scope.operations))):
        rows.append(dict(instance_id=op.instance_id, source_work_ref=op.source_operation_id,
            owner=op.owner, role_ref=op.role_ref, activation=op.activation,
            operation_expression=str(op.site.expression),
            annotations=fact(getattr(op.site.expression, 'annotations', {})),
            participants=participant_report(op.participants) if op.participants else None,
            issuer_ref=op.issuer.issuer_ref if op.issuer else None,
            bindings=fact(op.bindings), cost_weight=op.cost_weight,
            counting_basis='per_execution_of_guarded_instance; not_an_unconditional_arm_sum',
            predicates=[dict(expression=None if e is None else str(e), polarity=p, occurrence=o,kind=k)
                        for e,p,o,k in op.predicates],
            synchronization_arguments=[str(a) for a in op.sync_arguments],
            operand_guards=[guard(g) for g in op.operand_guards], access=access))
    return fact(dict(scope_id=scope.scope_id, source_scope_id=scope.source_scope_id,
        boundary_ref=scope.boundary_ref, activation=scope.root.activation, incoming_bindings=scope.incoming_bindings,
        inherited_predicates=[dict(expression=None if e is None else str(e),polarity=p,occurrence=o,kind=k)
                              for e,p,o,k in scope.inherited_predicates], status='completed_with_diagnostics' if scope.diagnostics else 'complete',
        roles=[dict(role_ref=r.role_ref,source_role_ref=r.source_role_ref,participants=participant_report(r.participants),
            fragments=r.fragment_refs, loops=r.loop_refs, operations=r.operation_refs, activation=r.activation) for r in scope.roles],
        loops=[dict(loop_ref=l.loop_ref, role_ref=l.role_ref, occurrence=l.occurrence,
            header=loop_domain_report(l.header), ordinal=str(l.ordinal),
            effective_minimum=None if l.effective_minimum is None else str(l.effective_minimum),
            effective_extent=None if l.effective_extent is None else str(l.effective_extent),
            source_coordinate=None if l.source_coordinate is None else str(l.source_coordinate),
            activation=l.activation, alignment='role_local_ordinal_not_barrier_generation') for l in scope.loops],
        tree=tree(scope.root), operations=rows, synchronization_refs=scope.synchronization_refs,
        barrier_references=scope.barrier_references, diagnostics=scope.diagnostics,
        source_role_associations=scope.role_associations, source_role_components=scope.role_components,
        handoff_endpoints=scope.handoff_endpoints, handoff_groups=scope.handoff_groups,
        persistent_candidates=candidates_report(scope.persistent_candidates,protocol),
        persistent_normalization=None if normalized is None else dict(
            status=normalized.status,semantics='exact_task_instances; not_averaged_workload; original_scope_is_source_record',
            operation_instances=normalized.operation_instances,loop_instances=normalized.loop_instances,
            task_axes=normalized.task_axes,diagnostics=normalized.diagnostics,
            retired_diagnostics=normalized.retired_diagnostics,
            prepared_scope=None if normalized.scope is None else ws_prepared_report(normalized.scope)),
        barrier_declarations=scope.barrier_declarations, protocol_inputs=protocols,
        incoming_operations=[dict(instance_id=o.instance_id, source_work_ref=o.source_operation_id,
            owner=o.owner, activation=o.activation, bindings=fact(o.bindings),
            operand_guards=[guard(g) for g in o.operand_guards],
            predicates=[dict(expression=str(e),polarity=p,occurrence=n,kind=k) for e,p,n,k in o.predicates],
            participants=participant_report(o.participants) if o.participants else None,
            work_ownership='external_reference_only') for o in scope.incoming_operations],
        incoming_protocol_inputs=[protocol(p) for p in scope.incoming_protocol_inputs],
        incoming_boundaries=scope.incoming_boundaries,
        incoming_structure=scope.incoming_structure,
        incoming_semantics='preceding_context_candidates; not_assumed_barrier_contributions',
        protocol_input_status='completed_with_diagnostics' if any(p.issues for p in
            (*scope.protocol_inputs, *scope.incoming_protocol_inputs)) else 'complete',
        incoming_state_status='external_state_pending' if scope.incoming_boundaries else 'inputs_prepared_not_solved',
        association_semantics='source_structure_candidates; resolve_roles_via_source_role_ref; not_dependency_edges',
        expansions=scope.expansions, mode=scope.mode, dependency_analysis='not_run',
        operand_guard_assumption_count=sum(g.status=='conservative_union'
                                          for op in scope.operations for g in op.operand_guards),
        backend_readiness='pending_ws_solver',
        order_policy='sequence_children_preserve_source_order; participant_arms_are_thread_domains; guard_arms_are_alternatives'))
