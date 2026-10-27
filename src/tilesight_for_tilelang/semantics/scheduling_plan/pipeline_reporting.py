"""Detached pipeline-local inventory reports; no inferred execution order."""
from collections import Counter

from ...progress import fact
from ..access_descriptions import access_inventory_report
from ..scoped_context import loop_domain_report
from ..structure_pass import structure_summary
from .pipeline_state import EventEdges
from .conservative.reporting import policy_summary


def pipeline_analysis_report(result):
    execution = result.execution
    source_rows = {item.operation_id: row for item, row in zip(execution.operations,
        access_inventory_report(tuple(item.site for item in execution.operations)))}

    def endpoint(item):
        instance, source = item.instance, item.operation
        issuer = source.issuer
        return dict(endpoint_id=item.endpoint_id, instance=fact(instance),
            source_operation_id=source.operation_id, source=source_rows[source.operation_id],
            issuer_ref=issuer.issuer_ref if issuer else None,
            issuer_status=issuer.status if issuer else 'not_analyzed',
            context_ref=issuer.context_ref if issuer else None,
            execution_domain=[loop_domain_report(axis) for axis in source.context.context.axes],
            predicates=fact(source.context.context.predicates),
            bindings_policy='exact values only; representative indexes are not original coordinates')

    plans = []
    for plan in result.plans:
        node = plan.node
        combined = EventEdges()
        if plan.same_round is not None:
            combined.extend(plan.same_round.relations)
        closure = plan.cross_round
        if closure is not None:
            combined.extend(closure.relations)
        def ordering(value):
            return dict(execution_status=value.execution_status, coverage_status=value.coverage_status,
                        relations=fact(value.relations), diagnostics=fact(value.diagnostics))
        plans.append(dict(scope_id=plan.scope_id, source=node.source, occurrence=node.occurrence,
            segment_id=node.segment_id, stages=node.stages,
            axis_ref=plan.scope_id + ':axis',
            loop=loop_domain_report(node.original.loop), effective_domain=fact(node.effective_domain),
            endpoints=[endpoint(item) for item in plan.endpoints],
            issuer_refs=sorted({item.operation.issuer.issuer_ref for item in plan.endpoints
                               if item.operation.issuer and item.operation.issuer.issuer_ref is not None}),
            deferred_instances=fact(tuple(i for i in plan.deferred_instances if i.disposition != 'inactive')),
            inactive_instances=fact(tuple(i for i in plan.deferred_instances if i.disposition == 'inactive')),
            deferred_regions=[dict(node_id=item.node_id, source=item.source, reason=item.reason)
                              for item in plan.deferred_regions],
            inherited_diagnostics=fact(plan.inherited_diagnostics),
            relation_analysis=dict(execution_status=plan.relation_status,
                                   reason='scalar_and_protocol_closure_pending' if closure else
                                   'cross_round_pending' if plan.same_round else 'inventory_checkpoint'),
            boundary_analysis=dict(execution_status='not_applicable', reason='serial_regions'),
            relations=None if plan.same_round is None else fact(combined.snapshot()), boundary=None,
            conservative_policy=None if plan.same_round is None else policy_summary(combined.snapshot()),
            cross_round=None if closure is None else dict(axis_ref=closure.axis_ref,
                minimum=fact(closure.minimum), extent=fact(closure.extent), trip_count=closure.trip_count,
                iteration_domain=closure.iteration_domain,
                memory=dict(execution_status='not_run' if closure.memory is None else 'completed',
                    coverage_status='not_assessed' if closure.memory is None else closure.memory.coverage_status,
                    result=fact(closure.memory)),
                issue=ordering(closure.issue), synchronization=ordering(closure.synchronization),
                diagnostics=fact(closure.diagnostics), participant_queries=fact(closure.participant_queries),
                participation_evaluation='Queries precede P1 effective-domain simplification; invariants use that scope domain',
                invariant_endpoints=fact(closure.invariant_endpoints),
                issue_occurrence_assumptions=fact(closure.issue_occurrence_assumptions),
                issue_assumption_scope='Issue ordering only; does not establish memory writes, work quantities, or barrier completion',
                coordinate_bindings=fact(closure.coordinate_bindings),
                scalar_recurrence=closure.scalar_recurrence, whole_loop_boundary='not_applicable'),
            same_round=None if plan.same_round is None else dict(
                execution_status='completed', coverage_status='limited' if (
                    plan.same_round.diagnostics or any(op.assumptions for op in plan.same_round.projection.operations) or any(i.disposition != 'inactive' for i in plan.deferred_instances) or plan.deferred_regions or
                    plan.inherited_diagnostics) else 'complete',
                access_projection=plan.same_round.projection.accesses.execution_status,
                access_queries=fact(plan.same_round.projection.accesses.accesses),
                query_results=fact(plan.same_round.projection.accesses.queries.results
                                   if plan.same_round.projection.accesses.queries else ()),
                guard_queries=fact(plan.same_round.projection.guard_queries),
                operations=[dict(endpoint_id=op.endpoint.endpoint_id, participants=fact(op.domain),
                    active=op.active, definite=op.definite, source_definite=op.source_definite,
                    condition_assumptions=op.assumptions, reads=fact(op.reads), writes=fact(op.writes),
                    findings=op.findings) for op in plan.same_round.projection.operations],
                iteration_frontier=fact(plan.same_round.frontier), issue_first=fact(plan.same_round.issue_first),
                issue_last=fact(plan.same_round.issue_last), synchronizations=fact(plan.same_round.synchronizations),
                scalar_inputs=fact(plan.same_round.scalar_inputs), diagnostics=fact(plan.same_round.diagnostics),
                cross_round='reported_separately' if closure else 'not_run', whole_loop_boundary='not_applicable')))
    inferred = any(plan.same_round is not None for plan in result.plans)
    closed = any(plan.cross_round is not None for plan in result.plans)
    return fact(dict(schema='tilesight-pipeline-analysis/v1', input_identity=result.input_identity,
        summary=dict(stage='pipeline-analysis', checkpoint='cross_round' if closed else 'same_round' if inferred else 'instance_inventory', execution_status='completed',
            inventory_status='completed',
            coverage_status='not_assessed' if plans else 'not_applicable',
            identified_scope_count=len(plans), deferred_scope_count=sum(s.status != 'inactive' for s in result.deferred_scopes),
            inactive_scope_count=sum(s.status == 'inactive' for s in result.deferred_scopes),
            endpoint_count=sum(len(plan.endpoints) for plan in result.plans),
            condition_assumption_count=sum(len(f.assumptions) for f in execution.conditional_values),
            recurrence_assumption_count=sum(len(p.cross_round.memory.assumptions) for p in result.plans if p.cross_round and p.cross_round.memory),
            deferred_instance_count=sum(i.disposition != 'inactive' for p in result.plans for i in p.deferred_instances),
            inactive_instance_count=sum(i.disposition == 'inactive' for p in result.plans for i in p.deferred_instances),
            outside_instance_count=len(result.outside_instances),
            outside_instance_dispositions=dict(Counter(i.disposition for i in result.outside_instances)),
            relation_analysis='partial' if inferred else 'not_run', boundary_analysis='not_applicable',
            region_composition_policy='serial_regions', region_composition_execution='not_run',
            program_emission='not_run', downstream='not_run'),
        conditional_values=fact(execution.conditional_values),
        scopes=plans, deferred_scopes=fact(tuple(s for s in result.deferred_scopes if s.status != 'inactive')),
        inactive_scopes=fact(tuple(s for s in result.deferred_scopes if s.status == 'inactive')),
        outside_instances=fact(result.outside_instances),
        source_accounting=dict(source_mapping=fact(execution.source_mapping),
            inactive_operation_ids=[op.operation_id for op in execution.operations if op.disposition == 'inactive']),
        inherited_context=dict(p1_coverage_status=execution.coverage_status,
            p1_diagnostics=fact(execution.diagnostics),
            selected_structure_coverage_status=execution.selected.coverage_status,
            selected_structure_summary=structure_summary(execution.selected),
            representative_cta=fact(execution.representative_cta)),
        diagnostics=[],
        assumptions=['Endpoint inventory order is not actor order or execution order.',
                     'A semantic endpoint is not yet a backend Phase or Program operation.',
                     'Cost weights have not been applied to access or synchronization facts.',
                     'Cross-round components are reported separately; scalar/queue closure is not implied.',
                     'Whole-loop dependency transfer is not applicable under serial region composition.',
                     'Pipeline fill/drain is modeled by TileSight; no setup/cleanup inference is performed.',
                     'P3 region composition and Program emission have not run.']))
