"""Detached pipeline-local inventory reports; no inferred execution order."""
from collections import Counter

from ...progress import fact
from ..access_descriptions import access_inventory_report
from ..scoped_context import loop_domain_report
from ..structure_pass import structure_summary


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
        plans.append(dict(scope_id=plan.scope_id, source=node.source, occurrence=node.occurrence,
            segment_id=node.segment_id, stages=node.stages,
            axis_ref=plan.scope_id + ':axis',
            loop=loop_domain_report(node.original.loop), effective_domain=fact(node.effective_domain),
            endpoints=[endpoint(item) for item in plan.endpoints],
            issuer_refs=sorted({item.operation.issuer.issuer_ref for item in plan.endpoints
                               if item.operation.issuer and item.operation.issuer.issuer_ref is not None}),
            deferred_instances=fact(plan.deferred_instances),
            deferred_regions=[dict(node_id=item.node_id, source=item.source, reason=item.reason)
                              for item in plan.deferred_regions],
            inherited_diagnostics=fact(plan.inherited_diagnostics),
            relation_analysis=dict(execution_status=plan.relation_status, reason='inventory_checkpoint'),
            boundary_analysis=dict(execution_status=plan.boundary_status, reason='inventory_checkpoint'),
            relations=None, boundary=None))
    return fact(dict(schema='tilesight-pipeline-analysis/v1', input_identity=result.input_identity,
        summary=dict(stage='pipeline-analysis', checkpoint='instance_inventory', execution_status='completed',
            inventory_status='completed',
            coverage_status='not_assessed' if plans else 'not_applicable',
            identified_scope_count=len(plans), deferred_scope_count=len(result.deferred_scopes),
            endpoint_count=sum(len(plan.endpoints) for plan in result.plans),
            deferred_instance_count=sum(len(plan.deferred_instances) for plan in result.plans),
            outside_instance_count=len(result.outside_instances),
            outside_instance_dispositions=dict(Counter(i.disposition for i in result.outside_instances)),
            relation_analysis='not_run', boundary_analysis='not_run',
            program_emission='not_run', downstream='not_run'),
        scopes=plans, deferred_scopes=fact(result.deferred_scopes),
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
                     'Relations and boundary transfer are not analyzed at this checkpoint.']))
