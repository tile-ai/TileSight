"""Detached P1 report projections; no semantic interpretation."""
from collections import Counter

from ...progress import fact
from ..access_descriptions import access_inventory_report
from ..scoped_context import loop_domain_report
from ..structure_pass import structure_report


def execution_structure_report(result):
    from ..participant_domains import participant_report
    from .ws.reporting import ws_prepared_report
    selected = structure_report(result.selected)
    source_nodes = {}

    def index(node):
        source_nodes[tuple(node['occurrence'])] = node
        for child in node['children']:
            index(child['node'])

    index(selected['normalized_tree'])
    kinds = Counter()

    def tree(node):
        kinds[node.kind] += 1
        return dict(node_id=node.node_id, kind=node.kind, source=node.source,
                    occurrence=list(node.occurrence), operations=list(node.operations), reason=node.reason,
                    stages=node.stages, pipeline_id=node.pipeline_id, segment_id=node.segment_id, effective_domain=fact(node.effective_domain), loop=None if node.original.loop is None else loop_domain_report(node.original.loop),
                    loop_classification_basis='selected_structure_loop_domain',
                    source_annotations=(dict(node.original.syntax.attribute('annotations', {}) or {})
                                        if node.original.syntax is not None else {}),
                    children=[dict(role=role, node=tree(child)) for role, child in node.children])

    target = tree(result.root)
    operations = []
    for item, inventory in zip(result.operations, access_inventory_report(tuple(o.site for o in result.operations))):
        inventory.update(operation_id=item.operation_id, source_owner=item.owner, disposition=item.disposition,
                         issuer_ref=item.issuer.issuer_ref if item.issuer else None,
                         issuer_status=item.issuer.status if item.issuer else 'not_analyzed',
                         execution_domain=[loop_domain_report(a) for a in item.context.context.axes],
                         predicates=fact(item.context.context.predicates),
                         accounting='source_occurrence_unscaled; no new work or timing assigned')
        operations.append(inventory)
    def deferred(node):
        output = []
        if node.kind in ('deferred_region', 'excluded'):
            output.append(dict(node_id=node.node_id, reason=node.reason,
                               source_tree=source_nodes[node.occurrence]))
        for _, child in node.children:
            output.extend(deferred(child))
        return output
    return fact(dict(schema='tilesight-execution-structure/v4', input_identity=result.input_identity,
        summary=dict(stage='execution-structure', execution_status='completed', coverage_status=result.coverage_status,
                     node_kinds=dict(kinds), ws_scope_count=len(result.ws_scopes), operation_count=len(operations), instance_count=len(result.instances),
                     diagnostic_codes=dict(Counter(i.code for i in result.diagnostics)),
                     slot_statuses=dict(Counter(i.status for i in result.slot_regions)),
                     aggregation_statuses=dict(Counter(i['plan'].status for i in result.multiplicity_plans)),
                     nonuniform_occurrence_operations=sum(i['plan'].nonuniform is True for i in result.multiplicity_plans),
                     condition_assumption_count=sum(len(f.assumptions) for f in result.conditional_values),
                     program_emission='not_assessed', downstream='not_run',
                     structural_transformations='deferred' if kinds['deferred_region'] else 'represented'),
        policy=dict(inner_loop_mode=result.inner_loop_mode, representative_limit=16 if result.inner_loop_mode == 'cap16' else None, cost_scaling='not_applied'),
        ws_scopes=[ws_prepared_report(s) for s in result.ws_scopes],
        instances=[dict(fact(i), participants=participant_report(i.participants) if i.participants else None)
                   for i in result.instances], expansions=result.expansions, pipeline_scopes=result.pipeline_scopes,
        segments=result.segments, parameter_domains=result.parameter_domains, slot_regions=result.slot_regions,
        multiplicity_plans=result.multiplicity_plans, conditional_values=result.conditional_values,
        representative_cta=result.representative_cta,
        target_tree=target, operations=operations, source_mapping=[dict(source=s, occurrence=o, owner=t, disposition=d)
            for s, o, t, d in result.source_mapping],
        retained_regions=deferred(result.root), diagnostics=result.diagnostics,
        selections=result.selected.selections, excluded_sources=result.selected.exclusions,
        ws_groups=selected['ws_groups'], issuers=selected['issuers'],
        inherited_context=dict(summary=selected['summary']),
        assumptions=['Ordinary Pipeline and WS role-internal serial loops are prepared separately; WS protocol solving has not run.',
                     'When a representative CTA is chosen, it is bound consistently across this P1 scenario; CTA-dependent paths and workloads may vary across the launch.',
                     'CTA first-arm preference is solved outside unresolved loop/thread alternatives; nested alternatives simplify under the same final CTA binding.',
                     'Representative indices are not actual coordinates; cost weights are plans, not applied costs.',
                     'Guarded and participant group arms are not serial schedules.',
                     'Buffer shapes, allocations, strides, addresses and source workload remain unchanged.',
                     'Node operation members do not impose expression evaluation order.',
                     'Per-operation multiplicity averages are cost plans; work-valued sums require later cost binding.',
                     'Segment boundaries preserve physical buffers; cross-segment overlap is not modeled.',
                     'Workload, dependencies, Program emission and latency have not run.']))
