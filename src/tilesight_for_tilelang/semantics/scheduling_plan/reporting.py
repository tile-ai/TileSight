"""Detached P1 report projections; no semantic interpretation."""
from collections import Counter

from ...progress import fact
from ..access_descriptions import access_inventory_report
from ..scoped_context import loop_domain_report
from ..structure_pass import structure_report


def execution_structure_report(result):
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
                    stages=node.stages, loop=None if node.original.loop is None else loop_domain_report(node.original.loop),
                    loop_classification_basis='selected_structure_loop_domain',
                    source_annotations=(dict(node.original.syntax.attribute('annotations', {}) or {})
                                        if node.original.syntax is not None else {}),
                    children=[dict(role=role, node=tree(child)) for role, child in node.children])

    target = tree(result.root)
    operations = []
    for item, inventory in zip(result.operations, access_inventory_report(tuple(o.site for o in result.operations))):
        inventory.update(operation_id=item.operation_id, owner=item.owner, disposition=item.disposition,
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
    return fact(dict(schema='tilesight-execution-structure/v1', input_identity=result.input_identity,
        summary=dict(stage='execution-structure', execution_status='completed', coverage_status=result.coverage_status,
                     node_kinds=dict(kinds), operation_count=len(operations),
                     diagnostic_codes=dict(Counter(i.code for i in result.diagnostics)),
                     program_emission='not_assessed', downstream='not_run',
                     structural_transformations='deferred' if kinds['deferred_region'] else 'represented'),
        target_tree=target, operations=operations, source_mapping=[dict(source=s, occurrence=o, owner=t, disposition=d)
            for s, o, t, d in result.source_mapping],
        retained_regions=deferred(result.root), diagnostics=result.diagnostics,
        selections=result.selected.selections, excluded_sources=result.selected.exclusions,
        ws_groups=selected['ws_groups'], issuers=selected['issuers'],
        inherited_context=dict(summary=selected['summary']),
        assumptions=['No period expansion or WS conversion.',
                     'Node operation members do not impose expression evaluation order.',
                     'Workload, dependencies, Program emission and latency have not run.']))
