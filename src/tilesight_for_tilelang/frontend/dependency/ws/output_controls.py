"""Contract structurally identified coordinate selectors at exact occurrences."""
from copy import copy
from .handoffs import compose
from .projection import analyze


def project(module, prepared):
    graph = prepared.graph_analysis
    main_axes = {prepared.loops[r]['axis']['axis_id']
                 for r in prepared.projection_analysis['main_loop_refs']}
    selectors = []
    for ref, view in graph['domains'].items():
        event = graph['events'].get(ref)
        if event is None or view.get('internal_kind') or not view.get('inner_iterations'):
            continue
        op = module.operations[event.operation_ref]
        if op.work.get('disposition') != 'dependency_only' or event.work_profile_refs:
            continue
        node = module.nodes[op.owner_node_ref]
        attr = node.attributes.get('predicate_attribution', {})
        result_ids = {r['result_id'] for r in op.result_specs}
        inner_axes = {i['axis_id'] for i in view['inner_iterations']}
        axes = set(attr.get('value_axis_ids', ()))
        if (node.kind == 'branch' and node.expr_refs.get('predicate') in result_ids
                and op.semantics['completion'] == 'immediate' and not op.semantics['effects']
                and attr.get('complete') and not attr.get('data_refs')
                and not attr.get('unresolved_refs') and axes & main_axes and axes & inner_axes
                and axes <= main_axes | inner_axes):
            selectors.append(ref)
    if not selectors:
        return prepared, ()
    rows = list(graph['relations']); ledger = []
    for ref in selectors:
        incoming = [r for r in rows if r['target_domain_ref'] == ref]
        outgoing = [r for r in rows if r['source_domain_ref'] == ref]
        if any(r['source_domain_ref'] == r['target_domain_ref'] for r in incoming + outgoing):
            # Do not hide an actual control recurrence.
            continue
        replacements = []
        for a in incoming:
            for b in outgoing:
                hit = compose(a, b)
                if hit is None:
                    continue
                replacements.append(dict(a, **hit,
                    target=b['target'], target_domain_ref=b['target_domain_ref'],
                    target_loop_ref=b['target_loop_ref'], target_event=b['target_event'],
                    reasons=tuple(dict.fromkeys((*a['reasons'], *b['reasons'], 'coordinate_selector_projection'))),
                    assumptions=tuple(dict.fromkeys((*a['assumptions'], *b['assumptions']))),
                    proofs=(*a['proofs'], *b['proofs'], dict(selector_domain_ref=ref))))
        rows = [r for r in rows if ref not in (r['source_domain_ref'], r['target_domain_ref'])]
        rows.extend(replacements)
        ledger.append(dict(domain_ref=ref, rule='inner_coordinate_selector',
                           incoming=len(incoming), outgoing=len(outgoing), replacements=len(replacements)))
    removed = {r['domain_ref'] for r in ledger}
    result = copy(prepared)
    result.graph_analysis = dict(graph,
        domains={r: v for r, v in graph['domains'].items() if r not in removed},
        events={r: e for r, e in graph['events'].items() if r not in removed},
        relations=tuple(rows),
        actor_cells=tuple(dict(c, domain_refs=tuple(r for r in c['domain_refs'] if r not in removed))
                          for c in graph['actor_cells']))
    result.projection_analysis = analyze(result)
    return result, tuple(ledger)
