"""Read-only old/new capability comparison; never used to fill new records."""
from math import prod


def compare(captured, bindings, module):
    from tilesight_for_tilelang.semantics.context import input_context
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.structure_pass import normalize_structure, walk_structure, structure_summary
    from tilesight_for_tilelang.frontend.contracts import payload
    context, _, _ = input_context(captured.planned, bindings, require_complete=False)
    old = normalize_structure(extract_structure(captured.planned.body), context,
                              compiler_layout_facts=captured.shared_layout_facts)
    gaps, mismatches = [], []
    counts = dict(matched_nodes=0, numeric_loop_bounds=0, exact_participants=0)
    new_axes = {a['axis_id']: a for c in module.contexts.values() for a in c.axes}
    for node in walk_structure(old.normalized_root):
        ref = node.source.node_id.replace('stmt:', 'node:', 1)
        new = module.nodes.get(ref)
        if new is None:
            continue
        counts['matched_nodes'] += 1
        if node.loop is not None and new.kind == 'loop' and node.loop.numeric_extent is not None:
            counts['numeric_loop_bounds'] += 1
            axis = new_axes.get(new.attributes['axis_id'])
            fact = axis['extent'] if axis else None
            value = int(fact.value) if fact and fact.state == 'known' and type(fact.value).__name__ in ('IntImm', 'int') else None
            row = dict(field='loop_extent', node=ref, old=node.loop.numeric_extent,
                       new=payload(fact))
            if value is None:
                gaps.append(row)
            elif value != node.loop.numeric_extent:
                mismatches.append(row)
        participants = node.context.participants
        operations = [module.operations[o] for o in new.operation_refs if module.operations[o].active]
        if participants is not None and participants.exact_membership and operations and new.kind in ('store', 'evaluate', 'binding'):
            # Only compare coordinate domains with an actual physical frame.
            if not participants.frame or participants.frame == ('implicit_issuer',):
                continue
            expected = prod(b - a for a, b in participants.box.bounds)
            counts['exact_participants'] += 1
            fact = operations[-1].participants.value['count']
            row = dict(field='participant_count', node=ref, old=expected, new=payload(fact))
            if fact.state != 'known':
                gaps.append(row)
            elif fact.value != expected:
                mismatches.append(row)
    return dict(old_summary=structure_summary(old), checked=counts, precision_gaps=gaps,
                value_differences=mismatches,
                note='Stage scopes differ. Differences require adjudication; old results are not an oracle.')
