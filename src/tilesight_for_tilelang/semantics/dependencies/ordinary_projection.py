"""Account ordinary relations against actual public Sequence completion order.

No added operations, artificial Pipeline, scheduler or name-based endpoint joins.
"""
from ..collector import occurrences
from ..contracts import OrdinaryProjection, SequenceConsumption


def sequence_sites(program, sight):
    result = {}

    def walk(region, launch, path):
        if isinstance(region, sight.Sequence):
            for position, child in enumerate(region.children):
                if hasattr(child, 'op_id'):
                    result[(launch, child.op_id)] = (path, position)
                else:
                    walk(child, launch, path + (position,))
        elif isinstance(region, sight.Loop):
            for section in ('prologue', 'body', 'epilogue'):
                child = getattr(region, section)
                if child is not None:
                    walk(child, launch, path + (region.loop_id, section))
        # A Pipeline is intentionally not a Sequence.
    for launch in program.launches:
        walk(launch.body, launch.name, ())
    return result


def project_ordinary(neutral, emitted, sight, builder_products):
    data = neutral.ordinary_interpretation
    if data is None:
        return OrdinaryProjection(gaps=('ordinary_source_not_interpreted',))
    gaps, consumed = list(data.gaps) + [g.reason for g in data.summary.gaps], []
    paths = dict(occurrences(neutral.items))
    bindings = {}
    for binding in neutral.source_product_bindings:
        op = paths.get(binding.canonical_path)
        bindings.setdefault((binding.event_id, binding.product_index), []).append(op)
    # Actual Builder-return identities, not adapter operation names.
    sites = {(s.launch, s.op.op_id): s for s in emitted.program.op_sites()}
    target_products = {}
    for key, ops in bindings.items():
        if len(ops) != 1 or ops[0] is None:
            continue
        actual = [(s.launch, s.op.op_id) for s in sites.values()
                  if s.op.op_id in builder_products and builder_products[s.op.op_id][0] is ops[0]]
        if actual:
            target_products[key] = tuple(actual)
    source_keys = {}
    for record in data.products:
        source_keys.setdefault(record.source, []).append(record.key)
    positions = sequence_sites(emitted.program, sight)
    for cell in data.summary.cells:
        if not cell.summary.complete:
            gaps.extend(g.reason for g in cell.summary.gaps)
            gaps.extend(g.reason for case in cell.summary.cases for g in case.transfer.gaps)
            gaps.append('ordinary_cell_transfer_incomplete')
            continue
        for case in cell.summary.cases:
            for edge in case.transfer.dependencies:
                left = source_keys.get(edge.source.source, ())
                right = source_keys.get(edge.target.source, ())
                if (len(left) != 1 or len(right) != 1 or edge.source.product != 0 or
                        edge.target.product != 0 or edge.axis_relations or
                        edge.source.iterations or edge.target.iterations):
                    gaps.append('ordinary_relation_endpoint_or_round_not_projected')
                    continue
                a, b = target_products.get(left[0], ()), target_products.get(right[0], ())
                proposed = []
                for src in a:
                    for dst in b:
                        x, y = positions.get(src), positions.get(dst)
                        if src[0] != dst[0] or x is None or y is None or x[0] != y[0] or x[1] >= y[1]:
                            proposed = []
                            break
                        proposed.append(SequenceConsumption(left[0], right[0], src[1], dst[1],
                                                           src[0], x[0], x[1], y[1], edge.kind))
                    if not proposed:
                        break
                if len(proposed) != len(a)*len(b) or not proposed:
                    gaps.append('ordinary_sequence_endpoints_not_ordered')
                    continue
                consumed.extend(proposed)
    return OrdinaryProjection(tuple(dict.fromkeys(consumed)), tuple(dict.fromkeys(gaps)), data.products)


def ordinary_payload(result):
    if result is None:
        return None
    return {
        'consumer': 'official_sequence_completion_order',
        'added_dependencies': 0,
        'gaps': list(result.gaps),
        'aggregate_products': [{
            'source_product': p.key, 'source': p.source.node_id, 'kind': p.original.kind,
            'consumed_axes': [{'source': a.source.node_id, 'variable': str(a.variable),
                              'execution': a.execution, 'extent': a.extent}
                             for a in p.consumed_axes]} for p in result.products],
        'consumed': [{
            'kind': c.kind, 'source_product': c.source_key, 'target_product': c.target_key,
            'source_site': c.source_site, 'target_site': c.target_site, 'launch': c.launch,
            'sequence_path': c.sequence_path, 'positions': (c.source_position, c.target_position),
            'events': ('done', 'start')} for c in result.consumed]}
