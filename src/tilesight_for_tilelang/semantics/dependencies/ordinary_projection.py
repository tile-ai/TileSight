"""Consume ordinary relations through actual official structured completion.

No added work, dependencies, scheduler, or source-name endpoint joins.
"""
from ..collector import occurrences
from ..contracts import OrdinaryConsumption, OrdinaryProjection
from .ordinary_coordinates import loop_coordinates, ordinal_families, same_work_instance
from .ordinary_order import execution_index, serial_order


def project_ordinary(neutral, emitted, sight, builder_products):
    data = neutral.ordinary_interpretation
    if data is None:
        return OrdinaryProjection(gaps=('ordinary_source_not_interpreted',))
    gaps = list(data.gaps) + [g.reason for g in data.summary.gaps]
    consumed, empty = [], []
    paths = dict(occurrences(neutral.items))
    bindings = {}
    for binding in neutral.source_product_bindings:
        bindings.setdefault((binding.event_id, binding.product_index), []).append(
            paths.get(binding.canonical_path))
    sites = {(s.launch, s.op.op_id): s for s in emitted.program.op_sites()}
    target_products = {}
    for key, ops in bindings.items():
        if len(ops) == 1 and ops[0] is not None:
            actual = [(s.launch, s.op.op_id) for s in sites.values()
                      if s.op.op_id in builder_products and builder_products[s.op.op_id][0] is ops[0]]
            if actual:
                target_products[key] = tuple(actual)
    source_keys = {record.key: record.source for record in data.products}
    index = execution_index(emitted.program, sight)
    if index.gaps:
        return OrdinaryProjection(gaps=tuple(dict.fromkeys(gaps + list(index.gaps))), products=data.products)
    coordinates = loop_coordinates(neutral, emitted, index, builder_products)
    for cell_id, cell in enumerate(data.summary.cells):
        if not cell.summary.complete:
            gaps.extend(g.reason for g in cell.summary.gaps)
            gaps.extend(g.reason for case in cell.summary.cases for g in case.transfer.gaps)
            gaps.append('ordinary_cell_transfer_incomplete')
            continue
        for case_id, case in enumerate(cell.summary.cases):
            for relation_id, edge in enumerate(case.transfer.dependencies):
                left, right = edge.source.product_key, edge.target.product_key
                if (left is None or right is None
                        or source_keys.get(left) != edge.source.source
                        or source_keys.get(right) != edge.target.source
                        or left[1] != edge.source.product or right[1] != edge.target.product):
                    gaps.append('ordinary_relation_endpoint_not_projected')
                    continue
                a, b = target_products.get(left, ()), target_products.get(right, ())
                if not a or not b:
                    gaps.append('ordinary_actual_endpoint_missing')
                    continue
                same_instance = same_work_instance(edge.source, edge.target, case)
                proposed, vacuous, failed = [], [], False
                for src in a:
                    for dst in b:
                        x, y = index.sites.get(src), index.sites.get(dst)
                        if x is None or y is None:
                            gaps.append('ordinary_actual_endpoint_missing')
                            failed = True
                            continue
                        rounds = ordinal_families(edge, x, y, coordinates)
                        if rounds.gap:
                            gaps.append(rounds.gap)
                            failed = True
                            continue
                        result = serial_order(x, y, rounds.source, rounds.target, rounds.equations,
                                              same_instance=same_instance)
                        if result.status == "gap":
                            gaps.append(result.gap)
                            failed = True
                            continue
                        record = OrdinaryConsumption(
                            left, right, src[1], dst[1], src[0], edge.kind,
                            result.rule, result.scope, result.detail, (cell_id, case_id), relation_id,
                            tuple(rounds.source.items()), tuple(rounds.target.items()),
                            tuple((scope, eq.delta, eq.target_interval) for scope, eq in rounds.equations.items()),
                            edge, case.domain)
                        (vacuous if result.status == "empty" else proposed).append(record)
                # A partial subset of one relation is not fully consumed.
                if not failed:
                    consumed.extend(proposed)
                    empty.extend(vacuous)
    return OrdinaryProjection(tuple(dict.fromkeys(consumed)), tuple(dict.fromkeys(gaps)),
                              data.products, tuple(dict.fromkeys(empty)),
                              tuple(sorted(target_products.items())))


def ordinary_payload(result):
    if result is None:
        return None
    from ...progress import fact

    def payload(c):
        return fact({
            'kind': c.kind, 'source_product': c.source_key, 'target_product': c.target_key,
            'source_site': c.source_site, 'target_site': c.target_site, 'launch': c.launch,
            'basis': c.rule, 'scope': c.scope, 'detail': c.detail, 'case': c.case,
            'relation_id': c.relation_id,
            'source_operand': c.relation.source.operand,
            'target_operand': c.relation.target.operand,
            'intersection': c.relation.intersection,
            'case_domain': c.domain,
            'source_rounds': c.source_iterations, 'target_rounds': c.target_iterations,
            'axis_equations': c.equations,
            'source_selections': c.relation.source.iterations,
            'target_selections': c.relation.target.iterations,
            'source_axis_relations': c.relation.axis_relations,
            'work_instance_axes': tuple(a for a in c.relation.source.domain.axes
                                        if a.execution == 'coherent_parameter'),
            'sequence_path': c.scope if c.rule == "sequence_completion" else (),
            'positions': (c.source_position, c.target_position) if c.rule == "sequence_completion" else (),
            'events': ('done', 'start')})

    return {
        'consumer': 'official_structured_completion_order',
        'added_dependencies': 0,
        'gaps': list(result.gaps),
        'aggregate_products': [{
            'source_product': p.key, 'source': p.source.node_id, 'kind': p.original.kind,
            'consumed_axes': [{'source': a.source.node_id, 'variable': str(a.variable),
                              'execution': a.execution, 'extent': a.extent}
                             for a in p.consumed_axes]} for p in result.products],
        'consumed': [payload(c) for c in result.consumed],
        'empty_relations': [payload(c) for c in result.empty]}
