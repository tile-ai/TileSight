"""Choose one physical CTA for the complete P1 scenario.

First-arm preference is constrained by the choices already made. A failed proof
is never an infeasibility proof, and temporal/thread coordinates stay symbolic.
"""
from .contracts import RepresentativeCta
from ..structure import WS_SCOPE_ATTRIBUTE


def _walk(node):
    yield node
    for _, child in node.children:
        yield from _walk(child)


def plan_representative_cta(selected, *, evaluation_limit=200_000):
    index = selected.queries.index
    coordinates = tuple(c for c in index.coordinates if c.kind == 'cta')
    if not coordinates:
        return RepresentativeCta('not_applicable', evaluation_limit=evaluation_limit)
    from tilelang import tvm
    from ..context import ExpressionContext
    from ..expressions import _safe_value
    from ..scoped_context import restore_expressions
    t = tvm.tirx
    symbols = {s.symbol_id: s.variable for s in index.symbols}
    cta_ids = {c.symbol_id for c in coordinates}
    varying = any(cta_ids.intersection(r.coordinate_ids) for r in selected.queries.results) or any(
        r.symbol_id in cta_ids for u in index.uses for r in u.references)
    nodes = tuple(_walk(selected.normalized_root))
    dimensions, bindings, conditions, guards = {}, [], [], []
    evaluations = 0

    def result(status, reason='', point=None):
        grid = tuple(dimensions.get('blockIdx.' + axis, 1) for axis in 'xyz')
        chosen = () if point is None else tuple(zip(('blockIdx.x', 'blockIdx.y', 'blockIdx.z'), point))
        values = () if point is None else tuple((c.symbol_id, point['xyz'.index(c.physical_tag[-1])]) for c in coordinates)
        linear = None if point is None else point[0] + grid[0] * (point[1] + grid[1] * point[2])
        return RepresentativeCta(status, reason, grid, chosen, linear, values,
                                 tuple(conditions), varying, evaluations, evaluation_limit)

    for coordinate in coordinates:
        if coordinate.physical_tag not in ('blockIdx.x', 'blockIdx.y', 'blockIdx.z'):
            return result('unresolved', 'cta_physical_tag_unavailable')
        domains = [n.loop for n in nodes if n.loop is not None and n.loop.source == coordinate.source]
        if not domains:
            # Do not infer launch geometry from an unrepresented source scope.
            return result('unresolved', 'cta_launch_domain_unavailable')
        sizes = {(d.numeric_minimum, d.numeric_extent) for d in domains}
        if len(sizes) != 1:
            return result('unresolved', 'cta_launch_geometry_conflict')
        start, count = next(iter(sizes))
        if start != 0 or count is None or count < 0:
            return result('unresolved', 'cta_launch_domain_unresolved')
        tag = coordinate.physical_tag
        if tag in dimensions and dimensions[tag] != count:
            return result('unresolved', 'cta_launch_geometry_conflict')
        dimensions[tag] = count
        if count == 0:
            return result('empty', 'cta_launch_empty')
        bindings.append((symbols[coordinate.symbol_id], 'xyz'.index(tag[-1])))
    if any(size == 0 for size in dimensions.values()):
        return result('empty', 'cta_launch_empty')
    analyzer = tvm.arith.Analyzer()
    safety_context = ExpressionContext({})
    # Only scope-entry constraints are inputs. Branch-narrowed descendant
    # ranges must not be mistaken for constraints on the complete launch.
    entry = restore_expressions(selected.normalized_root.context.expressions)
    explicit = dict(getattr(selected, 'coordinate_bindings', ()))
    for coordinate in coordinates:
        variable = symbols[coordinate.symbol_id]
        restrictions = []
        if coordinate.symbol_id in explicit:
            restrictions.append(variable == explicit[coordinate.symbol_id])
        for table in (entry.fixed_coordinates, entry.vmap):
            if variable in table:
                restrictions.append(variable == table[variable])
        bounds = entry.ranges.get(variable)
        if bounds is not None:
            restrictions.append(t.And(variable >= bounds.min, variable < bounds.min + bounds.extent))
        for restriction in restrictions:
            guards.append(restriction)
            conditions.append(dict(source='entry_context', occurrence=(), condition=str(restriction),
                arm='required', excluded_infeasible_arms=()))

    def search(predicates):
        nonlocal evaluations
        grid = tuple(dimensions.get('blockIdx.' + axis, 1) for axis in 'xyz')
        for z in range(grid[2]):
            for y in range(grid[1]):
                for x in range(grid[0]):
                    if evaluations >= evaluation_limit:
                        return 'unknown', None, 'cta_search_evaluation_limit'
                    evaluations += 1
                    point = (x, y, z)
                    env = {variable: t.IntImm(variable.dtype, point[axis]) for variable, axis in bindings}
                    unknown, rejected = False, False
                    for predicate in predicates:
                        if predicate is None:
                            unknown = True
                            continue
                        try:
                            bound = t.stmt_functor.substitute(predicate, env)
                            if not _safe_value(bound, safety_context):
                                unknown = True
                                continue
                            value = analyzer.simplify(bound)
                        except Exception:
                            # Native interpretation failure is not a proof that
                            # this point (or the preferred arm) is infeasible.
                            unknown = True
                            continue
                        if not isinstance(value, t.IntImm):
                            unknown = True
                        elif not int(value):
                            rejected = True
                            break
                    if rejected:
                        continue
                    if unknown:
                        return 'unknown', None, 'cta_path_condition_unresolved'
                    return 'sat', point, ''
        return 'unsat', None, ''

    marked = {g.marker_occurrence for g in selected.ws_groups}

    def visit(node):
        if node.status == 'inactive' or node.context.empty:
            return ''
        if node.ws is not None or node.occurrence in marked or (node.syntax is not None and node.syntax.kind == 'attribute'
                and node.syntax.attribute('attr_key') == WS_SCOPE_ATTRIBUTE):
            return ''
        guard = node.execution_condition
        # Arms under symbolic loop/thread membership are not a single path.
        # Binding the final CTA may simplify them during the one reconstruction,
        # but neither arm contributes constraints to the global CTA search.
        if node.participation is not None or guard is not None and guard.coordinate_kinds != ('cta',):
            return ''
        if guard is not None and guard.coordinate_kinds == ('cta',):
            if not guard.attribution_complete:
                return 'cta_path_condition_unresolved'
            if guard.condition.value is None:
                # The branch still owns both alternatives, but its unavailable
                # value is not a launch-domain restriction.  This occurs when
                # a numerical condition combines a known CTA-derived value
                # with runtime data.  Choosing a physical CTA does not require
                # choosing that numerical arm; the subsequent reconstruction
                # keeps or selects the alternatives under the bound CTA.
                return ''
            predicate = guard.condition.value
            state, _, reason = search((*guards, predicate))
            arm = 'then'
            rejected = ()
            if state == 'unknown':
                return reason
            if state == 'unsat':
                arm, predicate, rejected = 'else', t.Not(predicate), ('then',)
                state, _, reason = search((*guards, predicate))
                if state == 'unknown':
                    return reason
                if state == 'unsat':
                    return 'cta_path_infeasible'
            guards.append(predicate)
            conditions.append(dict(source=node.source.node_id, occurrence=node.occurrence,
                condition=str(guard.condition.value), arm=arm, excluded_infeasible_arms=rejected))
            for role, child in node.children:
                if role in (arm, 'condition'):
                    reason = visit(child)
                    if reason:
                        return reason
            return ''
        for _, child in node.children:
            reason = visit(child)
            if reason:
                return reason
        return ''

    reason = visit(selected.normalized_root)
    if reason:
        return result('empty' if reason == 'cta_path_infeasible' else 'unresolved', reason)
    if not guards:
        return result('chosen', point=(0, 0, 0))
    state, point, reason = search(guards)
    return result('chosen', point=point) if state == 'sat' else result(
        'empty' if state == 'unsat' else 'unresolved', reason or 'cta_path_infeasible')
