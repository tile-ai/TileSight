"""Bind explicit S6 allocations using frozen S5 formulas, without Query."""
from math import prod
from ..work.integrate import Integrator, number
from .layout import integer


class IntegralCache:
    """One S6 model view's integrals of frozen profiles, before occurrence scaling."""
    def __init__(self, module):
        self.module = module
        self.values = {}

    def evaluate(self, key, expression, domains, budget):
        if key not in self.values:
            self.values[key] = Integrator(self.module.symbol_objects, budget).run(expression, domains)
        return self.values[key]


def quantities(module, event, enclosing_axes, *, budget=65536, integrals=None):
    from tilelang import tvm
    t = tvm.tirx
    if integrals is not None and integrals.module is not module:
        raise ValueError('work integral cache belongs to a different frozen module')
    allocation = event.work_allocation
    if allocation.get('work_owner') is False:
        return (), ()
    source_domains = allocation.get('source_domains')
    retained = {a['axis_id']: integer(a['extent']) for a in enclosing_axes}
    if source_domains is not None:
        # S6 supplies the mean denominator for the common Region axis. Other
        # enclosing loops still own their repetition in the detached tree.
        retained = {k: n for k, n in retained.items() if k != allocation.get('normalized_axis_id')}
        denominator = allocation['normalization_count']
    else:
        denominator = 1
        source_domains = (dict(axis_id=None, coordinates=None, allocation=allocation),)
    if any(n is None or n <= 0 for n in retained.values()):
        return (), ('work_retained_axis_count_unresolved',)
    denominator *= prod(retained.values())
    result, issues = [], []
    for ref in event.work_profile_refs:
        profile = module.work_profiles[ref]
        if profile['unresolved_fields']:
            issues.extend(profile['unresolved_fields']); continue
        total = 0.
        for item in source_domains:
            expr = profile['integrand']
            domains = [dict(d) for d in profile['domains']]
            recipe = item['allocation']
            spans = dict(recipe.get('restrictions', {}))
            axis, span = item['axis_id'], item['coordinates']
            if axis is not None:
                spans[axis] = (span['first'], span['first'] + (span['count']-1)*span['step'] + 1)
            known_axes = {d['axis_id'] for d in domains}
            if set(spans) - known_axes:
                issues.append('work_allocation_axis_missing'); break
            unchanged = all(number(d['lower']) == spans[d['axis_id']][0] and
                            number(d['extent']) == spans[d['axis_id']][1]-spans[d['axis_id']][0]
                            for d in domains if d['axis_id'] in spans)
            for d in domains:
                if d['axis_id'] in spans:
                    if d['lower'] is None or d['extent'] is None:
                        issues.append('work_allocation_domain_unresolved'); break
                    lo, hi = spans[d['axis_id']]
                    end = t.min(d['lower'] + d['extent'], hi)
                    d['lower'] = t.max(d['lower'], lo)
                    d['extent'] = t.max(0, end-d['lower'])
            else:
                if span is not None and span['step'] > 1 and span['count'] > 1:
                    unchanged = False
                    coordinate = module.symbol_objects[axis]
                    expr = t.if_then_else((coordinate-span['first']) % span['step'] == 0, expr, t.const(0, expr.dtype))
                # A split execution view may restrict independent scalar work.
                # Covered collective/logical axes cannot be multiplied again.
                participants = event.participants.value or {}
                original = module.operations[event.operation_ref].participants.value or {}
                points, frame = participants.get('exact_points'), tuple(participants.get('frame', ()))
                if points is not None and points != original.get('exact_points'):
                    unchanged = False
                    if not set(frame) <= known_axes:
                        issues.append('work_actor_partition_axis_missing'); break
                    unique = set(map(tuple, points))
                    bounds = [(min(p[i] for p in unique), max(p[i] for p in unique)+1)
                              for i in range(len(frame))] if unique else []
                    if unique and prod(hi-lo for lo, hi in bounds) == len(unique):
                        for d in domains:
                            if d['axis_id'] in frame:
                                lo, hi = bounds[frame.index(d['axis_id'])]
                                end = t.min(d['lower']+d['extent'], hi)
                                d['lower'] = t.max(d['lower'], lo)
                                d['extent'] = t.max(0, end-d['lower'])
                    else:
                        guard = t.const(False, 'bool')
                        for point in unique:
                            term = t.const(True, 'bool')
                            for coordinate, value in zip(frame, point):
                                term = t.And(term, module.symbol_objects[coordinate] == value)
                            guard = t.Or(guard, term)
                        expr = t.if_then_else(guard, expr, t.const(0, expr.dtype))
                if unchanged:
                    integral = profile['total']
                elif integrals is None:
                    integral = Integrator(module.symbol_objects, budget).run(expr, domains)
                else:
                    # Profile identity fixes the integrand and original domains.
                    # Every domain/actor/progression restriction participates in
                    # the key. Event IDs, aggregate shares and repeat divisors
                    # do not: they scale the same integral below, independently.
                    key = (event.operation_ref, profile.get('model_profile_ref', ref), budget, tuple((a,tuple(bounds)) for a,bounds in sorted(spans.items())),
                           axis, None if span is None else (span['first'], span['step'], span['count']),
                           frame, None if points is None else tuple(map(tuple, points)))
                    integral = integrals.evaluate(key, expr, domains, budget)
                value = number(integral.value) if integral.state == 'known' else None
                if value is None:
                    issues.append(integral.reason or 'work_numeric_value_unresolved'); break
                num, den = recipe.get('aggregate_share', (1, 1))
                total += value*num/den
                continue
            break
        else:
            metadata = {k:v for k,v in profile['quantity'].items() if k not in ('value_expr','formula')}
            result.append((dict(metadata, source_profile_ref=ref,
                                model_profile_ref=profile.get('model_profile_ref', ref)), total/denominator))
    return tuple(result), tuple(dict.fromkeys(issues))
