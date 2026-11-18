"""Inner-serial scheduling instances; representative ordinals are not addresses.

S1-S5 facts remain immutable. Exact instances bind source coordinates; cap16
instances retain the entire source domain and a separate scheduling ordinal.
Work allocation restricts an existing S5 profile, then divides its aggregate
over compressed axes. It never multiplies an already integrated profile by N.
"""
from dataclasses import replace
from fractions import Fraction
from .facts import integer


MODES = ('full', 'cap16')


class InnerLoopPending(Exception):
    pass


def validate_mode(mode):
    if mode not in MODES:
        raise ValueError('inner_loop_mode must be full or cap16')


def choices(facts, loop_ref, axis, parents=(), *, mode='cap16', budget=4096):
    validate_mode(mode)
    bindings = exact_bindings(parents)
    if axis is None:
        raise InnerLoopPending('inner_loop_axis_missing')
    lower_expr = facts.substitute(axis['lower'].value, bindings)
    extent_expr = facts.substitute(axis['extent'].value, bindings)
    lo, n = integer(lower_expr), integer(extent_expr)
    step = integer(axis.get('step', 1))
    variable = False
    if (lo is None or n is None) and mode == 'cap16':
        analyzer = facts.q.tvm.arith.Analyzer()
        # A retained main axis may parameterize this inner count. Bind its
        # source range for a finite envelope, never a representative round.
        context = facts.m.contexts.get(axis['extent'].context_ref)
        parent_ids = {x['axis_id'] for x in parents}
        for source in context.axes if context else ():
            if (source['kind'] != 'temporal_loop' or source['axis_id'] == axis['axis_id']
                    or source['axis_id'] in parent_ids):
                continue
            if source['lower'].state == source['extent'].state == 'known':
                lower = facts.substitute(source['lower'].value, bindings)
                extent = facts.substitute(source['extent'].value, bindings)
                analyzer.bind(facts.m.symbol_objects[source['axis_id']],
                              facts.q.tvm.ir.Range.from_min_extent(lower, extent))
        for item in parents:
            if item['actual_value'] is None:
                analyzer.bind(facts.m.symbol_objects[item['axis_id']],
                              facts.q.tvm.ir.Range(item['lower'], item['extent']))
        if hasattr(lower_expr, 'dtype') and hasattr(extent_expr, 'dtype'):
            lower_bound = analyzer.const_int_bound(lower_expr)
            count_bound = analyzer.const_int_bound(extent_expr)
            end_bound = analyzer.const_int_bound(lower_expr + extent_expr)
            if (-2**63 < lower_bound.min_value <= end_bound.max_value < 2**63 - 1
                    and 0 <= count_bound.min_value <= count_bound.max_value < 2**63 - 1):
                lo, n = int(lower_bound.min_value), int(count_bound.max_value)
                source_span = int(end_bound.max_value) - lo
                variable = True
    if lo is None or n is None or n < 0 or step != 1:
        raise InnerLoopPending('inner_loop_domain_unresolved')
    count = n if mode == 'full' else min(n, 16)
    if count > budget:
        raise InnerLoopPending('inner_loop_instance_budget')
    for index in range(count):
        yield dict(loop_ref=loop_ref, axis_id=axis['axis_id'], lower=lo,
                   extent=source_span if variable else n, source_lower=lower_expr,
                   source_extent=extent_expr, maximum_trip_count=n,
                   variable_count=variable,
                   representative_index=index, representative_count=count,
                   actual_value=lo + index if count == n and not variable else None,
                   unit_repeat_scale=None if variable else (n, count), mode=mode)


def exact_bindings(instances):
    return {x['axis_id']: x['actual_value'] for x in instances if x['actual_value'] is not None}


def signature(instances):
    return tuple((x['loop_ref'], x['actual_value'] if x['actual_value'] is not None
                  else x['representative_index']) for x in instances)


def paths(facts, loops, *, mode='cap16', budget=4096):
    """Nested headers bind exact parents only; no representative substitution."""
    visited = 0
    def walk(index, parents):
        nonlocal visited
        if index == len(loops):
            visited += 1
            if visited > budget:
                raise InnerLoopPending('inner_loop_instance_budget')
            yield parents
            return
        ref, axis = loops[index]
        for item in choices(facts, ref, axis, parents, mode=mode, budget=budget):
            yield from walk(index + 1, (*parents, item))
    yield from walk(0, ())


def allocation(instances):
    share = Fraction(1)
    for item in instances:
        if item['actual_value'] is None:
            share /= item['representative_count']
    return dict(restrictions={x['axis_id']: (x['actual_value'], x['actual_value'] + 1)
                              for x in instances if x['actual_value'] is not None},
                aggregate_axis_ids=tuple(x['axis_id'] for x in instances if x['actual_value'] is None),
                aggregate_share=(share.numerator, share.denominator),
                basis='restricted_S5_profile_not_unit_cost',
                physical_storage_scale=1)


def attach(event, instances):
    return replace(event, inner_iterations=tuple(instances), work_allocation=allocation(instances))


def compressed(event):
    return tuple(x for x in event.inner_iterations if x['actual_value'] is None)


def work_quantities(module, event, restrictions=None, *, budget=65536):
    """Evaluate the allocation recipe over the caller's retained-axis domain.

    Without a main-axis restriction this returns total work over that axis,
    not a per-main-round cost. Source S5 profiles and tile shapes are untouched.
    """
    from ..work.profiles import integrate_profile
    recipe = event.work_allocation or allocation(())
    restrictions = dict(restrictions or {})
    if set(restrictions) & set(recipe['aggregate_axis_ids']):
        raise ValueError('compressed axes must be integrated over their source domain')
    for axis, bounds in recipe['restrictions'].items():
        if axis in restrictions and restrictions[axis] != bounds:
            raise ValueError('conflicting exact inner coordinate restriction')
        restrictions[axis] = bounds
    numerator, denominator = recipe['aggregate_share']
    result = {}
    for ref in event.work_profile_refs:
        value = integrate_profile(module, ref, restrictions, budget=budget)
        if value.state == 'known':
            from tilelang import tvm
            value = replace(value, value=tvm.arith.Analyzer().simplify(
                tvm.tirx.Cast('float64', value.value) * numerator / denominator))
        result[ref] = value
    return result
