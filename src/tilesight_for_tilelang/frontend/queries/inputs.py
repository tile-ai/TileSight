"""Bounded queries of supplied input tables, never replaying program loops."""
from dataclasses import replace
from ..contracts import Fact
from ..extraction import key


def symbols(query, expr):
    result = set()
    def visit(node):
        if type(node).__name__ in ('Var', 'SizeVar'):
            result.add(key(node))
    query.t.stmt_functor.post_order_visit(query.t.Evaluate(expr), visit)
    return result


def _supplied_value(query, expression, indices, supplied, ctx, partial, budget=65536):
    """Return an exact scalar or an overapproximating integer range.

    Enumerate only coordinates needed by this query and its stable path facts.
    Prune prefixes with those facts; reject the entire query on budget exhaustion,
    invalid input, unsupported layout or any possibly out-of-bounds coordinate.
    """
    storage = query.m.storages[expression.storage_ref]
    def fail(reason):
        return Fact.unresolved(reason, ctx.context_id, partial)
    if not query.same_layout(query.m.views[expression.view_ref], storage):
        return fail('input_view_mapping_unresolved')
    shape_bindings = {}
    # Supplied input dimensions are facts in either execution mode. This is
    # shape evaluation, not a representative-path choice inside a WS region.
    for sid, symbol in query.m.symbols.items():
        bound = query.m.bindings.get(symbol['name'])
        if symbol.get('input') and type(bound) is int:
            var = query.m.symbol_objects[sid]
            shape_bindings[var] = query.t.const(bound, str(var.dtype))
    shape = [query.simplify(query.t.stmt_functor.substitute(dim, shape_bindings), ctx)
             for dim in storage['shape']]
    if any(type(n).__name__ not in ('IntImm', 'int') for n in shape):
        return fail('input_shape_symbolic')
    shape = [int(n) for n in shape]
    if len(shape) != len(indices):
        return fail('input_index_out_of_bounds')
    axes = {key(query.m.symbol_objects[a['axis_id']]): a for a in ctx.axes}
    needed = set().union(*(symbols(query, x) for x in indices))
    guards = []
    remaining = list(ctx.condition_facts)
    while remaining:
        selected = [(g, symbols(query, g)) for g in remaining
                    if symbols(query, g) & needed and symbols(query, g) <= axes.keys()]
        if not selected:
            break
        ids = {key(g) for g, _ in selected}
        remaining = [g for g in remaining if key(g) not in ids]
        for g, used in selected:
            guards.append(g)
            needed.update(used)
    if not needed <= axes.keys():
        return fail('input_index_domain_unresolved')
    domains = []
    for identity, axis in axes.items():
        if identity not in needed:
            continue
        lo, n = axis['lower'], axis['extent']
        if any(f.state != 'known' or type(f.value).__name__ not in ('IntImm', 'int') for f in (lo, n)):
            return fail('input_index_domain_unresolved')
        domains.append((query.m.symbol_objects[axis['axis_id']], int(lo.value), int(n.value)))
    analyzer = query.tvm.arith.Analyzer()
    visits, values, error = 0, [], None
    def reduce(expr, mapping):
        return analyzer.simplify(query.t.stmt_functor.substitute(expr, mapping))
    def walk(depth, mapping):
        nonlocal visits, error
        visits += 1
        if visits > budget:
            error = 'input_index_query_budget_exceeded'
        if error:
            return
        for guard in guards:
            reduced = reduce(guard, mapping)
            if type(reduced).__name__ == 'IntImm' and not int(reduced):
                return
        if depth < len(domains):
            var, lo, n = domains[depth]
            if n < 0:
                error = 'input_index_domain_unresolved'
                return
            for i in range(lo, lo + n):
                walk(depth + 1, mapping | {var: query.t.const(i, str(var.dtype))})
                if error:
                    return
            return
        coords = [reduce(x, mapping) for x in indices]
        if any(type(x).__name__ not in ('IntImm', 'int') for x in coords):
            error = 'input_index_domain_unresolved'
            return
        offset = 0
        for coord, size in zip(coords, shape):
            if not 0 <= int(coord) < size:
                error = 'input_index_out_of_bounds'
                return
            offset = offset * size + int(coord)
        if isinstance(supplied, dict) and set(supplied) == {'fill'}:
            value = supplied['fill']
        elif isinstance(supplied, (list, tuple)) and offset < len(supplied):
            value = supplied[offset]
        else:
            error = 'input_values_invalid'
            return
        values.append(query.t.const(value, expression.dtype))
    walk(0, {})
    if error:
        return fail(error)
    if not values:
        return fail('input_index_domain_empty')
    if all(query.tvm.ir.structural_equal(values[0], v) for v in values):
        return Fact.known(values[0], ctx.context_id)
    if not all(type(v).__name__ == 'IntImm' for v in values):
        return fail('input_value_range_unsupported')
    return replace(fail('input_value_bounded'), value_range=(min(int(v) for v in values), max(int(v) for v in values)))


def value_identity(query, expression):
    identities = set()
    def visit(node):
        if type(node).__name__ in ('Var', 'SizeVar'):
            identities.add(('symbol', key(node)))
        elif type(node).__name__ == 'BufferLoad':
            identities.add(('buffer', key(node.buffer)))
            identities.add(('storage', key(node.buffer.data)))
    query.t.stmt_functor.post_order_visit(query.t.Evaluate(expression), visit)
    return frozenset(identities)


def _prove_with_ranges(query, raw, child_facts, ctx):
    """Use ranges only to prove a literal. Never publish a proxy as a value."""
    replacements, bounds = [], []
    for _, ref, fact in child_facts:
        old = query.m.expressions[ref].raw
        if fact.state == 'known':
            replacements.append((old, fact.value))
        elif fact.value_range is not None:
            stored = query.range_values.get(id(fact))
            abstract = stored[1] if stored is not None else None
            if abstract is None:
                proxy = next((p for c, source, p in query.range_sources
                              if c == fact.context_ref and value_identity(query, source) == value_identity(query, fact.value)
                              and query.tvm.ir.structural_equal(source, fact.value)), None)
                if proxy is None:
                    proxy = query.t.Var('input_range_' + str(len(query.range_sources)), str(old.dtype))
                    query.range_sources.append((fact.context_ref, fact.value, proxy))
                abstract = (proxy, [(proxy, fact.value_range)])
                query.range_values[id(fact)] = (fact, abstract)
            replacements.append((old, abstract[0]))
            for binding in abstract[1]:
                if not any(key(binding[0]) == key(p) for p, _ in bounds):
                    bounds.append(binding)
    if not bounds:
        return None
    a = query.tvm.arith.Analyzer()
    for proxy, (lo, hi) in bounds:
        a.bind(proxy, query.tvm.ir.Range.from_min_extent(query.t.const(lo, str(proxy.dtype)), hi - lo + 1))
    candidate = a.simplify(query.rewrite(raw, replacements))
    if type(candidate).__name__ == 'IntImm':
        return Fact.known(candidate, ctx.context_id)
    # Preserve a range for enclosing arithmetic/comparisons, but leave the real
    # symbolic expression in the public Fact. Integer casts/overflow follow TVM.
    bound = a.const_int_bound(candidate)
    if -2**63 < bound.min_value <= bound.max_value < 2**63 - 1:
        fact = replace(Fact.unresolved('input_value_bounded', ctx.context_id, raw),
                       value_range=(int(bound.min_value), int(bound.max_value)))
        query.range_values[id(fact)] = (fact, (candidate, bounds))
        return fact
    return None


def supplied_value(query, expression, indices, supplied, ctx, partial, budget=65536):
    try:
        return _supplied_value(query, expression, indices, supplied, ctx, partial, budget)
    except (ValueError, TypeError, OverflowError, query.tvm.error.TVMError):
        return Fact.unresolved('input_value_query_unsupported', ctx.context_id, partial)


def prove_with_ranges(query, raw, child_facts, ctx):
    dtype = str(getattr(raw, 'dtype', ''))
    if dtype not in ('bool', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64'):
        return None
    try:
        return _prove_with_ranges(query, raw, child_facts, ctx)
    except (ValueError, TypeError, OverflowError, query.tvm.error.TVMError):
        return None
