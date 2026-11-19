"""S4's finite-upper-bound model for unresolved ordinary counted loops.

Source expressions stay intact. This assumption is a scheduling/count domain,
not evidence about the values produced on exiting the source loop.
"""


def finite_upper_bound(query, fact, ctx, ref=None, *, evidence=None):
    t = query.t
    expr = fact.value
    if fact.state == 'known' or not hasattr(expr, 'dtype'):
        return None
    if ref is not None:
        from .queries.input_length_bounds import input_length_bound
        bound = input_length_bound(query, ref, ctx)
        if bound is not None and bound['range'][0] >= 0:
            if evidence is not None:
                evidence.extend(bound['evidence'])
            return bound['range'][1]
    if ref is not None and fact.value_range is None:
        from .queries.bounds import bound_expression
        expr = bound_expression(query, ref, ctx)
    dtype = query.tvm.DataType(str(expr.dtype))
    if not str(expr.dtype).startswith(('int', 'uint')) or dtype.lanes != 1:
        return None
    analyzer = query.analyzer(ctx)
    caps, unsafe = [], []
    def inspect(node):
        if isinstance(node, t.Min) and any(isinstance(v, t.IntImm) for v in (node.a, node.b)):
            caps.append(node)
        if isinstance(node, (t.Add, t.Sub, t.Mul, t.Cast)):
            name = str(node.dtype)
            if not name.startswith(('int', 'uint')):
                unsafe.append(node)
                return
            typ = query.tvm.DataType(name)
            signed = name.startswith('int')
            lo = -(1 << (typ.bits - 1)) if signed else 0
            hi = (1 << (typ.bits - int(signed))) - 1
            bound = analyzer.const_int_bound(node.value if isinstance(node, t.Cast) else node)
            if bound.min_value < lo or bound.max_value > hi:
                unsafe.append(node)
    t.stmt_functor.post_order_visit(expr, inspect)
    # A machine dtype limit is not an application-level trip-count bound.
    if unsafe or not caps and fact.value_range is None:
        return None
    upper = int(fact.value_range[1]) if fact.value_range is not None else int(analyzer.const_int_bound(expr).max_value)
    maximum = (1 << (dtype.bits - int(str(expr.dtype).startswith('int')))) - 1
    if upper < 0 or upper >= maximum:
        return None
    return upper


def access_capacity_bound(q, loop):
    """Model a count from a mandatory unit-stride access, not a data value.

    Under the explicit legal-access premise, N consecutive distinct elements
    must fit in the target dimension. The unknown origin need not be solved,
    but its definition and indices must be invariant in this loop. Conditional
    stores and nested loops do not establish a mandatory per-round access.
    """
    m = q.m
    axis = loop.attributes['axis_id']
    entry = m.contexts[loop.entry_context_ref]

    def invariant(ref, ctx, seen=frozenset()):
        token = (ref, ctx.context_id)
        if token in seen or len(seen) >= q.session.budget.definitions:
            return False
        e = m.expressions[ref]
        origin = m.contexts[q.expression_contexts.get(ref, ctx.context_id)]
        if e.symbol_ref:
            if e.symbol_ref == axis:
                return False
            definition = m.definitions.get(origin.lexical_env.get(e.symbol_ref))
            if definition:
                return definition.kind == 'bind' and invariant(
                    definition.rhs_ref, m.contexts[definition.context_ref], seen | {token})
        if e.opcode == 'BufferLoad':
            # A changing loop-carried definition cannot be an invariant base,
            # even if its printed load expression is unchanged in every round.
            if origin.memory_env.get(e.storage_ref) != entry.memory_env.get(e.storage_ref):
                return False
        elif e.opcode == 'Call':
            return False
        return all(invariant(child, ctx, seen | {token}) for _, child in e.children)

    def split(ref, ctx):
        e = m.expressions[ref]
        if e.symbol_ref == axis:
            return 1
        if invariant(ref, ctx):
            return 0
        children = dict(e.children)
        if e.opcode not in ('Add', 'Sub') or len(children) != 2:
            return None
        coefficients = [split(child, ctx) for child in children.values()]
        if any(x is None for x in coefficients):
            return None
        a, b = coefficients
        return a+b if e.opcode == 'Add' else a-b

    candidates = []
    def walk(node):
        if node.kind in ('branch', 'loop', 'while', 'ws'):
            return
        if node.kind == 'store' and not node.expr_refs.get('predicate'):
            address = m.expressions[node.expr_refs['address']]
            if address.opcode != 'BufferLoad':
                return
            view = m.views[address.view_ref]
            storage = m.storages[address.storage_ref]
            if not q.same_layout(view, storage):
                return
            if view.get('strides'):
                stride = 1
                for shape, explicit in reversed(tuple(zip(view['shape'], view['strides']))):
                    size, actual = q.simplify(shape, entry), q.simplify(explicit, entry)
                    if (type(size).__name__ != 'IntImm' or type(actual).__name__ != 'IntImm'
                            or int(size) <= 0 or int(actual) != stride):
                        return
                    stride *= int(size)
            ctx = m.contexts[node.entry_context_ref]
            indices = [ref for label, ref in address.children if label.startswith('index:')]
            for dimension, (ref, extent) in enumerate(zip(indices, view['shape'])):
                coefficient = split(ref, ctx)
                if coefficient not in (-1, 1):
                    continue
                size = q.simplify(extent, entry)
                if type(size).__name__ != 'IntImm' or int(size) <= 0:
                    continue
                # Only direct, scalar integer coordinates are supported. No
                # wrapping cast, masked index, modulo or vector lane inference.
                dtype = q.tvm.DataType(m.expressions[ref].dtype)
                if dtype.lanes != 1 or not str(dtype).startswith(('int', 'uint')):
                    continue
                maximum = (1 << (dtype.bits-int(str(dtype).startswith('int'))))-1
                if int(size) >= maximum:
                    continue
                candidates.append(dict(rule='mandatory_unit_stride_capacity', upper=int(size),
                    premise='legal_memory_access', store_node_ref=node.node_id,
                    storage_ref=address.storage_ref, view_ref=address.view_ref,
                    dimension=dimension, index_ref=ref, stride=coefficient,
                    source_axis_id=axis, invariant_base='unchanged_definition_in_loop'))
        for _, child in node.children:
            walk(m.nodes[child])
    for _, child in loop.children:
        walk(m.nodes[child])
    if not candidates:
        return None
    return min(candidates, key=lambda candidate: candidate['upper'])
