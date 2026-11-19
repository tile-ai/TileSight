"""Demand-only bounds for adjacent lengths in immutable supplied prefix tables.

No search is executed and no range is published as a program value. An unknown
request ranges over legal table accesses; that modeling premise is explicit in
the returned evidence. Definite invalid indices and modified tables are rejected.
"""
def input_length_bound(q, ref, ctx, *, budget=256, table_budget=65536):
    m, t = q.m, q.t
    cache, active, evidence = {}, set(), []

    def limits(dtype):
        if not dtype or not dtype.startswith(('int', 'uint')):
            return None
        dt = q.tvm.DataType(dtype)
        if dt.lanes != 1 or not dtype.startswith(('int', 'uint')):
            return None
        signed = dtype.startswith('int')
        return (-(1 << (dt.bits-1)) if signed else 0, (1 << (dt.bits-int(signed)))-1)

    def origin(r, c):
        return q.session.writer_context(m.expression_contexts.get(r, c.context_id), c,
                                        inherit_facts=True)

    def unbind(r, c):
        seen = set()
        while r not in seen and len(seen) < budget:
            seen.add(r)
            e = m.expressions[r]
            o = origin(r, c)
            d = m.definitions.get(o.lexical_env.get(e.symbol_ref)) if e.symbol_ref else None
            if not d or d.kind != 'bind':
                return r, c
            r, c = d.rhs_ref, q.session.writer_context(d.context_ref, c, inherit_facts=True)
        return r, c

    def index(r, c):
        f = q.resolve(r, c, 'structure')
        value = f.value if hasattr(f.value, 'dtype') else m.expressions[r].raw
        versions, pending, seen = set(), [r], set()
        while pending and len(seen) < budget:
            x = pending.pop()
            if x in seen:
                continue
            seen.add(x)
            e, o = m.expressions[x], origin(x, c)
            if e.storage_ref:
                versions.add((e.storage_ref, o.memory_env.get(e.storage_ref)))
            if e.symbol_ref and e.symbol_ref in o.lexical_env:
                versions.add((e.symbol_ref, o.lexical_env[e.symbol_ref]))
            pending.extend(ch for _, ch in e.children)
        if pending:
            return None
        return value, versions, f

    def adjacent(r, c):
        e = m.expressions[r]
        if e.opcode != 'Sub':
            return None
        children = [unbind(ch, c) for _, ch in e.children]
        if len(children) != 2:
            return None
        (ar, ac), (br, bc) = children
        a, b = m.expressions[ar], m.expressions[br]
        if a.opcode != 'BufferLoad' or b.opcode != 'BufferLoad' or a.storage_ref != b.storage_ref:
            return None
        storage = m.storages[a.storage_ref]
        if (not storage.get('input') or origin(ar, ac).memory_env.get(a.storage_ref)
                or origin(br, bc).memory_env.get(b.storage_ref)):
            return None
        if not all(q.same_layout(m.views[x.view_ref], storage) for x in (a, b)):
            return None
        values = m.bindings.get(storage['name'])
        shape = storage['shape']
        if (not isinstance(values, (list, tuple)) or not 2 <= len(values) <= table_budget
                or len(shape) != 1 or type(shape[0]).__name__ not in ('int', 'IntImm')
                or int(shape[0]) != len(values) or any(type(v) is not int for v in values)):
            return None
        lim = limits(a.dtype)
        if lim is None or any(not lim[0] <= v <= lim[1] for v in values):
            return None
        differences = [y-x for x, y in zip(values, values[1:])]
        if any(v < 0 or v > lim[1] for v in differences):
            return None
        ai = [ch for label, ch in a.children if label.startswith('index:')]
        bi = [ch for label, ch in b.children if label.startswith('index:')]
        if len(ai) != 1 or len(bi) != 1:
            return None
        left, right = index(ai[0], ac), index(bi[0], bc)
        if left is None or right is None:
            return None
        av, ads, _ = left
        bv, bds, bf = right
        delta = q.tvm.arith.Analyzer().simplify(av-bv)
        if ads != bds or type(delta).__name__ != 'IntImm' or int(delta) != 1:
            return None
        low, high = 0, len(values)-2
        premise = 'legal_input_table_access'
        if type(bv).__name__ == 'IntImm':
            low = high = int(bv)
            premise = 'exact_index'
        elif bf.value_range is not None:
            low, high = map(int, bf.value_range)
            premise = 'proved_index_range'
        else:
            bound = q.analyzer(bc).const_int_bound(bv)
            if 0 <= bound.min_value <= bound.max_value < len(values)-1:
                low, high = int(bound.min_value), int(bound.max_value)
                premise = 'proved_index_range'
        if low < 0 or high >= len(values)-1 or low > high:
            return None
        selected = differences[low:high+1]
        evidence.append(dict(rule='supplied_adjacent_lengths', storage_ref=a.storage_ref,
            expression_ref=r, candidate_indices=(low, high), index_basis=premise,
            length_range=(min(selected), max(selected))))
        return min(selected), max(selected)

    def visit(r, c):
        token = (r, c.context_id)
        lim = limits(m.expressions[r].dtype)
        if lim is None:
            return None
        if token in cache:
            return cache[token]
        if token in active or len(cache)+len(active) >= budget:
            return (*lim, False)
        active.add(token)
        try:
            e = m.expressions[r]
            f = q.resolve(r, c, 'structure')
            if f.state == 'known' and type(f.value).__name__ in ('int', 'IntImm'):
                result = (int(f.value), int(f.value), False)
            elif (pair := adjacent(r, c)) is not None:
                result = (*pair, True)
            else:
                rr, cc = unbind(r, c)
                if rr != r:
                    result = visit(rr, cc)
                else:
                    args = [visit(ch, c) for _, ch in e.children]
                    result = (*map(int, f.value_range), False) if f.value_range is not None else (*lim, False)
                    if args and all(a is not None for a in args):
                        a = args[0]
                        if len(args) == 2:
                            b = args[1]
                            if e.opcode == 'Min':
                                result = (min(a[0], b[0]), min(a[1], b[1]),
                                          (a[2] and a[1] <= b[1]) or (b[2] and b[1] <= a[1]))
                            elif e.opcode == 'Max':
                                result = (max(a[0], b[0]), max(a[1], b[1]),
                                          (a[2] and a[1] >= b[1]) or (b[2] and b[1] >= a[1]))
                            elif e.opcode == 'Add':
                                result = (a[0]+b[0], a[1]+b[1], a[2] or b[2])
                            elif e.opcode == 'Sub':
                                result = (a[0]-b[1], a[1]-b[0], a[2] or b[2])
                            elif e.opcode == 'FloorDiv' and b[0] == b[1] and b[0] > 0:
                                result = (a[0]//b[0], a[1]//b[0], a[2])
                        elif e.opcode == 'Cast':
                            result = a
            if result is None or result[0] < lim[0] or result[1] > lim[1]:
                result = (*lim, False)
            cache[token] = result
            return result
        finally:
            active.remove(token)

    interval = visit(ref, ctx)
    if not evidence or interval is None or not interval[2] or interval[1] >= limits(m.expressions[ref].dtype)[1]:
        return None
    return dict(range=interval[:2], evidence=evidence)
