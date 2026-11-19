"""S1 thread partitions coupled by barrier contribution/wait objects.

Known disjoint slot images exclude coupling. Unknown slots stay symbolic;
generation matching is owned by S6, not a prerequisite for finding a scope.
"""
def identify_scopes(module):
    from itertools import product
    from math import prod
    from tilelang import tvm
    from .extraction import key
    physical = {n.attributes['axis_id'] for n in module.nodes.values()
                if n.attributes.get('thread_tag', '').startswith('threadIdx')}
    aliases = {n.attributes['symbol_ref']: n.expr_refs['value'] for n in module.nodes.values()
               if n.kind == 'binding'}
    symbols = {key(v): s for s, v in module.symbol_objects.items()}
    thread_extents = {}
    for n in module.nodes.values():
        if n.attributes.get('thread_tag', '').startswith('threadIdx'):
            ref = n.expr_refs.get('value') or n.expr_refs.get('extent')
            raw = module.expressions[ref].raw
            if type(raw).__name__ == 'IntImm':
                thread_extents[n.attributes['axis_id']] = int(raw)

    domains = {}
    def domain(node_ref):
        if node_ref in domains:
            return domains[node_ref]
        if not thread_extents or not 0 < prod(thread_extents.values()) <= 2048:
            return None
        predicate = module.expressions[module.nodes[node_ref].expr_refs['predicate']].raw
        ordered = sorted(thread_extents)
        points, analyzer = set(), tvm.arith.Analyzer()
        for point in product(*(range(thread_extents[s]) for s in ordered)):
            mapping = {module.symbol_objects[s]: tvm.tirx.const(v, 'int32') for s, v in zip(ordered, point)}
            value = analyzer.simplify(tvm.tirx.stmt_functor.substitute(predicate, mapping))
            if type(value).__name__ != 'IntImm':
                domains[node_ref] = None
                return None
            if int(value):
                points.add(point)
        domains[node_ref] = points
        return points

    def thread_related(ref, seen=None):
        seen = set() if seen is None else seen
        if ref in seen:
            return False
        seen.add(ref)
        e = module.expressions[ref]
        if e.symbol_ref in physical:
            return True
        if e.symbol_ref in aliases and thread_related(aliases[e.symbol_ref], seen):
            return True
        return any(thread_related(c, seen) for _, c in e.children)

    def slots(expr, node):
        raw = expr.raw
        if len(raw.indices) != 1:
            return ()
        index = raw.indices[0]
        if type(index).__name__ == 'IntImm':
            return (int(index),)
        # Prove a finite slot image, not a finite list of main-loop visits.
        # A periodic index such as k % 4 needs four residues even for 8192
        # rounds. Unknown images remain hints; an interval hull is not proof
        # that two groups use a common slot.
        analyzer = tvm.arith.Analyzer()
        bounds = {}
        while node is not None:
            if node.kind == 'loop':
                lo = module.expressions[node.expr_refs['lower']].raw
                extent = module.expressions[node.expr_refs['extent']].raw
                if type(lo).__name__ == type(extent).__name__ == 'IntImm':
                    bounds[node.attributes['axis_id']] = (int(lo), int(extent))
            node = module.nodes.get(node.parent_ref)
        variables = {}
        def visit(value):
            if type(value).__name__ in ('Var', 'SizeVar'):
                variables[key(value)] = value
        tvm.tirx.stmt_functor.post_order_visit(index, visit)
        ranges = []
        for var in variables.values():
            bound = bounds.get(symbols.get(key(var)))
            if bound is None or bound[1] < 0:
                return ()
            lower, extent = bound
            if not extent:
                return ()
            period = next((p for p in range(1, 65) if analyzer.can_prove(
                tvm.tirx.stmt_functor.substitute(index, {var: var+p}) == index)), None)
            size = min(extent, period) if period else extent
            if size > 64:
                return ()
            ranges.append(range(lower, lower+size))
        if prod(map(len, ranges)) > 64:
            return ()
        result = set()
        for point in product(*ranges):
            value = analyzer.simplify(tvm.tirx.stmt_functor.substitute(index,
                {v: tvm.tirx.const(x, v.dtype) for v, x in zip(variables.values(), point)}))
            if type(value).__name__ != 'IntImm':
                return ()
            result.add(int(value))
        return tuple(sorted(result))

    cache = {}
    def channels(ref):
        if ref in cache:
            return cache[ref]
        n, found, candidate = module.nodes[ref], {}, set()
        if n.kind == 'loop':
            extent = module.expressions[n.expr_refs['extent']].raw
            if type(extent).__name__ == 'IntImm' and int(extent) == 0:
                cache[ref] = found, candidate
                return found, candidate
        for oid in n.operation_refs:
            op = module.operations[oid]
            name = op.semantics['opcode']
            role = ('wait' if name in ('tl.mbarrier_wait_parity', 'tl.barrier_wait') else
                    'contribution' if name in ('tl.ptx_arrive_barrier', 'tirx.ptx_arrive_barrier',
                        'tl.mbarrier_arrive', 'tl.barrier_arrive', 'tirx.ptx_arrive_barrier_expect_tx',
                        'tl.ptx_cp_async_barrier_noinc', 'tl.tileop.tma_copy') else None)
            if (op.semantics.get('transfer') or {}).get('completion_protocol') == 'mbarrier':
                role = 'contribution'
            for operand in op.operands:
                if operand.role != 'resource' or role is None:
                    continue
                e = module.expressions[operand.expr_ref]
                if e.storage_ref and 'barrier' in module.storages[e.storage_ref]['scope']:
                    candidate.add(e.storage_ref)
                    for slot in slots(e, n) or (None,):
                        found.setdefault((e.storage_ref, slot), set()).add(role)
        for _, child in n.children:
            child_channels, child_candidate = channels(child)
            candidate.update(child_candidate)
            for ch, roles in child_channels.items():
                found.setdefault(ch, set()).update(roles)
        cache[ref] = found, candidate
        return found, candidate

    def coupled(left, right):
        a, ac = channels(left)
        b, bc = channels(right)
        exact = [(sa, ia if ia == ib else None)
                 for (sa, ia), ar in a.items() for (sb, ib), br in b.items()
                 if sa == sb and (ia is None or ib is None or ia == ib) and
                 (('wait' in ar and 'contribution' in br) or
                  ('contribution' in ar and 'wait' in br))]
        return exact, ac & bc

    def mark(ref):
        n = module.nodes[ref]
        n.ws_scope = True
        for _, child in n.children:
            mark(child)

    for node in module.nodes.values():
        groups = []
        if node.kind == 'branch' and len(node.children) == 2 and thread_related(node.expr_refs['predicate']):
            groups = [c for _, c in node.children]
        elif node.kind == 'sequence':
            groups = [ref for _, ref in node.children if module.nodes[ref].kind == 'branch'
                      and len(module.nodes[ref].children) == 1
                      and thread_related(module.nodes[ref].expr_refs['predicate'])]
        active, evidence, hints = set(), set(), set()
        for i, left in enumerate(groups):
            for right in groups[i + 1:]:
                exact, candidate = coupled(left, right)
                hints.update(candidate)
                if exact and node.kind == 'sequence':
                    a, b = domain(left), domain(right)
                    if a is None or b is None or not a or not b or a & b:
                        exact = []
                if exact:
                    active.update((left, right))
                    evidence.update(exact)
        if hints:
            node.attributes['ws_candidate_objects'] = tuple(sorted(hints))
        if evidence:
            node.attributes['ws'] = dict(marker_origin='thread_partition_barrier_coupling',
                role_node_refs=tuple(g for g in groups if g in active),
                protocol_channels=tuple(sorted(evidence, key=repr)),
                precision='object_coupling_not_generation_proof')
            mark(node.node_id)
