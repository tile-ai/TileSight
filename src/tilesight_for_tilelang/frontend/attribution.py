"""S3 provenance over a versioned definition graph, without executing loops.

Value coordinates, address coordinates and unknown numerical leaves are distinct.
A may-alias store cannot establish complete attribution of a particular read.
"""
from .extraction import key
from .semantics import describe


FIELDS = ('value_axis_ids', 'address_axis_ids', 'data_refs', 'unresolved_refs',
          'periodic_value_axis_ids', 'recurrence_refs', 'address_unresolved_refs',
          'numerical_memory_refs', 'publication_refs')


def empty():
    return {name: set() for name in FIELDS}


class AttributionQuery:
    def __init__(self, query):
        self.q, self.m = query, query.m
        self.cache, self.graph = {}, {}
        self.symbols = {key(v): s for s, v in self.m.symbol_objects.items()}
        self.call_operations = {s['expr_ref']: self.m.operations[oid]
                                for oid, s in self.m.source_operations.items() if s.get('expr_ref')}
        self.active_publications = set()
        self.payload_cache = {}

    def payload(self, ref, ctx):
        """Value origins without coordinates used only to select a definition.

        Full attribution remains authoritative for control dependencies. This
        additional query is used by ordinary S4 to distinguish selecting a
        score by index from storing the index itself as a numerical value.
        """
        root = self.expression(ref, ctx)
        if root not in self.payload_cache:
            result, seen, pending = empty(), set(), [root]
            while pending:
                token = pending.pop()
                if token in seen:
                    continue
                seen.add(token)
                if token not in self.graph:
                    self.graph[token] = self.describe(token)
                row, edges = self.graph[token]
                for field in FIELDS:
                    result[field].update(row[field])
                controls = set()
                if token[0] == 'definition' and token[1] in self.m.definitions:
                    d = self.m.definitions[token[1]]
                    controls = {r for guards, _ in d.alternatives for r, _ in guards}
                if token[0] == 'expression':
                    e = self.m.expressions[token[1]]
                    if e.opcode == 'Call':
                        semantic, _ = describe(e.raw)
                        positions = semantic.get('result_value_arguments')
                        if positions is not None:
                            children = dict(e.children)
                            controls.update(child for label, child in e.children
                                            if label not in {'arg:' + str(p) for p in positions})
                pending.extend(e for e in edges if not (e[0] == 'expression' and e[1] in controls))
            self.payload_cache[root] = result
        return self.payload_cache[root]

    @staticmethod
    def expression(ref, ctx, mode='value'):
        return ('expression', ref, ctx.context_id, None, None, mode)

    @staticmethod
    def definition(did, read=None, ctx=None, mode='value'):
        return ('definition', did, None, read, ctx.context_id if ctx else None, mode)

    def get(self, ref, ctx):
        root = self.expression(ref, ctx)
        if root not in self.cache:
            result, seen, pending = empty(), set(), [root]
            while pending:
                token = pending.pop()
                if token in seen:
                    continue
                seen.add(token)
                if token in self.cache:
                    row, edges = self.cache[token], ()
                else:
                    if token not in self.graph:
                        self.graph[token] = self.describe(token)
                    row, edges = self.graph[token]
                for field in FIELDS:
                    result[field].update(row[field])
                pending.extend(edges)
            self.cache[root] = result
        row = self.cache[root]
        return dict(**{k: sorted(v) for k, v in row.items()},
            complete=not row['unresolved_refs'] and not (
                row['recurrence_refs'] and not row['data_refs']),
            context_ref=ctx.context_id, context_revision=ctx.revision)

    def describe(self, token):
        kind, ref, cid, read, read_cid, mode = token
        if kind == 'definition':
            row, edges = self.describe_definition(ref, read, read_cid, mode)
        else:
            row, edges = self.describe_expression(ref, self.m.contexts[cid], mode)
        if mode == 'address':
            row['address_axis_ids'].update(row['value_axis_ids'])
            row['address_unresolved_refs'].update(row['unresolved_refs'])
            for field in ('value_axis_ids', 'data_refs', 'unresolved_refs',
                          'periodic_value_axis_ids', 'recurrence_refs', 'numerical_memory_refs'):
                row[field].clear()
        return row, edges

    def match(self, read, read_ctx, store, store_ctx):
        a, b = self.q.address(read, read_ctx), self.q.address(store, store_ctx)
        if a.state != 'known' or b.state != 'known':
            return None
        av, bv = a.value, b.value
        if av['storage_ref'] != bv['storage_ref']:
            return False
        if not self.q.same_layout(self.m.views[av['view_ref']], self.m.views[bv['view_ref']]):
            return None
        if len(av['offsets']) != len(bv['offsets']):
            return None
        if all(self.q.tvm.ir.structural_equal(x, y) for x, y in zip(av['offsets'], bv['offsets'])):
            return True
        # Only disjoint constant elements can be skipped without further proof.
        if any(type(x).__name__ == type(y).__name__ == 'IntImm' and int(x) != int(y)
               for x, y in zip(av['offsets'], bv['offsets'])):
            return False
        return None

    def memory_input(self, ref, ctx, mode):
        """Union source-region provenance; its locator is not its only value."""
        e = self.m.expressions[ref]
        if e.storage_ref:
            return self.definition(ctx.memory_env.get(e.storage_ref), ref, ctx,
                                   'address' if mode == 'address' else 'region')
        if e.symbol_ref:
            from .effects import storage_target
            target = storage_target(self.m, ref)
            if target:
                return self.definition(ctx.memory_env.get(target), None, ctx, mode)
        if e.opcode == 'Call':
            semantic, roles = describe(e.raw)
            if semantic['kind'] == 'address':
                children = dict(e.children)
                child = next((children.get('arg:' + str(pos)) for pos, role in roles.items()
                              if role == 'address'), None)
                if child:
                    return self.memory_input(child, ctx, mode)
        return self.expression(ref, ctx, mode)

    def covers(self, target, read, ctx, read_ctx):
        if not read:
            return False
        a, b = self.q.address(target, ctx), self.q.address(read, read_ctx)
        if a.state != 'known' or b.state != 'known':
            return False
        av, bv = a.value, b.value
        if av['storage_ref'] != bv['storage_ref']:
            return False
        if av.get('view_ref') is None or bv.get('view_ref') is None:
            return False
        if not self.q.same_layout(self.m.views[av['view_ref']], self.m.views[bv['view_ref']]):
            return False
        offsets, point = av['offsets'], bv['offsets']
        extents = av.get('extents') or tuple(self.q.t.IntImm('int32', 1) for _ in offsets)
        if len(offsets) != len(point) or len(extents) != len(point):
            return False
        return all(type(n).__name__ == 'IntImm' and int(n) > 0 and (
            self.q.tvm.ir.structural_equal(x, y) or (
                type(x).__name__ == type(y).__name__ == 'IntImm' and int(x) <= int(y) < int(x) + int(n)))
            for x, y, n in zip(offsets, point, extents))

    def has_early_exit(self, node):
        pending = [node.node_id]
        while pending:
            current = self.m.nodes[pending.pop()]
            if any(self.m.operations[o].semantics['opcode'] == 'tl.loop_break'
                   for o in current.operation_refs):
                return True
            pending.extend(child for _, child in current.children)
        return False

    def describe_definition(self, did, read, read_cid, mode):
        row, edges = empty(), []
        storage = self.m.storages[self.m.expressions[read].storage_ref] if read else None
        scalar_state = mode != 'region' and storage and (storage['scope'] in ('local', 'local.var')
            and storage['dtype'].startswith(('int', 'uint', 'bool'))
            and all(type(x).__name__ == 'IntImm' and int(x) == 1 for x in storage['shape']))
        if not did:
            if storage and not scalar_state:
                row['data_refs'].add(read)
                row['numerical_memory_refs'].add(read)
            else:
                row['unresolved_refs'].add(read or 'missing_definition')
            return row, edges
        d = self.m.definitions[did]
        ctx = self.m.contexts[d.context_ref]
        read_ctx = self.m.contexts[read_cid] if read_cid else None
        if d.kind == 'bind':
            edges.append(self.expression(d.rhs_ref, ctx, mode))
        elif d.kind == 'publication':
            if read and mode != 'region' and (did, read) not in self.active_publications:
                from .publication import publication_query
                projected = publication_query(self.q).lookup(did, read, read_ctx)
                if 'reason' not in projected:
                    self.active_publications.add((did, read))
                    try:
                        varies = False
                        known_values = [publication_query(self.q).writer_value(w) for w in projected['writers']]
                        if any(v is not None for v in known_values):
                            first = next(v for v in known_values if v is not None)
                            varies = any(v is None or not self.q.tvm.ir.structural_equal(v, first) for v in known_values)
                        for writer in projected['writers']:
                            attribution = self.get(writer['rhs_ref'], self.m.contexts[writer['context_ref']])
                            bound_axes = set(writer['bindings'])
                            varies |= bool(bound_axes & set(attribution['value_axis_ids']))
                            for field in FIELDS:
                                values = set(attribution[field])
                                if field in ('value_axis_ids', 'address_axis_ids', 'periodic_value_axis_ids'):
                                    values -= bound_axes
                                row[field].update(values)
                        if varies and len(projected['writers']) > 1:
                            for label, child in self.m.expressions[read].children:
                                if label.startswith('index:'):
                                    edges.append(self.expression(child, read_ctx, mode))
                        row['publication_refs'].add(did)
                        row['data_refs'].add(read)
                        row['numerical_memory_refs'].add(read)
                        return row, edges
                    finally:
                        self.active_publications.remove((did, read))
            edges.append(self.definition(d.input_refs[0], read, read_ctx, mode))
        elif d.kind == 'store':
            match = self.match(read, read_ctx, d.address_ref, ctx) if read and mode != 'region' else None
            if match is not False:
                edges.append(self.expression(d.rhs_ref, ctx, mode))
            if match is not True:
                edges.append(self.definition(ctx.memory_env.get(d.symbol_ref), read, read_ctx, mode))
            if match is None:
                row['unresolved_refs' if scalar_state else 'address_unresolved_refs'].add(
                    did + ':read_element_not_matched')
        elif d.kind in ('loop_header', 'loop_exit', 'guarded_merge'):
            if d.kind in ('loop_header', 'loop_exit'):
                row['recurrence_refs'].add(did)
            inputs = d.input_refs
            if d.kind == 'loop_exit' and read and len(inputs) == 2 and inputs[1]:
                loop = self.m.nodes[d.loop_ref]
                count = self.q.resolve(loop.expr_refs['extent'], ctx, 'attribution')
                back = self.m.definitions[inputs[1]]
                if (count.state == 'known' and type(count.value).__name__ == 'IntImm'
                        and int(count.value) > 0 and back.kind == 'store'
                        and not self.has_early_exit(loop)
                        and self.match(read, read_ctx, back.address_ref,
                                       self.m.contexts[back.context_ref]) is True):
                    # At least one iteration and an unconditional covering last
                    # write. The entry value is not another possible exit;
                    # any recurrence needed by the RHS stays on its own reads.
                    inputs = inputs[1:]
            for r in inputs:
                edges.append(self.definition(r, read, read_ctx, mode))
            for conditions, alternate in d.alternatives:
                edges.append(self.definition(alternate, read, read_ctx, mode))
                for r, _ in conditions:
                    origin = self.m.contexts.get(self.q.expression_contexts.get(r), ctx)
                    edges.append(self.expression(r, origin, mode))
        elif d.kind == 'effect' and d.rhs_ref:
            op = self.call_operations.get(d.rhs_ref)
            if op and op.local_guard_refs:
                # Effect-level choices need coverage of their own. Do not let
                # an optional write erase an unconditional preceding value.
                row['unresolved_refs'].add(did + ':guarded_effect')
                edges.append(self.definition(ctx.memory_env.get(d.symbol_ref), read, read_ctx, mode))
                return row, edges
            call = self.m.expressions[d.rhs_ref]
            semantic, _ = describe(call.raw) if call.opcode == 'Call' else ({}, {})
            if semantic.get('effects') and not semantic.get('memory_effects_unresolved'):
                children = dict(call.children)
                row['data_refs'].add(d.rhs_ref)
                row['numerical_memory_refs'].add(read or d.rhs_ref)
                for pos, effect in semantic['effects']:
                    child = children.get('arg:' + str(pos))
                    if child and effect in ('read', 'read_write'):
                        edges.append(self.memory_input(child, ctx, mode))
                for pos in semantic.get('value_arguments', ()):
                    child = children.get('arg:' + str(pos))
                    if child and pos not in {p for p, _ in semantic['effects']}:
                        edges.append(self.expression(child, ctx, mode))
                if mode == 'region' or not any(
                        effect in ('write', 'read_write') and self.covers(
                            children['arg:' + str(pos)], read, ctx, read_ctx)
                        for pos, effect in semantic['effects']):
                    edges.append(self.definition(ctx.memory_env.get(d.symbol_ref), read, read_ctx, mode))
            else:
                row['unresolved_refs'].add(did)
        else:
            row['unresolved_refs'].add(did)
        return row, edges

    def describe_expression(self, ref, ctx, mode):
        e = self.m.expressions[ref]
        origin = self.m.contexts.get(self.q.expression_contexts.get(ref), ctx)
        fact = self.q.resolve(ref, ctx, 'attribution')
        row, edges = empty(), []
        row['publication_refs'].update(r for r in fact.origins
            if r in self.m.definitions and self.m.definitions[r].kind == 'publication')
        if fact.state == 'known' and hasattr(fact.value, 'dtype'):
            nodes = []
            self.q.t.stmt_functor.post_order_visit(self.q.t.Evaluate(fact.value), nodes.append)
            if not any(type(x).__name__ == 'BufferLoad' for x in nodes):
                axes = {a['axis_id'] for a in ctx.axes}
                for x in nodes:
                    if type(x).__name__ in ('Var', 'SizeVar'):
                        symbol = self.symbols.get(key(x))
                        if symbol in axes:
                            row['value_axis_ids'].add(symbol)
                        elif not self.m.symbols.get(symbol, {}).get('input'):
                            row['unresolved_refs'].add(ref)
                    if type(x).__name__ == 'Call':
                        semantic, _ = describe(x)
                        if semantic['kind'] != 'compute' or semantic['completion'] != 'immediate':
                            row['unresolved_refs'].add(ref)
                if any(type(x).__name__ in ('Mod', 'FloorMod') or (
                        type(x).__name__ == 'Call' and any(w in str(x.op) for w in (
                            'bitwise_', 'shift_left', 'shift_right'))) for x in nodes):
                    row['periodic_value_axis_ids'].update(row['value_axis_ids'])
                return row, edges
        if e.symbol_ref:
            did = origin.lexical_env.get(e.symbol_ref)
            if did:
                edges.append(self.definition(did, mode=mode))
            elif any(a['axis_id'] == e.symbol_ref for a in ctx.axes):
                row['value_axis_ids'].add(e.symbol_ref)
            elif not self.m.symbols[e.symbol_ref].get('input'):
                row['unresolved_refs'].add(ref)
        elif e.opcode == 'BufferLoad':
            edges.extend(self.expression(c, ctx, 'address') for label, c in e.children
                         if label.startswith('index:'))
            did = origin.memory_env.get(e.storage_ref)
            edges.append(self.definition(did, ref, origin, mode))
        elif e.opcode == 'Let':
            body = dict(e.children)['body']
            c = self.m.contexts.get(self.q.expression_contexts.get(body), ctx)
            edges.append(self.expression(body, c, mode))
        else:
            if e.opcode == 'Call':
                semantic, _ = describe(e.raw)
                if (semantic.get('implicit_state') or {}).get('action') == 'sample':
                    # A sample is numerical data, not its seed/thread coordinate.
                    # The implicit state transition remains on the operation.
                    row['data_refs'].add(ref)
                    return row, edges
                if semantic.get('result_read_argument') is not None:
                    child = dict(e.children)['arg:' + str(semantic['result_read_argument'])]
                    row['data_refs'].add(ref)
                    row['numerical_memory_refs'].add(ref)
                    edges.append(self.memory_input(child, ctx, mode))
                    return row, edges
                if semantic.get('remote_memory'):
                    children = dict(e.children)
                    peer = self.q.resolve(children['arg:2'], ctx, 'address')
                    from math import prod
                    if (len(ctx.cluster_dims) != 3 or any(type(d).__name__ not in ('IntImm', 'int') or int(d) <= 0
                            for d in ctx.cluster_dims) or peer.state != 'known'):
                        row['unresolved_refs'].add(ref + ':remote_peer_domain')
                    else:
                        bound = self.q.analyzer(ctx).const_int_bound(peer.value)
                        if int(bound.min_value) < 0 or int(bound.max_value) >= prod(int(d) for d in ctx.cluster_dims):
                            row['unresolved_refs'].add(ref + ':remote_peer_domain')
                    row['data_refs'].add(ref)
                    for pos in (1, 2):
                        # Remote address and peer select data; neither is the
                        # local shared-memory value at that address.
                        edges.append(self.expression(children['arg:' + str(pos)], ctx, 'address'))
                    return row, edges
            edges.extend(self.expression(c, ctx, mode) for _, c in e.children)
            if e.opcode == 'Call':
                semantic, _ = describe(e.raw)
                if semantic['kind'] == 'collective' and not semantic.get('memory_effects_unresolved'):
                    row['data_refs'].add(ref)
                elif semantic['kind'] != 'compute' or semantic['completion'] != 'immediate':
                    row['unresolved_refs'].add(ref)
            elif not e.children and e.opcode not in ('IntImm', 'FloatImm', 'StringImm', 'int', 'float', 'str', 'bool'):
                row['unresolved_refs'].add(ref)
        return row, edges
