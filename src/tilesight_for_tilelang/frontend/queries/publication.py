"""Bounded shared-element provenance queries, without cloning loop bodies.

Only completed full-CTA publication snapshots are eligible. Writer coordinates
are private query bindings, never consumer coordinates. Unknown coverage,
competing writers and effects return no projection rather than inventing a value.
"""
from itertools import product
from math import prod


class UnsupportedPublication(Exception):
    pass


class PublicationQuery:
    def __init__(self, query, budget=16384):
        self.q, self.m, self.budget = query, query.m, budget
        self.indices, self.results, self.active = {}, {}, set()

    def integer(self, value):
        return int(value) if type(value).__name__ in ('IntImm', 'int') else None

    def substitute(self, value, bindings):
        if not hasattr(value, 'dtype'):
            raise UnsupportedPublication('non_expression')
        mapping = {self.m.symbol_objects[s]: self.q.t.const(v, str(self.m.symbol_objects[s].dtype))
                   for s, v in bindings.items()}
        return self.q.tvm.arith.Analyzer().simplify(self.q.t.stmt_functor.substitute(value, mapping))

    def loops(self, node):
        result = []
        while node.parent_ref:
            node = self.m.nodes[node.parent_ref]
            if node.kind == 'while':
                raise UnsupportedPublication('conditional_loop_extent_unresolved')
            if node.kind == 'loop':
                result.append(node)
        return list(reversed(result))

    def stamp(self, node, bindings):
        parts = []
        while node.parent_ref:
            parent = self.m.nodes[node.parent_ref]
            if parent.kind == 'loop':
                parts.append(bindings.get(parent.attributes['axis_id'], 0))
            else:
                parts.append(next(i for i, (_, child) in enumerate(parent.children) if child == node.node_id))
            node = parent
        return tuple(reversed(parts))

    def index(self, publication, read=None, read_ctx=None):
        did = (self.q.session.epoch, publication.definition_id, read,
               self.q.session.identity(read_ctx) if read_ctx is not None else None,
               bool(self.q.session.structural_depth))
        if did in self.indices:
            return self.indices[did]
        try:
            result = self._index(publication, read, read_ctx)
        except UnsupportedPublication as error:
            result = {'reason': str(error)}
        self.q.session.note_transient(result.get('reason'))
        if result.get('reason') not in ('publication_cycle', 'definition_budget', 'writer_coordinate_budget',
                                        'structural_value_pending'):
            self.indices[did] = result
        return result

    def _index(self, publication, read=None, read_ctx=None):
        sync_ctx = self.m.contexts[publication.context_ref]
        stores, bases, seen, pending = [], set(), set(), list(publication.input_refs)
        pending_base = False
        while pending:
            did = pending.pop()
            if not did or did in seen:
                continue
            seen.add(did)
            if len(seen) > self.budget:
                raise UnsupportedPublication('definition_budget')
            d = self.m.definitions[did]
            if d.kind == 'publication':
                if did == publication.definition_id:
                    raise UnsupportedPublication('publication_backedge')
                bases.add(did)
            elif d.kind == 'store':
                stores.append(d)
                pending.append(self.m.contexts[d.context_ref].memory_env.get(d.symbol_ref))
            elif d.kind == 'guarded_merge':
                # Store predicates are represented as a merge too; their guard
                # is checked below through the owning store node.
                pending.extend(v for _, v in d.alternatives)
            elif d.kind in ('loop_exit', 'loop_header'):
                loop = self.m.nodes[d.loop_ref]
                if loop.kind == 'while':
                    raise UnsupportedPublication('conditional_loop_extent_unresolved')
                if d.kind == 'loop_header' and loop.attributes['axis_id'] in {
                        a['axis_id'] for a in sync_ctx.axes}:
                    # An unchanged element retains its earlier published value.
                    # Use the common entry-edge proof; never mix a future
                    # backedge into the current publication's write index.
                    from .loops import loop_source
                    source = loop_source(self.q, d, read, read_ctx) if read_ctx is not None else None
                    if (source is not None and source.kind == 'forward'
                            and source.coverage == 'exact' and len(source.edges) == 1
                            and source.edges[0].kind == 'entry'):
                        pending.append(source.edges[0].ref)
                    else:
                        pending_base = True
                    continue
                ctx = (self.q.session.writer_context(d.context_ref, read_ctx, relation='independent')
                       if read_ctx is not None else self.m.contexts[d.context_ref])
                n = self.q.resolve(loop.expr_refs['extent'], ctx, 'publication')
                if n.state != 'known' or self.integer(n.value) is None or int(n.value) < 0:
                    raise UnsupportedPublication('loop_domain')
                nodes = [loop.node_id]
                while nodes:
                    item = self.m.nodes[nodes.pop()]
                    if item.kind in ('unsupported', 'while') or any(self.m.operations[o].semantics['opcode'] == 'tl.loop_break'
                                                       for o in item.operation_refs):
                        raise UnsupportedPublication('loop_early_exit')
                    nodes.extend(c for _, c in item.children)
                pending.extend(d.input_refs if int(n.value) else d.input_refs[:1])
            else:
                raise UnsupportedPublication('unexplained_write_effect')
        if len(bases) > 1:
            raise UnsupportedPublication('multiple_publication_versions')
        cells, visits, layout = {}, 0, None
        sync_axes = {a['axis_id'] for a in sync_ctx.axes if a['kind'] != 'physical_thread'}
        for d in stores:
            ctx = (self.q.session.writer_context(d.context_ref, read_ctx, relation='independent')
                   if read_ctx is not None else self.m.contexts[d.context_ref])
            if read is not None:
                from .access import match
                if match(self.q, read, read_ctx, d.address_ref, ctx, independent_threads=True) is False:
                    continue
            address = self.q.address(d.address_ref, ctx)
            if address.state != 'known':
                raise UnsupportedPublication('writer_address')
            view = self.m.views[address.value['view_ref']]
            if view['strides']:
                raise UnsupportedPublication('writer_layout_injectivity_unproved')
            if layout is not None and not self.q.same_layout(layout, view):
                raise UnsupportedPublication('writer_view_alias')
            layout = view
            node = self.m.nodes[ctx.scope_ref]
            guards = list(ctx.effective_model_guards + ctx.local_guards)
            if node.kind == 'store' and node.expr_refs.get('predicate'):
                guards.append((node.expr_refs['predicate'], True))
            axes = [a for a in ctx.axes if a['kind'] == 'physical_thread' or a['axis_id'] not in sync_axes]
            if any(a['kind'] == 'logical_element' for a in ctx.axes):
                raise UnsupportedPublication('parallel_writer')
            domains = []
            for a in axes:
                lo, n = a['lower'], a['extent']
                if lo.state != 'known' or n.state != 'known' or self.integer(lo.value) is None or self.integer(n.value) is None:
                    raise UnsupportedPublication('writer_domain')
                domains.append(range(int(lo.value), int(lo.value) + max(0, int(n.value))))
            if visits + prod(len(r) for r in domains) > self.budget:
                raise UnsupportedPublication('writer_coordinate_budget')
            conditions = []
            for ref, polarity in guards:
                origin = self.m.contexts.get(self.q.expression_contexts.get(ref), ctx)
                if read_ctx is not None:
                    origin = self.q.session.writer_context(origin.context_id, ctx)
                f = self.q.resolve(ref, origin, 'publication')
                if f.state != 'known':
                    raise UnsupportedPublication('writer_condition')
                conditions.append((f.value, polarity))
            for point in product(*domains):
                visits += 1
                bindings = dict(ctx.coordinate_bindings, **dict(zip((a['axis_id'] for a in axes), point)))
                accepted = True
                for expr, polarity in conditions:
                    truth = self.integer(self.substitute(expr, bindings))
                    if truth is None:
                        raise UnsupportedPublication('writer_condition')
                    accepted &= bool(truth) == polarity
                if not accepted:
                    continue
                offsets = tuple(self.integer(self.substitute(x, bindings)) for x in address.value['offsets'])
                if None in offsets:
                    raise UnsupportedPublication('writer_symbolic_element')
                actor = tuple((a['axis_id'], bindings[a['axis_id']]) for a in axes if a['kind'] == 'physical_thread')
                entry = dict(definition_ref=d.definition_id, rhs_ref=d.rhs_ref, context_ref=d.context_ref,
                             bindings=bindings, view_ref=address.value['view_ref'], stamp=self.stamp(node, bindings))
                previous = cells.setdefault(offsets, {}).get(actor)
                if previous is None or previous['stamp'] < entry['stamp']:
                    cells[offsets][actor] = entry
        return {'cells': cells, 'base': next(iter(bases), None), 'writer_coordinate_visits': visits,
                'pending_base': pending_base}

    def lookup(self, did, read, ctx):
        if self.q.session.structural_depth:
            return {'reason': 'structural_value_pending'}
        cache_key = (self.q.session.epoch, did, self.q.session.request(read, ctx, 'publication'))
        if cache_key in self.results:
            return self.results[cache_key]
        if cache_key in self.active:
            return {'reason': 'publication_cycle'}
        self.active.add(cache_key)
        try:
            result = self._lookup(did, read, ctx)
        except UnsupportedPublication as error:
            result = {'reason': str(error)}
        finally:
            self.active.remove(cache_key)
        self.q.session.note_transient(result.get('reason'))
        if result.get('reason') not in ('publication_cycle', 'definition_budget', 'writer_coordinate_budget',
                                        'structural_value_pending'):
            self.results[cache_key] = result
        return result

    def _lookup(self, did, read, ctx):
        publication = self.m.definitions[did]
        from .access import publication_reaches
        if not publication_reaches(self.q, did, read, ctx):
            raise UnsupportedPublication('publication_not_reaching')
        snapshot = self.index(publication)
        if 'reason' in snapshot or snapshot.get('pending_base'):
            # Retain the shared index when possible; otherwise a query-local
            # projection may exclude provably unrelated writers before asking
            # for their values/coordinates. Unknown competing writes still fail.
            snapshot = self.index(publication, read, ctx)
            if 'reason' in snapshot:
                return snapshot
        address = self.q.address(read, ctx)
        if address.state != 'known' or address.value['view_ref'] is None:
            raise UnsupportedPublication('consumer_address')
        domains = []
        for x in address.value['offsets']:
            value = self.substitute(x, ctx.coordinate_bindings)
            bound = self.q.analyzer(ctx).const_int_bound(value)
            lo, hi = int(bound.min_value), int(bound.max_value)
            if hi < lo or hi - lo >= 1024:
                raise UnsupportedPublication('consumer_domain')
            domains.append(range(lo, hi + 1))
        if prod(len(r) for r in domains) > 1024:
            raise UnsupportedPublication('consumer_element_budget')
        writers = []
        for point in product(*domains):
            candidates = list(snapshot['cells'].get(point, {}).values())
            if not candidates and snapshot.get('pending_base'):
                raise UnsupportedPublication('symbolic_recurrence')
            if not candidates and snapshot['base']:
                # A previous snapshot is used only when this entire read has
                # no intervening writer; partial mixed snapshots stay pending.
                if not any(snapshot['cells'].get(p) for p in product(*domains)):
                    return self.lookup(snapshot['base'], read, ctx)
            if len(candidates) != 1:
                raise UnsupportedPublication('competing_writers' if candidates else 'element_not_initialized')
            writer = candidates[0]
            if not self.q.same_layout(self.m.views[address.value['view_ref']], self.m.views[writer['view_ref']]):
                raise UnsupportedPublication('publication_view_mapping')
            writers.append(dict(writer, element=point))
        return dict(publication_ref=did, synchronization=publication.publication,
                    writers=writers, consumer_address=address.value,
                    consumer_context_ref=ctx.context_id)

    def writer_value(self, writer):
        ctx = self.q.session.bound_context(self.m.contexts[writer['context_ref']], writer['bindings'])
        f = self.q.resolve(writer['rhs_ref'], ctx, 'publication_value')
        return f.value if f.state == 'known' else None

    def literal(self, projection):
        values = []
        for writer in projection.get('writers', ()):
            value = self.writer_value(writer)
            if type(value).__name__ not in ('IntImm', 'FloatImm'):
                return None
            values.append(value)
        if values and all(self.q.tvm.ir.structural_equal(v, values[0]) for v in values):
            return values[0]
        return None


def publication_query(query):
    if not hasattr(query, '_publications'):
        query._publications = PublicationQuery(query)
    return query._publications
