"""Demand queries over versioned definitions and a flattened execution context."""
from contextlib import ExitStack
from math import prod
from .contracts import Fact
from .extraction import key


class Query:
    def __init__(self, module):
        from tilelang import tvm
        self.tvm, self.t = tvm, tvm.tirx
        self.m, self.cache, self.active = module, {}, set()
        self.analyzers = {}
        self.range_values, self.range_sources = {}, []
        self.expression_contexts = module.expression_contexts
        from .queries.session import QuerySession
        from .queries.sources import Sources
        self.session = QuerySession(self)
        self.sources = Sources(self)

    def invalidate(self, *, sealed=False):
        """The builder closes backedges; no construction cache crosses epochs."""
        self.session.invalidate(sealed=sealed)
        self.cache.clear()
        self.analyzers.clear()
        self.range_values.clear()
        self.range_sources.clear()
        if hasattr(self, '_publications'):
            del self._publications
        if hasattr(self, '_protocol_publications'):
            del self._protocol_publications

    def condition_terms(self, ref, ctx, polarity=True):
        from .queries.conditions import condition_terms
        return condition_terms(self, ref, ctx, polarity)

    def same_layout(self, left, right):
        if left['dtype'] != right['dtype']:
            return False
        for field in ('shape', 'strides'):
            if len(left[field]) != len(right[field]) or not all(
                    self.tvm.ir.structural_equal(a, b) for a, b in zip(left[field], right[field])):
                return False
        return bool(self.tvm.ir.structural_equal(left['element_offset'], right['element_offset']))

    def analyzer(self, ctx):
        identity = self.session.identity(ctx)
        if identity not in self.analyzers:
            a = self.tvm.arith.Analyzer()
            for axis in ctx.axes:
                lo, extent = axis['lower'], axis['extent']
                if lo.state == extent.state == 'known':
                    try:
                        a.bind(self.m.symbol_objects[axis['axis_id']],
                               self.tvm.ir.Range.from_min_extent(lo.value, extent.value))
                    except (ValueError, TypeError, self.tvm.error.TVMError):
                        pass
            self.analyzers[identity] = a
        return self.analyzers[identity]

    def simplify(self, expr, ctx):
        if not hasattr(expr, 'dtype') or type(expr).__name__ == 'StringImm':
            return expr
        try:
            if ctx.coordinate_bindings:
                expr = self.t.stmt_functor.substitute(expr, {
                    self.m.symbol_objects[s]: self.t.const(v, str(self.m.symbol_objects[s].dtype))
                    for s, v in ctx.coordinate_bindings.items()})
            if (type(expr).__name__ == 'Call' and len(expr.args) == 2
                    and all(type(v).__name__ == 'IntImm' for v in expr.args)):
                name = getattr(expr.op, 'name', '').rsplit('.', 1)[-1]
                fold = {'bitwise_and': lambda a,b: a & b,
                        'bitwise_or': lambda a,b: a | b,
                        'bitwise_xor': lambda a,b: a ^ b}.get(name)
                if fold is not None:
                    return self.t.const(fold(*(int(v) for v in expr.args)), str(expr.dtype))
            a = self.analyzer(ctx)
            with ExitStack() as stack:
                for guard in ctx.condition_facts:
                    stack.enter_context(a.constraint_scope(guard))
                return a.simplify(expr)
        except (ValueError, TypeError, self.tvm.error.TVMError):
            return expr

    def rewrite(self, raw, pairs):
        if not hasattr(raw, 'dtype'):
            return raw
        mapping = {}
        for old, new in pairs:
            if new is None or not hasattr(new, 'dtype'):
                continue
            # A load/binding may have an implicit storage conversion. Replacing
            # an operand must retain its declared dtype (including bool/uint).
            if str(old.dtype) != str(new.dtype):
                new = self.t.Cast(str(old.dtype), new)
            mapping[key(old)] = new
        if not mapping:
            return raw
        def replace_child(obj):
            # A resolved child is authoritative as a whole. Rewriting a shared
            # descendant first can rebuild that child and lose its native ID,
            # silently discarding the child's already-resolved value.
            return mapping.get(key(obj))
        return self.t.stmt_functor.ir_transform(self.t.Evaluate(raw), replace_child, None).value

    def definition(self, did, ctx, purpose):
        d = self.m.definitions[did]
        if d.kind == 'bind':
            return self.resolve(d.rhs_ref, self.session.writer_context(d.context_ref, ctx, inherit_facts=True), purpose)
        if d.kind == 'guarded_merge':
            source = self.sources.node(did, None, ctx)
            if len(source.edges) == 1 and source.edges[0].ref:
                return self.definition(source.edges[0].ref, ctx, purpose)
            # S0 value joins can stay exact symbolic expressions when a thread
            # or WS branch is intentionally retained. They are not memory joins.
            join = self.m.symbols.get(d.symbol_ref, {}).get('branch_result')
            if join and len(d.alternatives) == 2 and all(a for _, a in d.alternatives):
                values = [self.definition(a, ctx, purpose) for _, a in d.alternatives]
                if all(v.state == 'known' and hasattr(v.value, 'dtype') for v in values):
                    if self.tvm.ir.structural_equal(values[0].value, values[1].value):
                        return Fact('known', values[0].value,
                            'assumed' if any(v.certainty != 'exact' for v in values) else 'exact',
                            ctx.context_id, origins=tuple(dict.fromkeys((did, *(r for v in values for r in v.origins)))))
                    branch = self.m.nodes[join['branch_ref']]
                    condition_ref = branch.attributes.get('model_predicate_ref', join['condition_ref'])
                    condition = self.resolve(condition_ref, self.m.contexts[d.context_ref], purpose)
                    if condition.state == 'known':
                        # Both branch values have already been resolved. Use a
                        # value-level Select so interval/overflow consumers see
                        # their bounds; a residual lazy-call intrinsic otherwise
                        # looks like an arbitrary full-dtype result to Analyzer.
                        expression = self.t.Select(condition.value, values[0].value, values[1].value)
                        assumed = [v for v in (condition, *values) if v.certainty != 'exact']
                        return Fact('known', self.simplify(expression, ctx),
                            'assumed' if assumed else 'exact', ctx.context_id,
                            origins=tuple(dict.fromkeys((did, *(r for v in assumed for r in v.origins)))))
            return Fact.unresolved('guarded_definition_unselected', ctx.context_id)
        if d.kind in ('loop_header', 'loop_exit'):
            return Fact.unresolved('symbolic_recurrence', ctx.context_id, {'recurrence_ref': did})
        return Fact.unresolved(d.kind, ctx.context_id)

    def truth(self, ref, polarity, ctx):
        if (ref, polarity) in ctx.effective_model_guards:
            return True
        if (ref, not polarity) in ctx.effective_model_guards:
            return False
        value = self.resolve(ref, ctx, 'structure')
        if value.state == 'known' and type(value.value).__name__ in ('IntImm', 'bool', 'int'):
            return bool(int(value.value)) == polarity
        return None

    def resolve(self, ref, ctx, purpose='value_dependency'):
        expression = self.m.expressions[ref]
        if expression.opcode in ('IntImm', 'FloatImm', 'StringImm', 'int', 'float', 'bool', 'str'):
            return (Fact('known', expression.raw, 'assumed', ctx.context_id, origins=ctx.assumption_origins)
                    if ctx.assumption_origins else Fact.known(expression.raw, ctx.context_id))
        cache_key = (self.session.epoch, self.session.request(ref, ctx, purpose))
        if cache_key in self.cache:
            return self.cache[cache_key]
        if cache_key in self.active:
            self.session.note_transient('recursive_definition')
            return Fact.unresolved('recursive_definition', ctx.context_id)
        if self.session.structural_depth and expression.opcode == 'BufferLoad':
            # Address projection may consume an already completed value, but
            # must not start a nested publication query to prove disjointness.
            from dataclasses import replace
            completed = (self.session.epoch, replace(cache_key[1], structural=False))
            if completed in self.cache:
                return self.cache[completed]
            self.session.note_transient('structural_value_pending')
            return Fact.unresolved('structural_value_pending', ctx.context_id, expression.raw)
        if len(self.active) >= min(self.session.budget.expressions, 128):
            self.session.note_transient('query_expression_budget')
            return Fact.unresolved('query_expression_budget', ctx.context_id)
        self.active.add(cache_key)
        generation = self.session.transient_generation
        try:
            value = self._resolve(ref, ctx, purpose)
            if value.state == 'known' and ctx.assumption_origins:
                value = Fact(value.state, value.value,
                    value.certainty if value.certainty != 'exact' else 'assumed', ctx.context_id,
                    value.reason, tuple(dict.fromkeys(value.origins + ctx.assumption_origins)), value.value_range)
            dtype = self.m.expressions[ref].dtype
            if value.state == 'known' and dtype and hasattr(value.value, 'dtype') and str(value.value.dtype) != dtype:
                value = Fact('known', self.simplify(self.t.Cast(dtype, value.value), ctx),
                             value.certainty, ctx.context_id, origins=value.origins)
            self.session.note_transient(value.reason)
            if (value.reason not in ('loop_backedge_pending', 'recursive_definition', 'query_expression_budget',
                                    'query_definition_budget', 'structural_value_pending', 'publication_cycle')
                    or self.session.reusable_pending(value.reason, generation)):
                self.cache[cache_key] = value
            return value
        finally:
            self.active.remove(cache_key)

    def _resolve(self, ref, ctx, purpose):
        e = self.m.expressions[ref]
        raw = e.raw
        if e.opcode == 'Call':
            from .semantics import call_name, describe
            if describe(raw)[0].get('thread_election'):
                return Fact.unresolved('elected_active_lane_identity_unresolved', ctx.context_id, raw)
            if call_name(raw) == 'tl.block_rank_in_cluster':
                dims = ctx.cluster_dims
                if len(dims) != 3 or any(type(d).__name__ not in ('IntImm', 'int') or int(d) <= 0 for d in dims):
                    return Fact.unresolved('cluster_domain_unresolved', ctx.context_id, raw)
                axes = {a.get('tag'): a for a in ctx.axes if a['kind'] == 'CTA'}
                rank, stride = self.t.const(0, e.dtype), 1
                for tag, extent in zip(('blockIdx.x', 'blockIdx.y', 'blockIdx.z'), dims):
                    n = int(extent)
                    if n > 1 and tag not in axes:
                        return Fact('unresolved', raw, context_ref=ctx.context_id,
                                    reason='cluster_coordinate_unbound', value_range=(0, prod(int(d) for d in dims)-1))
                    if n > 1:
                        sid = axes[tag]['axis_id']
                        coordinate = self.t.const(ctx.coordinate_bindings[sid], e.dtype) if sid in ctx.coordinate_bindings else self.m.symbol_objects[sid]
                        rank = rank + (coordinate % n) * stride
                    stride *= n
                return Fact.known(self.simplify(rank, ctx), ctx.context_id)
        if e.symbol_ref:
            if e.symbol_ref in ctx.coordinate_bindings:
                return Fact.known(self.t.const(ctx.coordinate_bindings[e.symbol_ref], e.dtype), ctx.context_id)
            origin_id = getattr(self, 'expression_contexts', {}).get(ref)
            origin = self.m.contexts[origin_id] if origin_id else ctx
            did = origin.lexical_env.get(e.symbol_ref)
            if did:
                fact = self.definition(did, ctx, purpose)
                if fact.state == 'known':
                    return Fact('known', self.simplify(fact.value, ctx), fact.certainty, ctx.context_id,
                                fact.reason, tuple(dict.fromkeys((did,) + fact.origins)), fact.value_range)
                return fact
            name = self.m.symbols[e.symbol_ref]['name']
            if self.m.symbols[e.symbol_ref].get('input') and isinstance(self.m.bindings.get(name), (int, float)):
                return Fact.known(self.t.const(self.m.bindings[name], e.dtype), ctx.context_id)
            return Fact.known(raw, ctx.context_id)
        if e.opcode == 'Let':
            # Let is resolved in its body context constructed by S3, not by
            # substituting printed names (which would break shadowing).
            body_ctx = getattr(self, 'expression_contexts', {}).get(dict(e.children)['body'])
            if body_ctx:
                return self.resolve(dict(e.children)['body'], self.m.contexts[body_ctx], purpose)
        child_facts = [(label, child, self.resolve(child, ctx, purpose)) for label, child in e.children]
        pairs = [(self.m.expressions[c].raw, f.value) for _, c, f in child_facts
                 if f.state == 'known']
        partial = self.simplify(self.rewrite(raw, pairs), ctx)
        if e.opcode == 'BufferLoad':
            storage = self.m.storages[e.storage_ref]
            indices = [f for label, _, f in child_facts if label.startswith('index:')]
            origin_id = getattr(self, 'expression_contexts', {}).get(ref)
            origin = self.m.contexts[origin_id] if origin_id else ctx
            did = origin.memory_env.get(e.storage_ref)
            if did:
                from .queries.evaluate import memory_value
                value = memory_value(self, did, ref, ctx, purpose)
                if value.state == 'known':
                    return value
                return Fact(value.state, partial, value.certainty, ctx.context_id,
                            value.reason, value.origins, value.value_range)
            if storage['scope'].startswith('shared') and self.m.publication_evidence:
                from .queries.protocol_publication import project
                value = project(self, None, ref, ctx, purpose)
                if value is not None:
                    return value
            supplied = self.m.bindings.get(storage['name']) if storage.get('input') else None
            if supplied is not None and all(f.state == 'known' for f in indices):
                from .input_values import supplied_value
                return supplied_value(self, e, [f.value for f in indices], supplied, ctx, partial)
            return Fact.unresolved('memory_value_not_static', ctx.context_id, partial)
        if e.opcode == 'Call':
            from .semantics import describe
            semantic, _ = describe(raw)
            if semantic['kind'] == 'collective':
                from .queries.collectives import uniform_shuffle
                value = uniform_shuffle(self, e, ctx, purpose)
                if value is not None:
                    return value
            if semantic['kind'] in ('unknown', 'memory', 'collective', 'synchronization', 'random') or semantic.get('matrix_instruction'):
                return Fact.unresolved('call_result_not_static', ctx.context_id, partial)
        if any(f.value_range is not None for _, _, f in child_facts):
            from .input_values import prove_with_ranges
            bounded = prove_with_ranges(self, raw, child_facts, ctx)
            if bounded is not None:
                return bounded
        unknown = [f.reason for _, _, f in child_facts if f.state == 'unresolved']
        assumed = [f for _, _, f in child_facts if f.certainty != 'exact']
        def known_result():
            return (Fact('known', partial, 'assumed', ctx.context_id,
                         origins=tuple(dict.fromkeys(r for f in assumed for r in f.origins)))
                    if assumed else Fact.known(partial, ctx.context_id))
        # A simplifier may prove a literal despite an unknown operand (x-x).
        if type(partial).__name__ in ('IntImm', 'FloatImm', 'StringImm', 'int', 'float', 'str', 'bool'):
            return known_result()
        return (Fact.unresolved(unknown[0], ctx.context_id, partial) if unknown
                else known_result())

    def affine_recurrence(self, definition, read, ctx, purpose):
        from .queries.loops import affine_recurrence
        return affine_recurrence(self, definition, read, ctx, purpose)

    def address(self, ref, ctx):
        e = self.m.expressions[ref]
        if e.opcode == 'Cast':
            # Allreduce's Boolean output locator may be wrapped in a cast by
            # lowering. A locator cast does not change the underlying storage.
            return self.address(dict(e.children)['value'], ctx)
        if e.symbol_ref:
            matches = [s for s, value in self.m.storages.items() if value['symbol_ref'] == e.symbol_ref]
            if len(matches) == 1:
                s = self.m.storages[matches[0]]
                return Fact.known(dict(storage_ref=matches[0], view_ref=None, element_dtype=s['dtype'],
                    address_space=s['scope'], offsets=(), extents=(), strides=(),
                    element_offset=self.t.const(0, 'int32'), pointer_base=True), ctx.context_id)
            did = ctx.lexical_env.get(e.symbol_ref)
            if did and self.m.definitions[did].kind == 'bind':
                d = self.m.definitions[did]
                return self.address(d.rhs_ref, self.m.contexts[d.context_ref])
        if e.opcode == 'BufferLoad':
            s = self.m.views[e.view_ref]
            indices = [self.resolve(child, ctx, 'address') for label, child in e.children if label.startswith('index:')]
            description = dict(storage_ref=e.storage_ref, view_ref=e.view_ref,
                element_dtype=s['dtype'], address_space=s['scope'],
                offsets=tuple(f.value for f in indices), extents=(), strides=s['strides'],
                element_offset=s['element_offset'])
            if all(f.state == 'known' for f in indices):
                return Fact.known(description, ctx.context_id)
            return Fact.unresolved('address_index_unresolved', ctx.context_id, description)
        if e.opcode == 'Call':
            from .semantics import describe, call_name
            semantic, roles = describe(e.raw)
            if semantic['kind'] == 'address':
                children = dict(e.children)
                for index, role in roles.items():
                    child = children.get('arg:' + str(index))
                    if role == 'address' and child:
                        result = self.address(child, ctx)
                        # Keep wrapper and its complete parameters; never claim
                        # the pointer/region has the scalar locator's extent.
                        if isinstance(result.value, dict):
                            value = dict(result.value, wrapper=call_name(e.raw), wrapper_ref=ref,
                                parameters=tuple((label, self.resolve(c, ctx, 'address'))
                                                 for label, c in e.children if c != child))
                            if call_name(e.raw) in ('tl.region', 'tl.tileop.region'):
                                extents = [self.resolve(c, ctx, 'address') for label, c in e.children
                                           if label.startswith('arg:') and int(label[4:]) >= 2]
                                value['extents'] = tuple(f.value for f in extents)
                                if any(f.state != 'known' for f in extents):
                                    return Fact.unresolved('region_extent_unresolved', ctx.context_id, value)
                            descriptor = semantic.get('descriptor')
                            if descriptor and descriptor['kind'] == 'tma_tensor':
                                from .low_level import tensor_map_dtype, literal
                                fields = {name: tuple(self.resolve(children['arg:' + str(i)], ctx, 'address')
                                          for i in descriptor[name + '_arguments'])
                                          for name in ('shape', 'stride', 'box', 'element_stride')}
                                # Descriptor dimensions are fastest-first. Keep
                                # that order and do not claim allocation-layout
                                # offsets: the load supplies separate coordinates.
                                data_type = self.resolve(children['arg:0'], ctx, 'address')
                                value.update(extents=tuple(f.value for f in fields['box']),
                                             tensor_map=dict(rank=descriptor['rank'], fields=fields,
                                                 data_type=data_type,
                                                 unit_element_strides=all(f.state == 'known' and literal(f.value) == 1
                                                                          for f in fields['element_stride']),
                                                 element_dtype=tensor_map_dtype(literal(data_type.value))
                                                 if data_type.state == 'known' else None))
                                if any(f.state != 'known' for f in fields['box']):
                                    return Fact.unresolved('descriptor_box_unresolved', ctx.context_id, value)
                            return Fact(result.state, value, context_ref=ctx.context_id, reason=result.reason)
                        return result
        return Fact.unresolved('address_form_not_supported', ctx.context_id, {'expr_ref': ref})
