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

    def same_layout(self, left, right):
        if left['dtype'] != right['dtype']:
            return False
        for field in ('shape', 'strides'):
            if len(left[field]) != len(right[field]) or not all(
                    self.tvm.ir.structural_equal(a, b) for a, b in zip(left[field], right[field])):
                return False
        return bool(self.tvm.ir.structural_equal(left['element_offset'], right['element_offset']))

    def analyzer(self, ctx):
        if ctx.context_id not in self.analyzers:
            a = self.tvm.arith.Analyzer()
            for axis in ctx.axes:
                lo, extent = axis['lower'], axis['extent']
                if lo.state == extent.state == 'known':
                    try:
                        a.bind(self.m.symbol_objects[axis['axis_id']],
                               self.tvm.ir.Range.from_min_extent(lo.value, extent.value))
                    except (ValueError, TypeError, self.tvm.error.TVMError):
                        pass
            self.analyzers[ctx.context_id] = a
        return self.analyzers[ctx.context_id]

    def simplify(self, expr, ctx):
        if not hasattr(expr, 'dtype') or type(expr).__name__ == 'StringImm':
            return expr
        try:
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
        def post(obj):
            return mapping.get(key(obj), obj)
        return self.t.stmt_functor.ir_transform(self.t.Evaluate(raw), None, post).value

    def definition(self, did, ctx, purpose):
        d = self.m.definitions[did]
        if d.kind == 'bind':
            return self.resolve(d.rhs_ref, self.m.contexts[d.context_ref], purpose)
        if d.kind == 'guarded_merge':
            selected = []
            for guards, alternate in d.alternatives:
                known = all(self.truth(ref, polarity, ctx) is True for ref, polarity in guards)
                if known and alternate:
                    selected.append(alternate)
            if len(set(selected)) == 1:
                return self.definition(selected[0], ctx, purpose)
            # S0 value joins can stay exact symbolic expressions when a thread
            # or WS branch is intentionally retained. They are not memory joins.
            join = self.m.symbols.get(d.symbol_ref, {}).get('branch_result')
            if join and len(d.alternatives) == 2 and all(a for _, a in d.alternatives):
                values = [self.definition(a, ctx, purpose) for _, a in d.alternatives]
                if all(v.state == 'known' and hasattr(v.value, 'dtype') for v in values):
                    if self.tvm.ir.structural_equal(values[0].value, values[1].value):
                        return Fact.known(values[0].value, ctx.context_id, (did,))
                    branch = self.m.nodes[join['branch_ref']]
                    condition_ref = branch.attributes.get('model_predicate_ref', join['condition_ref'])
                    condition = self.resolve(condition_ref, self.m.contexts[d.context_ref], purpose)
                    if condition.state == 'known':
                        expression = self.t.if_then_else(condition.value, values[0].value, values[1].value)
                        return Fact.known(self.simplify(expression, ctx), ctx.context_id, (did,))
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
        cache_key = (ref, ctx.context_id, ctx.revision, ctx.definition_view_revision, purpose)
        if cache_key in self.cache:
            return self.cache[cache_key]
        if cache_key in self.active:
            return Fact.unresolved('recursive_definition', ctx.context_id)
        self.active.add(cache_key)
        try:
            value = self._resolve(ref, ctx, purpose)
            dtype = self.m.expressions[ref].dtype
            if value.state == 'known' and dtype and hasattr(value.value, 'dtype') and str(value.value.dtype) != dtype:
                value = Fact.known(self.simplify(self.t.Cast(dtype, value.value), ctx),
                                   ctx.context_id, value.origins)
            self.cache[cache_key] = value
            return value
        finally:
            self.active.remove(cache_key)

    def _resolve(self, ref, ctx, purpose):
        e = self.m.expressions[ref]
        raw = e.raw
        if e.opcode == 'Call':
            from .semantics import call_name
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
                    return Fact.known(self.simplify(fact.value, ctx), ctx.context_id, (did,))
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
                d = self.m.definitions[did]
                if d.kind == 'publication':
                    from .publication import publication_query
                    publications = publication_query(self)
                    projection = publications.lookup(did, ref, ctx)
                    if 'reason' not in projection:
                        value = publications.literal(projection)
                        if value is not None:
                            return Fact.known(value, ctx.context_id, (did,))
                if d.kind in ('loop_header', 'loop_exit') and storage['scope'].startswith('local'):
                    recurrence = self.affine_recurrence(d, e, ctx, purpose)
                    if recurrence is not None:
                        return recurrence
                if d.kind == 'guarded_merge':
                    candidates = [alternate for guards, alternate in d.alternatives
                                  if all(self.truth(r, p, ctx) is True for r, p in guards)]
                    if len(candidates) == 1 and candidates[0]:
                        d = self.m.definitions[candidates[0]]
                if d.kind == 'store' and storage['scope'].startswith('local'):
                    address = self.m.expressions[d.address_ref]
                    writer_ctx = self.m.contexts[d.context_ref]
                    a = self.address(d.address_ref, writer_ctx)
                    if a.state == 'known' and all(f.state == 'known' for f in indices):
                        same = len(indices) == len(a.value['offsets']) and all(
                            bool(self.tvm.ir.structural_equal(f.value, v))
                            for f, v in zip(indices, a.value['offsets']))
                        reader_view = self.m.views[e.view_ref]
                        same &= self.same_layout(reader_view, self.m.views[a.value['view_ref']])
                        if same:
                            return self.resolve(d.rhs_ref, writer_ctx, purpose)
                return Fact.unresolved('memory_version_' + d.kind, ctx.context_id, partial)
            supplied = self.m.bindings.get(storage['name']) if storage.get('input') else None
            if supplied is not None and all(f.state == 'known' for f in indices):
                from .input_values import supplied_value
                return supplied_value(self, e, [f.value for f in indices], supplied, ctx, partial)
            return Fact.unresolved('memory_value_not_static', ctx.context_id, partial)
        if e.opcode == 'Call':
            from .semantics import describe
            semantic, _ = describe(raw)
            if semantic['kind'] in ('unknown', 'memory', 'collective', 'synchronization', 'random'):
                return Fact.unresolved('call_result_not_static', ctx.context_id, partial)
        if any(f.value_range is not None for _, _, f in child_facts):
            from .input_values import prove_with_ranges
            bounded = prove_with_ranges(self, raw, child_facts, ctx)
            if bounded is not None:
                return bounded
        unknown = [f.reason for _, _, f in child_facts if f.state == 'unresolved']
        # A simplifier may prove a literal despite an unknown operand (x-x).
        if type(partial).__name__ in ('IntImm', 'FloatImm', 'StringImm', 'int', 'float', 'str', 'bool'):
            return Fact.known(partial, ctx.context_id)
        return (Fact.unresolved(unknown[0], ctx.context_id, partial) if unknown
                else Fact.known(partial, ctx.context_id))

    def affine_recurrence(self, definition, read, ctx, purpose):
        """A proved scalar x=x+c recurrence, without replaying any iteration."""
        if len(definition.input_refs) != 2 or not all(definition.input_refs):
            return None
        entry, back = (self.m.definitions[r] for r in definition.input_refs)
        if entry.kind != 'store' or back.kind != 'store':
            return None
        dctx, bctx = self.m.contexts[definition.context_ref], self.m.contexts[back.context_ref]
        if dctx.effective_model_guards != bctx.effective_model_guards:
            return None
        initial = self.resolve(entry.rhs_ref, self.m.contexts[entry.context_ref], purpose)
        if initial.state != 'known':
            return None
        expression = self.m.expressions[back.rhs_ref]
        if expression.opcode not in ('Add', 'Sub'):
            return None
        children = dict(expression.children)
        left, right = self.m.expressions[children['a']], self.m.expressions[children['b']]
        if left.opcode != 'BufferLoad' or left.storage_ref != read.storage_ref:
            return None
        origin_id = getattr(self, 'expression_contexts', {}).get(left.expr_id)
        reaching = self.m.contexts[origin_id].memory_env.get(read.storage_ref) if origin_id else None
        reaching_definition = self.m.definitions.get(reaching)
        if (reaching_definition is None or reaching_definition.kind != 'loop_header'
                or reaching_definition.loop_ref != definition.loop_ref):
            return None
        loop = self.m.nodes[definition.loop_ref]
        if loop.attributes['axis_kind'] != 'temporal_loop':
            return None
        source_address = self.address(left.expr_id, bctx)
        entry_address = self.address(entry.address_ref, self.m.contexts[entry.context_ref])
        update_address = self.address(back.address_ref, bctx)
        read_address = self.address(read.expr_id, ctx)
        addresses = (source_address, entry_address, update_address, read_address)
        if not all(a.state == 'known' for a in addresses):
            return None
        # Scalar-cell rule only. No guessing array-element recurrence aliasing.
        if any(len(a.value['offsets']) != 1 or type(a.value['offsets'][0]).__name__ != 'IntImm'
               or int(a.value['offsets'][0]) != 0 for a in addresses):
            return None
        if any(not self.same_layout(self.m.views[a.value['view_ref']],
                                   self.m.views[addresses[0].value['view_ref']]) for a in addresses):
            return None
        delta = self.resolve(right.expr_id, bctx, purpose)
        if delta.state != 'known' or type(delta.value).__name__ != 'IntImm':
            return None
        lower = self.resolve(loop.expr_refs['lower'], dctx, 'structure')
        extent = self.resolve(loop.expr_refs['extent'], dctx, 'structure')
        if lower.state != 'known' or extent.state != 'known':
            return None
        factor = extent.value if definition.kind == 'loop_exit' else self.m.symbol_objects[loop.attributes['axis_id']] - lower.value
        step = delta.value if expression.opcode == 'Add' else -delta.value
        return Fact.known(self.simplify(initial.value + factor * step, ctx), ctx.context_id,
                          (definition.definition_id, entry.definition_id, back.definition_id))

    def address(self, ref, ctx):
        e = self.m.expressions[ref]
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
                            return Fact(result.state, value, context_ref=ctx.context_id, reason=result.reason)
                        return result
        return Fact.unresolved('address_form_not_supported', ctx.context_id, {'expr_ref': ref})
