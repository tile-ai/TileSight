"""S3 enter/children/exit traversal, separate from all legacy pass parsers."""
from dataclasses import replace
from math import prod
from itertools import product
from .contracts import Definition, ExecutionContext, Fact
from .query import Query
from .extraction import key
from .effects import EffectTargets
from .boolean_terms import context_terms, conjuncts


class ContextBuilder:
    def __init__(self, module, *, materialize_operations=True):
        self.m, self.query = module, Query(module)
        self.expression_contexts = {}
        self.query.expression_contexts = self.expression_contexts
        self.symbol_ids = {key(v): k for k, v in module.symbol_objects.items()}
        self.expression_operations = {s.get('expr_ref'): module.operations[oid]
                                      for oid, s in module.source_operations.items() if s.get('expr_ref')}
        self.participant_cache = {}
        self.candidate_point_cache = {}
        self.effects = EffectTargets(module)
        self.materialize_operations = materialize_operations

    def context(self, parent, scope, **updates):
        prefix = 'model:' + str(self.m.model_revision) + ':' if self.m.model_revision else ''
        ref = prefix + 'context:' + str(len(self.m.contexts))
        if parent is None:
            ctx = ExecutionContext(ref, None, scope, {}, {}, (), (), ())
            ctx = replace(ctx, revision=self.m.model_revision,
                          definition_view='model' if self.m.model_revision else 'source',
                          definition_view_revision=self.m.model_revision,
                          coordinate_bindings=dict(self.m.coordinate_bindings))
        else:
            ctx = replace(parent, context_id=ref, parent_ref=parent.context_id, scope_ref=scope,
                          lexical_env=dict(parent.lexical_env), memory_env=dict(parent.memory_env))
        if 'memory_env' in updates and 'unpublished_shared' not in updates:
            dirty = set(ctx.unpublished_shared)
            for storage, did in updates['memory_env'].items():
                if did != ctx.memory_env.get(storage) and self.m.storages.get(storage, {}).get('scope', '').startswith('shared'):
                    if self.m.definitions[did].kind == 'publication':
                        dirty.discard(storage)
                    else:
                        dirty.add(storage)
            updates['unpublished_shared'] = tuple(sorted(dirty))
        ctx = replace(ctx, **updates)
        origins = dict(ctx.condition_origins)
        for fact in ctx.condition_facts:
            origins.setdefault(key(fact), ref)
        ctx = replace(ctx, condition_origins=tuple(origins.items()))
        self.m.contexts[ref] = ctx
        return ctx

    def define(self, symbol, kind, ctx, **kw):
        prefix = 'model:' + str(self.m.model_revision) + ':' if self.m.model_revision else ''
        ref = prefix + 'definition:' + str(len(self.m.definitions))
        self.m.definitions[ref] = Definition(ref, symbol, kind, ctx.context_id, **kw)
        return ref

    def condition_facts(self, value, ctx, polarity=True):
        """Only stable coordinate/input facts enter the arithmetic analyzer.

        Memory-dependent path conditions still live in reachability with their
        expression occurrence/context, but must not prove facts about a later
        memory version having identical printed syntax.
        """
        if not ctx.ws_scope:
            if type(value).__name__ == 'Not':
                return self.condition_facts(value.a, ctx, not polarity)
            if (type(value).__name__ == 'And' and polarity) or (type(value).__name__ == 'Or' and not polarity):
                facts = self.condition_facts(value.a, ctx, polarity)
                return self.condition_facts(value.b, replace(ctx, condition_facts=facts), polarity)
        if not hasattr(value, 'dtype') or str(value.dtype) != 'bool':
            return ctx.condition_facts
        allowed = {key(self.m.symbol_objects[a['axis_id']]) for a in ctx.axes}
        allowed.update(key(self.m.symbol_objects[s]) for s, v in self.m.symbols.items() if v.get('input'))
        safe = [True]
        def visit(x):
            if type(x).__name__ == 'BufferLoad' or (type(x).__name__ in ('Var', 'SizeVar') and key(x) not in allowed):
                safe[0] = False
            if type(x).__name__ == 'Call':
                from .semantics import describe
                semantic, _ = describe(x)
                if semantic['kind'] != 'compute' or semantic['completion'] != 'immediate':
                    safe[0] = False
        self.query.t.stmt_functor.post_order_visit(self.query.t.Evaluate(value), visit)
        return ctx.condition_facts + ((value if polarity else self.query.t.Not(value)),) if safe[0] else ctx.condition_facts

    def expression(self, ref, ctx):
        e = self.m.expressions[ref]
        self.expression_contexts[ref] = ctx.context_id
        if e.opcode == 'Let':
            children = dict(e.children)
            self.expression(children['value'], ctx)
            symbol = self.symbol_ids[key(e.raw.var)]
            did = self.define(symbol, 'bind', ctx, rhs_ref=children['value'])
            env = dict(ctx.lexical_env, **{symbol: did})
            value_ctx = self.expression_effects(children['value'], ctx)
            body_ctx = self.context(value_ctx, ctx.scope_ref, lexical_env=env)
            self.expression(children['body'], body_ctx)
            return
        for _, child in e.children:
            self.expression(child, ctx)

    def expression_effects(self, ref, ctx):
        changed = {}
        def walk(r):
            e = self.m.expressions[r]
            op = self.expression_operations.get(r)
            for _, child in e.children:
                walk(child)
            if op:
                targets, _ = self.effects.writes(op)
                changed.update((s, r) for s in targets)
        walk(ref)
        if not changed:
            return ctx
        env = dict(ctx.memory_env)
        for storage in sorted(changed):
            env[storage] = self.define(storage, 'effect', ctx, rhs_ref=changed[storage])
        return self.context(ctx, ctx.scope_ref, memory_env=env)

    def references(self, ref, ctx):
        refs = set()
        def visit(r):
            e = self.m.expressions[r]
            c = self.m.contexts[self.expression_contexts.get(r, ctx.context_id)]
            if e.symbol_ref and e.symbol_ref in c.lexical_env:
                refs.add(c.lexical_env[e.symbol_ref])
            if e.storage_ref and e.storage_ref in c.memory_env:
                refs.add(c.memory_env[e.storage_ref])
            for _, child in e.children:
                visit(child)
        visit(ref)
        return tuple(sorted(refs))

    def thread_independent(self, expression, ctx):
        """Prove independence; a missing printed tx is not sufficient evidence."""
        if not hasattr(expression, 'dtype'):
            return False
        allowed = {key(self.m.symbol_objects[a['axis_id']]) for a in ctx.axes
                   if a['kind'] != 'physical_thread'}
        allowed.update(key(self.m.symbol_objects[s]) for s, v in self.m.symbols.items() if v.get('input'))
        input_buffers = {key(b): ref for ref, b in self.m.buffer_objects.items()
                         if self.m.storages[ref].get('input') and self.m.storages[ref]['scope'] == 'global'
                         and ref not in ctx.memory_env}
        safe = [True]
        def visit(node):
            kind = type(node).__name__
            if kind in ('Var', 'SizeVar') and key(node) not in allowed:
                safe[0] = False
            if kind == 'BufferLoad' and key(node.buffer) not in input_buffers:
                safe[0] = False
            if kind == 'Call':
                from .semantics import describe
                semantic, _ = describe(node)
                if semantic['kind'] != 'compute' or semantic['completion'] != 'immediate':
                    safe[0] = False
        self.query.t.stmt_functor.post_order_visit(self.query.t.Evaluate(expression), visit)
        return safe[0]

    def participant_terms(self, ctx):
        # Boolean factoring is independent of branch selection. WS retains
        # every source branch, but physical membership and activation still
        # consume its conjuncts separately, at their original contexts.
        return tuple(dict.fromkeys(term for ref, polarity in context_terms(self.m, ctx)
                                   for term in conjuncts(self.m, ref, polarity)))

    def participants(self, ctx):
        # Axis facts contain dictionaries; the context ID is the safe identity.
        if ctx.context_id in self.participant_cache:
            return self.participant_cache[ctx.context_id]
        axes = [a for a in ctx.axes if a['kind'] == 'physical_thread']
        thread_symbols = {key(self.m.symbol_objects[a['axis_id']]) for a in axes}
        membership, activation, joint, uncertain = [], [], [], []
        activation_unknown, inactive = False, False
        for ref, polarity in self.participant_terms(ctx):
            guard_context = self.m.contexts[self.expression_contexts.get(ref, ctx.context_id)]
            f = self.query.resolve(ref, guard_context, 'structure')
            expr = f.value
            if f.state == 'known' and type(expr).__name__ == 'IntImm':
                inactive |= bool(int(expr)) != polarity
            if f.state == 'unresolved':
                if self.thread_independent(expr, guard_context):
                    activation.append((ref, polarity))
                    activation_unknown = True
                    continue
                uncertain.append((ref, polarity))
                membership.append((ref, polarity))
                continue
            if not hasattr(expr, 'dtype'):
                activation.append((ref, polarity))
                continue
            used = set()
            def visit(x):
                if type(x).__name__ in ('Var', 'SizeVar'):
                    used.add(key(x))
            self.query.t.stmt_functor.post_order_visit(self.query.t.Evaluate(expr), visit)
            if used & thread_symbols:
                membership.append((ref, polarity))
                if used - thread_symbols:
                    joint.append((ref, polarity))
            else:
                activation.append((ref, polarity))
                activation_unknown |= type(expr).__name__ != 'IntImm'
        count = Fact()
        if not membership and axes and all(a['extent'].state == 'known' for a in axes):
            values = [a['extent'].value for a in axes]
            if all(type(v).__name__ in ('IntImm', 'int') for v in values):
                count = Fact.known(prod(int(v) for v in values), ctx.context_id)
        if count.state == 'unvisited':
            count = Fact.unresolved('symbolic_membership_count', ctx.context_id)
        points = None
        if membership and not joint and axes:
            values = [(a['lower'], a['extent']) for a in axes]
            if all(f.state == 'known' and type(f.value).__name__ in ('IntImm', 'int') for pair in values for f in pair):
                sizes = [int(n.value) for _, n in values]
                if 0 <= prod(sizes) <= 2048:
                    constraints = [(self.query.resolve(ref, self.m.contexts[self.expression_contexts.get(ref, ctx.context_id)], 'structure'), polarity) for ref, polarity in membership]
                    if all(f.state == 'known' for f, _ in constraints):
                        token = (tuple((a['axis_id'], int(lo.value), int(n.value)) for a, (lo, n) in zip(axes, values)),
                                 tuple((str(f.value), polarity) for f, polarity in constraints))
                        cached = self.candidate_point_cache.get(token) if not ctx.ws_scope else None
                        selected = list(cached) if cached is not None else []
                        exact = True
                        analyzer = self.query.tvm.arith.Analyzer()
                        domain_points = () if cached is not None else product(*(range(int(lo.value), int(lo.value) + int(n.value)) for lo, n in values))
                        for point in domain_points:
                            mapping = {self.m.symbol_objects[a['axis_id']]: self.query.t.const(v, 'int32') for a, v in zip(axes, point)}
                            accept = True
                            for f, polarity in constraints:
                                reduced = analyzer.simplify(self.query.t.stmt_functor.substitute(f.value, mapping))
                                if type(reduced).__name__ not in ('IntImm', 'int'):
                                    exact = False
                                    break
                                accept &= bool(int(reduced)) == polarity
                            if not exact:
                                break
                            if accept:
                                selected.append(point)
                        if exact:
                            points = tuple(selected)
                            count = Fact.known(len(points), ctx.context_id)
                            if not ctx.ws_scope:
                                self.candidate_point_cache[token] = points
        domain = dict(frame=tuple(a['axis_id'] for a in axes), membership_guards=tuple(membership),
                      activation_guards=tuple(activation), joint_guards=tuple(joint),
                      exact_membership_when_active=not uncertain, unresolved_guards=tuple(uncertain),
                      full_cta_when_active=bool(axes) and not membership,
                      activation=(Fact.known(False, ctx.context_id) if inactive else
                                  Fact.unresolved('symbolic_activation', ctx.context_id) if activation_unknown else
                                  Fact.known(True, ctx.context_id)),
                      count=count, exact_points=points, actor_ref=None, derived_from_context_revision=ctx.revision)
        # Physical issuer bounds and data-dependent membership are separate
        # facts in both ordinary and WS contexts. A candidate domain supports
        # issue ordering; it does not establish count, activation or arrivals.
        domain['candidate_domain'] = self.candidate_domain(ctx, axes)
        from .elections import bind_count
        bind_count(self, ctx, axes, domain)
        result = Fact.known(domain, ctx.context_id)
        self.participant_cache[ctx.context_id] = result
        return result

    def candidate_domain(self, ctx, axes):
        """Retain proved physical restrictions without claiming activation.

        Existing count/exact_points still mean final membership. This separate
        upper-bound domain survives an unresolved inner predicate and must not
        be used as its execution count. Only S4 may remove that predicate by
        an explicit model choice, after which ordinary rebinding is sufficient.
        """
        accepted, pending, constraints = [], [], []
        thread_ids = {key(self.m.symbol_objects[a['axis_id']]) for a in axes}
        # Factor only logical conjunctions (including negated disjunctions).
        # WS keeps its source branch topology, but that must not prevent an
        # independent physical-domain proof for tx>=128 AND unknown_data.
        terms = self.participant_terms(ctx)
        for ref, polarity in terms:
            origin = self.m.contexts[self.expression_contexts.get(ref, ctx.context_id)]
            f = self.query.resolve(ref, origin, 'structure')
            used = set()
            if f.state == 'known' and hasattr(f.value, 'dtype'):
                self.query.t.stmt_functor.post_order_visit(self.query.t.Evaluate(f.value),
                    lambda x: used.add(key(x)) if type(x).__name__ in ('Var', 'SizeVar') else None)
            if f.state == 'known' and hasattr(f.value, 'dtype') and used <= thread_ids:
                accepted.append((ref, polarity))
                constraints.append((f.value, polarity))
            else:
                pending.append((ref, polarity))
        points, count = None, Fact.unresolved('candidate_thread_domain_unresolved', ctx.context_id)
        if axes and all(f.state == 'known' and type(f.value).__name__ in ('IntImm', 'int')
                        for a in axes for f in (a['lower'], a['extent'])):
            sizes = [int(a['extent'].value) for a in axes]
            token = (tuple((a['axis_id'], int(a['lower'].value), n) for a, n in zip(axes, sizes)),
                     tuple((str(expr), polarity) for expr, polarity in constraints))
            if token in self.candidate_point_cache:
                points = self.candidate_point_cache[token]
                count = Fact.known(len(points), ctx.context_id)
            elif all(n >= 0 for n in sizes) and prod(sizes) <= 2048:
                selected = []
                exact = True
                analyzer = self.query.tvm.arith.Analyzer()
                for point in product(*(range(int(a['lower'].value), int(a['lower'].value) + n)
                                       for a, n in zip(axes, sizes))):
                    mapping = {self.m.symbol_objects[a['axis_id']]: self.query.t.const(v, 'int32')
                               for a, v in zip(axes, point)}
                    keep = True
                    for expr, polarity in constraints:
                        reduced = analyzer.simplify(self.query.t.stmt_functor.substitute(expr, mapping))
                        if type(reduced).__name__ != 'IntImm':
                            exact = False
                            break
                        keep &= bool(int(reduced)) == polarity
                    if not exact:
                        break
                    if keep:
                        selected.append(point)
                if exact:
                    points = tuple(selected)
                    count = Fact.known(len(points), ctx.context_id)
                    self.candidate_point_cache[token] = points
        return dict(frame=tuple(a['axis_id'] for a in axes), exact_points=points, count=count,
                    proved_guard_refs=tuple(accepted), residual_guard_refs=tuple(pending),
                    interpretation='candidate_upper_bound_not_execution_count',
                    derived_from_context_revision=ctx.revision)

    def bind_operations(self, node, ctx):
        for oid in node.operation_refs:
            op = self.m.operations[oid]
            if not op.active:
                continue
            source_ref = self.m.source_operations[oid].get('expr_ref')
            c = self.m.contexts[self.expression_contexts.get(source_ref, ctx.context_id)]
            if op.local_guard_refs:
                c = self.context(c, node.node_id, local_guards=op.local_guard_refs)
            op.execution_context_ref = c.context_id
            if self.materialize_operations:
                op.participants = self.participants(c)
            for operand in op.operands:
                operand.definition_refs = self.references(operand.expr_ref, c)
                if not self.materialize_operations:
                    continue
                if operand.role in ('address', 'resource'):
                    from .queries.descriptors import operand_address
                    operand.address = operand_address(self.query, op, operand, c)
                    operand.resolved_value = Fact('not_applicable')
                else:
                    operand.resolved_value = self.query.resolve(operand.expr_ref, c)

    def mutated_storages(self, node):
        result = set()
        unknown = False
        for oid in node.operation_refs:
            op = self.m.operations[oid]
            if not op.active:
                continue
            targets, opaque = self.effects.writes(op)
            result.update(targets)
            unknown |= opaque
        for edge, child in node.children:
            if node.kind == 'branch' and node.selected_edge and edge != node.selected_edge:
                continue
            more, opaque = self.mutated_storages(self.m.nodes[child])
            result.update(more)
            unknown |= opaque
        return result, unknown

    def apply_effects(self, node, ctx):
        changed = {}
        for oid in node.operation_refs:
            op = self.m.operations[oid]
            # The store itself is represented below by its element definition.
            if op.semantics['opcode'] == 'buffer_store':
                continue
            targets, _ = self.effects.writes(op)
            expr = self.m.source_operations[op.source_id].get('expr_ref')
            changed.update((s, expr) for s in targets)
        if changed:
            env = dict(ctx.memory_env)
            for storage in sorted(changed):
                env[storage] = self.define(storage, 'effect', ctx, rhs_ref=changed[storage])
            ctx = self.context(ctx, node.node_id, memory_env=env)
        if node.kind == 'store':
            address = node.expr_refs['address']
            storage = self.m.expressions[address].storage_ref
            predicate = node.expr_refs.get('predicate')
            truth = self.query.truth(predicate, True, ctx) if predicate else True
            if truth is False:
                return ctx
            did = self.define(storage, 'store', ctx, rhs_ref=node.expr_refs['value'], address_ref=address)
            if truth is None:
                did = self.define(storage, 'guarded_merge', ctx, alternatives=(
                    (((predicate, True),), did), (((predicate, False),), ctx.memory_env.get(storage))))
            return self.context(ctx, node.node_id, memory_env=dict(ctx.memory_env, **{storage: did}))
        for oid in node.operation_refs:
            op = self.m.operations[oid]
            if op.semantics['opcode'] != 'tirx.tvm_storage_sync' or op.local_guard_refs or len(op.operands) != 1:
                continue
            value = self.m.expressions[op.operands[0].expr_ref].raw
            if str(getattr(value, 'value', value)) != 'shared':
                continue
            if any(self.query.truth(ref, polarity, ctx) is not True or
                   self.query.resolve(ref, ctx, 'publication').state != 'known' or
                   type(self.query.resolve(ref, ctx, 'publication').value).__name__ != 'IntImm'
                   for ref, polarity in ctx.effective_model_guards + ctx.local_guards):
                continue
            participants = self.participants(ctx).value
            if not participants['full_cta_when_active'] or participants['activation'].state != 'known' or not participants['activation'].value:
                continue
            env = dict(ctx.memory_env)
            for storage, source in sorted(ctx.memory_env.items()):
                if self.m.storages[storage]['scope'].startswith('shared'):
                    env[storage] = self.define(storage, 'publication', ctx, input_refs=(source,),
                        publication=dict(synchronization_ref=oid, scope='CTA',
                            participant_frame=participants['frame'], source_version=source,
                            source_context_ref=ctx.context_id, revision=ctx.revision))
            ctx = self.context(ctx, node.node_id, memory_env=env)
        return ctx

    def visit_while(self, node, ctx):
        """Preserve source state; an S4 count model does not solve exit values."""
        ref, predicate = node.node_id, node.expr_refs['condition']
        raw = self.m.expressions[predicate].raw
        zero = type(raw).__name__ in ('IntImm', 'bool') and not bool(int(raw))
        node.attributes['empty_iteration_domain'] = zero
        axis = dict(axis_id=node.attributes['axis_id'], kind='temporal_loop', source_kind='while',
                    lower=Fact.known(self.query.t.const(0, 'int64'), ctx.context_id),
                    extent=Fact.known(self.query.t.const(0, 'int64'), ctx.context_id) if zero else
                           Fact.unresolved('conditional_loop_extent_unresolved', ctx.context_id), step=1)
        model = node.attributes.get('extent_model') if self.m.model_revision and not node.ws_scope and not zero else None
        if model is not None:
            axis['source_extent'] = axis['extent']
            axis['extent'] = Fact('known', self.query.t.const(model['count'], 'int64'),
                                  'modeled', ctx.context_id, model['policy'], (predicate,))
            axis['extent_model'] = model
        changed, _ = self.mutated_storages(node)
        memory, headers = dict(ctx.memory_env), {}
        for storage in sorted(changed):
            headers[storage] = self.define(storage, 'loop_header', ctx,
                input_refs=(ctx.memory_env.get(storage),), loop_ref=ref)
            memory[storage] = headers[storage]
        header = self.context(ctx, ref, axes=ctx.axes + (axis,), memory_env=memory)
        self.expression(predicate, header)
        self.bind_operations(node, header)
        tested = self.apply_effects(node, header)
        condition = self.query.resolve(predicate, tested, 'structure').value
        body = self.context(tested, ref,
            source_reachability=ctx.source_reachability + ((predicate, True),),
            effective_model_guards=ctx.effective_model_guards if model else ctx.effective_model_guards + ((predicate, True),),
            condition_facts=ctx.condition_facts if model else self.condition_facts(condition, tested))
        for _, child in node.children:
            body = self.visit(child, body)
        out = dict(ctx.memory_env)
        for storage, hid in headers.items():
            self.m.definitions[hid].input_refs += (body.memory_env.get(storage),)
            if not zero:
                out[storage] = self.define(storage, 'loop_exit', ctx,
                    input_refs=(ctx.memory_env.get(storage), body.memory_env.get(storage)), loop_ref=ref)
        self.query.invalidate()
        result = self.context(ctx, ref, memory_env=out)
        node.exit_context_ref = result.context_id
        if not zero and not self.m.model_revision:
            self.m.finding('S3', 'conditional_loop_extent_unresolved', ref,
                           'condition_and_carried_state_retained_without_iteration_replay')
        return result

    def visit(self, ref, parent):
        node = self.m.nodes[ref]
        guards = tuple(dict.fromkeys(parent.source_reachability + node.entry_attachments))
        model_guards = tuple(dict.fromkeys(parent.effective_model_guards + node.entry_attachments))
        ctx = self.context(parent, ref, source_reachability=guards,
                           effective_model_guards=model_guards, ws_scope=node.ws_scope)
        if 'cluster_dims' in node.attributes:
            ctx = self.context(ctx, ref, cluster_dims=node.attributes['cluster_dims'])
        node.entry_context_ref = ctx.context_id
        if node.kind == 'while':
            return self.visit_while(node, ctx)
        scope_base = replace(ctx, cluster_dims=parent.cluster_dims)
        if node.kind == 'block_realize':
            block = self.m.nodes[dict(node.children)['block']]
            env = dict(ctx.lexical_env)
            for i, symbol in enumerate(block.attributes.get('iter_symbols', ())):
                rhs = node.expr_refs.get('iter:' + str(i))
                if rhs:
                    self.expression(rhs, ctx)
                    env[symbol] = self.define(symbol, 'bind', ctx, rhs_ref=rhs)
            predicate = node.expr_refs.get('predicate')
            facts = ctx.condition_facts
            if predicate:
                self.expression(predicate, ctx)
                condition = self.query.resolve(predicate, ctx, 'structure').value
                guards += ((predicate, True),)
                model_guards += ((predicate, True),)
                facts = self.condition_facts(condition, ctx)
            ctx = self.context(ctx, ref, lexical_env=env, source_reachability=guards,
                effective_model_guards=model_guards, condition_facts=facts)
        for expr in node.expr_refs.values():
            self.expression(expr, ctx)
        model_predicate = node.attributes.get('model_predicate_ref')
        if model_predicate:
            # New model-only Boolean nodes reuse original leaves and their
            # evaluation contexts; they introduce no source operations.
            def model_expression(ref):
                if ref in self.expression_contexts:
                    return
                self.expression_contexts[ref] = ctx.context_id
                for _, child in self.m.expressions[ref].children:
                    model_expression(child)
            model_expression(model_predicate)
        self.bind_operations(node, ctx)
        if node.kind in ('branch', 'loop'):
            # Predicate and loop-header expressions execute before entering a
            # child. Their effects cannot be postponed until after the region.
            ctx = self.apply_effects(node, ctx)
        if node.kind == 'branch':
            predicate = node.expr_refs['predicate']
            effective_predicate = model_predicate or predicate
            changed, _ = self.mutated_storages(node)
            shared = {s for s in changed if self.m.storages[s]['scope'].startswith('shared')}
            if shared:
                # A sibling thread arm may write even when this consumer's arm
                # does not. Do not revive a pre-branch publication in that arm.
                ctx = self.context(ctx, ref, unpublished_shared=tuple(sorted(set(ctx.unpublished_shared) | shared)),
                    interference_scopes=ctx.interference_scopes + (
                        ((ref, tuple(sorted(shared))),) if not node.selected_edge else ()))
            outputs = []
            edges = dict(node.children)
            for edge in ('then', 'else'):
                if node.selected_edge and edge != node.selected_edge:
                    continue
                branch_guards = guards + ((predicate, edge == 'then'),)
                modeled = node.selection in ('representative_round', 'modeled_first')
                effective = model_guards if modeled else model_guards + ((effective_predicate, edge == 'then'),)
                # A model choice has already discharged this selection query.
                # Its source predicate remains provenance, not a fact to prove
                # again (or import into every modeled iteration).
                facts = ctx.condition_facts
                if not modeled:
                    condition = self.query.resolve(effective_predicate, ctx, 'structure').value
                    facts = self.condition_facts(condition, ctx, edge == 'then')
                branch = self.context(ctx, ref, source_reachability=branch_guards,
                                      effective_model_guards=effective, condition_facts=facts,
                                      assumption_origins=ctx.assumption_origins + ((ref,) if modeled else ()))
                result = self.visit(edges[edge], branch) if edge in edges else branch
                outputs.append((effective, result))
            if node.selected_edge:
                chosen = outputs[0][1]
                # Values flow out of a selected arm; its lexical path does not.
                result = self.context(ctx, ref, memory_env=chosen.memory_env,
                                      lexical_env=chosen.lexical_env,
                                      assumption_origins=chosen.assumption_origins,
                                      interference_scopes=tuple(x for x in ctx.interference_scopes if x[0] != ref))
            else:
                memory, lexical = dict(ctx.memory_env), dict(ctx.lexical_env)
                for attr, target in (('memory_env', memory), ('lexical_env', lexical)):
                    keys = set().union(*(getattr(c, attr) for _, c in outputs))
                    for symbol in sorted(keys):
                        versions = [getattr(c, attr).get(symbol) for _, c in outputs]
                        if len(set(versions)) == 1:
                            if versions[0]:
                                target[symbol] = versions[0]
                        else:
                            target[symbol] = self.define(symbol, 'guarded_merge', ctx,
                                alternatives=tuple((g, getattr(c, attr).get(symbol)) for g, c in outputs))
                result = self.context(ctx, ref, memory_env=memory, lexical_env=lexical,
                    interference_scopes=tuple(x for x in ctx.interference_scopes if x[0] != ref))
        elif node.kind == 'loop':
            axis = dict(axis_id=node.attributes['axis_id'], kind=node.attributes['axis_kind'],
                source_kind=node.attributes['source_kind'],
                lower=self.query.resolve(node.expr_refs['lower'], ctx, 'structure'),
                extent=self.query.resolve(node.expr_refs['extent'], ctx, 'structure'), step=1)
            extent_model = node.attributes.get('extent_model')
            if extent_model is not None and self.m.model_revision and not node.ws_scope:
                axis['source_extent'] = axis['extent']
                axis['extent'] = Fact('known', self.query.t.const(extent_model['upper'],
                    self.m.expressions[node.expr_refs['extent']].dtype), 'modeled', ctx.context_id,
                    'finite_loop_upper_bound', (node.expr_refs['extent'],))
                axis['extent_model'] = extent_model
            memory = dict(ctx.memory_env)
            changed, _ = self.mutated_storages(node)
            headers = {}
            for storage in sorted(changed):
                headers[storage] = self.define(storage, 'loop_header', ctx,
                    input_refs=(ctx.memory_env.get(storage),), loop_ref=ref)
                memory[storage] = headers[storage]
            body = self.context(ctx, ref, axes=ctx.axes + (axis,), memory_env=memory)
            for _, child in node.children:
                body = self.visit(child, body)
            out = dict(ctx.memory_env)
            zero = axis['extent'].state == 'known' and type(axis['extent'].value).__name__ in ('IntImm', 'int') and int(axis['extent'].value) == 0
            for storage, header in headers.items():
                d = self.m.definitions[header]
                d.input_refs += (body.memory_env.get(storage),)
                if not zero:
                    out[storage] = self.define(storage, 'loop_exit', ctx,
                        input_refs=(ctx.memory_env.get(storage), body.memory_env.get(storage)), loop_ref=ref)
            self.query.invalidate()
            result = self.context(ctx, ref, memory_env=out)
        elif node.kind == 'binding':
            symbol = node.attributes['symbol_ref']
            did = self.define(symbol, 'bind', ctx, rhs_ref=node.expr_refs['value'])
            value_ctx = self.apply_effects(node, ctx)
            body = self.context(value_ctx, ref, lexical_env=dict(ctx.lexical_env, **{symbol: did}))
            for _, child in node.children:
                body = self.visit(child, body)
            result = self.context(ctx, ref, memory_env=body.memory_env) if node.children else body
        else:
            result = self.apply_effects(node, ctx)
            if node.kind == 'scope' and node.attributes.get('attr_key') in ('thread_extent', 'virtual_thread'):
                tag = node.attributes.get('thread_tag', '')
                axis = dict(axis_id=node.attributes['axis_id'],
                    kind='physical_thread' if tag.startswith('threadIdx') else 'CTA', tag=tag,
                    lower=Fact.known(self.query.t.const(0, 'int32'), ctx.context_id),
                    extent=self.query.resolve(node.expr_refs['value'], ctx, 'structure'), step=1)
                result = self.context(result, ref, axes=ctx.axes + (axis,))
            for _, child in node.children:
                result = self.visit(child, result)
            # Lexical scopes restore bindings/axes; memory writes remain visible.
            if node.kind in ('scope', 'allocation', 'block', 'block_realize'):
                result = self.context(scope_base, ref, memory_env=result.memory_env)
        node.exit_context_ref = result.context_id
        return result


def build_contexts(module, *, annotate_attribution=True, materialize_operations=True):
    builder = ContextBuilder(module, materialize_operations=materialize_operations)
    builder.query.session.begin_construction()
    root = builder.context(None, module.root_ref)
    builder.visit(module.root_ref, root)
    # Header/backedge links are now complete. Refresh operand facts against the
    # same immutable evaluation contexts; do not revisit or unroll structure.
    builder.query.invalidate(sealed=True)
    builder.participant_cache.clear()
    module.expression_contexts = dict(builder.expression_contexts)
    refresh_axis_facts(module, builder.query)
    if materialize_operations:
        bind_operation_facts(module, builder=builder)
    if annotate_attribution:
        bind_attribution(module, builder.query)
    if materialize_operations:
        from .allocation_facts import bind_allocations
        bind_allocations(module, builder.query)
    return module


def refresh_axis_facts(module, query):
    """Publish loop bounds only after the definition graph is closed.

    A nested loop may query an enclosing header before its carried definition
    exists. Operand rebinding alone cannot repair the axis copied into every
    descendant context. Re-query missing bounds in structural preorder, using
    the original loop-entry context. This neither chooses iterations nor
    replaces an explicit modeled extent with a source expression.
    """
    axes = {}
    for ctx in module.contexts.values():
        for axis in ctx.axes:
            axes.setdefault(axis['axis_id'], {})[id(axis)] = axis
    pending = [module.root_ref]
    while pending:
        node = module.nodes[pending.pop()]
        pending.extend(child for edge, child in reversed(node.children)
                       if node.kind != 'branch' or not node.selected_edge or edge == node.selected_edge)
        if node.kind != 'loop' or node.entry_context_ref not in module.contexts:
            continue
        copies = tuple(axes.get(node.attributes['axis_id'], {}).values())
        if not copies:
            continue
        changed = False
        ctx = module.contexts[node.entry_context_ref]
        for field in ('lower', 'extent'):
            if all(axis[field].state == 'known' for axis in copies):
                continue
            fact = query.resolve(node.expr_refs[field], ctx, 'structure')
            for axis in copies:
                if axis[field].state != 'known':
                    axis[field] = fact
                    changed = True
        if changed:
            # Analyzers and private writer contexts may have bound the old
            # domain; no query cache may cross this publication step.
            query.invalidate(sealed=True)


def bind_operation_facts(module, *, builder=None, query=None):
    if builder is None:
        builder = ContextBuilder(module)
        builder.expression_contexts = module.expression_contexts
        builder.query = query or Query(module)
        builder.query.expression_contexts = builder.expression_contexts
    for op in module.operations.values():
        if not op.active:
            continue
        ctx = module.contexts[op.execution_context_ref]
        op.participants = builder.participants(ctx)
        for operand in op.operands:
            if operand.role in ('address', 'resource'):
                from .queries.descriptors import operand_address
                operand.address = operand_address(builder.query, op, operand, ctx)
            else:
                operand.resolved_value = builder.query.resolve(operand.expr_ref, ctx)


def bind_attribution(module, query=None):
    """Materialize the final operand contract, never a stale model revision."""
    from .attribution import AttributionQuery
    attribution = AttributionQuery(query or Query(module))
    for op in module.operations.values():
        if op.active:
            ctx = module.contexts[op.execution_context_ref]
            for operand in op.operands:
                operand.attribution = attribution.get(operand.expr_ref, ctx)
    for node in module.nodes.values():
        if node.kind == 'branch' and node.entry_context_ref in module.contexts:
            ctx = module.contexts[node.entry_context_ref]
            node.attributes['predicate_attribution'] = attribution.get(node.expr_refs['predicate'], ctx)
    return module
