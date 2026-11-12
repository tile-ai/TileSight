"""S3 enter/children/exit traversal, separate from all legacy pass parsers."""
from dataclasses import replace
from math import prod
from itertools import product
from .contracts import Definition, ExecutionContext, Fact
from .query import Query
from .extraction import key
from .effects import EffectTargets


class ContextBuilder:
    def __init__(self, module):
        self.m, self.query = module, Query(module)
        self.expression_contexts = {}
        self.query.expression_contexts = self.expression_contexts
        self.symbol_ids = {key(v): k for k, v in module.symbol_objects.items()}
        self.expression_operations = {s.get('expr_ref'): module.operations[oid]
                                      for oid, s in module.source_operations.items() if s.get('expr_ref')}
        self.participant_cache = {}
        self.effects = EffectTargets(module)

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
        ctx = replace(ctx, **updates)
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

    def participants(self, ctx):
        # Axis facts contain dictionaries; the context ID is the safe identity.
        if ctx.context_id in self.participant_cache:
            return self.participant_cache[ctx.context_id]
        axes = [a for a in ctx.axes if a['kind'] == 'physical_thread']
        thread_symbols = {key(self.m.symbol_objects[a['axis_id']]) for a in axes}
        membership, activation, joint, uncertain = [], [], [], []
        activation_unknown, inactive = False, False
        for ref, polarity in ctx.effective_model_guards + ctx.local_guards:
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
                        selected = []
                        exact = True
                        analyzer = self.query.tvm.arith.Analyzer()
                        for point in product(*(range(int(lo.value), int(lo.value) + int(n.value)) for lo, n in values)):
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
        domain = dict(frame=tuple(a['axis_id'] for a in axes), membership_guards=tuple(membership),
                      activation_guards=tuple(activation), joint_guards=tuple(joint),
                      exact_membership_when_active=not uncertain, unresolved_guards=tuple(uncertain),
                      full_cta_when_active=bool(axes) and not membership,
                      activation=(Fact.known(False, ctx.context_id) if inactive else
                                  Fact.unresolved('symbolic_activation', ctx.context_id) if activation_unknown else
                                  Fact.known(True, ctx.context_id)),
                      count=count, exact_points=points, actor_ref=None, derived_from_context_revision=ctx.revision)
        result = Fact.known(domain, ctx.context_id)
        self.participant_cache[ctx.context_id] = result
        return result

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
            op.participants = self.participants(c)
            for operand in op.operands:
                operand.definition_refs = self.references(operand.expr_ref, c)
                if operand.role in ('address', 'resource'):
                    operand.address = self.query.address(operand.expr_ref, c)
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
        return ctx

    def visit(self, ref, parent):
        node = self.m.nodes[ref]
        guards = tuple(dict.fromkeys(parent.source_reachability + node.entry_attachments))
        model_guards = tuple(dict.fromkeys(parent.effective_model_guards + node.entry_attachments))
        ctx = self.context(parent, ref, source_reachability=guards,
                           effective_model_guards=model_guards, ws_scope=node.ws_scope)
        node.entry_context_ref = ctx.context_id
        scope_base = ctx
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
        self.bind_operations(node, ctx)
        if node.kind in ('branch', 'loop'):
            # Predicate and loop-header expressions execute before entering a
            # child. Their effects cannot be postponed until after the region.
            ctx = self.apply_effects(node, ctx)
        if node.kind == 'branch':
            predicate = node.expr_refs['predicate']
            outputs = []
            edges = dict(node.children)
            for edge in ('then', 'else'):
                if node.selected_edge and edge != node.selected_edge:
                    continue
                branch_guards = guards + ((predicate, edge == 'then'),)
                modeled = node.selection in ('representative_round', 'modeled_first')
                effective = model_guards if modeled else model_guards + ((predicate, edge == 'then'),)
                condition = self.query.resolve(predicate, ctx, 'structure').value
                facts = ctx.condition_facts if modeled else self.condition_facts(condition, ctx, edge == 'then')
                branch = self.context(ctx, ref, source_reachability=branch_guards,
                                      effective_model_guards=effective, condition_facts=facts)
                result = self.visit(edges[edge], branch) if edge in edges else branch
                outputs.append((effective, result))
            if node.selected_edge:
                chosen = outputs[0][1]
                # Values flow out of a selected arm; its lexical path does not.
                result = self.context(ctx, ref, memory_env=chosen.memory_env,
                                      lexical_env=chosen.lexical_env)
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
                result = self.context(ctx, ref, memory_env=memory, lexical_env=lexical)
        elif node.kind == 'loop':
            axis = dict(axis_id=node.attributes['axis_id'], kind=node.attributes['axis_kind'],
                source_kind=node.attributes['source_kind'],
                lower=self.query.resolve(node.expr_refs['lower'], ctx, 'structure'),
                extent=self.query.resolve(node.expr_refs['extent'], ctx, 'structure'), step=1)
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


def build_contexts(module):
    builder = ContextBuilder(module)
    root = builder.context(None, module.root_ref)
    builder.visit(module.root_ref, root)
    # Header/backedge links are now complete. Refresh operand facts against the
    # same immutable evaluation contexts; do not revisit or unroll structure.
    builder.query.cache.clear()
    builder.query.range_values.clear()
    builder.query.range_sources.clear()
    builder.participant_cache.clear()
    for op in module.operations.values():
        if not op.active:
            continue
        ctx = module.contexts[op.execution_context_ref]
        op.participants = builder.participants(ctx)
        for operand in op.operands:
            if operand.role in ('address', 'resource'):
                operand.address = builder.query.address(operand.expr_ref, ctx)
            else:
                operand.resolved_value = builder.query.resolve(operand.expr_ref, ctx)
    module.expression_contexts = dict(builder.expression_contexts)
    from .attribution import AttributionQuery
    attribution = AttributionQuery(builder.query)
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
