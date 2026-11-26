"""Timeout-only first-arm, first-iteration work model and serial Region adapter.

No definition graph query, participant inference or protocol solver runs here.
Source facts remain provenance; chosen-path values come from lexical syntax.
"""
from copy import copy
from dataclasses import replace
from itertools import product
from .contracts import ExecutionContext, Fact
from .extraction import key

POLICY = 's4_timeout_coarse_serial/v1'


def enabled(module):
    return module.scenarios.get('scenario:0', {}).get('analysis_mode') == POLICY


class Model:
    def __init__(self, source):
        from tilelang import tvm
        from .scenarios import fork
        self.tvm, self.t = tvm, tvm.tirx
        self.m = fork(source)
        self.m.model_revision = source.model_revision + 1
        self.m.contexts = {}
        self.m.expression_contexts = {}
        self.axes, self.launch = {}, {}
        # Static input lookup is limited to buffers with no writes in source.
        written = set()
        for op in source.operations.values():
            for position, mode in op.semantics.get('effects', ()):
                if mode not in ('write', 'read_write'):
                    continue
                label = 'address' if position in ('self', 'address') else 'arg:' + str(position)
                p = next((p for p in op.operands if p.operand_id.endswith('/' + label)), None)
                storage = p.address.value.get('storage_ref') if p and isinstance(p.address.value, dict) else None
                if storage is None:
                    written.update(self.m.storages)
                else:
                    written.add(storage)
        self.input_buffers = {key(b): self.m.storages[s] for s, b in self.m.buffer_objects.items()
                              if self.m.storages[s].get('input') and s not in written}
        self.input_values = {key(self.m.symbol_objects[s]): self.t.const(v, self.m.symbols[s]['dtype'])
                             for s in self.m.symbols if self.m.symbols[s].get('input')
                             for v in [self.m.bindings.get(self.m.symbols[s]['name'])]
                             if isinstance(v, (int, float))}
        for op in self.m.operations.values():
            op.active = False

    def value(self, raw, env):
        """Pure lexical substitution. No memory-state or recurrence evaluation."""
        t = self.t
        if not hasattr(raw, 'dtype'):
            return raw
        def pre(x):
            if type(x).__name__ in ('Var', 'SizeVar'):
                return env.get(key(x), self.input_values.get(key(x)))
            if type(x).__name__ == 'Select':
                return self.value(x.true_value, env)
            if type(x).__name__ == 'Call' and str(x.op) in ('tirx.if_then_else', 'tir.if_then_else'):
                return self.value(x.args[1], env)
            if type(x).__name__ == 'BufferLoad' and key(x.buffer) in self.input_buffers:
                storage = self.input_buffers[key(x.buffer)]
                supplied = self.m.bindings.get(storage['name'])
                dims = [self.value(d, env) for d in x.buffer.shape]
                indices = [self.value(i, env) for i in x.indices]
                if supplied is not None and not x.buffer.strides and all(type(v).__name__ == 'IntImm' for v in dims + indices):
                    if all(0 <= int(i) < int(d) for i, d in zip(indices, dims)):
                        offset = 0
                        for i, d in zip(indices, dims):
                            offset = offset * int(d) + int(i)
                        if isinstance(supplied, dict) and set(supplied) == {'fill'}:
                            return t.const(supplied['fill'], x.dtype)
                        if isinstance(supplied, (list, tuple)) and offset < len(supplied):
                            return t.const(supplied[offset], x.dtype)
            return None
        return self.tvm.arith.Analyzer().simplify(t.stmt_functor.ir_transform(t.Evaluate(raw), pre, None).value)

    def fact(self, ref, env):
        return Fact.known(self.value(self.m.expressions[ref].raw, env))

    def context(self, node, axes, env, guards):
        cid = 'coarse:' + node.node_id
        ctx = ExecutionContext(cid, None, node.node_id, {}, {}, tuple(axes), guards, (),
            revision=self.m.model_revision, definition_view='model', definition_view_revision=self.m.model_revision,
            coordinate_bindings=dict(self.m.coordinate_bindings), assumption_origins=(POLICY,))
        self.m.contexts[cid] = ctx
        node.entry_context_ref = node.exit_context_ref = cid
        node.attributes['coarse_first_bindings'] = dict(env)
        return ctx

    def resolve(self, ref, ctx, purpose):
        return self.fact(ref, self.m.nodes[ctx.scope_ref].attributes['coarse_first_bindings'])

    def address(self, ref, ctx):
        # Reuse the syntax-only address grammar with this lexical resolver.
        # This is not a Query instance: no source memory/merge facts are queried.
        from .query import Query
        return Query.address(self, ref, ctx)

    def operations(self, node, ctx, env, predicate=False):
        required = set()
        if predicate:
            def retain(ref):
                if ref in required or ref not in self.m.expressions:
                    return
                required.add(ref)
                for _, child in self.m.expressions[ref].children:
                    retain(child)
            for oid in node.operation_refs:
                op = self.m.operations[oid]
                if (any(mode in ('write', 'read_write') for _, mode in op.semantics.get('effects', ()))
                        or op.semantics.get('protocol')):
                    retain(self.m.source_operations[op.source_id].get('expr_ref'))
        physical = [a for a in ctx.axes if a['kind'] == 'physical_thread']
        ranges = []
        for a in physical:
            lo, n = numeric(a['lower']), numeric(a['extent'])
            if lo is None or n is None:
                ranges = None; break
            ranges.append(range(lo, lo + n))
        points = tuple(product(*ranges)) if ranges is not None else None
        members = dict(frame=[a['axis_id'] for a in physical], exact_points=points,
            count=Fact.known(len(points)) if points is not None else Fact.unresolved('coarse_launch_threads_unresolved'),
            membership_guards=(), joint_guards=(), exact_membership_when_active=points is not None,
            full_cta_when_active=True, derived_from_context_revision=self.m.model_revision)
        for oid in node.operation_refs:
            op = self.m.operations[oid]
            effects = op.semantics.get('effects', ())
            side_effect = any(mode in ('write', 'read_write') for _, mode in effects) or op.semantics.get('protocol')
            if predicate and not side_effect and self.m.source_operations[op.source_id].get('expr_ref') not in required:
                continue
            op.active, op.execution_context_ref = True, ctx.context_id
            op.participants = Fact('known', members, 'modeled', ctx.context_id, POLICY)
            op.local_guard_refs = ()
            op.semantics = dict(op.semantics, effect_guard_ref=None)
            for p in op.operands:
                p.resolved_value = self.fact(p.expr_ref, env)
                p.address = self.address(p.expr_ref, ctx)
                p.definition_refs, p.local_guard_refs = (), ()
                self.m.expression_contexts[p.expr_ref] = ctx.context_id

    def walk(self, ref, axes=(), env=None, guards=()):
        env = dict(env or {})
        node = self.m.nodes[ref]
        node.selected_edge = None
        ctx = self.context(node, axes, env, guards)
        self.operations(node, ctx, env, predicate=node.kind == 'branch')
        children = list(node.children)
        if node.kind == 'branch':
            node.selected_edge, node.selection = 'then', 'coarse_first'
            condition = node.expr_refs['predicate']
            self.m.selections[ref] = dict(condition_ref=condition, edge='then', certainty='modeled', policy=POLICY)
            for edge, child in children:
                if edge == 'then':
                    return self.walk(child, axes, env, guards + ((condition, True),))
            return env
        if node.kind in ('loop', 'while'):
            sid = node.attributes['axis_id']
            if node.kind == 'while':
                count = 0 if numeric(self.fact(node.expr_refs['condition'], env)) == 0 else 2
                rule = 'while_initial_false' if count == 0 else 'while_two_rounds'
                lower, extent = Fact.known(self.t.const(0, 'int64')), Fact('known', self.t.const(count, 'int64'),
                    'exact' if count == 0 else 'modeled', reason=rule)
                node.attributes['extent_model'] = dict(policy=rule, count=count,
                    is_upper_bound=False, source_condition_ref=node.expr_refs['condition'])
            else:
                lower, extent = (self.fact(node.expr_refs[n], env) for n in ('lower', 'extent'))
            axis = dict(axis_id=sid, kind=node.attributes['axis_kind'], source_kind=node.attributes['source_kind'],
                        lower=lower, extent=extent, step=1)
            if node.attributes.get('thread_tag'):
                axis['tag'] = node.attributes['thread_tag']
            if node.kind == 'while':
                axis['extent_model'] = node.attributes['extent_model']
            self.axes[ref] = axis
            if numeric(extent) == 0:
                return env
            bodyenv = dict(env)
            if axis['kind'] != 'physical_thread':
                bodyenv[key(self.m.symbol_objects[sid])] = lower.value
            if axis['kind'] == 'CTA':
                self.launch[sid] = axis
                self.m.coordinate_bindings[sid] = 0
                bodyenv[key(self.m.symbol_objects[sid])] = self.t.const(0, str(self.m.symbol_objects[sid].dtype))
            for _, child in children:
                bodyenv = self.walk(child, axes + (axis,), bodyenv,
                    guards + ((node.expr_refs['condition'], True),) if node.kind == 'while' else guards)
            return env  # Never publish a first-iteration state as a loop exit.
        if node.kind == 'scope' and node.attributes.get('attr_key') in ('thread_extent', 'virtual_thread'):
            sid, tag = node.attributes['axis_id'], node.attributes.get('thread_tag', '')
            axis = dict(axis_id=sid, kind='physical_thread' if tag.startswith('threadIdx') else 'CTA', tag=tag,
                        lower=Fact.known(self.t.const(0, 'int32')), extent=self.fact(node.expr_refs['value'], env), step=1)
            axes += (axis,)
            if axis['kind'] == 'CTA':
                self.launch[sid] = axis
                env[key(self.m.symbol_objects[sid])] = self.t.const(0, str(self.m.symbol_objects[sid].dtype))
                self.m.coordinate_bindings[sid] = 0
        if node.kind == 'binding':
            sid = node.attributes['symbol_ref']
            env[key(self.m.symbol_objects[sid])] = self.value(self.m.expressions[node.expr_refs['value']].raw, env)
        output = env
        for _, child in children:
            output = self.walk(child, axes, output, guards)
        return env if node.kind in ('scope', 'allocation', 'block', 'block_realize') or node.kind == 'binding' and children else output


def numeric(fact):
    return int(fact.value) if fact.state == 'known' and type(fact.value).__name__ in ('IntImm', 'int') else None


def build_model(source, *, timeout, elapsed):
    builder = Model(source)
    builder.walk(source.root_ref)
    m = builder.m
    m.scenarios['scenario:0'] = dict(analysis_mode=POLICY, trigger='S4_timeout',
        s4_timeout_seconds=timeout, s4_elapsed_seconds=elapsed,
        approximations=(POLICY, 'all_branches_then', 'full_cta_threads', 'first_iteration_work', 'serial_completion'),
        launch_domains=list(builder.launch.values()), coarse_axes=builder.axes)
    m.stages['S4'] = dict(status='coarse', seconds=elapsed, policy=POLICY)
    return m


def bind_work(source, *, budget):
    from .work.profiles import ProfileBuilder
    from .work.rules import quantities
    m = copy(source)
    m.operations = {r: replace(o, work=dict(o.work)) for r, o in source.operations.items()}
    m.findings, m.stages, m.work_profiles = list(source.findings), dict(source.stages), {}
    builder = ProfileBuilder(m, budget)
    for op in m.operations.values():
        if not op.active:
            op.work = dict(disposition='inactive', profile_refs=[]); continue
        disposition, local, issues, rule = quantities(op, m)
        op.work = dict(disposition=disposition, base_quantities=local, profile_refs=[], rule_ref=rule,
                       unresolved_fields=issues, policy_dispositions=[])
        if disposition == 'dependency_only':
            op.work['policy_dispositions'] = [dict(policy_ref=rule, scope_ref=op.owner_node_ref,
                raw_model=0, scheduled=0, omitted=0, reason='semantic_not_performance_work')]
        for index, q in enumerate(local):
            profile = builder.prepare(op, q, index)
            builder.finish(profile)
            m.work_profiles[profile['profile_id']] = profile
            op.work['profile_refs'].append(profile['profile_id'])
            if profile['total'].state != 'known':
                m.finding('S5', 'work_total_unresolved', profile['profile_id'], profile['total'].reason)
        for reason in issues:
            m.finding('S5', 'operation_work_unresolved', op.instance_id, reason)
    return m


def regions(source):
    from .dependency.contracts import DependencyPlan, Region, Event, Constraint
    m = copy(source)
    m.stages, m.findings = dict(source.stages), list(source.findings)
    plan = DependencyPlan(policy=dict(analysis_mode=POLICY, dependency_solver='serial_completion',
        loop_count_models={r: dict(a['extent_model']) for r, a in source.scenarios['scenario:0']['coarse_axes'].items()
                           if a.get('extent_model')}))
    axes = m.scenarios['scenario:0']['coarse_axes']
    def walk(ref):
        node = m.nodes[ref]
        axis = axes.get(ref)
        if axis and numeric(axis['extent']) == 0:
            return dict(kind='sequence', items=[])
        items = []
        events = {}
        for oid in node.operation_refs:
            op = m.operations[oid]
            if not op.active:
                continue
            eid = 'coarse:' + oid
            events[eid] = Event(eid, oid, op.source_id, op.execution_context_ref, op.participants,
                (), {}, tuple(op.work.get('profile_refs', ())), completion='synchronous',
                completion_contract=dict(policy=POLICY))
        if events:
            rid = 'coarse-region:' + ref
            ids = list(events)
            edges = tuple(Constraint(a, 'done', b, 'start', 0, (POLICY,)) for a, b in zip(ids, ids[1:]))
            plan.regions[rid] = Region(rid, 'segment', ref, POLICY, events=events, constraints=edges,
                assumptions=[POLICY], status='solved', execution_mode='sequence')
            items.append(dict(kind='region', region_ref=rid))
        body = [walk(child) for edge, child in node.children if not node.selected_edge or edge == node.selected_edge]
        if axis and axis['kind'] == 'temporal_loop':
            items.append(dict(kind='serial_loop', source_node_ref=ref, axis=axis, items=body))
        else:
            items.extend(body)
        return dict(kind='sequence', items=items)
    plan.structure = walk(m.root_ref)
    plan.coverage = dict(regions=len(plan.regions), events=sum(len(r.events) for r in plan.regions.values()),
                         analysis_mode=POLICY)
    from .dependency.model import seal
    seal(m, plan)
    m.dependency_plan = plan
    return m
