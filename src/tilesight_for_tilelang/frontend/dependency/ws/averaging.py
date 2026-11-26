"""One WS task model, with source workload kept outside protocol projection.

This adapter creates a private fact view, not source loop instances. Task
coordinates select the task-local protocol frame; inner handoff axes use fixed
mean counts. The original S1-S5 module and its workload profiles stay frozen.

For task domain K, S5 supplies immutable source formulas. S6 projects them
into its selected model and maps an inner interval [a(k), b(k)) to
[ceil(E[a]), ceil(E[b])). Allocations distribute the model's work over
its occurrences; a common serial Loop repeats the average task |K| times.
Fractional allocation preserves model work, not discarded source work or
the exact source scheduling latency.
Protocol contributions, slot identities and phases are never averaged.
This task projection is separate from cap16 for ordinary inner loops.
"""
from copy import copy
from dataclasses import replace
from fractions import Fraction
from math import ceil, prod

from ...contracts import Fact
from ...query import Query
from ...work.integrate import Integrator, number
from ..facts import Facts, integer


def model(facts, prepared):
    """Recognize repeated tasks containing a real submission/wait cycle.

    A slot-selector loop containing only alternative submissions is not a
    task pipeline, even when its enclosing loop repeats many times.
    """
    records = {p['event_ref']: p for p in prepared.protocol_inputs}
    def handoff_candidate(ref):
        actions = {records[e]['action'] for e in prepared.loops[ref]['protocol_event_refs']}
        return bool(actions & {'wait', 'rendezvous'} and
                    actions & {'submit', 'arrive', 'rendezvous', 'arrive_expect_tx'})

    tasks = []
    for task in prepared.task_analysis.get('tasks', ()):
        if task['classification'] != 'repeated_task_candidate':
            continue
        carriers = []
        for ref in task['inner_protocol_loop_refs']:
            # Only the innermost handoff loop is the pipeline. An outer
            # task/subtask chain belongs to the averaging domain, not to a
            # second nested pipeline or a set of cap16 scheduling replicas.
            # A lowering loop that only issues matrix instructions is part of
            # this handoff, not a deeper pipeline: its commit/wait live here.
            # Presence of protocol events alone must not disable averaging.
            if any(x['parent_loop_ref'] == ref and handoff_candidate(child)
                   for child, x in prepared.loops.items()):
                continue
            if handoff_candidate(ref):
                from .domains import occurrences
                from .normalize import Pending
                from .series import intersection
                checked, repeated = False, False
                for eid in prepared.loops[ref]['protocol_event_refs']:
                    try:
                        rows = occurrences(facts, prepared, prepared.events[eid])
                    except Pending:
                        continue
                    checked |= bool(rows)
                    if any(intersection(a, b) for i, a in enumerate(rows) for b in rows[i+1:]):
                        repeated = True
                        break
                if checked and not repeated:
                    continue
                carriers.append(ref)
        if carriers:
            chain, parent_ref = [task], prepared.loops[task['task_loop_ref']]['parent_loop_ref']
            inventory = {t['task_loop_ref']: t for t in prepared.task_analysis['tasks']}
            while parent_ref in inventory:
                ancestor = inventory[parent_ref]
                if ancestor['count'] is None or ancestor['count'] < 1:
                    return dict(status='pending', reason='persistent_task_domain_unresolved', owner=parent_ref)
                chain.insert(0, ancestor)
                parent_ref = prepared.loops[parent_ref]['parent_loop_ref']
            tasks.append((chain, carriers))
    if not tasks:
        return None
    populations = {prod(t['count'] for t in chain) for chain, _ in tasks}
    if len(populations) != 1:
        return dict(status='pending', reason='persistent_task_population_alignment_unresolved')
    bindings = {task['task_axis']['axis_id']:task['lower'] for chain,_ in tasks for task in chain}
    from .model_work import decisions_for, TaskQuery
    decisions = decisions_for(facts,prepared,bindings)
    work_query = TaskQuery(facts.m,decisions,prepared)
    axes, means = {}, []
    task_refs = []
    for chain, carriers in tasks:
        domains = []
        for task in chain:
            parent = task['task_axis']
            bindings[parent['axis_id']] = task['lower']
            axes[task['task_loop_ref']] = dict(parent, extent=Fact.known(1))
            task_refs.append(task['task_loop_ref'])
            domains.append(dict(axis_id=parent['axis_id'], kind='temporal_loop',
                          lower=parent['lower'].value, extent=parent['extent'].value, step=1))
        for ref in carriers:
            axis = prepared.loops[ref]['axis']
            if axis is None or axis['extent'].state != 'known' or axis['lower'].state != 'known':
                return dict(status='pending', reason='persistent_inner_count_formula_unresolved', owner=ref)
            node = facts.m.nodes[ref]
            work_extent = work_query.domain_value(node.expr_refs.get('extent'),node.entry_context_ref,axis['extent'].value)
            work_lower = work_query.domain_value(node.expr_refs.get('lower'),node.entry_context_ref,axis['lower'].value)
            if work_extent is None or work_lower is None:
                return dict(status='pending', reason='persistent_model_domain_unresolved', owner=ref)
            total = Integrator(facts.m.symbol_objects).run(work_extent, domains)
            n = number(total.value) if total.state == 'known' else None
            if type(n) is not int or n <= 0:
                return dict(status='pending', reason='persistent_inner_count_mean_unresolved', owner=ref)
            mean = Fraction(n, prod(t['count'] for t in chain))
            # The backend needs integer interval boundaries. Cost allocation
            # uses projected model totals and fractional work per modeled round.
            lower_total = Integrator(facts.m.symbol_objects).run(work_lower, domains)
            start_sum = number(lower_total.value) if lower_total.state == 'known' else None
            if type(start_sum) is not int:
                return dict(status='pending', reason='persistent_inner_lower_mean_unresolved', owner=ref)
            population = prod(t['count'] for t in chain)
            # Project interval boundaries together. Adjacent source intervals
            # [a,b), [b,c) must share the same modeled cut at ceil(E[b]);
            # independently rounding their lengths can introduce a gap.
            lower = ceil(Fraction(start_sum, population))
            upper = ceil(Fraction(start_sum + n, population))
            count = upper - lower
            if count <= 0:
                return dict(status='pending', reason='persistent_positive_interval_collapsed', owner=ref)
            axes[ref] = dict(axis, lower=replace(Fact.known(lower), certainty='modeled'),
                             extent=replace(Fact.known(count), certainty='modeled'))
            means.append(dict(loop_ref=ref, source_lower=axis['lower'], source_extent=axis['extent'],
                              work_lower=work_lower, work_extent=work_extent,
                              modeled_lower=lower, modeled_upper=upper, total_round_count=n,
                              numerator=mean.numerator, denominator=mean.denominator,
                              modeled_round_count=count))
    return dict(status='ready', policy='single_average_ws_task', task_count=next(iter(populations)),
                model_decisions=decisions,
                task_bindings=bindings, axes=axes, means=tuple(means),
                task_loop_refs=tuple(dict.fromkeys(task_refs)),
                main_loop_expansion=False, cap16=False,
                fractional_counts='ceiling_mean_boundaries_with_exact_total_work_allocation')


def project(facts, prepared, *, repeat_tasks=False):
    spec = model(facts, prepared)
    if spec is None or spec['status'] != 'ready':
        return facts, prepared, spec
    if repeat_tasks:
        # Protocol evidence only: repeat the same fixed task geometry over
        # the source population, without creating scheduling events or work.
        # This proves continuation across an odd-sized modeled slot cycle.
        for ref in spec['task_loop_refs']:
            spec['axes'][ref] = dict(prepared.loops[ref]['axis'])
        spec['protocol_task_domain'] = 'repeated_average_task'
    source = facts.m
    view = copy(source)
    by_axis = {a['axis_id']: a for a in spec['axes'].values()}
    view.contexts = {ref: replace(ctx, axes=tuple(by_axis.get(a['axis_id'], a) for a in ctx.axes),
                                coordinate_bindings=dict(ctx.coordinate_bindings,
                                    **({} if repeat_tasks else spec['task_bindings'])))
                     for ref, ctx in source.contexts.items()}
    extent_refs = {source.nodes[ref].expr_refs[field]: replace(axis[field], value=facts.t.const(
                       integer(axis[field].value), source.expressions[source.nodes[ref].expr_refs[field]].dtype))
                   for ref, axis in spec['axes'].items() for field in ('lower', 'extent')}
    from .average_bounds import BoundAliases
    aliases = BoundAliases(facts, prepared, spec)
    source_values = Query(view)
    from .normalize import variables
    task_symbols = {source.symbol_objects[s] for s in spec['task_bindings']}
    task_guards = set()
    for event in prepared.events.values():
        for ref, _ in event.participants.value.get('activation_guards', ()):
            origin = source.contexts[source.expression_contexts.get(ref, event.context_ref)]
            value = facts.q.resolve(ref, origin, 'structure')
            if value.state == 'known' and variables(facts, value.value) <= task_symbols:
                task_guards.add(ref)
    # A task-dependent terminal guard must use the same modeled bound as its
    # loop. Updating only the axis would leave e.g. k == N(task)-1 testing the
    # first source task's bound, silently moving the drain into the interior.
    # Project only arithmetic bound terms inside activation guards, never
    # addresses, arbitrary values, or protocol contribution counts.
    guard_bounds = {}
    for event in prepared.events.values():
        pending = [r for r, _ in event.participants.value.get('activation_guards', ())]
        seen = set()
        while pending:
            ref = pending.pop()
            if ref in seen:
                continue
            seen.add(ref)
            expression = source.expressions[ref]
            if expression.opcode in ('Add', 'Sub', 'Mul', 'Div', 'FloorDiv', 'FloorMod', 'Mod'):
                origin = source.contexts[source.expression_contexts.get(ref, event.context_ref)]
                value = facts.q.resolve(ref, origin, 'structure')
                if value.state == 'known' and hasattr(value.value, 'dtype'):
                    context_axes = {a['axis_id'] for a in origin.axes}
                    for mean in spec['means']:
                        axis = prepared.loops[mean['loop_ref']]['axis']
                        if axis['axis_id'] not in context_axes:
                            continue
                        extent = mean['source_extent'].value
                        # Constant extents need no projection. Replacing a
                        # literal such as 1 would also corrupt first-round tests.
                        if number(extent) is not None:
                            continue
                        delta = number(facts.q.tvm.arith.Analyzer().simplify(value.value - extent))
                        if delta in (0, -1):
                            guard_bounds[ref] = Fact.known(facts.t.const(mean['modeled_round_count'] + delta,
                                                                      expression.dtype))
                            break
            if ref not in guard_bounds:
                pending.extend(r for _, r in expression.children)

    class FrameQuery(Query):
        def resolve(self, ref, ctx, purpose='value_dependency'):
            if purpose == 'structure' and ref in extent_refs:
                return replace(extent_refs[ref], context_ref=ctx.context_id)
            # Activation-only substitutions must not leak through the value
            # query cache. Other references to the same source formula (e.g.
            # a counter increment) still receive their coordinate projection.
            alias = None if purpose != 'structure' and ref in guard_bounds else aliases.lookup(ref, ctx)
            if alias is not None:
                return alias
            return super().resolve(ref, ctx, purpose)

    class ModelQuery(FrameQuery):
        def __init__(self, module):
            super().__init__(module)
            # Query caches are normally purpose-independent. This adapter has
            # deliberately different structural bounds, so value/address
            # queries need a separate unprojected cache and recursive resolver.
            # Value recurrences still consume modeled loop geometry through
            # their structural queries. Only activation-bound substitutions
            # are excluded from this cache, not the loop frame itself.
            self.values = FrameQuery(module)

        def resolve(self, ref, ctx, purpose='value_dependency'):
            if purpose != 'structure':
                return self.values.resolve(ref, ctx, purpose)
            if ref in task_guards:
                # A task-validity/variant predicate keeps its source meaning.
                # For example task+1 < tasks must not inherit an averaged
                # inner bound just because N(task) happens to be task+1.
                return source_values.resolve(ref, ctx, purpose)
            if ref in extent_refs:
                return replace(extent_refs[ref], context_ref=ctx.context_id)
            if ref in guard_bounds:
                return replace(guard_bounds[ref], context_ref=ctx.context_id, certainty='modeled')
            return super().resolve(ref, ctx, purpose)

    projected = Facts(view)
    projected.q = ModelQuery(view)
    # Materialize only the operand/participant projection, using the same
    # context-query utilities. Do not traverse IR or rerun branch selection.
    from ...context import ContextBuilder
    participants = ContextBuilder(view)
    participants.query = projected.q
    participants.expression_contexts = view.expression_contexts
    view.operations = dict(source.operations)
    protocols = {p['event_ref']: p for p in prepared.protocol_inputs}
    for event in prepared.events.values():
        old = source.operations[event.operation_ref]
        op = copy(old)
        op.operands = [replace(p) for p in old.operands]
        ctx = view.contexts[op.execution_context_ref]
        op.participants = participants.participants(ctx)
        for operand in op.operands:
            if operand.role in ('address', 'resource'):
                from ...queries.descriptors import operand_address
                operand.address = operand_address(projected.q, op, operand, ctx)
            else:
                protocol = protocols.get(event.event_id, {})
                # Quantities are not coordinate aliases. Keep contribution
                # thresholds, transaction bytes and issue parameters in the
                # source task frame; only mbarrier wait phase is a coordinate.
                coordinate = protocol.get('mechanism') == 'mbarrier' and protocol.get('action') == 'wait'
                query = source_values if protocol and not coordinate else projected.q
                operand.resolved_value = query.resolve(operand.expr_ref, ctx)
        view.operations[event.operation_ref] = op
    if not repeat_tasks:
        from .model_work import project_profiles
        project_profiles(facts, prepared, spec, view)
    from .prepare import prepare
    result = prepare(projected, view.nodes[prepared.source_node_ref])
    result.task_analysis['averaging'] = spec
    result.task_analysis['source_task_inventory'] = prepared.task_analysis['tasks']
    spec['projected_guard_bounds'] = tuple(guard_bounds)
    spec['source_task_guards'] = tuple(sorted(task_guards))
    spec['projected_boundary_aliases'] = aliases.evidence
    spec['preserved_task_invariants'] = aliases.invariants
    spec['participant_projection'] = {eid: dict(operation_ref=e.operation_ref, context_ref=e.context_ref,
        source_frame=tuple(e.participants.value.get('frame', ()))) for eid, e in prepared.events.items()}
    result.policy.update(prepared.policy, persistent='single_average_ws_task')
    return projected, result, spec


def finish(regions, placement, prepared, spec, module=None, *, model_facts=None):
    """Record model differences and normalization for common serial repetition."""
    if not regions or spec is None or spec.get('status') != 'ready':
        return placement
    if module is not None:
        owners = {e.operation_ref for r in regions.values() for e in r.events.values()}
        differences = []
        from .domains import occurrences
        from .normalize import Pending
        for original in prepared.events.values():
            oid = original.operation_ref
            if oid in owners:
                continue
            guards = tuple(module.contexts[module.operations[oid].execution_context_ref].effective_model_guards)
            selected = tuple(d['decision_ref'] for d in spec.get('model_decisions', ())
                if d['role']=='representative_task_path' and
                (d['source_guard_ref'],not d['selected_polarity']) in guards)
            disposition, evidence = 'unexplained_model_omission', None
            if selected:
                disposition, evidence = 'representative_path_discarded', selected
            elif model_facts is not None:
                try:
                    rows = occurrences(model_facts,prepared,original)
                    if not rows:
                        disposition, evidence = 'averaged_activation_discarded', 'empty_model_occurrence_domain'
                except Pending as exc:
                    evidence = str(exc)
            differences.append(dict(operation_ref=oid,disposition=disposition,evidence=evidence,
                source_profile_refs=tuple(module.operations[oid].work.get('profile_refs', ())),
                model_task_bindings=dict(spec['task_bindings']),source_guards=guards,
                model_intervals=tuple((r['loop_ref'],r['modeled_lower'],r['modeled_upper']) for r in spec['means'])))
        spec['source_differences'] = tuple(differences)
    # Normalize each model operation's work over its retained occurrences.
    # Workload is never read to close a barrier or select a dependency edge.
    totals = {}
    for region in regions.values():
        for event in region.events.values():
            key = (event.operation_ref, str(event.participants.value.get('exact_points')))
            count = sum(d['coordinates']['count'] if d['coordinates'] is not None else 1
                        for d in event.work_allocation.get('source_domains', ()))
            totals[key] = totals.get(key, 0) + count
    for region in regions.values():
        region.assumptions.append('persistent_single_average_task')
        region.boundary['persistent_average'] = spec
        evidence = prepared.task_analysis.get('protocol_boundary_projection', {})
        channels = evidence.get('channels', ())
        if channels:
            region.boundary['task_protocol_projection'] = dict(
                preparation_ref=prepared.source_node_ref,
                evidence_field='task_analysis.protocol_boundary_projection',
                channel_keys=tuple((c['storage_ref'],c['slot']) for c in channels),
                proof_domain=evidence['proof_domain'],
                policy=evidence['policy'])
            if any(p['resolution']=='finite_boundary_rebase'
                   for c in channels for p in c['projection']):
                region.assumptions.append('persistent_finite_task_boundary_serialized')
        for event in region.events.values():
            key = (event.operation_ref, str(event.participants.value.get('exact_points')))
            old = event.work_allocation
            domains = old.get('source_domains', ())
            if not domains or not totals[key]:
                continue
            share = sum(d['coordinates']['count'] if d['coordinates'] is not None else 1 for d in domains)
            event.work_allocation = dict(old, source_domains=(dict(domain_ref='average:' + event.event_id,
                axis_id=None, coordinates=None,
                allocation=dict(restrictions={}, aggregate_axis_ids=(), aggregate_share=(share, totals[key]))),))
    axis = dict(axis_id='ws-task-average:' + prepared.source_node_ref, kind='temporal_loop',
                lower=Fact.known(0), extent=Fact.known(spec['task_count']), step=1)
    return dict(kind='serial_loop', source_node_ref=prepared.source_node_ref, axis=axis,
                items=[placement], boundary='complete', composition='single_average_ws_task')
