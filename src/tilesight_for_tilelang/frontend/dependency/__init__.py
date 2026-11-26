"""S6 ordinary-path prototype; no legacy parser entry points."""
from copy import copy
from .contracts import DependencyPlan, Region
from .facts import Facts, integer
from .solve import solve_segment
from .recurrence import solve_loop


def analyze_dependencies(source, *, inner_loop_mode='cap16', inner_instance_budget=4096):
    from ..coarse import enabled, regions
    if enabled(source):
        return regions(source)
    from .inner_loops import choices, exact_bindings, attach, InnerLoopPending, validate_mode
    validate_mode(inner_loop_mode)
    if inner_instance_budget <= 0:
        raise ValueError('inner_instance_budget must be positive')
    module = copy(source)
    module.findings, module.stages = list(source.findings), dict(source.stages)
    plan = DependencyPlan(policy=dict(main_loop_expansion=False, recurrence_piece_budget=4096,
                                     inner_loop_mode=inner_loop_mode, inner_instance_budget=inner_instance_budget,
                                     uncertain_positive_distance='minimum_possible_with_assumption',
                                     ws='common_region', work_profiles='reference_only'))
    facts = Facts(module)
    from .loop_model import LoopModels
    loop_models = LoopModels(facts)
    ordinary_nodes = set()
    model_views = {}

    def is_ws(node):
        return node.ws_scope and node.node_id not in ordinary_nodes

    def children(node):
        return [module.nodes[r] for edge, r in node.children
                if not node.selected_edge or edge == node.selected_edge]

    def temporal(node):
        return node.kind in ('loop', 'while') and node.attributes.get('axis_kind') == 'temporal_loop'

    def contains_loop(node):
        return temporal(node) or is_ws(node) or any(contains_loop(c) for c in children(node))

    def explicit(node):
        return 'tl_pipelined_num_stages' in node.attributes.get('annotations', {})

    def leaf(node):
        return temporal(node) and (explicit(node) or not any(contains_loop(c) for c in children(node)))

    def finite_thread_group(node):
        """A physical split with only compiler-unrolled temporal children.

        These loops form finite instructions inside one actor-aware graph, not
        independent pipelines sequenced by S7. Ordinary serial/pipelined loops
        retain their existing selection policy; WS scopes are never opened.
        """
        if (node.kind != 'branch' or node.selected_edge is not None
                or len(children(node)) < 2
                or not contains_loop(node)
                or node.attributes.get('branch_classification') != 'participant_filter'):
            return False

        def eligible(n):
            if is_ws(n):
                return False
            if temporal(n) and (explicit(n) or n.kind != 'loop'
                    or n.attributes.get('source_kind') != str(int(facts.t.ForKind.UNROLLED))):
                return False
            return all(eligible(c) for c in children(n))

        return all(eligible(c) for c in children(node))

    def emit(node, region, instances):
        for oid in node.operation_refs:
            if module.operations[oid].active:
                if len(region.events) >= inner_instance_budget and instances:
                    raise InnerLoopPending('inner_loop_instance_budget')
                suffix = '/inner:' + ':'.join(str(x['representative_index']) for x in instances) if instances else ''
                event = attach(facts.event(oid, exact_bindings(instances), suffix), instances)
                if any(x['actual_value'] is None for x in instances):
                    op = module.operations[oid]
                    from .synchronization import compressed_cta_rendezvous
                    if ((event.completion not in ('synchronous','immediate') or op.semantics['kind']=='synchronization')
                            and not compressed_cta_rendezvous(event, op)):
                        region.requirements.append(dict(code='inner_protocol_requires_exact_projection', owner=oid))
                region.events[event.event_id] = event

    def collect(node, region, instances=()):
        if is_ws(node):
            region.requirements.append(dict(code='nested_region_not_lowered', owner=node.node_id))
            return
        if temporal(node):
            finite_unroll = (region.origin == 'thread_group' and node.kind == 'loop'
                             and node.attributes.get('source_kind') == str(int(facts.t.ForKind.UNROLLED)))
            if (region.kind != 'pipeline' and not finite_unroll) or explicit(node):
                region.requirements.append(dict(code='nested_region_not_lowered', owner=node.node_id))
                return
            try:
                emit(node, region, instances)  # Header executes once per parent invocation.
                for item in choices(facts, node.node_id, facts.axis(node), instances,
                                    mode=inner_loop_mode, budget=inner_instance_budget):
                    for child in children(node):
                        collect(child, region, (*instances, item))
            except InnerLoopPending as exc:
                region.requirements.append(dict(code=str(exc), owner=node.node_id))
            return
        emit(node, region, instances)
        for child in children(node):
            collect(child, region, instances)

    def finish(region):
        (solve_loop if region.kind == 'pipeline' else solve_segment)(facts, region)
        loop_models.record(region)
        plan.regions[region.region_id] = region
        model_views[region.region_id] = module
        return dict(kind='region', region_ref=region.region_id)

    def compose(node):
        if is_ws(node):
            from .ws import prepare, solve_protocols
            prepared = prepare(facts, node)
            prepared.policy.update(inner_loop_mode=inner_loop_mode, inner_instance_budget=inner_instance_budget)
            source_task = (facts, prepared)
            from .ws.averaging import project as average_task, finish as finish_task
            ws_facts, prepared, average = average_task(facts, prepared)
            plan.preparations[node.node_id] = prepared
            if average is not None and average['status'] == 'pending':
                prepared.task_analysis['averaging'] = average
                owner = average.get('owner', node.node_id)
                module.finding('S6', average['reason'], owner)
                module.finding('S6', 'ws_deferred', node.node_id)
                prepared.projection_analysis['output_requirements'] = [dict(code=average['reason'], owner=owner)]
                return dict(kind='deferred_ws', source_node_ref=node.node_id)
            protocol = solve_protocols(ws_facts, prepared, source_task=source_task if average else None)
            for requirement in (protocol['requirements'] + prepared.queue_analysis['requirements']
                    + prepared.memory_analysis['requirements'] + prepared.graph_analysis['requirements']):
                module.finding('S6', requirement['code'], requirement['owner'])
            from .ws.output import export
            def auxiliary(loop_ref):
                # WS membership is source provenance. Only this independent
                # subtree uses ordinary loop selection; do not mutate S1-S5.
                before, prior = set(plan.regions), set(ordinary_nodes)
                def mark(n):
                    ordinary_nodes.add(n.node_id)
                    for child in children(n):
                        mark(child)
                mark(module.nodes[loop_ref])
                try:
                    tree = compose(module.nodes[loop_ref])
                finally:
                    ordinary_nodes.clear(); ordinary_nodes.update(prior)
                regions = {r: plan.regions.pop(r) for r in tuple(plan.regions) if r not in before}
                return regions, tree
            regions, placement, pending = export(prepared, module=module, compose_loop=auxiliary)
            prepared.projection_analysis['output_requirements'] = pending
            if pending:
                for row in pending:
                    module.finding('S6', row['code'], row['owner'])
                module.finding('S6', 'ws_deferred', node.node_id)
            placement = finish_task(regions, placement, prepared, average, module, model_facts=ws_facts)
            for rid in regions:
                model_views.setdefault(rid, ws_facts.m)
            plan.regions.update(regions)
            return placement
        if finite_thread_group(node):
            region = Region('dependency:thread-group:' + node.node_id, 'segment',
                            node.node_id, 'thread_group')
            emit(node, region, ())
            groups = []
            for edge, ref in node.children:
                before = set(region.events)
                collect(module.nodes[ref], region)
                groups.append(dict(edge=edge, source_node_ref=ref,
                                   event_refs=tuple(e for e in region.events if e not in before)))
            placement = finish(region)
            region.boundary['thread_groups'] = tuple(groups)
            placement.update(composition='thread_group', source_node_ref=node.node_id)
            return placement
        if leaf(node):
            header = None
            if any(module.operations[o].active for o in node.operation_refs):
                h = Region('dependency:header:' + node.node_id, 'segment', node.node_id, 'loop_header')
                for oid in node.operation_refs:
                    if module.operations[oid].active:
                        e = facts.event(oid, {}, '')
                        h.events[e.event_id] = e
                header = finish(h)
            region = Region('dependency:' + node.node_id, 'pipeline', node.node_id,
                            'explicit_pipelined' if explicit(node) else 'innermost_serial', loop_models.axis(node))
            for child in children(node):
                collect(child, region)
            if region.axis is None:
                region.requirements.append(dict(code='loop_axis_missing', owner=node.node_id))
            elif integer(region.axis['extent'].value) == 0:
                region.events.clear()
            body = finish(region)
            return dict(kind='sequence', source_node_ref=node.node_id, items=[header, body]) if header else body
        if not contains_loop(node):
            region = Region('dependency:' + node.node_id, 'segment', node.node_id, 'straight_line')
            collect(node, region)
            return finish(region)
        items = []
        header = None
        if node.operation_refs:
            region = Region('dependency:header:' + node.node_id, 'segment', node.node_id, 'structure_header')
            for oid in node.operation_refs:
                if module.operations[oid].active:
                    event = facts.event(oid, {}, '')
                    region.events[event.event_id] = event
            header = finish(region)
            if node.kind != 'branch':
                items.append(header)
        # Preserve the enclosing tree. No thread branch becomes a sequential
        # pair of loop bodies, and no child loop is expanded into its parent.
        if node.kind == 'sequence':
            pending = []
            def flush():
                if pending:
                    region = Region('dependency:segment:' + pending[0].node_id, 'segment', node.node_id, 'straight_line')
                    for child in pending:
                        collect(child, region)
                    items.append(finish(region))
                    pending.clear()
            for child in children(node):
                if contains_loop(child):
                    flush()
                    items.append(compose(child))
                else:
                    pending.append(child)
            flush()
        else:
            items.extend(compose(c) for c in children(node))
        model_axis = loop_models.axis(node) if temporal(node) else None
        model = (model_axis or {}).get('count_model', {})
        if model.get('requirement'):
            module.finding('S6', model['requirement'], node.node_id)
        logical = node.kind == 'loop' and node.attributes.get('axis_kind') == 'logical_element'
        placement = dict(kind='serial_loop' if temporal(node) else 'scope' if logical else node.kind,
                    source_node_ref=node.node_id, axis=model_axis,
                    items=items, boundary='complete' if temporal(node) else None)
        if logical:
            placement.update(composition='logical_element_scope',
                             logical_axis_ref=node.attributes['axis_id'],
                             source_context_ref=node.entry_context_ref)
        if node.kind == 'branch':
            # items are actual surviving branch bodies, never header operations.
            # Keep the header in an enclosing sequence for all placement walkers.
            placement['branch_edges'] = tuple(edge for edge, _ in node.children
                if node.selected_edge is None or edge == node.selected_edge)
            if header:
                return dict(kind='sequence', source_node_ref=node.node_id,
                            items=[header, placement], composition='header_then_branch')
        return placement

    plan.structure = compose(module.nodes[module.root_ref])
    plan.policy['loop_count_models'] = {
        ref: axis['count_model'] for ref, axis in loop_models.cache.items()
        if axis is not None and 'count_model' in axis}
    from .protocol_composition import compose_protocols
    compose_protocols(facts, plan)
    from .ws.composition import compose_external_completions
    compose_external_completions(plan)
    from .assembly_boundary import close_async_boundaries
    close_async_boundaries(plan)
    for region in plan.regions.values():
        region.status = 'completed_with_requirements' if region.requirements else 'completed'
        for row in region.requirements:
            module.finding('S6', row['code'], row['owner'])
    plan.coverage = dict(regions=len(plan.regions), events=sum(len(r.events) for r in plan.regions.values()),
                         constraints=sum(len(r.constraints) for r in plan.regions.values()),
                         protocol_constraints=len(plan.async_protocol['links']),
                         requirements=sum(len(r.requirements) for r in plan.regions.values()))
    plan.coverage['deferred_ws'] = sum(f['stage'] == 'S6' and f['code'] == 'ws_deferred' for f in module.findings)
    plan.coverage['prepared_ws_events'] = sum(len(p.events) for p in plan.preparations.values())
    from .model import seal
    seal(module, plan, model_views)
    module.dependency_plan = plan
    return module
