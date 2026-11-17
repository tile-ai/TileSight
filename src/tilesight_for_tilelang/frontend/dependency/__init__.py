"""S6 ordinary-path prototype; no legacy parser entry points."""
from copy import copy
from .contracts import DependencyPlan, Region
from .facts import Facts, integer
from .solve import solve_segment
from .recurrence import solve_loop


def analyze_dependencies(source):
    module = copy(source)
    module.findings, module.stages = list(source.findings), dict(source.stages)
    plan = DependencyPlan(policy=dict(main_loop_expansion=False, recurrence_piece_budget=4096,
                                     uncertain_positive_distance='one_with_assumption',
                                     ws='deferred', work_profiles='reference_only'))
    facts = Facts(module)

    def children(node):
        return [module.nodes[r] for edge, r in node.children
                if not node.selected_edge or edge == node.selected_edge]

    def temporal(node):
        return node.kind in ('loop', 'while') and node.attributes.get('axis_kind') == 'temporal_loop'

    def contains_loop(node):
        return temporal(node) or node.ws_scope or any(contains_loop(c) for c in children(node))

    def explicit(node):
        return 'tl_pipelined_num_stages' in node.attributes.get('annotations', {})

    def leaf(node):
        return temporal(node) and (explicit(node) or not any(contains_loop(c) for c in children(node)))

    def collect(node, region):
        if node.ws_scope or temporal(node):
            region.requirements.append(dict(code='nested_region_not_lowered', owner=node.node_id))
            return
        for oid in node.operation_refs:
            if module.operations[oid].active:
                event = facts.event(oid, {}, '')
                region.events[event.event_id] = event
        for child in children(node):
            collect(child, region)

    def finish(region):
        (solve_loop if region.kind == 'pipeline' else solve_segment)(facts, region)
        plan.regions[region.region_id] = region
        return dict(kind='region', region_ref=region.region_id)

    def compose(node):
        if node.ws_scope:
            from .ws import prepare, solve_protocols
            prepared = prepare(facts, node)
            plan.preparations[node.node_id] = prepared
            protocol = solve_protocols(facts, prepared)
            for requirement in (protocol['requirements'] + prepared.queue_analysis['requirements']
                    + prepared.memory_analysis['requirements'] + prepared.graph_analysis['requirements']):
                module.finding('S6', requirement['code'], requirement['owner'])
            module.finding('S6', 'ws_deferred', node.node_id)
            return dict(kind='deferred_ws', source_node_ref=node.node_id)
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
                            'explicit_pipelined' if explicit(node) else 'innermost_serial', facts.axis(node))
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
        if node.operation_refs:
            region = Region('dependency:header:' + node.node_id, 'segment', node.node_id, 'structure_header')
            for oid in node.operation_refs:
                if module.operations[oid].active:
                    event = facts.event(oid, {}, '')
                    region.events[event.event_id] = event
            items.append(finish(region))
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
        return dict(kind='serial_loop' if temporal(node) else node.kind,
                    source_node_ref=node.node_id, axis=facts.axis(node) if temporal(node) else None,
                    items=items, boundary='complete' if temporal(node) else None)

    plan.structure = compose(module.nodes[module.root_ref])
    from .protocol_composition import compose_protocols
    compose_protocols(facts, plan)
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
    module.dependency_plan = plan
    return module
