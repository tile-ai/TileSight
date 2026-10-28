"""Bottom-up P3 composition of segments and opaque completed P2 products."""
from dataclasses import replace

from .contracts import Boundary, CompositionResult, RegionSummary, Relation
from .facts import collect_facts
from .segment_analysis import SegmentAnalyzer
from .segment_state import SegmentState, unique
from .boundaries import analyzed_loop_boundary, repeated_boundary, domain_of, inherited_requirements, complete_loop_body


def compose_regions(layout, *, facts=None):
    facts = collect_facts(layout) if facts is None else facts
    analyzer = SegmentAnalyzer(facts)
    segments = tuple(analyzer.analyze(s) for s in layout.segments)
    by_segment = {s.segment_id: s for s in segments}
    plans = {p.scope_id: p for p in layout.pipeline_analysis.plans}

    def visit(node):
        if node.kind == 'segment':
            result = by_segment[node.segment_id]
            return RegionSummary(node.region_id, 'segment', result.boundary,
                relations=result.relations, diagnostics=result.diagnostics, assumptions=result.assumptions)
        if node.kind in ('empty', 'inactive'):
            return RegionSummary(node.region_id, node.kind, Boundary())
        if node.kind == 'deferred':
            return RegionSummary(node.region_id, 'deferred', Boundary(unknown_effects=(node.region_id,)))
        state = SegmentState(facts.equal_symbols)
        local_roots = analyzer.statement(node.local_instance_ids, state)
        if node.kind == 'analyzed_loop':
            boundary, gaps, domain, completion = analyzed_loop_boundary(plans[node.scope_id], node.region_id)
            state.consume(boundary)
            if plans[node.scope_id].cross_round is None or plans[node.scope_id].cross_round.trip_count != 0:
                analyzer.control(local_roots, (node.region_id,), state, 'loop_header_value')
            return RegionSummary(node.region_id, node.kind, state.boundary(),
                relations=tuple(unique(state.relations)), diagnostics=tuple(unique((*state.diagnostics, *gaps))),
                assumptions=tuple(unique(state.assumptions)), loop_domain=domain,
                inherited=inherited_requirements(plans[node.scope_id]), loop_completion=completion)

        header = state if node.kind == 'outer_loop' else None
        if header is not None:
            state = SegmentState(facts.equal_symbols)
        children = tuple((role, visit(child)) for role, child in node.children)
        projections = []
        grouped = node.source_node.kind in ('participant_group', 'guarded_group')
        if grouped:
            branches = [state.clone() for _ in children]
            for (_, child), branch in zip(children, branches):
                branch.consume(child.boundary)
            state.join(branches, reason=node.source_node.kind, base=state.clone())
            if node.source_node.kind == 'participant_group':
                state.unordered_boundaries([child.boundary for _, child in children],
                                          'participant_branch_effect_direction_unresolved')
            analyzer.control(local_roots, tuple(child.region_id for _, child in children if child.kind != 'empty'), state)
        else:
            previous = None
            for _, child in children:
                state.consume(child.boundary)
                if previous is not None:
                    projections.append(Relation(previous.region_id, child.region_id, 'serial_composition',
                        reason='backend sequence projection, not an observed wait', basis='backend_serial_projection'))
                previous = child
            condition_sources = ()
            for (role, child), (_, original) in zip(children, node.children):
                if role == 'condition':
                    condition_sources = analyzer.roots(analyzer.subtree_ids(original.source_node))
                elif role == 'domains':
                    analyzer.control(condition_sources, (child.region_id,), state)
        boundary = state.boundary()
        domain = None
        completion = None
        if node.kind == 'outer_loop':
            domain = domain_of(node.source_node)
            count = getattr(getattr(node.source_node.original, 'loop', None), 'numeric_extent', None)
            # Header and body each execute in their own scope exactly once in
            # analysis. Body relations stay in this loop-domain-qualified node.
            body, completion = complete_loop_body(
                repeated_boundary(boundary, node.region_id, count=count, domain=domain),
                node.region_id, count=count, domain=domain)
            header.consume(body)
            if count != 0:
                analyzer.control(local_roots, (node.region_id,), header, 'loop_header_value')
            boundary = header.boundary()
            state.relations.extend(header.relations)
            state.diagnostics.extend(header.diagnostics)
            state.assumptions.extend(header.assumptions)
            if count is None:
                state.assumptions.append((node.region_id, 'possibly_zero_serial_repetition'))
        if boundary.pending_protocols and node.kind in ('outer_loop', 'sequence'):
            state.diagnostics.append((node.region_id, 'cross_region_protocol_transfer_pending'))
        return RegionSummary(node.region_id, node.kind, boundary, children,
            tuple(unique(state.relations)), tuple(unique(state.diagnostics)), tuple(unique(state.assumptions)),
            tuple(projections), domain, loop_completion=completion)

    root = visit(layout.root)
    required = {o.instance_id for o in layout.ownership
                if o.placement not in ('p2_body', 'inactive', 'deferred')}
    if required != analyzer.consumed:
        raise ValueError('P3 local instance consumption differs from layout ownership')
    # Scalar values crossing segment boundaries retain stable definition-use IDs.
    # They are source requirements, not inferred from inventory order.
    existing = {e for s in segments for e in s.relations}
    cross_scalar = tuple(e for e in facts.scalar_relations if e not in existing)
    root = replace(root, relations=tuple(unique((*root.relations, *cross_scalar))))
    return CompositionResult(layout, root, segments, tuple(sorted(analyzer.consumed)), facts.diagnostics)
