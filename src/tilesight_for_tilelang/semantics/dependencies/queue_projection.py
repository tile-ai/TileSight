"""First production consumer of recursive WGMMA completion relationships.

Only a complete same-occurrence epoch is selected here. Other coordinate
projections retain the existing production consumer with an explicit reason.
No queue counting or wait-limit interpretation is repeated in this module.
"""
from copy import copy

from ..contracts import LoopN, QueueProjection
from .participants import _bounds


def _same_occurrence(requirement, observer):
    from tilelang import tvm
    t = tvm.tirx
    if observer.group_parameter is not None:
        return False
    source, wait = requirement.coordinates, observer.wait_coordinates
    if len(source) != len(wait):
        return False
    mapping = {}
    for axis, variable in source:
        match = [(a, v) for a, v in wait if a is axis]
        full = (axis.start, axis.start + axis.extent)
        if (len(match) != 1 or _bounds(requirement.owner.domain, axis) != full or
                _bounds(observer.completion.domain, axis) != full):
            return False
        mapping[variable] = axis.variable
        mapping[match[0][1]] = axis.variable
    parameters = tuple(a for a in requirement.owner.domain.axes
                       if a.execution == 'coherent_parameter')
    wait_parameters = tuple(a for a in observer.completion.domain.axes
                            if a.execution == 'coherent_parameter')
    if (len(parameters) != len(wait_parameters) or
            any(not any(a is b for b in wait_parameters) or
                _bounds(requirement.owner.domain, a) != (a.start, a.start+a.extent) or
                _bounds(observer.completion.domain, a) != (a.start, a.start+a.extent)
                for a in parameters)):
        return False
    condition = t.stmt_functor.substitute(observer.condition, mapping)
    return bool(requirement.owner.domain.expression_context.analyzer.can_prove(condition))


def _plan(index, events):
    """No mutation: an epoch either has all source/target bindings or none."""
    from tilelang import tvm
    data = index.neutral.queue_interpretation
    if data is None:
        return None, 'recursive_queue_input_absent'
    if data.gaps:
        return None, 'recursive_queue_source_binding_incomplete'
    requirements = data.requirements
    streams = requirements.completions.streams
    by_source = {}
    for event in events:
        by_source.setdefault(event.source, []).append(event)
    effects = [e for e in streams.inventory.effects
               if e.mechanism == 'wgmma' and e.kind in ('commit', 'group_wait')
               and e.source in by_source]
    if not effects:
        return None, 'recursive_queue_epoch_not_identified'
    paths = tuple(s.path for s in by_source)
    for gap in requirements.gaps:
        if not gap.sources or any(a.path[:len(b)] == b or b[:len(a.path)] == a.path
                                  for a in gap.sources for b in paths):
            return None, 'recursive_queue_interpretation_incomplete:' + gap.reason
    binding_keys = {owner: (event, product) for owner, event, product in data.bindings}
    owner_ids = {owner for e in effects if e.kind == 'commit' for owner in e.owner_ids}
    if any(e.kind == 'commit' and (e.origin != 'tile_implicit' or not e.owner_ids) for e in effects):
        return None, 'recursive_queue_unowned_commit_not_projected'
    selected = [r for r in requirements.requirements if r.owner.owner_id in owner_ids]
    if len(selected) != len(owner_ids):
        return None, 'recursive_queue_owner_completion_missing'
    wait_map, cuts = {}, set()
    original_products = set()
    for requirement in selected:
        if requirement.partition_gaps or not requirement.cells:
            return None, 'recursive_queue_participant_coverage_incomplete'
        key = binding_keys.get(requirement.owner.owner_id)
        if key in original_products:
            return None, 'recursive_queue_conditional_product_join_pending'
        original_products.add(key)
        binding = index.bindings.get(key)
        if binding is None or binding.operation.kind != 'gemm':
            return None, 'recursive_queue_original_product_not_retained'
        if len(binding.sites) != 1 or not binding.first.in_pipeline:
            return None, 'recursive_queue_target_scope_not_projected'
        path = binding.canonical_path
        loop = index.nodes.get(path[:-2]) if len(path) == 3 and path[-2] == 'body' else None
        if (len(requirement.coordinates) != 1 or not isinstance(loop, LoopN) or
                type(loop.trips) is not int or loop.trips != requirement.coordinates[0][0].extent or
                binding.operation.window != 0):
            return None, 'recursive_queue_canonical_iteration_mapping_pending'
        observers = []
        for cell in requirement.cells:
            if cell.gaps or len(cell.observers) != 1:
                return None, 'recursive_queue_cell_alternatives_not_projected'
            observer = cell.observers[0]
            if not _same_occurrence(requirement, observer):
                return None, 'recursive_queue_coordinate_projection_pending'
            observers.append(observer)
            cuts.add(id(observer.relation.cut))
        original_waits = {id(o.completion.effect): o.completion.effect for o in observers}
        if len(original_waits) != 1:
            return None, 'recursive_queue_collective_wait_join_pending'
        wait = next(iter(original_waits.values()))
        matched = by_source.get(wait.source, ())
        if len(matched) != 1:
            return None, 'recursive_queue_wait_epoch_not_identified'
        wait_map.setdefault(matched[0].event_id, []).append(binding)
    # Empty waits remain represented. A partially associated completion cut
    # cannot be silently dropped just because some owners mapped successfully.
    for cut in requirements.completions.cuts:
        effect = cut.wait.effect
        if not any(effect is e for e in effects):
            continue
        if cut.gaps:
            return None, 'recursive_queue_wait_cut_incomplete'
        if id(cut) not in cuts:
            analyzer = cut.wait.domain.expression_context.analyzer
            if not analyzer.can_prove(tvm.tirx.EQ(cut.after, cut.before)):
                return None, 'recursive_queue_wait_completion_not_projected'
        matched = by_source.get(effect.source, ())
        if len(matched) != 1:
            return None, 'recursive_queue_wait_epoch_not_identified'
        wait_map.setdefault(matched[0].event_id, [])
    for effect in effects:
        if effect.kind == 'group_wait' and not any(c.wait.effect is effect for c in requirements.completions.cuts):
            return None, 'recursive_queue_wait_not_interpreted'
    return wait_map, ''


def project_queue_epoch(index, events, release_cover):
    """Return a migration record; commit only a fully projected epoch."""
    from ..protocols import WAIT, group_frontier, temporal_loop
    sources = tuple(e.source for e in events)
    wait_map, reason = _plan(index, events)
    if wait_map is None:
        return QueueProjection('legacy_retained', sources, reason)
    # Projection helpers may add coverage (e.g. register visibility fences).
    # A local copy keeps an unsupported projection entirely transactional.
    staged = copy(index)
    staged.relations, staged.coverage = list(index.relations), dict(index.coverage)
    begin = len(staged.relations)
    pending, waiting, previous = [], [], None

    def record_waits(relations):
        for event in waiting:
            for ordinal in event.root_effect_indices:
                if event.effects[ordinal].call in ('tl.wait_wgmma', 'tl.warpgroup_wait'):
                    staged.mark(event, ordinal, 'represented_by_explicit_relation' if relations
                        else 'represented_by_official_inference', 'recursive_queue_completion',
                        relations=relations, evidence=('source_qualified_symbolic_group_relation',))

    def compatible(source, target):
        return (source.last.in_pipeline and target.first.in_pipeline and
                source.last.chain == target.first.chain and source.last.launch == target.first.launch)

    for event in events:
        if staged.by_event.get(event.event_id):
            target = group_frontier(staged, event)
            if pending:
                if any(not compatible(s, target) for s in pending):
                    return QueueProjection('legacy_retained', sources, 'recursive_queue_successor_scope_pending')
                relations = tuple(staged.edge(source, target,
                    distance=target.window-source.operation.window,
                    rule='recursive_wgmma_wait_completion',
                    witnesses=tuple(w.event_id for w in waiting)+(event.event_id,)) for source in pending)
                record_waits(relations)
                pending, waiting = [], []
            previous = target
        if event.event_id in wait_map:
            # These owners came from the recursive relation, never keep/count.
            pending.extend(wait_map[event.event_id])
            waiting.append(event)
            if not pending:
                record_waits(())
                waiting = []
        for ordinal in event.root_effect_indices:
            effect = event.effects[ordinal]
            if effect.call in ('tl.wait_wgmma', 'tl.warpgroup_wait'):
                continue
            if pending and effect.category in ('barrier', 'fence', 'async_group'):
                if not release_cover(staged, event, ordinal, tuple(pending), previous):
                    return QueueProjection('legacy_retained', sources, 'recursive_queue_release_projection_pending')
    if pending:
        if temporal_loop(events[0]) is None:
            return QueueProjection('legacy_retained', sources, 'recursive_queue_exit_projection_pending')
        first = next((e for e in events if staged.by_event.get(e.event_id)), None)
        if first is None:
            return QueueProjection('legacy_retained', sources, 'recursive_queue_iteration_entry_missing')
        for prefix in events:
            if prefix is first:
                break
            if any(effect.call not in WAIT or (prefix.event_id, ordinal) not in staged.coverage
                   for ordinal, effect in enumerate(prefix.effects)):
                return QueueProjection('legacy_retained', sources,
                                       'recursive_queue_iteration_prefix_projection_pending')
        target = group_frontier(staged, first)
        if any(not compatible(s, target) for s in pending):
            return QueueProjection('legacy_retained', sources, 'recursive_queue_iteration_scope_pending')
        relations = tuple(staged.edge(source, target,
            distance=1+target.window-source.operation.window,
            rule='recursive_wgmma_loop_completion',
            witnesses=tuple(w.event_id for w in waiting)) for source in pending)
        record_waits(relations)
    index.relations[:] = staged.relations
    index.coverage.clear()
    index.coverage.update(staged.coverage)
    return QueueProjection('recursive_consumed', sources, relations=tuple(staged.relations[begin:]))
