"""First production consumer of recursive WGMMA completion relationships.

Only a complete same-occurrence epoch is selected here. Other coordinate
projections retain the existing production consumer with an explicit reason.
No queue counting or wait-limit interpretation is repeated in this module.
"""
from copy import copy

from ..contracts import QueueProjection, QueueBoundaryWitness
from .participants import _bounds
from .queue_coordinates import (occurrence_mapping, mapped_distance,
                                full_interval_covered, template_prefix_witness)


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
        matches = [b for b in index.by_event.get(key[0], ()) if
                   (b.event_id, b.product_index) == key] if key is not None else []
        binding = matches[0] if len(matches) == 1 else None
        if binding is None or binding.operation.kind != 'gemm':
            return None, 'recursive_queue_original_product_not_retained'
        if len(binding.sites) != 1 or not binding.first.in_pipeline:
            return None, 'recursive_queue_target_scope_not_projected'
        mapping = occurrence_mapping(index, binding)
        if mapping is None:
            return None, 'recursive_queue_canonical_iteration_mapping_pending'
        if mapping.kind == 'fixed_boundary':
            if requirement.coordinates:
                return None, 'recursive_queue_fixed_source_has_loop_coordinates'
        elif (len(requirement.coordinates) != 1 or
              requirement.coordinates[0][0].source != mapping.source_axis.source or
              not requirement.coordinates[0][0].variable.same_as(mapping.source_axis.variable)):
            return None, 'recursive_queue_source_axis_mapping_mismatch'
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
    staged.queue_fixed_coverage = list(getattr(index, 'queue_fixed_coverage', ()))
    fixed_begin = len(staged.queue_fixed_coverage)
    begin = len(staged.relations)
    pending, waiting, previous = [], [], None
    mappings = {}
    extensions = []

    def mapping(binding):
        value = occurrence_mapping(staged, binding)
        if value is not None:
            mappings[value.key] = value
        return value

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

    def project_frontier(target, event, next_iteration=False):
        products = sorted(staged.by_event.get(event.event_id, ()), key=lambda b: b.product_index)
        target_maps = [mapping(b) for b in products]
        target_map = target_maps[0] if target_maps and all(m is not None for m in target_maps) else None
        if target_map is not None and any(
                (m.target_loop, m.kind, m.offset, m.target_interval) !=
                (target_map.target_loop, target_map.kind, target_map.offset, target_map.target_interval)
                for m in target_maps):
            return None, 'recursive_queue_frontier_coordinates_disagree'
        relations = []
        for source in pending:
            source_map = mapping(source)
            if source_map is None:
                return None, 'recursive_queue_source_coordinates_missing'
            if source_map.kind == 'fixed_boundary':
                if next_iteration:
                    return None, 'recursive_queue_fixed_iteration_recurrence_pending'
                if target_map is None:
                    # Drained work can be consumed by the actual loop exit.
                    # This is not a point witness for a body periodic relation.
                    a, b = source.last, target.first
                    if (a.launch == b.launch and a.chain[:-1] == b.chain[:-1] and
                            a.chain and b.chain and a.chain[-1][0] == b.chain[-1][0] and
                            (a.chain[-1][1], b.chain[-1][1]) == ('body', 'epilogue') and
                            source_map.offset == staged.nodes[source_map.target_loop].trips-1 and
                            staged.completion_covers(source, target, 0)):
                        continue
                    return None, 'recursive_queue_fixed_exit_not_represented'
                distance = mapped_distance(source_map, target_map)
                if distance is None or not staged.completion_covers(source, target, distance):
                    return None, 'recursive_queue_fixed_relation_not_represented'
                staged.queue_fixed_coverage.append(QueueBoundaryWitness(
                    source.last.launch, source.last.chain, source.last.op.op_id,
                    target.first.op.op_id, distance, source_map.target_interval,
                    source_map.key, target_map.key, tuple(w.source for w in waiting), source_map.provenance))
                continue
            if target_map is None or not compatible(source, target):
                return None, 'recursive_queue_successor_scope_pending'
            distance = mapped_distance(source_map, target_map, next_iteration=next_iteration)
            if distance is None or distance < 0:
                return None, 'recursive_queue_iteration_relation_pending'
            interval = (max(source_map.target_interval[0], target_map.target_interval[0]-distance),
                        min(source_map.target_interval[1], target_map.target_interval[1]-distance))
            fixed = [x.interval for x in staged.queue_fixed_coverage
                     if (x.launch,x.scope,x.source,x.target,x.distance) ==
                     (source.last.launch,source.last.chain,source.last.op.op_id,target.first.op.op_id,distance)]
            if not full_interval_covered(staged.nodes[source_map.target_loop].trips, distance, interval, fixed):
                extension = template_prefix_witness(staged, source, products[0], distance, interval)
                if extension is None or not full_interval_covered(
                        staged.nodes[source_map.target_loop].trips,distance,interval,fixed+[extension.interval]):
                    return None, 'recursive_queue_periodic_interval_not_covered'
                extensions.append(extension)
            relations.append(staged.edge(source, target, distance=distance,
                rule='recursive_wgmma_loop_completion' if next_iteration else 'recursive_wgmma_wait_completion',
                witnesses=tuple(w.event_id for w in waiting)+(event.event_id,)))
        return tuple(relations), ''

    for event in events:
        if staged.by_event.get(event.event_id):
            target = group_frontier(staged, event)
            if pending:
                relations, reason = project_frontier(target, event)
                if relations is None:
                    return QueueProjection('legacy_retained', sources, reason)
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
        relations, reason = project_frontier(target, first, next_iteration=True)
        if relations is None:
            return QueueProjection('legacy_retained', sources, reason)
        record_waits(relations)
    index.relations[:] = staged.relations
    index.coverage.clear()
    index.coverage.update(staged.coverage)
    index.queue_fixed_coverage = staged.queue_fixed_coverage
    return QueueProjection('recursive_consumed', sources, relations=tuple(staged.relations[begin:]),
        mappings=tuple(mappings.values()), fixed_coverage=tuple(staged.queue_fixed_coverage[fixed_begin:]),
        template_extensions=tuple(extensions))
