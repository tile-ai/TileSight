"""Finite source/template coordinate maps for queue relationship projection."""
from dataclasses import replace
from ..contracts import LoopN, QueueOccurrenceMapping


def _unchanged_role_loop(index, binding, axis, loop):
    """A retained one-window role before the global WS window translation."""
    from ..collector import freeze
    from ..protocols import fields, snapshot_at
    key = binding.event_id, binding.product_index
    matches = [(candidate, tuple(path))
               for candidate in index.neutral.reroll_candidates
               for path, event, product in candidate.source_products
               if (event, product) == key]
    if len(matches) != 1:
        return False
    candidate, original = matches[0]
    if candidate.actor != binding.operation.actor or len(original) != 3 or original[1] != 'body':
        return False
    retained = {}
    for before, after in candidate.retained:
        if tuple(before) in retained:
            return False
        retained[tuple(before)] = tuple(after)
    target = retained.get(original)
    if target is None or len(target) != 3 or target[1] != 'body':
        return False
    before, after = candidate.before[original[0]], candidate.after[target[0]]
    if before.kind != 'LoopN' or after.kind != 'LoopN':
        return False
    a, b = fields(before), fields(after)
    if (a['trips'] != axis.extent or b['trips'] != axis.extent or loop.trips != axis.extent or
            freeze(axis.source) not in a['sources'] or freeze(axis.source) not in b['sources']):
        return False
    windows, shifts = set(), set()
    for path, event, product in candidate.source_products:
        path = tuple(path)
        destination = retained.get(path)
        if (len(path) != 3 or path[:2] != original[:2] or destination is None):
            continue
        if len(destination) != 3 or destination[:2] != target[:2]:
            return False
        member = index.bindings.get((event, product))
        snapshot = snapshot_at(candidate.after, destination)
        if (member is None or snapshot.kind != 'Op' or
                member.operation.actor != candidate.actor or
                member.canonical_path[:-1] != binding.canonical_path[:-1]):
            return False
        local = fields(snapshot)['window']
        windows.add(local)
        shifts.add(member.operation.window - local)
    # Only the common merged-window translation is handled here. A nonzero
    # role-local window can instead retime the source data slot, which needs
    # its own coordinate interpretation rather than this identity map.
    return windows == {0} and len(shifts) == 1


def occurrence_mapping(index, binding):
    """Use retained identities or an already checked boundary transformation."""
    from ..protocols import fields, temporal_loop
    key = binding.event_id, binding.product_index
    path = binding.canonical_path
    if len(path) != 3 or path[-2] != 'body':
        return None
    loop_path = path[:-2]
    loop = index.nodes.get(loop_path)
    if not isinstance(loop, LoopN) or type(loop.trips) is not int:
        return None
    axis = temporal_loop(index.events[key[0]])
    projections = getattr(index, 'boundary_projections', ())
    for projection in projections:
        for source_key, target_path, point in projection.occurrence_mappings:
            if tuple(source_key) == key and tuple(target_path) == path:
                if axis is not None or not 0 <= point < loop.trips:
                    return None
                return QueueOccurrenceMapping(key, path, loop_path, 'fixed_boundary',
                    None, None, point, point, (point, point+1), projection.actor+':'+projection.policy)
    if axis is None or type(axis.start) is not int or type(axis.extent) is not int:
        return None
    if axis.source not in loop.sources:
        return None
    full_role = (loop.trips == axis.extent and
                 (_unchanged_role_loop(index, binding, axis, loop)
                  if index.neutral.warp_specialized else binding.operation.window == 0))
    if full_role:
        offset = -axis.start
        return QueueOccurrenceMapping(key, path, loop_path, 'retained_body', axis,
            (axis.start, axis.start+axis.extent), axis.variable+offset, offset,
            (0, loop.trips))
    # Each source body identity must occur in the recorded retained set. An
    # unrelated N->N+1 loop or coincidentally equal window is not a mapping.
    for candidate in index.neutral.reroll_candidates:
        projection = next((p for p in projections if p.actor == candidate.actor), None)
        if projection is None or binding.operation.actor != candidate.actor:
            continue
        locations = [tuple(p) for p,e,o in candidate.source_products if (e,o) == key]
        retained = {tuple(a) for a,b in candidate.retained}
        if len(locations) != 1 or locations[0] not in retained:
            continue
        original = locations[0]
        if len(original) != 3 or original[1] != 'body':
            continue
        before = candidate.before[original[0]]
        if (before.kind != 'LoopN' or fields(before)['trips'] != axis.extent or
                projection.source_iterations != axis.extent or
                projection.template_iterations != loop.trips or loop.trips != axis.extent+1):
            continue
        template_keys = [(e,o) for p,e,o in candidate.source_products
                         if len(p) == 3 and p[0] == original[0] and p[1] == 'body'
                         and tuple(p) in retained]
        template = [index.bindings[k] for k in template_keys if k in index.bindings]
        windows = [b.operation.window for b in template]
        if not windows or max(windows)-min(windows) != 1:
            continue
        relative = binding.operation.window-min(windows)
        offset = relative-axis.start
        return QueueOccurrenceMapping(key, path, loop_path, 'retained_body', axis,
            (axis.start, axis.start+axis.extent), axis.variable+offset, offset,
            (relative, relative+axis.extent), candidate.actor+':'+projection.policy)
    return None


def mapped_distance(source, target, *, next_iteration=False):
    if source.target_loop != target.target_loop:
        return None
    if source.kind == target.kind == 'fixed_boundary':
        return target.offset-source.offset
    if source.kind != 'retained_body' or target.kind != 'retained_body':
        return None
    a, b = source.source_axis, target.source_axis
    if a.source != b.source or not a.variable.same_as(b.variable):
        return None
    return target.offset-source.offset + int(next_iteration)


def full_interval_covered(trips, distance, interval, fixed_intervals=()):
    """Check integer intervals, without expanding iterations or extrapolating."""
    lo, hi = max(0, -distance), min(trips, trips-distance)
    cursor = lo
    for left, right in sorted((interval,)+tuple(fixed_intervals)):
        left, right = max(left, lo), min(right, hi)
        if right <= cursor:
            continue
        if left > cursor:
            return False
        cursor = right
    return cursor >= hi


def template_prefix_witness(index, source, target, distance, interval):
    """One existing uniform-template approximation, never an exact source edge."""
    if distance != 0 or source.operation.actor != target.operation.actor:
        return None
    mapping = occurrence_mapping(index, target)
    if mapping is None or interval != (1, index.nodes[mapping.target_loop].trips):
        return None
    if source.operation.window != target.operation.window:
        return None
    for projection in getattr(index, 'boundary_projections', ()):
        if projection.actor != target.operation.actor:
            continue
        if not any(kind == 'first_template_only' and tuple(key) == mapping.key and before is None
                   for kind,key,before,after in projection.work_changes):
            continue
        for witness in getattr(index, 'queue_fixed_coverage', ()):
            if (witness.kind != 'source_fixed' or witness.source != source.last.op.op_id or
                    witness.launch != source.last.launch or witness.scope != source.last.chain or
                    witness.distance != 0 or witness.interval != (0,1) or
                    witness.provenance != projection.actor+':'+projection.policy):
                continue
            frontiers = [b for b in index.by_event.get(witness.target_key[0], ())
                         if b.product_index == witness.target_key[1]]
            if len(frontiers) != 1:
                continue
            frontier = frontiers[0]
            if (frontier.operation.window != target.operation.window or
                    len({source.last.op.op_id,target.first.op.op_id,frontier.first.op.op_id}) != 3 or
                    not index.actor_issue_covers(source,target,0) or
                    not index.actor_issue_covers(target,frontier,0)):
                continue
            return replace(witness, target=target.first.op.op_id, target_key=mapping.key,
                           kind='template_prefix_approximation', frontier=witness.target)
    return None
