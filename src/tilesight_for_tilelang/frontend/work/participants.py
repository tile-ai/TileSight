"""Read frozen physical-thread facts for warp-scoped work quantities."""
from collections import Counter
from math import prod


def integer(fact):
    value = fact.value if fact.state == 'known' else None
    return int(value) if type(value).__name__ in ('IntImm', 'int') else None


def thread_domain(op, module):
    axes = sorted((a for a in module.contexts[op.execution_context_ref].axes
                   if a['kind'] == 'physical_thread'), key=lambda a: a['tag'])
    if not axes or any(a.get('tag') not in ('threadIdx.x', 'threadIdx.y', 'threadIdx.z')
                       or integer(a['lower']) != 0 or a['step'] != 1
                       or (integer(a['extent']) or 0) <= 0 for a in axes):
        return None
    members = op.participants.value or {}
    if not members.get('exact_membership_when_active'):
        return None
    extents = [integer(a['extent']) for a in axes]
    if members.get('full_cta_when_active'):
        return axes, extents, None
    points = members.get('exact_points')
    frame = members.get('frame', [])
    if points is None or any(a['axis_id'] not in frame for a in axes):
        return None
    positions = [frame.index(a['axis_id']) for a in axes]
    points = {tuple(int(p[i]) for i in positions) for p in points}
    if any(any(v < 0 or v >= extent for v, extent in zip(p, extents)) for p in points):
        return None
    return axes, extents, points


def complete_warp_count(domain, group_size=32):
    _, extents, points = domain
    if points is None:
        count = prod(extents)
        return count // group_size if count % group_size == 0 else None
    strides = [prod(extents[:i]) for i in range(len(extents))]
    populations = Counter(sum(v * s for v, s in zip(p, strides)) // group_size for p in points)
    return len(populations) if all(n == group_size for n in populations.values()) else None
