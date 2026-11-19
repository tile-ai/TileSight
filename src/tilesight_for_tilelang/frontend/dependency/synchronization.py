"""Ordinary CTA and single-invocation named rendezvous contracts."""
from .facts import integer


def compressed_cta_rendezvous(event, op):
    """An unconditional full-CTA sync remains a boundary in the cap16 model.

    This only admits the representative rendezvous. It does not establish an
    exact source coordinate, a must-write cover, or an async/named generation.
    """
    if (not any(x['actual_value'] is None for x in event.inner_iterations)
            or op.semantics['opcode'] not in ('tirx.tvm_storage_sync', 'tir.tvm_storage_sync')
            or len(op.operands) != 1):
        return False
    scope = op.operands[0].resolved_value
    domain = event.participants.value or {}
    active = domain.get('activation')
    return (scope.state == 'known' and str(scope.value).strip('"') in ('shared', 'shared.dyn')
            and active is not None and active.state == 'known' and integer(active.value) == 1
            and domain.get('full_cta_when_active', False)
            and domain.get('exact_membership_when_active', False) and not domain.get('joint_guards'))


def complete_warps(facts, event, group_size=32):
    domain = event.participants.value or {}
    axes = {a['axis_id']: a for a in facts.m.contexts[event.context_ref].axes if a['kind'] == 'physical_thread'}
    sizes = {'threadIdx.x': 1, 'threadIdx.y': 1, 'threadIdx.z': 1}
    for a in axes.values():
        if (a.get('tag') not in sizes or a['extent'].state != 'known'
                or integer(a['extent'].value) is None or integer(a['lower'].value) != 0):
            return False
        sizes[a['tag']] = integer(a['extent'].value)
    if domain.get('full_cta_when_active'):
        return bool(axes) and (sizes['threadIdx.x'] * sizes['threadIdx.y'] * sizes['threadIdx.z']) % group_size == 0
    points = domain.get('exact_points')
    if points is None:
        return False
    warps = {}
    for point in points:
        coords = {'threadIdx.x': 0, 'threadIdx.y': 0, 'threadIdx.z': 0}
        for ref, value in zip(domain['frame'], point):
            if ref not in axes:
                return False
            coords[axes[ref]['tag']] = value
        linear = coords['threadIdx.x'] + sizes['threadIdx.x'] * (coords['threadIdx.y'] + sizes['threadIdx.y'] * coords['threadIdx.z'])
        warps.setdefault(linear // group_size, set()).add(linear % group_size)
    return bool(warps) and all(len(lanes) == group_size for lanes in warps.values())


def conflicting_generations(facts, region):
    """Same hardware ID is never namespaced by actor or source occurrence."""
    groups = {}
    for event in region.events.values():
        op = facts.m.operations[event.operation_ref]
        if op.semantics['opcode'] not in ('tirx.tvm_storage_sync', 'tir.tvm_storage_sync'):
            continue
        args = [p.resolved_value for p in op.operands]
        if not args or str(args[0].value).strip('"') not in ('shared', 'shared.dyn'):
            continue
        identity = 0 if len(args) == 1 else integer(args[1].value) if len(args) == 3 and args[1].state == 'known' else None
        if identity is not None:
            groups.setdefault(identity, []).append(event)
    conflicts = set()
    for events in groups.values():
        if any(not (facts.actor_covers(events[0], e) and facts.actor_covers(e, events[0])) for e in events[1:]):
            conflicts.update(e.event_id for e in events)
    return conflicts


def storage_rendezvous(facts, event, op):
    if op.semantics['opcode'] not in ('tirx.tvm_storage_sync', 'tir.tvm_storage_sync'):
        return False, 'protocol_not_lowered'
    args = [p.resolved_value for p in op.operands]
    if not args or args[0].state != 'known' or str(args[0].value).strip('"') not in ('shared', 'shared.dyn'):
        return False, 'storage_sync_scope_unresolved'
    if not facts.executes_when_participating(event) and not compressed_cta_rendezvous(event, op):
        return False, 'storage_sync_activation_unresolved'
    domain = event.participants.value or {}
    if len(args) == 1:
        return (True, '') if domain.get('full_cta_when_active') else (False, 'storage_sync_participants_unresolved')
    if len(args) != 3 or any(p.state != 'known' for p in args):
        return False, 'named_barrier_arguments_unresolved'
    identity, count = integer(args[1].value), integer(args[2].value)
    actual = domain.get('count')
    if identity is None or not 0 <= identity < 16 or count is None or count <= 0 or count % 32:
        return False, 'named_barrier_arguments_unresolved'
    if actual is None or actual.state != 'known' or integer(actual.value) != count:
        return False, 'named_barrier_count_mismatch'
    if not domain.get('full_cta_when_active') and domain.get('exact_points') is None:
        return False, 'named_barrier_participants_unresolved'
    if not complete_warps(facts, event):
        return False, 'named_barrier_partial_warp'
    return True, ''
