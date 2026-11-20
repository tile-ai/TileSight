"""Execution rendezvous for elect.sync, separate from memory visibility.

The pinned helper executes a full-mask election in each entering warp, even
when only some warps' elected predicates are subsequently retained. The mask
describes physical participants; it never assigns a concrete leader lane.
"""
from collections import defaultdict
from dataclasses import replace
from .facts import integer
from .participation import membership_known


def cohorts(facts, event):
    op = facts.m.operations[event.operation_ref]
    if not op.semantics.get('thread_election'):
        return None
    return physical_warps(facts, event)


def physical_warps(facts, event):
    """Project an exact physical domain into complete hardware warp cohorts."""
    domain = event.participants.value or {}
    key = facts.actor_key(event)
    if not membership_known(domain) or len(key) != 3 or key[1] != 'points':
        return ()
    axes = {a['axis_id']: a for a in facts.m.contexts[event.context_ref].axes
            if a['kind'] == 'physical_thread'}
    sizes = {'threadIdx.x': 1, 'threadIdx.y': 1, 'threadIdx.z': 1}
    for a in axes.values():
        if (a.get('tag') not in sizes or a['extent'].state != 'known'
                or integer(a['extent'].value) is None or integer(a['lower'].value) != 0):
            return ()
        sizes[a['tag']] = integer(a['extent'].value)
    groups = defaultdict(list)
    for point in key[2]:
        xyz = {'threadIdx.x': 0, 'threadIdx.y': 0, 'threadIdx.z': 0}
        for ref, value in zip(domain['frame'], point):
            if ref not in axes:
                return ()
            xyz[axes[ref]['tag']] = value
        linear = xyz['threadIdx.x'] + sizes['threadIdx.x'] * (
            xyz['threadIdx.y'] + sizes['threadIdx.y'] * xyz['threadIdx.z'])
        groups[linear // 32].append((linear % 32, point))
    if any({lane for lane, _ in rows} != set(range(32)) for rows in groups.values()):
        return ()
    return tuple((warp, tuple(sorted(point for _, point in rows)))
                 for warp, rows in sorted(groups.items()))


def split_events(facts, events):
    """One execution view per physical warp; source operations stay frozen."""
    output, origins, unresolved = {}, {}, []
    for ref, event in events.items():
        groups = cohorts(facts, event)
        if not groups:
            output[ref] = event
            origins[ref] = ref
            if groups == ():
                unresolved.append(ref)
            continue
        for index, (warp, points) in enumerate(groups):
            key = ref if len(groups) == 1 else ref + '/elect-warp:' + str(warp)
            domain = dict(event.participants.value, exact_points=points,
                          full_cta_when_active=False, exact_membership_when_active=True)
            domain['count'] = replace(domain['count'], value=32)
            output[key] = replace(event, event_id=key,
                participants=replace(event.participants, value=domain),
                work_profile_refs=event.work_profile_refs if index == 0 else (),
                work_allocation=dict(event.work_allocation, election_warp=warp,
                                     election_membermask=0xffffffff))
            origins[key] = ref
    return output, origins, unresolved


def phase(facts, election, peer, *, before):
    # The common instruction is a control rendezvous. A START arrival cannot
    # retire an asynchronous copy or publish another thread's shared store.
    groups = cohorts(facts, election)
    if not groups:
        return None
    covered = facts.actor_covers(election, peer)
    # A retained operation can aggregate several full warps. Each intersecting
    # cohort still contributes its own rendezvous ordering to that operation.
    left, right = election.participants.value or {}, peer.participants.value or {}
    if not covered and left.get('frame') == right.get('frame') and right.get('exact_membership_when_active'):
        covered = facts.actor_overlap(election, peer) is True
    if not covered and not before:
        # A retained operation may aggregate leaders from several warps. Each
        # of those leaders consumes its own election, without choosing a lane.
        from ..elections import identity
        domain = peer.participants.value or {}
        if identity(domain) is not None:
            active = {c['warp'] for c in domain['selection']['cohorts'] if c['selected_count']}
            covered = any(warp in active for warp, _ in groups)
    if not covered:
        return None
    return 'start' if before else 'done'
