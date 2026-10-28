"""P2 fixed-stream non-bulk queues and named participant rendezvous.

Consumes operation instances already visited by P2. No source-tree traversal,
WS inference, numerical execution, or implicit empty initial queue.
"""
from dataclasses import dataclass
from math import prod

from .pipeline_participants import integer
from .pipeline_state import EventEdges
from .conservative.contracts import ParticipantOrdering
from .conservative.policy import normalize_participant_ordering


@dataclass(frozen=True)
class ProtocolEvent:
    endpoint: str
    name: str
    domain: object
    args: tuple = ()
    kind: str = 'ordinary'
    implicit_commit: bool = False
    memory: bool = False
    pending: str = ''
    ordinary_supported: bool = False  # Supplied by the existing operation interpreter.
    route: tuple = ()  # (structural group identity, arm ordinal), not a barrier namespace.


@dataclass(frozen=True)
class ProtocolResult:
    relations: tuple = ()
    diagnostics: tuple = ()
    records: tuple = ()
    entry_requirements: tuple = ()
    exit_requirements: tuple = ()


def domain_key(domain):
    return (domain.frame, domain.box.bounds) if domain.box is not None and domain.definite and domain.reliable else None


def capture_protocol(item, *, conditional=False, unordered=False, route=()):
    site = item.endpoint.operation.site
    args = tuple(getattr(site.expression, 'args', ()))
    annotations = {str(k): v for k, v in (getattr(site.expression, 'annotations', None) or {}).items()}
    kind, implicit, pending = 'ordinary', False, ''
    if site.name == 'tl.tileop.async_copy':
        kind = 'submit'
        flag = annotations.get('no_implicit_async_commit_wait', 0)
        # The pipeline-managed form can lower to synchronous memory. Its flag
        # alone does not identify an actual cp.async transaction.
        if integer(flag) != 0:
            pending = 'async_copy_mechanism_unresolved'
        else:
            implicit = True
    elif site.name in ('tirx.ptx_commit_group', 'tl.cp_async_commit'):
        kind = 'commit'
    elif site.name in ('tirx.ptx_wait_group', 'tl.cp_async_wait'):
        kind = 'wait'
        if len(args) != 1 or integer(args[0]) is None or integer(args[0]) < 0:
            pending = 'async_wait_limit_unresolved'
    elif site.name == 'tirx.tvm_storage_sync' and len(args) == 3:
        kind = 'named_barrier'
        if (getattr(args[0], 'value', None) not in ('shared', 'shared.dyn') or
                integer(args[1]) is None or integer(args[1]) < 0 or
                integer(args[2]) is None or integer(args[2]) <= 0):
            pending = 'named_barrier_identity_or_count_unresolved'
    if kind != 'ordinary':
        if conditional or unordered:
            pending = pending or 'protocol_conditional_or_operand_order_unresolved'
        if domain_key(item.domain) is None or not item.definite:
            pending = pending or 'protocol_participant_domain_unresolved'
    memory = bool(item.reads or item.writes) and (
        site.kind in ('load', 'store') or site.name == 'tl.tileop.fill')
    return ProtocolEvent(item.endpoint.endpoint_id, site.name, item.domain, args,
                         kind, implicit, memory, pending, route=route)


def compatible_routes(left, right):
    """A common prefix/suffix is comparable; different arms of a group are not."""
    choices = dict(left.route)
    return all(group not in choices or choices[group] == arm for group, arm in right.route)


def stream_has_conflicting_arms(stream):
    choices = {}
    for event in stream:
        for group, arm in event.route:
            if group in choices and choices[group] != arm:
                return True
            choices[group] = arm
    return False


def analyze_protocols(events, *, cross_round=False, invariant_endpoints=(), trip_count=None):
    """Finite scans over recorded streams; g is one-based, c/q count groups."""
    if cross_round and trip_count is not None and trip_count < 2:
        return ProtocolResult()
    edges = EventEdges(); diagnostics = set(); records = []; entry = []; exits = []
    stable = set(invariant_endpoints)
    positions = {e.endpoint: i for i, e in enumerate(events)}

    def valid_distance(distance):
        if cross_round and distance <= 0:
            return False
        if not cross_round and distance != 0:
            return False
        if trip_count is not None and (trip_count == 0 or distance >= trip_count):
            return False
        return True

    def add(source, target, kind, evidence, distance=0, decision=None):
        if not valid_distance(distance):
            return
        edges.add(source, target, kind=kind, evidence=evidence, distance=distance, decision=decision)

    def order(event, protocol, *, purpose, evidence, distance=0):
        if not valid_distance(distance):
            return
        if not compatible_routes(event, protocol):
            return
        source, target = ((protocol.endpoint, event.endpoint) if purpose == 'release'
                          else (event.endpoint, protocol.endpoint))
        normalized = normalize_participant_ordering(ParticipantOrdering(
            source, target, distance, purpose, event.domain, protocol.domain,
            protocol.kind, event.kind == 'ordinary' and event.ordinary_supported))
        decision = normalized.decision
        if decision.disposition == 'unresolved':
            diagnostics.add((event.endpoint, decision.reason))
            return
        if decision.disposition == 'absent':
            return
        add(source, target, 'synchronization', evidence, distance, decision)
        if decision.interpretation == 'conservative':
            records.append(dict(mechanism='participant_projection', endpoint=event.endpoint,
                protocol=protocol.endpoint, status='conservative',
                source=source, target=target, distance=distance, purpose=purpose,
                assumption=decision.reason, modeled_bounds=normalized.modeled_bounds,
                reason=('possible_participant_envelope_contained_in_exact_named_barrier'
                        if not event.domain.definite else 'overlapping_participant_subset'),
                participants=event.domain))

    def release(event):
        if cross_round:
            return
        for later in events[positions[event.endpoint] + 1:]:
            order(later, event, purpose='release',
                  evidence='participating execution follows protocol completion')

    # Physical named barrier identity is its ID. Reject inconsistent domains
    # for that ID rather than concealing them in separate domain-keyed barriers.
    barriers = {}
    implicit_barrier_zero = tuple(e for e in events if e.name == 'tirx.tvm_storage_sync'
        and len(e.args) == 1 and getattr(e.args[0], 'value', None) in ('shared', 'shared.dyn'))
    for event in events:
        if event.kind == 'named_barrier':
            key = integer(event.args[1]) if len(event.args) > 1 else None
            barriers.setdefault(key, []).append(event)
    for barrier, stream in barriers.items():
        domains = {domain_key(e.domain) for e in stream}
        counts = {integer(e.args[2]) for e in stream}
        problem = next((e.pending for e in stream if e.pending), '')
        if stream_has_conflicting_arms(stream):
            problem = problem or 'protocol_branch_order_unresolved'
        if barrier == 0 and implicit_barrier_zero:
            problem = problem or 'named_barrier_zero_mixed_with_cta_sync'
            diagnostics.update((e.endpoint, problem) for e in implicit_barrier_zero)
        if len(domains) != 1 or None in domains or len(counts) != 1:
            problem = problem or 'named_barrier_incompatible_participants'
        elif prod(hi - lo for lo, hi in next(iter(domains))[1]) != next(iter(counts)):
            problem = problem or 'named_barrier_count_mismatch'
        if cross_round and not all(e.endpoint in stable for e in stream):
            problem = problem or 'named_barrier_round_participation_unresolved'
        if problem:
            diagnostics.update((e.endpoint, problem) for e in stream)
            continue
        domain = stream[0].domain
        for generation, event in enumerate(stream):
            records.append(dict(mechanism='named_barrier', endpoint=event.endpoint,
                barrier_id=barrier, generation_in_iteration=generation,
                generations_per_iteration=len(stream), participants=domain,
                count=next(iter(counts)), status='interpreted'))
            if not cross_round:
                prior = positions[stream[generation-1].endpoint] if generation else -1
                for before in events[prior+1:positions[event.endpoint]]:
                    if before.memory:
                        order(before, event, purpose='memory_before_rendezvous',
                              evidence='ordinary memory before matching named participant rendezvous')
                release(event)
        if cross_round:
            first, last = stream[0], stream[-1]
            add(last.endpoint, first.endpoint, 'synchronization',
                'next generation of the same named barrier', 1)
            for event in events[positions[last.endpoint]+1:]:
                if event.memory:
                    order(event, first, purpose='memory_before_rendezvous', distance=1,
                          evidence='tail memory before next-round named rendezvous')
            for event in events[:positions[first.endpoint]]:
                order(event, last, purpose='release', distance=1,
                      evidence='previous-round named rendezvous release')

    queues = {}
    for event in events:
        if event.kind in ('submit', 'commit', 'wait'):
            queues.setdefault(domain_key(event.domain), []).append(event)
    # Partial/overlapping issuer queues cannot be silently treated as disjoint.
    incompatible = set()
    keys = [key for key in queues if key is not None]
    for i, key in enumerate(keys):
        for other in keys[i+1:]:
            if key[0] != other[0] or len(key[1]) != len(other[1]) or all(max(a,c) < min(b,d)
                for (a,b),(c,d) in zip(key[1],other[1])):
                incompatible.update((key,other))
    for key, stream in queues.items():
        problem = next((e.pending for e in stream if e.pending), '')
        if stream_has_conflicting_arms(stream):
            problem = problem or 'protocol_branch_order_unresolved'
        if key is None or key in incompatible:
            problem = problem or 'async_queue_domain_mismatch'
        if cross_round and not all(e.endpoint in stable for e in stream):
            problem = problem or 'async_queue_round_participation_unresolved'
        if problem:
            diagnostics.update((e.endpoint, problem) for e in stream)
            continue
        groups, opened, waits = [], [], []
        for event in stream:
            if event.kind == 'submit':
                opened.append(event.endpoint)
                if event.implicit_commit:
                    groups.append((tuple(opened), event.endpoint)); opened = []
            elif event.kind == 'commit':
                groups.append((tuple(opened), event.endpoint)); opened = []
            else:
                waits.append((event, len(groups), integer(event.args[0])))
                entry.append(dict(endpoint=event.endpoint, mechanism='cp_async',
                    requirement='preceding_external_committed_groups', newest_pending=integer(event.args[0]),
                    initial_queue='unspecified'))
                release(event)
        q = len(groups)
        if groups:
            entry.append(dict(endpoint=groups[0][1], mechanism='cp_async',
                requirement='entry_uncommitted_group', captured_by_group=1,
                initial_queue='unspecified', participants=stream[0].domain))
        records.extend(dict(mechanism='cp_async', endpoint=commit, group_in_iteration=g,
            groups_per_iteration=q, copies=copies, status='committed')
            for g,(copies,commit) in enumerate(groups,1))
        if opened:
            exits.append(dict(mechanism='cp_async', uncommitted=tuple(opened), participants=stream[0].domain))
            if cross_round:
                diagnostics.update((e,'async_uncommitted_across_iteration') for e in opened)
        for g, (copies, commit) in enumerate(groups, 1):
            if not copies:
                continue
            candidates = []
            for wait, c, limit in waits:
                d = max(0, (g + limit - c + q - 1) // q)
                if d == 0 and positions[wait.endpoint] <= positions[commit]:
                    d = 1
                candidates.append((d, positions[wait.endpoint], wait))
            if not candidates:
                exits.append(dict(mechanism='cp_async', group=g, copies=copies, pending='no_local_wait'))
                diagnostics.update((copy,'async_completion_requires_outer_wait') for copy in copies)
                continue
            d, _, wait = min(candidates, key=lambda v:(v[0],v[1]))
            if d > 0 and (not cross_round or trip_count is not None and d >= trip_count):
                exits.append(dict(mechanism='cp_async', group=g, copies=copies, pending='later_iteration_or_outer_wait', distance=d))
            if cross_round and opened:
                continue
            for copy in copies:
                add(copy, wait.endpoint, 'async_completion',
                    'one-based committed group %s <= distance*%s + committed_before_wait - pending_limit' % (g,q), d)
        if not q and waits:
            # This is an external requirement, never a fabricated local copy.
            exits.append(dict(mechanism='cp_async', status='external_prefix_only', participants=stream[0].domain))
            diagnostics.update((wait.endpoint, 'async_external_entry_required') for wait, _, _ in waits)
    return ProtocolResult(edges.snapshot(), tuple(sorted(diagnostics)), tuple(records), tuple(entry), tuple(exits))
