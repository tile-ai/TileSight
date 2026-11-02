"""Associate peeled/drained WS events with existing recurring templates.

This consumes P2 event/value/protocol products. Data-tile coordinates are evidence
for association, not a replacement for source scheduling coordinates or resource
windows. No main-loop instances are constructed.
"""
from collections import defaultdict
from dataclasses import dataclass, replace

from .relations import intersection
from .dispatch import _pullback
from ..scheduling_plan.ws_dependency.series import select


@dataclass(frozen=True)
class BoundaryMatch:
    event_ref: str
    template_ref: str
    schedule_round: int
    data_tile_round: int | None
    basis: str
    evidence: tuple = ()
    pending_checks: tuple = ()


@dataclass(frozen=True)
class BoundaryAlignment:
    matches: tuple = ()
    trip_count: int | None = None
    findings: tuple = ()
    candidates: tuple = ()


@dataclass(frozen=True)
class ReadyEvidence:
    producer_source: str
    data_coordinates: object
    consumer_coordinates: object
    wait_ref: str
    wait_coordinates: object
    relations: tuple
    region_status: str


def _writes(op):
    return {a.buffer for a in op.accesses if 'write' in a.mode}


def _reads(op):
    return {a.buffer for a in op.accesses if 'read' in a.mode}


def ready_region_status(source, target):
    """Exclude disjoint regions; symbolic offsets remain an explicit candidate.

    This report stage does not re-run address analysis. Protocol coordinates
    alone are not a claim that two symbolic physical regions are identical.
    """
    def span(access):
        try:
            offsets = tuple(int(str(v)) for v in access.offsets)
            extents = tuple(int(str(v)) for v in access.extents)
            strides = tuple(int(str(v)) for v in access.strides)
            if not strides:
                shape = tuple(int(str(v)) for v in access.shape)
                strides, step = [], 1
                for length in reversed(shape):
                    strides.append(step)
                    step *= length
                strides = tuple(reversed(strides))
            if not (len(offsets) == len(extents) == len(strides)) or any(n <= 0 for n in extents):
                return None
            start = int(str(access.element_offset)) + sum(o*s for o,s in zip(offsets,strides))
            low = start + sum(min(0, (n-1)*s) for n,s in zip(extents,strides))
            high = start + sum(max(0, (n-1)*s) for n,s in zip(extents,strides)) + 1
            dense, step = True, 1
            for n, s in reversed(tuple(zip(extents, strides))):
                if n > 1:
                    dense &= abs(s) == step
                    step *= n
            return low, high, dense
        except ValueError:
            return None
    possible = False
    for write in source.accesses:
        for read in target.accesses:
            if 'write' not in write.mode or 'read' not in read.mode or write.buffer != read.buffer:
                continue
            if write.dtype != read.dtype:
                possible = True
                continue
            a, b = span(write), span(read)
            if a is None or b is None:
                possible = True
                continue
            if max(a[0], b[0]) >= min(a[1], b[1]):
                continue
            if a[2] and b[2]:
                return 'overlap'
            possible = True
    return 'symbolic_region_pending' if possible else 'disjoint'


def compose_pairs(left, right):
    """Compose two published coordinate pairs through their common event."""
    a, middle_left = left
    middle_right, b = right
    if any(d is None for d in (*left, *right)):
        return None
    if (middle_left.source_axis, middle_left.kind) != (middle_right.source_axis, middle_right.kind):
        return None
    common = intersection(middle_left.coordinates, middle_right.coordinates)
    if common is None:
        return None
    # Repeated coordinates are not invertible. They remain unassociated rather
    # than choosing one of their possibly different scheduling rounds.
    if any(d.coordinates.count > 1 and not d.coordinates.step for d in (middle_left, middle_right)):
        return None
    return (replace(a, coordinates=select(a.coordinates, _pullback(middle_left.coordinates, common))),
            replace(b, coordinates=select(b.coordinates, _pullback(middle_right.coordinates, common))))


def expression_links(events, operations):
    """Existing expression paths retain every independent participant cell."""
    groups = defaultdict(list)
    for identity, event in events.items():
        groups[(event.role_ref, event.source.node_ref, operations[identity].actor)].append(identity)
    for members in groups.values():
        paths = defaultdict(list)
        for identity in members:
            paths[events[identity].operation.site.expression_path].append(identity)
        for path, identities in paths.items():
            prefix = path[:-1]
            while prefix and prefix not in paths:
                prefix = prefix[:-1]
            for identity in identities:
                for parent in paths.get(prefix, ()):
                    yield identity, parent
        for value in paths.get(('value',), ()):
            for store in paths.get(('store',), ()):
                yield value, store


def identify_boundaries(plan, projected, work, operations):
    """Match tile anchors through ready data, then their boundary value slices."""
    from tilelang import tvm
    from ..expression_index import expression_children
    from ..operations import _op_name
    t = tvm.tirx
    events = {e.event_id: e for e in plan.events if e.event_id in operations}
    domains = {w.event_ref: w for w in work.events}
    incoming = defaultdict(list)
    for r in projected:
        if r.kind != 'empty': incoming[r.target].append(r)
    body = {i for i in events if domains[i].loop_ref is not None}
    once = set(events) - body
    node_order = {}
    def index_nodes(node):
        node_order[node.node_id] = len(node_order)
        for _, child in node.children:
            index_nodes(child)
    index_nodes(plan.prepared.root)
    def order(identity):
        return node_order[events[identity].source.node_ref]
    role_ranges = {}
    for identity in body:
        role = events[identity].role_ref
        lo, hi = role_ranges.get(role, (order(identity), order(identity)))
        role_ranges[role] = min(lo, order(identity)), max(hi, order(identity))
    source_storage = {}
    for e in events.values():
        for a in e.operation.site.accesses:
            if a.buffer is not None:
                source_storage[a.buffer.data] = a.storage_ref

    def fingerprint(identity, *, value=True):
        event, op = events[identity], operations[identity]
        axes = {a.variable: ('axis', a.execution, str(a.extent.value), n)
                for n, a in enumerate(reversed(event.operation.context.context.axes))
                if a.execution in ('parallel_element', 'serial_element')}
        def expr(x):
            if isinstance(x, t.BufferLoad):
                return ('load', source_storage.get(x.buffer.data, x.buffer.data), str(x.dtype),
                        tuple(expr(v) for v in x.indices))
            if isinstance(x, t.Var): return axes.get(x, ('var', x))
            if isinstance(x, (t.IntImm, t.FloatImm, t.StringImm)):
                return (type(x).__name__, str(x.dtype), str(x.value))
            return (type(x).__name__, _op_name(x) if isinstance(x,t.Call) else '',
                    tuple((label, expr(child)) for label,child in expression_children(x)))
        attrs = tuple((k,str(v)) for k,v in op.attributes
                      if k not in ('cost_policy','reuse_source','fused_into'))
        accesses = tuple((a.buffer,a.storage,a.mode,a.dtype,a.extents) for a in op.accesses)
        # Tile operands already have storage, geometry, flags and dtype facts.
        detail = expr(event.operation.site.expression) if op.family=='scalar' and value else None
        return (event.role_ref,op.actor,op.family,op.name,op.dtype,attrs,accesses,detail)

    def ready(identity):
        """Trace control predecessors to flips, then transaction data producers."""
        pending, seen, found = [(identity, None, (), frozenset())], set(), []
        target = operations[identity]
        while pending:
            current, suffix, path, visited = pending.pop()
            if current in visited:
                continue
            key = current, suffix, visited
            if key in seen: continue
            seen.add(key)
            visited = visited | {current}
            for wait in incoming[current]:
                if wait.source_domain is None or wait.target_domain is None:
                    continue
                pair = (wait.source_domain, wait.target_domain)
                pair = pair if suffix is None else compose_pairs(pair, suffix)
                if pair is None:
                    continue
                if wait.reason == 'barrier_wait_completion':
                    for arrival in incoming[wait.source]:
                        if arrival.reason != 'transaction_completion' or arrival.source not in operations:
                            continue
                        source = operations[arrival.source]
                        if not (_writes(source) & _reads(target)): continue
                        region_status = ready_region_status(source, target)
                        if region_status == 'disjoint': continue
                        combined = compose_pairs((arrival.source_domain, arrival.target_domain), pair)
                        if combined is None: continue
                        data, consumer = (d.coordinates for d in combined)
                        at_wait = compose_pairs((arrival.source_domain, arrival.target_domain),
                                                (wait.source_domain, wait.target_domain))
                        if at_wait is None: continue
                        wait_coordinates = select(at_wait[1].coordinates,
                            _pullback(at_wait[0].coordinates, data))
                        found.append(ReadyEvidence(source.source_id, data, consumer, current,
                            wait_coordinates, (arrival.relation_ref, wait.relation_ref, *path), region_status))
                elif wait.source in events and operations[wait.source].family in ('control','synchronization'):
                    pending.append((wait.source, pair, (wait.relation_ref, *path), visited))
        return tuple(found)

    core = [i for i in sorted(body) if operations[i].family=='gemm']
    signatures = defaultdict(list)
    for i in core: signatures[fingerprint(i)].append(i)
    anchors, findings, candidates, conflicts = {}, [], [], set()
    def record_into(table, match):
        if match.event_ref in conflicts:
            candidates.append((match.event_ref, (match.template_ref, match.schedule_round)))
            return
        previous = table.get(match.event_ref)
        if previous is not None and (previous.template_ref, previous.schedule_round) != (
                match.template_ref, match.schedule_round):
            findings.append((match.event_ref, 'boundary_ownership_ambiguous',
                             previous.template_ref, match.template_ref))
            candidates.append((match.event_ref, (previous, match)))
            table.pop(match.event_ref)
            conflicts.add(match.event_ref)
            return
        if previous is not None:
            match = replace(match, evidence=tuple(dict.fromkeys(previous.evidence+match.evidence)),
                            pending_checks=tuple(dict.fromkeys(previous.pending_checks+match.pending_checks)))
        table[match.event_ref] = match
    ready_cache = {i:ready(i) for i in core}
    for i in sorted(once):
        if operations[i].family!='gemm': continue
        options=[]
        for target in signatures[fingerprint(i)]:
            for boundary_ready in ready(i):
                point = boundary_ready.data_coordinates
                if point.count!=1:continue
                for body_ready in ready_cache[target]:
                    values, consumer = body_ready.data_coordinates, body_ready.consumer_coordinates
                    if (boundary_ready.producer_source != body_ready.producer_source or
                            values.count<2 or values.step!=consumer.step or
                            values.step!=body_ready.wait_coordinates.step):continue
                    offset=consumer.first-values.first
                    schedule=point.first+offset
                    wait_schedule = point.first + body_ready.wait_coordinates.first - values.first
                    d=domains[target]
                    low=min(x.first for x in d.coordinates);high=max(x.last for x in d.coordinates)
                    if schedule not in (low-1,high+1):continue
                    options.append((target,schedule,point.first,boundary_ready.wait_ref,body_ready.wait_ref,
                                    wait_schedule, boundary_ready.relations + body_ready.relations,
                                    ('access_region_equivalence',) if 'symbolic_region_pending' in (
                                        boundary_ready.region_status, body_ready.region_status) else ()))
        unique=defaultdict(list)
        for option in options:
            unique[option[:3]].append(option)
        candidates.append((i,tuple(unique)))
        if len(unique)==1:
            for target,schedule,data,wait,body_wait,wait_schedule,refs,pending_checks in next(iter(unique.values())):
                record_into(anchors, BoundaryMatch(i,target,schedule,data,'ready_data_coordinate',refs,pending_checks))
                record_into(anchors, BoundaryMatch(wait,body_wait,wait_schedule,data,'anchor_ready_wait',refs,pending_checks))
        elif options:
            findings.append((i,'boundary_anchor_ambiguous',tuple(unique)))

    # Normalization labels finite relations as "boundary". Recover the retained
    # P2 reason instead of treating every write/read conflict as value flow.
    raw_pairs = set()
    for boundary in getattr(plan, 'boundaries', ()):
        if any(reason[0] == 'local_RAW' for reason in boundary.reasons):
            raw_pairs.add((boundary.source, boundary.source_event,
                           boundary.target, boundary.target_event))
    for guarded in getattr(plan, 'relations', ()):
        edge = guarded.edge
        if any(reason[0] == 'local_RAW' for reason in edge.reasons):
            raw_pairs.add((edge.source, edge.source_event, edge.target, edge.target_event))
    # Data links only: do not use launch/WAR/WAW reachability as value ownership.
    forward, backward = defaultdict(set), defaultdict(set)
    def link(a,b):
        forward[a].add(b);backward[b].add(a)
    for r in projected:
        if r.kind=='empty' or r.source not in events or r.target not in events:continue
        raw = r.reason == 'local_RAW' or (r.reason in ('ordinary', 'boundary') and
            (r.source, r.source_event, r.target, r.target_event) in raw_pairs)
        if raw and _writes(operations[r.source]) & _reads(operations[r.target]):
            link(r.source,r.target)
    for source, target in expression_links(events, operations):
        link(source, target)

    def reachable(seed,graph,allowed):
        seen,pending=set(),[seed]
        while pending:
            i=pending.pop()
            for j in graph[i]:
                if j in allowed and j not in seen:seen.add(j);pending.append(j)
        return seen

    matches=dict(anchors)
    def record(match):
        record_into(matches, match)
    numeric_keys=defaultdict(list)
    for i in sorted(body):numeric_keys[fingerprint(i)].append(i)
    for i,anchor in tuple(anchors.items()):
        if operations[i].family!='gemm':continue
        d=domains[anchor.template_ref]
        first=min(x.first for x in d.coordinates)
        before=anchor.schedule_round<first
        lo, hi = role_ranges[events[i].role_ref]
        # Boundary provenance cannot travel through the main loop or into the
        # opposite boundary via conservative once-to-once RAW candidates.
        allowed={j for j in once if events[j].role_ref==events[i].role_ref
                 and (order(j) < lo if before else order(j) > hi)
                 and (order(j) >= order(i) if before else order(j) <= order(i))}
        owned=reachable(i,forward if before else backward,allowed)
        # Match value expressions uniquely inside this role. Actual definition
        # slices exclude tail normalization even when its expression looks equal.
        for j in sorted(owned):
            choices=numeric_keys[fingerprint(j)]
            if len(choices)==1:
                record(BoundaryMatch(j,choices[0],anchor.schedule_round,anchor.data_tile_round,
                                     'anchor_value_slice',(i,),anchor.pending_checks))
            else:
                candidates.append((j,tuple(choices)))
        # A group wait matches its retired operation, not the wait's parameter.
        for r in projected:
            if r.source!=i or r.reason!='WGMMA_group_retirement':continue
            peers=[(v.target, v.target_domain.coordinates.first-v.source_domain.coordinates.first)
                   for v in projected if v.source==anchor.template_ref and
                   v.reason=='WGMMA_group_retirement' and v.target in body and
                   not v.issues and v.source_domain is not None and v.target_domain is not None and
                   v.source_domain.coordinates.count == v.target_domain.coordinates.count and
                   v.source_domain.coordinates.step == v.target_domain.coordinates.step]
            peers=tuple(dict.fromkeys(peers))
            if r.target in once and len(peers)==1:
                target, delta = peers[0]
                record(BoundaryMatch(r.target,target,anchor.schedule_round+delta,
                    anchor.data_tile_round,'retired_anchor',(r.relation_ref,),anchor.pending_checks))
    # Each recurring tile family must account for its original plus boundary
    # invocations. This determines a count; it is not max(role.extent).
    counts=[]
    for target in core:
        extras=[m for m in matches.values() if m.template_ref==target]
        coords={m.schedule_round for m in extras}
        recurrent=domains[target].coordinates
        if any(any(s.first<=v<=s.last and (s.count==1 or (v-s.first)%s.step==0)
                   for s in recurrent) for v in coords):
            findings.append((target,'boundary_coordinate_duplicates_body'));continue
        counts.append(sum(s.count for s in recurrent)+len(coords))
    count=counts[0] if anchors and counts and len(set(counts))==1 and not findings else None
    return BoundaryAlignment(tuple(matches.values()),count,tuple(findings),tuple(candidates))
