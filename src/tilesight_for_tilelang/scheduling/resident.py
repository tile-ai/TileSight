"""Finite CTA templates and explicit resident groups, after oracle cost binding.

This layer consumes public Program structure and bound timings only. It never
recomputes work, dependency, occupancy, or traffic. A wave consists of independent
SMs; each SM shares its resource calendar among its resident CTA copies.
"""
from dataclasses import replace
from time import monotonic

from .timeline import Dependency, Operation, Reservation, TimelineError, simulate


POLICY = 'resident_cta_groups_v1'


def pipeline_edges(pipeline):
    edges = [Dependency(e.source.op_id, e.target.op_id, e.source.kind,
                        e.target.kind, e.distance, e.lag_s)
             for e in (*pipeline.dependencies, *pipeline.carries)]
    for actor in pipeline.actors:
        for i, (a, offset_a) in enumerate(actor.sequence):
            b, offset_b = actor.sequence[(i + 1) % len(actor.sequence)]
            edges.append(Dependency(a, b, 'start' if actor.order == 'issue' else 'done',
                distance=int(i + 1 == len(actor.sequence)) + offset_b - offset_a))
    buffers = {b.name: b for b in pipeline.buffers}
    for slot in pipeline.buffer_slots:
        capacity = slot.capacity if slot.capacity is not None else buffers[slot.buffer].slots
        edges.append(Dependency(slot.release.op_id, slot.acquire.op_id,
                                slot.release.kind, slot.acquire.kind, capacity))
    return tuple(dict.fromkeys(edges))


def cta_template(body, bound, *, timeout_s):
    """Preserve serial boundaries; instantiate only explicitly finite loop bodies.

    A pipeline's out-of-domain endpoints have the same boundary cuts as the
    existing finite provider. Entry/exit gates belong to this CTA, not the SM.
    """
    from tilesight.modeling.program.contract import Loop, Pipeline, Sequence, is_op
    operations, edges = [], []
    trips = dict(bound.binding.trip_counts)
    deadline = monotonic() + timeout_s
    clipped = 0

    def gate(name):
        operations.append(Operation(name, 'boundary', 0.))
        return name

    def emit(op, name):
        timing = bound.cost(op.op_id).timing
        operations.append(Operation(name, op.actor, timing.latency,
            tuple(Reservation(r.resource, r.service_time, r.offset) for r in timing.resources)))
        return name

    def walk(node, path):
        nonlocal clipped
        if monotonic() > deadline:
            raise TimelineError('timeline_timeout', 'CTA template construction exceeded time budget')
        if is_op(node):
            name = emit(node, path + '/' + node.op_id)
            return name, name
        entry, exit = gate(path + '/entry'), gate(path + '/exit')
        if isinstance(node, Sequence):
            previous = entry
            for i, child in enumerate(node.children):
                first, last = walk(child, path + '/s' + str(i))
                edges.append(Dependency(previous, first))
                previous = last
            edges.append(Dependency(previous, exit))
        elif isinstance(node, Loop):
            previous = entry
            if node.prologue is not None:
                first, previous = walk(node.prologue, path + '/prologue')
                edges.append(Dependency(entry, first))
            n = trips[node.loop_id]
            if isinstance(node.body, Pipeline):
                for i in range(n):
                    if monotonic() > deadline:
                        raise TimelineError('timeline_timeout', 'pipeline instantiation exceeded time budget')
                    for op in node.body.ops:
                        name = emit(op, path + '/body/' + op.op_id + '@' + str(i))
                        edges.extend((Dependency(previous, name), Dependency(name, exit)))
                for edge in pipeline_edges(node.body):
                    clipped += min(n, abs(edge.distance))
                    for i in range(n):
                        j = i + edge.distance
                        if 0 <= j < n:
                            edges.append(replace(edge,
                                source=path + '/body/' + edge.source + '@' + str(i),
                                target=path + '/body/' + edge.target + '@' + str(j), distance=0))
                if n == 0:
                    edges.append(Dependency(previous, exit))
                previous = exit
                if node.epilogue is not None:
                    # The pipeline completion gate precedes its epilogue.
                    first, last = walk(node.epilogue, path + '/epilogue')
                    edges.append(Dependency(previous, first))
                    return entry, last
            else:
                for i in range(n):
                    first, last = walk(node.body, path + '/i' + str(i))
                    edges.append(Dependency(previous, first))
                    previous = last
                if node.epilogue is not None:
                    first, last = walk(node.epilogue, path + '/epilogue')
                    edges.append(Dependency(previous, first))
                    previous = last
                edges.append(Dependency(previous, exit))
        else:
            raise TypeError('unsupported public Program region: ' + type(node).__name__)
        return entry, exit

    entry, exit = walk(body, 'cta')
    return tuple(operations), tuple(edges), entry, exit, clipped


def simulate_group(templates, *, timeout_s):
    operations, edges = [], []
    for i, (ops, deps, _entry, _exit, _clipped) in enumerate(templates):
        prefix = 'cta%04d/' % i
        operations.extend(replace(op, identity=prefix + op.identity, actor=prefix + op.actor)
                          for op in ops)
        edges.extend(replace(e, source=prefix + e.source, target=prefix + e.target) for e in deps)
    return simulate(operations, edges, 1, timeout_s=timeout_s)


def schedule_resident_groups(*, launch, group_sequence, wave, slots, bind_single,
                             original, tail_policy, timeout_s, records):
    """Return a launch SpatialResult before launch/host overhead is added.

    Approximation: barriered waves, contiguous CTA assignment to SMs, FIFO
    arbitration within an SM. Device bandwidth is partitioned among active SMs.
    No cross-CTA synchronization or cross-SM resource calendar is synthesized.
    """
    from tilesight.modeling.program.contract import Persistent
    from tilesight.modeling.program.spatial import SpatialResult
    if wave.residency == 1:
        return original
    if isinstance(launch.scheduler, Persistent) or any(x != 1 for x in launch.cluster):
        records.append(dict(kind='resident_dispatch', policy=POLICY, launch=launch.name,
            applied=False, reason='persistent_dispatch_or_cluster_uses_existing_spatial_model'))
        return original
    started = monotonic()
    templates, groups = {}, {}
    total = len(group_sequence)
    residency = wave.residency
    completion = [0.] * min(slots, total)
    elapsed, waves, critical_unit, critical_group = 0., 0, None, None

    def remaining():
        value = timeout_s - (monotonic() - started)
        if value <= 0:
            raise TimelineError('timeline_timeout', 'resident dispatch exceeded time budget')
        return value

    for begin in range(0, total, slots):
        remaining()
        ids = group_sequence[begin:begin + slots]
        active = min(wave.active_sms, (len(ids) + residency - 1) // residency)
        priced_active = active if tail_policy == 'tail_active_sms' else wave.active_sms
        finishes = []
        for offset in range(0, len(ids), residency):
            members = tuple(ids[offset:offset + residency])
            key = (priced_active, members)
            if key not in groups:
                copies = []
                for group_id in members:
                    tkey = (priced_active, group_id)
                    if tkey not in templates:
                        bound = bind_single(group_id, priced_active)
                        templates[tkey] = cta_template(launch.body, bound, timeout_s=remaining())
                    copies.append(templates[tkey])
                result = simulate_group(copies, timeout_s=remaining())
                done = {e.operation: e.done for e in result.executions}
                exits = tuple(done['cta%04d/' % i + template[3]] for i, template in enumerate(copies))
                groups[key] = result.total, exits
                records.append(dict(kind='resident_group', policy=POLICY, launch=launch.name,
                    work_group_ids=members, active_sms=priced_active, resident_ctas=len(members),
                    total=result.total, cta_completion_s=exits,
                    operation_instances=len(result.executions),
                    reservation_count=len(result.reservations),
                    clipped_dependencies=sum(t[4] for t in copies),
                    cost_residency=1, resource_scope='shared_per_sm',
                    dispatch='barriered_waves_contiguous_ctas',
                    fixed_latency='oracle_rebound_not_divided'))
            duration, exits = groups[key]
            finishes.append(duration)
            for i, end in enumerate(exits):
                completion[offset + i] = elapsed + end
        longest = max(finishes)
        critical_sm = finishes.index(longest)
        members = tuple(ids[critical_sm * residency:(critical_sm + 1) * residency])
        exits = groups[priced_active, members][1]
        critical_local = exits.index(max(exits))
        critical_unit = begin + critical_sm * residency + critical_local
        critical_group = group_sequence[critical_unit]
        elapsed += longest
        waves += 1
    return SpatialResult(kernel_body_s=elapsed, slot_completion_s=tuple(completion),
        critical_unit=critical_unit, critical_group=critical_group, waves=waves,
        tail_work_units=total % slots, scope='resident_cta_groups', scheduler=POLICY,
        timeline_complete=False)
