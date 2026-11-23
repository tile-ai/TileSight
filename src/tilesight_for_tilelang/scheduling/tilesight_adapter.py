"""Versioned provider for TileSight's post-cost, pre-search region boundary."""
from dataclasses import asdict
from hashlib import sha256
import json
from .timeline import Dependency, Operation, Reservation, simulate


class TimelineProvider:
    contract_version = 1

    def __init__(self, program, *, timeout_s=120.0):
        self.timeout_s = timeout_s
        self.records = []
        self.pipelines = {}
        for launch in program.launches:
            for loop in launch.loops():
                body = loop.body
                if not hasattr(body, 'actors'):
                    continue
                if loop.boundary_anchor_op is not None or loop.ii_mode not in ('inherit', 'resource_ii', 'periodic_best'):
                    raise ValueError('event_timeline does not consume periodic anchor or worst-case overrides')
                key = (loop.loop_id, frozenset(op.op_id for op in body.ops))
                if key in self.pipelines and self.pipelines[key] != body:
                    raise ValueError('ambiguous pipeline identity across launches')
                if body.resource_orders or any(actor.resource is not None for actor in body.actors):
                    raise ValueError('event_timeline does not consume periodic resource-order overrides')
                if any(op.reads or op.writes for op in body.ops):
                    raise ValueError('event_timeline requires explicit dependencies, not automatic buffer-flow inference')
                self.pipelines[key] = body

    def canonical(self):
        return dict(backend='event_timeline', contract_version=self.contract_version,
                    policy='finite_fifo_ready_v1', timeout_s=self.timeout_s,
                    boundary='finite_domain_with_serial_entry_exit', queue_capacity='unbounded')

    def evaluate(self, region, path, context, prologue, epilogue):
        # This hook runs before PeriodicDAG lowering and lower-bound/search work.
        from tilesight.modeling.regions import phase_regions
        from tilesight.modeling.native_executor import RegionEvaluation, ResourceTraceEntry, _evaluate, _shift_trace
        leaves = phase_regions(region.body)
        key = (region.periodic_axis.loop_name, frozenset(leaf.phase.name for leaf in leaves))
        pipeline = self.pipelines[key]
        operations = []
        for leaf in leaves:
            timing = context.resolver.resolve(leaf.phase)
            operations.append(Operation(leaf.phase.name, leaf.phase.actor, timing.latency,
                tuple(Reservation(r.resource, r.service_time, r.offset) for r in timing.resources)))
        edges = [Dependency(e.source.op_id, e.target.op_id, e.source.kind,
                            e.target.kind, e.distance, e.lag_s)
                 for e in (*pipeline.dependencies, *pipeline.carries)]
        for actor in pipeline.actors:
            # Only explicitly declared order. Empty sequence means no extra order.
            for index, (a, offset_a) in enumerate(actor.sequence):
                b, offset_b = actor.sequence[(index + 1) % len(actor.sequence)]
                wraps = int(index + 1 == len(actor.sequence))
                edges.append(Dependency(a, b, 'start' if actor.order == 'issue' else 'done',
                                        distance=wraps + offset_b - offset_a))
        buffers = {b.name: b for b in pipeline.buffers}
        for slot in pipeline.buffer_slots:
            capacity = slot.capacity if slot.capacity is not None else buffers[slot.buffer].slots
            edges.append(Dependency(slot.release.op_id, slot.acquire.op_id,
                                    slot.release.kind, slot.acquire.kind, capacity))
        result = simulate(operations, tuple(dict.fromkeys(edges)), region.trip_count, timeout_s=self.timeout_s)
        digest = sha256(json.dumps(dict(operations=[asdict(o) for o in operations],
            edges=[asdict(e) for e in edges], iterations=region.trip_count,
            policy=self.canonical()), sort_keys=True).encode()).hexdigest()
        binding = context.resolver.oracle.binding
        self.records.append(dict(region=path, input_digest=digest,
            binding_context_id=binding.binding_context_id, work_group_id=binding.group_id,
            wave=binding.wave.canonical(), cache_scenario=binding.cache_scenario,
            **asdict(result)))
        body = _evaluate(region.body, path + '/body', context, inside_periodic_body=True)
        trace = tuple(ResourceTraceEntry(path=path + '/body/' + op, phase=op, resource=resource,
                    offset_s=prologue.total_s + start, service_time_s=duration)
                    for op, _iteration, resource, start, duration in result.reservations)
        total = prologue.total_s + result.total + epilogue.total_s
        return RegionEvaluation(name=region.name, kind='loop', total_s=total,
            first_s=total, steady_s=0., drain_s=0., strategy='event_timeline_finite',
            estimate_scope='finite_fifo_schedule', trip_count=region.trip_count,
            children=(prologue, body, epilogue),
            resource_trace=prologue.resource_trace + trace +
                _shift_trace(epilogue.resource_trace, prologue.total_s + result.total),
            operation_trace=tuple((e.operation, e.iteration, e.launch, e.execute, e.done)
                                  for e in result.executions),
            diagnostics=('event_timeline: finite FIFO; zero-cost logical enqueue; unbounded queues',
                         'event_timeline: outside-domain dependency endpoints are serial-boundary cuts',
                         'event_timeline input_digest=' + digest))


def analyze(program, ts, arch, *, options, context=None, schedule_backend='tilesight', timeline_options=None):
    if schedule_backend == 'tilesight':
        if timeline_options:
            raise ValueError('timeline_options requires event_timeline')
        return ts.sight.analyze(program, arch, options=options, context=context), ()
    if schedule_backend != 'event_timeline':
        raise ValueError('unknown schedule backend: ' + schedule_backend)
    from tilesight.modeling.program import analysis
    if getattr(analysis, 'REGION_SCHEDULE_PROVIDER_VERSION', None) != 1:
        raise ValueError('event_timeline requires the pinned region-provider integration checkout; '
                         'run tools/prepare_timeline_backend.py')
    defaults = ts.sight.Options()
    for field in ('search_config', 'periodic_topology_trials', 'periodic_topology_seed',
                  'boundary_policy', 'unroll_threshold', 'max_finite_iterations'):
        if getattr(options, field) != getattr(defaults, field):
            raise ValueError('event_timeline does not consume search-only option: ' + field)
    if options.ii_mode not in ('resource_ii', 'periodic_best'):
        raise ValueError('event_timeline does not consume a periodic worst-case selection')
    provider = TimelineProvider(program, **(timeline_options or {}))
    result = ts.sight.analyze(program, arch, options=options, context=context, schedule_provider=provider)
    return result, tuple(provider.records)
