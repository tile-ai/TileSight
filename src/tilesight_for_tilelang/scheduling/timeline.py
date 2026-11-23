"""Deterministic finite event simulation with shared, offset-aware resources.

Edges are templates, never expanded into an iterations-times-edges graph.
Start means logical launch; execution can wait for a resource after launch.
Done depends on actual execution, not on launch plus nominal latency.
"""
from dataclasses import dataclass
from collections import defaultdict
from heapq import heappop, heappush
from itertools import count
from math import isfinite
from time import monotonic


@dataclass(frozen=True)
class Reservation:
    resource: str
    duration: float
    offset: float = 0.0


@dataclass(frozen=True)
class Operation:
    identity: str
    actor: str
    latency: float
    resources: tuple = ()


@dataclass(frozen=True)
class Dependency:
    source: str
    target: str
    source_event: str = 'done'
    target_event: str = 'start'
    distance: int = 0
    lag: float = 0.0


@dataclass(frozen=True)
class Execution:
    operation: str
    iteration: int
    launch: float
    execute: float
    done: float


@dataclass(frozen=True)
class Timeline:
    total: float
    executions: tuple
    reservations: tuple
    clipped_dependencies: int
    policy: str = 'finite_fifo_ready_v1'


class TimelineError(ValueError):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(code + ': ' + detail)


class Calendar:
    """Exclusive intervals, including reservations whose offsets are in the future."""
    def __init__(self):
        self.intervals = defaultdict(list)

    def earliest(self, uses, now):
        # Finished reservations can never constrain a later scheduling decision.
        for use in uses:
            rows = self.intervals[use.resource]
            while rows and rows[0][1] <= now:
                rows.pop(0)
        candidate = now
        while True:
            moved = candidate
            for use in uses:
                if use.duration == 0:
                    continue
                for start, end in self.intervals[use.resource]:
                    if end <= candidate + use.offset:
                        continue
                    if start >= candidate + use.offset + use.duration:
                        break
                    moved = max(moved, end - use.offset)
            if moved == candidate:
                return candidate
            candidate = moved

    def reserve(self, uses, at):
        from bisect import insort
        for use in uses:
            if use.duration:
                insort(self.intervals[use.resource],
                       (at + use.offset, at + use.offset + use.duration))


def simulate(operations, dependencies, iterations, *, timeout_s=120.0):
    """Simulate an explicitly bounded region. Outside-domain edges are boundary cuts.

    The caller owns the already solved serial entry/exit regions. No missing
    barrier contributions or actor order are invented here. Operation IDs give
    only a deterministic arbitration tie-break, never an implicit dependency.
    """
    operations = tuple(sorted(operations, key=lambda op: op.identity))
    dependencies = tuple(dependencies)
    identities = {op.identity: i for i, op in enumerate(operations)}
    if len(identities) != len(operations):
        raise ValueError('duplicate operation ID')
    if not isinstance(iterations, int) or isinstance(iterations, bool) or iterations < 0:
        raise ValueError('iterations must be a nonnegative integer')
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError('timeout_s must be positive and finite')
    for op in operations:
        if not isfinite(op.latency) or op.latency < 0:
            raise ValueError('invalid operation latency')
        names = set()
        for use in op.resources:
            if use.resource in names:
                raise ValueError('duplicate exclusive resource in one operation')
            names.add(use.resource)
            if (not isfinite(use.duration) or not isfinite(use.offset) or
                    min(use.duration, use.offset) < 0 or
                    use.offset + use.duration > op.latency + 1e-15):
                raise ValueError('invalid reservation or reservation exceeds completion')
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for edge in dependencies:
        if edge.source_event not in ('start', 'done') or edge.target_event not in ('start', 'done'):
            raise ValueError('unknown dependency endpoint')
        if not isinstance(edge.distance, int) or isinstance(edge.distance, bool) or not isfinite(edge.lag) or edge.lag < 0:
            raise ValueError('invalid dependency distance or lag')
        source, target = identities[edge.source], identities[edge.target]
        incoming[target, edge.target_event].append((source, edge.distance, edge.lag))
        outgoing[source, edge.source_event].append((target, edge.target_event, edge.distance, edge.lag))
    n = len(operations)
    calendar = Calendar()
    # Instances are instantiated on demand; source-free roots are seeded below.
    states, events, serial = {}, [], count()
    traces = []
    clipped = sum(min(iterations, abs(edge.distance)) for edge in dependencies)
    deadline = monotonic() + timeout_s

    def state(i, k):
        key = (i, k)
        if key not in states:
            counts = {kind: sum(0 <= k - d < iterations for _, d, _ in incoming[i, kind])
                      for kind in ('start', 'done')}
            states[key] = dict(counts, start_time=0., done_time=0., launch=None,
                               execute=None, done_at=None, finished=False, scheduled=set())
        return states[key]

    def enqueue(at, kind, i, k, ticket=None):
        heappush(events, (at, 1 if kind == 'execute' else 0,
                          next(serial) if ticket is None else ticket, kind, i, k))

    def ready(i, k, kind):
        st = state(i, k)
        if st[kind] or kind in st['scheduled'] or (kind == 'done' and not st['finished']):
            return
        st['scheduled'].add(kind)
        enqueue(st[kind + '_time'], kind, i, k)

    # Root discovery does not allocate states for blocked operations or edges.
    for k in range(iterations):
        for i in range(n):
            if not any(0 <= k - d < iterations for _, d, _ in incoming[i, 'start']):
                ready(i, k, 'start')
        if k % 128 == 0 and monotonic() > deadline:
            raise TimelineError('timeline_timeout', 'root discovery exceeded time budget')
    finished_count = 0
    steps = 0
    while events:
        at, _, ticket, kind, i, k = heappop(events)
        st, op = state(i, k), operations[i]
        steps += 1
        if steps % 2048 == 0 and monotonic() > deadline:
            raise TimelineError('timeline_timeout', 'event simulation exceeded time budget')
        if kind == 'execute':
            earliest = calendar.earliest(op.resources, at)
            if earliest > at:
                enqueue(earliest, kind, i, k, ticket)
                continue
            calendar.reserve(op.resources, at)
            st['execute'] = at
            for use in op.resources:
                if use.duration:
                    traces.append((op.identity, k, use.resource, at + use.offset, use.duration))
            enqueue(at + op.latency, 'finish', i, k)
            continue
        if kind == 'finish':
            st['finished'] = True
            st['done_time'] = max(st['done_time'], at)
            ready(i, k, 'done')
            continue
        if kind == 'start':
            st['launch'] = at
            enqueue(at, 'execute', i, k)
        else:
            st['done_at'] = at
            finished_count += 1
        for target, endpoint, distance, lag in outgoing[i, kind]:
            target_k = k + distance
            if not 0 <= target_k < iterations:
                continue
            dst = state(target, target_k)
            dst[endpoint] -= 1
            dst[endpoint + '_time'] = max(dst[endpoint + '_time'], at + lag)
            ready(target, target_k, endpoint)
    if finished_count != n * iterations:
        pending = [(operations[i].identity, k, st['start'], st['done'])
                   for (i, k), st in states.items() if st['done_at'] is None][:8]
        raise TimelineError('timeline_deadlock',
                            '%d/%d completed; blocked examples %r' % (finished_count, n * iterations, pending))
    executions = tuple(Execution(operations[i].identity, k, st['launch'], st['execute'], st['done_at'])
                       for (i, k), st in sorted(states.items(), key=lambda row: (row[0][1], row[0][0])))
    return Timeline(max((e.done for e in executions), default=0.), executions, tuple(traces), clipped)
