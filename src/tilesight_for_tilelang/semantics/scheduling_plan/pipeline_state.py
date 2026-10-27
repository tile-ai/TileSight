"""Forward single-iteration memory state, independent of the emitted graph.

Caller establishes traversal direction and supplies operation-owned accesses.
This module neither orders participant branches nor closes the loop recurrence.
"""
from dataclasses import dataclass, replace

from .access_regions.geometry import intersect_regions, subtract_region
from .conservative.contracts import MemoryRelation
from .conservative.policy import decide_dependency, decide_occurrence


@dataclass(frozen=True)
class EventEdge:
    source: str
    source_event: str
    target: str
    target_event: str
    distance: int
    reasons: tuple  # (kind, precise|conservative, evidence reference)
    decisions: tuple = ()  # Shared policy provenance; does not change edge identity.


class EventEdges:
    """Finite key-based deduplication; adding an edge never traverses edges."""
    def __init__(self):
        self._edges = {}
        self._decisions = {}

    def add(self, source, target, *, kind, evidence='', source_event='done',
            target_event='start', distance=0, interpretation='precise', decision=None):
        if decision is not None:
            if decision.disposition != 'emit':
                raise ValueError('unresolved decisions cannot emit edges')
            if decision.distance is not None and decision.distance != distance:
                raise ValueError('decision distance differs from edge distance')
            interpretation = decision.interpretation
        if source_event not in ('start', 'done') or target_event != 'start':
            raise ValueError('events must be source start/done to target start')
        if type(distance) is not int or distance < 0:
            raise ValueError('ordinal distance must be a nonnegative integer')
        if interpretation not in ('precise', 'conservative'):
            raise ValueError('unknown interpretation')
        if source == target and distance == 0:
            return
        key = (source, source_event, target, target_event, distance)
        self._edges.setdefault(key, set()).add((kind, interpretation, evidence))
        if decision is not None and interpretation == 'conservative':
            self._decisions.setdefault(key, set()).add(decision)

    def snapshot(self):
        return tuple(EventEdge(*key, tuple(sorted(reasons)), tuple(sorted(
            self._decisions.get(key, ()), key=lambda d: (d.rule_id, d.reason))))
            for key, reasons in self._edges.items())

    def extend(self, relations):
        for edge in relations:
            for kind, interpretation, evidence in edge.reasons:
                self.add(edge.source, edge.target, source_event=edge.source_event,
                         target_event=edge.target_event, distance=edge.distance,
                         kind=kind, interpretation=interpretation, evidence=evidence)
            key = (edge.source, edge.source_event, edge.target, edge.target_event, edge.distance)
            if key in self._edges:
                self._decisions.setdefault(key, set()).update(edge.decisions)


@dataclass(frozen=True)
class MemoryUse:
    region: object
    access_ref: str
    definite: bool = True  # Source-semantic certainty; independent of adopted occurrence.
    modeled_occurrence: bool | None = None
    assumptions: tuple = ()

    @property
    def occurs(self):
        return decide_occurrence(self.definite, self.modeled_occurrence).occurs


@dataclass(frozen=True)
class MemoryRecord:
    endpoint: str
    use: MemoryUse


@dataclass(frozen=True)
class IterationFrontier:
    """One symbolic round, NOT the complete-loop boundary product."""
    incoming_reads: tuple
    first_writes: tuple
    outgoing_writes: tuple
    outstanding_reads: tuple
    findings: tuple
    cross_round_status: str = 'not_run'


class ForwardMemoryState:
    def __init__(self, edges=None, *, equal_symbols=()):
        self.edges = edges if edges is not None else EventEdges()
        self.equal_symbols = frozenset(equal_symbols)
        self._writes, self._reads = {}, {}
        self._incoming, self._first_writes = [], []
        self._findings, self._processed = set(), set()

    def _related(self, table, storage):
        if storage is None:
            return tuple(record for values in table.values() for record in values)
        return (*table.get(storage, ()), *table.get(None, ()))

    def _remaining(self, region, records):
        pieces = (region,)
        for record in records:
            if record.use.occurs:
                pieces = tuple(piece for old in pieces for piece in subtract_region(
                    old, record.use.region, equal_symbols=self.equal_symbols))
        return pieces

    def _relate(self, source, target, use, kind):
        overlap = intersect_regions(source.use.region, use.region, equal_symbols=self.equal_symbols)
        if overlap.status == 'empty':
            return
        decision = decide_dependency(MemoryRelation(
            overlap.status == 'exact', source.use.definite, use.definite,
            overlap.reason if overlap.status == 'unknown' else 'memory access source certainty'))
        self.edges.add(source.endpoint, target, kind=kind,
            decision=decision,
            evidence=source.use.access_ref + ' -> ' + use.access_ref)
        if overlap.status == 'unknown':
            self._findings.add((source.endpoint, target, overlap.reason))

    def _overwrite(self, table, use):
        if not use.occurs:
            return
        keys = tuple(table) if use.region.storage is None else (use.region.storage, None)
        for key in keys:
            if key not in table:
                continue
            table[key] = [replace(record, use=replace(record.use, region=piece))
                for record in table[key]
                for piece in subtract_region(record.use.region, use.region, equal_symbols=self.equal_symbols)]
            if not table[key]:
                del table[key]

    def process(self, endpoint, *, reads=(), writes=()):
        """One operation: reads before writes, without adding any launch edges."""
        if endpoint in self._processed:
            raise ValueError('operation instance processed twice: ' + endpoint)
        self._processed.add(endpoint)
        for use in reads:
            if any(d.extent == 0 for d in use.region.dimensions):
                continue
            writers = self._related(self._writes, use.region.storage)
            for writer in writers:
                self._relate(writer, endpoint, use, 'RAW')
            self._incoming.extend(MemoryRecord(endpoint, replace(use, region=piece))
                for piece in self._remaining(use.region, writers))
            self._reads.setdefault(use.region.storage, []).append(MemoryRecord(endpoint, use))
        for use in writes:
            if any(d.extent == 0 for d in use.region.dimensions):
                continue
            writers = self._related(self._writes, use.region.storage)
            readers = self._related(self._reads, use.region.storage)
            self._first_writes.extend(MemoryRecord(endpoint, replace(use, region=piece))
                for piece in self._remaining(use.region, writers))
            for writer in writers:
                self._relate(writer, endpoint, use, 'WAW')
            for reader in readers:
                self._relate(reader, endpoint, use, 'WAR')
            self._overwrite(self._writes, use)
            self._overwrite(self._reads, use)
            self._writes.setdefault(use.region.storage, []).append(MemoryRecord(endpoint, use))

    def snapshot(self):
        return IterationFrontier(tuple(self._incoming), tuple(self._first_writes),
            tuple(record for values in self._writes.values() for record in values),
            tuple(record for values in self._reads.values() for record in values),
            tuple(sorted(self._findings)))

    def fork(self):
        child = ForwardMemoryState(self.edges, equal_symbols=self.equal_symbols)
        child._writes = {key: list(items) for key, items in self._writes.items()}
        child._reads = {key: list(items) for key, items in self._reads.items()}
        child._incoming, child._first_writes = list(self._incoming), list(self._first_writes)
        child._findings, child._processed = set(self._findings), set(self._processed)
        return child

    def join(self, branches):
        """Join possible exits, without using any branch's exit as another's entry."""
        if not branches:
            return
        def merge(tables):
            union = tuple(dict.fromkeys(record for table in tables for record in table))
            return [record if all(record in table for table in tables) else
                    replace(record, use=replace(record.use, definite=False, modeled_occurrence=False)) for record in union]
        for attr in ('_writes', '_reads'):
            tables = [getattr(branch, attr) for branch in branches]
            keys = dict.fromkeys(key for table in tables for key in table)
            setattr(self, attr, {key: merge([table.get(key, ()) for table in tables]) for key in keys})
        self._incoming = merge([branch._incoming for branch in branches])
        self._first_writes = merge([branch._first_writes for branch in branches])
        self._findings = set().union(*(branch._findings for branch in branches))
        self._processed = set().union(*(branch._processed for branch in branches))
