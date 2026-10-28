"""Independent P3 zero-distance state. No P2 inference or graph searches."""
from dataclasses import replace

from ...dependency_pass.geometry import subtract
from ..access_regions.geometry import intersect_regions, subtract_region
from ..conservative.contracts import MemoryRelation, IssueRelation
from ..conservative.policy import decide_dependency
from .contracts import Boundary, Relation


def unique(values):
    return list(dict.fromkeys(values))


def storage_index(effects):
    index = {}
    for effect in effects:
        index.setdefault(effect.region.storage, []).append(effect)
    return index


def related(index, effect):
    storage = effect.region.storage
    return ([e for values in index.values() for e in values] if storage is None else
            [*index.get(storage, ()), *index.get(None, ())])


class SegmentState:
    def __init__(self, equal_symbols=()):
        self.equal_symbols = equal_symbols
        self.writes, self.reads, self.incoming, self.overwrites = [], [], [], []
        self.first, self.last = [], []
        self.relations, self.diagnostics, self.assumptions = [], [], []
        self.pending, self.unknown = [], []
        self.ordinary_memory, self.releases = [], []

    def clone(self):
        other = SegmentState(self.equal_symbols)
        for name, value in vars(self).items():
            setattr(other, name, list(value) if isinstance(value, list) else value)
        return other

    def add(self, source, target, kind, *, source_event='done', conservative=False,
            reason='', basis='source_requirement'):
        if source != target:
            self.relations.append(Relation(source, target, kind, source_event,
                                           conservative=conservative, reason=reason, basis=basis))

    def relate(self, before, after, kind):
        common = intersect_regions(before.region, after.region, equal_symbols=self.equal_symbols)
        if common.status == 'empty':
            return
        decision = decide_dependency(MemoryRelation(common.status == 'exact', before.definite,
            after.definite, common.reason or 'region overlap in established source order'))
        assumed = decision.interpretation == 'conservative'
        self.add(before.endpoint, after.endpoint, kind, conservative=assumed, reason=decision.reason,
                 basis='modeled_boundary_requirement' if before.domain or after.domain else 'source_requirement')
        if assumed:
            self.assumptions.append((before.endpoint, after.endpoint, decision.rule_id, decision.reason))

    def remaining(self, effect, writes):
        pieces = [effect]
        for write in writes:
            if write.definite:
                pieces = [replace(piece, region=r) for piece in pieces
                          for r in subtract_region(piece.region, write.region, equal_symbols=self.equal_symbols)]
        return pieces

    def memory(self, reads, writes):
        writers = storage_index(self.writes)
        for read in reads:
            for write in related(writers, read):
                self.relate(write, read, 'RAW')
            self.incoming.extend(self.remaining(read, related(writers, read)))
            self.reads.append(read)
        for write in writes:
            for previous in related(storage_index(self.writes), write):
                self.relate(previous, write, 'WAW')
            for read in related(storage_index(self.reads), write):
                self.relate(read, write, 'WAR')
            self.writes = [part for old in self.writes for part in self.remaining(old, (write,))]
            self.reads = [part for old in self.reads for part in self.remaining(old, (write,))]
            self.writes.append(write)
            if write.definite:
                self.overwrites.append(write)

    def issue(self, entries, exits, domain):
        if not entries or domain.empty:
            return
        remaining = [domain]
        updated = []
        for previous, old in self.last:
            decision = decide_dependency(IssueRelation(old, domain, reason='sequential statement issuer overlap'))
            if decision.disposition == 'emit':
                for source in previous:
                    for target in entries:
                        self.add(source, target, 'issue_order', source_event='start',
                                 conservative=decision.interpretation == 'conservative', reason=decision.rule_id)
            comparable = old.frame == domain.frame and old.box is not None and domain.box is not None
            if comparable and len(old.box.bounds) == len(domain.box.bounds):
                if old.definite:
                    remaining = [replace(d, box=b, full_cta=False) for d in remaining
                                 for b in subtract(d.box, old.box)]
                boxes = subtract(old.box, domain.box) if domain.definite else (old.box,)
                updated.extend((previous, replace(old, box=b, full_cta=False)) for b in boxes)
            else:
                updated.append((previous, old))
        self.first.extend((tuple(entries), d) for d in remaining)
        self.last = [*updated, (tuple(exits), domain)]

    def consume(self, boundary):
        # Read requirements precede the abstract child's writes. Internal writes
        # are already accounted for by its summary, not replayed as operations.
        old_reads, old_writes = list(self.reads), list(self.writes)
        writers, readers = storage_index(old_writes), storage_index(old_reads)
        for read in boundary.incoming_reads:
            for write in related(writers, read):
                self.relate(write, read, 'RAW')
            self.incoming.extend(self.remaining(read, related(writers, read)))
        for write in boundary.outgoing_writes:
            for old in related(writers, write):
                self.relate(old, write, 'WAW')
            for read in related(readers, write):
                self.relate(read, write, 'WAR')
        self.writes = [p for old in old_writes for p in self.remaining(old, boundary.overwrites)]
        self.reads = [p for old in old_reads for p in self.remaining(old, boundary.overwrites)]
        self.writes.extend(boundary.outgoing_writes)
        self.reads.extend(boundary.outstanding_reads)
        self.overwrites.extend(boundary.overwrites)
        # Every first participant frontier sees the same predecessor snapshot.
        last = list(self.last)
        merged = []
        for entries, domain in boundary.issue_first:
            self.last = list(last)
            self.issue(entries, (), domain)
            merged.extend(self.last)
        self.last = unique(merged) if boundary.issue_first else last
        self.last.extend(boundary.issue_last)
        self.pending.extend(boundary.pending_protocols)
        self.unknown.extend(boundary.unknown_effects)

    def join(self, branches, *, reason, base=None):
        if not branches:
            return
        for name in ('relations', 'diagnostics', 'assumptions', 'incoming', 'pending', 'unknown'):
            setattr(self, name, unique(v for b in branches for v in getattr(b, name)))
        for name in ('ordinary_memory', 'releases'):
            setattr(self, name, unique(v for b in branches for v in getattr(b, name)))
        # Keep pre-branch versions: either arm may be absent. No fabricated kill.
        for name in ('writes', 'reads'):
            values = [replace(v, definite=False) for b in branches for v in getattr(b, name)]
            if base is not None:
                values.extend(getattr(base, name))
            setattr(self, name, unique(values))
        self.overwrites = list(base.overwrites) if base is not None else []
        self.first = unique((ids, replace(d, definite=False, full_cta=False))
                            for b in branches for ids, d in b.first)
        self.last = unique((ids, replace(d, definite=False, full_cta=False))
                           for b in branches for ids, d in b.last)
        self.assumptions.append((reason, 'possible_exit_union'))
        self.incoming = [replace(e, definite=False) for e in self.incoming]

    def unordered_boundaries(self, boundaries, reason):
        for n, left in enumerate(boundaries):
            for right in boundaries[n+1:]:
                reads, writes = storage_index(right.incoming_reads), storage_index(right.outgoing_writes)
                for a in (*left.incoming_reads, *left.outgoing_writes):
                    candidates = related(writes, a)
                    if a.mode == 'write':
                        candidates += related(reads, a)
                    for b in candidates:
                        if intersect_regions(a.region, b.region, equal_symbols=self.equal_symbols).status != 'empty':
                            self.diagnostics.append((a.endpoint, b.endpoint, reason))

    def boundary(self):
        return Boundary(tuple(unique(self.incoming)), tuple(unique(self.writes)),
                        tuple(unique(self.reads)), tuple(unique(self.overwrites)),
                        tuple(unique(self.first)), tuple(unique(self.last)),
                        tuple(unique(self.pending)), tuple(unique(self.unknown)))
