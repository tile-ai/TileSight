"""Compositional regional state for ordinary sequences and coherent choices."""
from dataclasses import dataclass, replace

from .geometry import Conditions
from .regional import FrontierItem, conflict, remainder


@dataclass(frozen=True)
class RegionalSummary:
    entry_reads: tuple = ()
    first_writes: tuple = ()
    writers: tuple = ()
    readers: tuple = ()
    conflicts: tuple = ()


def unordered(source, target, overlap):
    return None


def event_summary(event):
    item = FrontierItem.initial(event)
    if event.box is not None and event.box.empty or event.participants.box is not None and event.participants.box.empty:
        return RegionalSummary()
    if event.mode == 'read':
        return RegionalSummary(entry_reads=(item,), readers=(item,))
    return RegionalSummary(first_writes=(item,), writers=(item,))


def _remaining(items, covers, ordering, *, cover_before=False):
    result = tuple(items)
    for cover in covers:
        result = tuple(piece for item in result for piece in remainder(item, cover, ordering, cover_before=cover_before))
    return result


def compose(left, right, ordering=unordered, *, version_ordering=None):
    """Order comes from a caller's structural/participant witness, not list order."""
    # A rendezvous may order two accesses without making the later writer the
    # unique version for future, concurrent readers. Keep those contracts apart.
    version_ordering = ordering if version_ordering is None else version_ordering
    additions = []
    for sources, targets, kind in ((left.writers, right.entry_reads, 'RAW'),
                                    (left.writers, right.first_writes, 'WAW'),
                                    (left.readers, right.first_writes, 'WAR')):
        for source in sources:
            for target in targets:
                candidate = conflict(source, target, kind, ordering)
                if candidate is not None:
                    additions.append(candidate)
    return RegionalSummary(
        entry_reads=left.entry_reads + _remaining(right.entry_reads, left.writers, version_ordering, cover_before=True),
        first_writes=left.first_writes + _remaining(right.first_writes, left.first_writes, version_ordering, cover_before=True),
        writers=_remaining(left.writers, right.writers, version_ordering) + right.writers,
        readers=_remaining(left.readers, right.first_writes, version_ordering) + right.readers,
        conflicts=left.conflicts + right.conflicts + tuple(additions))


def sequence(summaries, ordering=unordered):
    result = RegionalSummary()
    for summary in summaries:
        result = compose(result, summary, ordering)
    return result


def qualify(summary, condition):
    def item(frontier):
        applicable = frontier.conditions.intersect(condition)
        return None if applicable is None else replace(frontier, conditions=applicable)
    def items(frontiers):
        return tuple(updated for f in frontiers if (updated := item(f)) is not None)
    conflicts = []
    for candidate in summary.conflicts:
        source, target = item(candidate.source), item(candidate.target)
        domain = candidate.overlap.conditions.intersect(condition)
        if source is not None and target is not None and domain is not None:
            conflicts.append(replace(candidate, source=source, target=target,
                                     overlap=replace(candidate.overlap, conditions=domain)))
    return RegionalSummary(items(summary.entry_reads), items(summary.first_writes),
                           items(summary.writers), items(summary.readers), tuple(conflicts))


def choice(identity, then, otherwise=None):
    """Each arm is summarized independently; absence of else means identity."""
    yes = qualify(then, Conditions(((identity, True),)))
    no = qualify(otherwise or RegionalSummary(), Conditions(((identity, False),)))
    return RegionalSummary(*(getattr(yes, name) + getattr(no, name) for name in
        ('entry_reads', 'first_writes', 'writers', 'readers', 'conflicts')))


def optional_summary(summary):
    """Possible arm effects, without assuming a CTA-wide Boolean decision."""
    def optional(item):
        return replace(item, optional=True)
    return RegionalSummary(*(tuple(optional(f) for f in getattr(summary, name)) for name in
        ('entry_reads', 'first_writes', 'writers', 'readers')),
        tuple(replace(c, source=optional(c.source), target=optional(c.target)) for c in summary.conflicts))
