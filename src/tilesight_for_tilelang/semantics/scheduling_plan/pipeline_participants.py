"""Physical issuer domains and forward issue frontiers, without source traversal."""
from dataclasses import dataclass, replace

from ..dependency_pass.geometry import Box, intersection, subtract
from ..scoped_context import restore_expressions
from .conservative.contracts import SourceCertainty
from .conservative.policy import decide_dependency


def integer(value):
    return value if type(value) in (int, bool) else int(value) if type(value).__name__ == 'IntImm' else None


@dataclass(frozen=True)
class ParticipantDomain:
    frame: tuple
    box: Box | None
    definite: bool
    full_cta: bool
    source_definite: bool = True


def participant_domain(node):
    axes = sorted((a for a in node.context.axes if a.execution == 'thread'), key=lambda a: a.physical_tag or '')
    if not axes:
        return ParticipantDomain(('implicit_issuer',), Box(((0, 1),)), not node.context.predicates, False)
    context = restore_expressions(node.context.expressions)
    tables = dict(node.context.expressions.tables)
    ranges, values = dict(tables.get('ranges', ())), dict(tables.get('vmap', ()))
    bounds, full = [], True
    frame = tuple(a.physical_tag or a.source.node_id for a in axes)
    for axis in axes:
        chosen, bound = integer(values.get(axis.variable)), ranges.get(axis.variable)
        lo = chosen if chosen is not None else integer(bound.min) if bound is not None else axis.numeric_minimum
        extent = 1 if chosen is not None else integer(bound.extent) if bound is not None else axis.numeric_extent
        if lo is None or extent is None or extent < 0:
            return ParticipantDomain(frame, None, False, False)
        bounds.append((lo, lo + extent))
        full &= lo == axis.numeric_minimum and extent == axis.numeric_extent
    definite = node.status != 'unknown_context' and not node.context.empty
    for predicate in node.context.predicates:
        value = predicate.value
        definite &= value is not None and (integer(value) == 1 or
            type(value) not in (int, bool) and context.analyzer.can_prove(value))
    return ParticipantDomain(frame, Box(tuple(bounds)), bool(definite), bool(full and definite))


class IssueFrontier:
    def __init__(self, edges):
        self.edges, self.records, self.first, self.findings = edges, [], [], []

    def statement(self, entries, exits, domain):
        if not entries:
            return
        if domain.box is None:
            self.findings.append(('issue_participants_unresolved', tuple(entries)))
            return
        remaining, updated = [domain.box], []
        for prior_exits, prior in self.records:
            if prior.frame != domain.frame or prior.box is None:
                self.findings.append(('issue_participant_frames_differ', tuple(entries)))
                updated.append((prior_exits, prior))
                continue
            if intersection(prior.box, domain.box) is not None:
                for source in prior_exits:
                    for target in entries:
                        self.edges.add(source, target, source_event='start', kind='issue_order',
                            decision=decide_dependency(SourceCertainty(
                                domain.definite and prior.definite and domain.source_definite and prior.source_definite,
                                'same-round issuer occurrence or source certainty')),
                            evidence='overlapping physical issuer domains')
            if prior.definite:
                remaining = [part for old in remaining for part in subtract(old, prior.box)]
            parts = subtract(prior.box, domain.box) if domain.definite else (prior.box,)
            updated.extend((prior_exits, replace(prior, box=part, full_cta=False)) for part in parts)
        self.first.extend((tuple(entries), replace(domain, box=part, full_cta=False)) for part in remaining)
        updated.append((tuple(exits), domain))
        self.records = updated

    def fork(self):
        child = IssueFrontier(self.edges)
        child.records, child.first, child.findings = list(self.records), list(self.first), list(self.findings)
        return child

    def join(self, branches):
        for name in ('records', 'first', 'findings'):
            setattr(self, name, list(dict.fromkeys(item for branch in branches for item in getattr(branch, name))))
