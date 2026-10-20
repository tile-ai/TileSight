"""Bound transaction issue generations using existing advancing source events."""
from dataclasses import replace
from types import SimpleNamespace

from ..contracts import (TransactionBoundaryOccurrence, TransactionGenerationCase,
                         TransactionGenerationReference, TransactionGenerations)
from .domains import domain_gaps
from .participants import _bounds
from .sequence import _gap
from .sync_occurrences import (_Index, _Frame, _Unknown, _tir, _int, _and, _or, _project)


class _BoundaryQuery:
    """Source-domain query; deliberately has no ordinal or inverse."""
    expr = _Frame.expr
    proves = _Frame.proves
    cursor = _Frame.cursor
    parameters = _Frame.parameters
    shared_domain = _Frame.shared_domain

    def __init__(self, index, summary, family):
        _, t = _tir()
        self.index, self.summary, self.family = index, summary, family
        self.context = family.domain.expression_context.fork()
        self.coordinates = {}
        if domain_gaps(family.domain):
            raise _Unknown('transaction_query_domain_not_interpreted')
        terms = []
        for axis in family.domain.axes:
            if axis.execution == 'thread':
                continue
            lo, hi = _bounds(family.domain, axis)
            x = t.Cast('int64', axis.variable)
            terms.extend((x >= _int(lo), x < _int(hi)))
        if family.visit is not None:
            visit = family.visit
            x = t.Cast('int64', visit.axis.variable)
            terms.append(t.EQ(t.floormod(x, _int(visit.period)), _int(visit.residue)))
        self.view = SimpleNamespace(image=_and(terms))

    def in_summary(self, summary):
        # Only the lookup source changes; query coordinates/assumptions do not.
        other = object.__new__(type(self))
        other.__dict__.update(self.__dict__)
        other.summary = summary
        return other


def _sub(value, substitutions):
    return _tir()[1].stmt_functor.substitute(value, substitutions)


def _occurrence(piece, substitutions=None):
    source, ordinal, guard = piece
    substitutions = substitutions or {}
    coordinates = tuple((axis, _sub(_sub(expr, {source.q: ordinal}), substitutions))
                        for axis, expr in source.view.coordinates)
    return TransactionBoundaryOccurrence(source.family, coordinates, _sub(guard, substitutions))


def _assignment(memory, family, cohort, certificate=None):
    assignments = memory.assignments if certificate is None else certificate.assignments
    return next((a for a in assignments if a.family is family and a.cohort is cohort), None)


def _lower_bounds(query, cohort, memory, certificates, active):
    """Yield guarded bounds and original wait/publication witnesses."""
    _, t = _tir()
    index = query.index
    errors = []
    values = []
    try:
        count = query.expr(query.cursor(cohort, 'wait'))
        for piece in index.locate(query, cohort, 'wait', count-1,
                                  t.And(active, count > 0)):
            assignment = _assignment(memory, piece[0].family, cohort)
            if assignment is None:
                errors.append('transaction_prior_wait_generation_not_associated')
                continue
            generation = _project(piece, assignment.generation)
            values.append((generation+1, piece[2], 'same_barrier_wait', (_occurrence(piece),)))
    except _Unknown as error:
        errors.append(str(error))
    for certificate in certificates:
        if certificate.kind != 'reciprocal':
            continue
        for peer in certificate.cohorts:
            if peer is cohort:
                continue
            try:
                count = query.expr(query.cursor(peer, 'wait'))
                waits = index.locate(query, peer, 'wait', count-1, t.And(active, count > 0))
                for waited in waits:
                    assignment = _assignment(memory, waited[0].family, peer, certificate)
                    if assignment is None:
                        raise _Unknown('transaction_peer_wait_generation_not_associated')
                    h = _project(waited, assignment.generation)
                    # -1 is only the initialization token, already represented
                    # by the independent zero lower bound.
                    for contribution in peer.contributions:
                        source_query = query.in_summary(index.summary(contribution))
                        publications = index.locate(source_query, peer, 'arrival', h,
                                                    t.And(waited[2], h >= 0))
                        for publication in publications:
                            frame = publication[0]
                            before = frame.expr(frame.cursor(cohort, 'wait'))
                            prerequisites = index.locate(frame, cohort, 'wait', before-1,
                                                         before > 0)
                            for prerequisite in prerequisites:
                                original = _assignment(memory, prerequisite[0].family,
                                                       cohort, certificate)
                                if original is None:
                                    raise _Unknown('transaction_publication_wait_not_associated')
                                mapping = {frame.q: h}
                                g = _sub(_project(prerequisite, original.generation), mapping)
                                guard = t.And(publication[2], _sub(prerequisite[2], mapping))
                                witnesses = (_occurrence(waited), _occurrence(publication),
                                             _occurrence(prerequisite, mapping))
                                values.append((g+1, guard, 'reciprocal_wait', witnesses))
            except _Unknown as error:
                errors.append(str(error))
    return values, errors


def _associate(record, summary, family, memory, index):
    _, t = _tir()
    cohort = next((c for c in memory.candidates.cohorts if
                   c.identity is family.effect.identity and c.slot == family.slot), None)
    result = TransactionGenerationReference(record, family, cohort)
    try:
        query = _BoundaryQuery(index, summary, family)
        result = replace(result, residual=query.view.image)
        certificates = tuple(c for c in memory.certificates if any(x is cohort for x in c.cohorts))
        if cohort is None or not certificates:
            raise _Unknown('transaction_progression_not_associated')
        if cohort.ordinal_gaps:
            raise _Unknown('transaction_cohort_facts_not_interpreted')
        if not any(c.participants is summary.participants for c in cohort.contributions):
            raise _Unknown('transaction_reference_not_a_required_contributor')
        q = query.expr(query.cursor(cohort, 'arrival'))
        support = _sub(cohort.count_satisfied, {cohort.ordinal: q})
        publications = index.locate(query, cohort, 'arrival', q, support)
        cases, errors = [], []
        for publication in publications:
            guard = publication[2]
            if not query.proves(support, guard):
                errors.append('transaction_required_arrival_not_supported')
                continue
            upper = _occurrence(publication)
            initial = _and((query.view.image, guard, t.EQ(q, _int(0))))
            if not query.proves(t.Not(initial)):
                cases.append(TransactionGenerationCase(q, initial, 'initialization', upper))
            lower, reasons = _lower_bounds(query, cohort, memory, certificates, guard)
            errors.extend(reasons)
            for bound, condition, basis, witnesses in lower:
                matching = _and((query.view.image, guard, condition, t.EQ(bound, q)))
                if not query.proves(t.Not(matching)):
                    cases.append(TransactionGenerationCase(q, matching, basis, upper, witnesses))
        # All cases use the same checked upper expression q: incompatible
        # lower witnesses cannot create a different-generation alternative.
        covered = _or(c.condition for c in cases)
        residual = _and((query.view.image, t.Not(covered)))
        if query.proves(t.Not(residual)):
            residual = t.const(False, 'bool')
        else:
            errors.append('transaction_generation_not_associated')
        return replace(result, cases=tuple(cases), residual=residual,
                       gaps=tuple(dict.fromkeys(errors)))
    except _Unknown as error:
        return replace(result, gaps=(str(error),))


def associate_transaction_generations(facts, memory):
    """Return per-reference issue relations; no whole-copy or byte closure."""
    streams = memory.candidates.streams
    diagnostics = (facts.gaps + memory.gaps + memory.candidates.gaps + streams.gaps +
                   tuple(g for s in streams.summaries for g in s.gaps) +
                   tuple(g for c in memory.candidates.cohorts for g in c.ordinal_gaps))
    gaps = list(dict.fromkeys(diagnostics))
    references = []
    records = [(r, r.expectation) for r in facts.copies] + [
        (r, r.effect) for r in facts.expectations]
    same_input = streams.inventory is facts.inventory and streams.participants is facts.participants
    index = _Index(memory.candidates, kinds=('mbarrier',))
    for record, effect in records:
        rows = [(s, f) for s in streams.summaries for f in s.families
                if f.effect is effect] if same_input and effect is not None else []
        if not rows:
            reason = ('transaction_generation_input_mismatch' if not same_input else
                      'transaction_expect_source_not_ranked')
            references.append(TransactionGenerationReference(record, gaps=(reason,)))
            origin = effect if effect is not None else record.effect
            gaps.append(_gap(origin.source, reason))
        for summary, family in rows:
            result = _associate(record, summary, family, memory, index)
            references.append(result)
            gaps.extend(_gap(family.effect.source, reason) for reason in result.gaps)
    return TransactionGenerations(facts, memory, tuple(references), tuple(dict.fromkeys(gaps)))
