"""Whole-source transaction relations; no byte completion or added workload."""
from dataclasses import replace
from itertools import combinations

from ..contracts import (ParticipantBox, CopyTransaction, TransactionIssuerCell,
                         TransactionSourceCase, TransactionSourceAssociation,
                         TransactionByteObligation, TransactionObligations)
from .domains import domain_gaps, expand_preserving_evaluation
from .ordinal_arithmetic import safe_rank
from .participants import _bounds
from .sequence import _gap
from .sync_arithmetic import (issuer_support, executing_thread_support,
                              issuer_lane_cardinality)
from .sync_occurrences import _tir, _int, _and, _or, _Unknown


def _same_box(a, b):
    return (len(a.axes) == len(b.axes) and
            all(x is y for x, y in zip(a.axes, b.axes)) and a.intervals == b.intervals)


def _safe_relation(expression, context):
    """Compose checked count arithmetic inside its boolean applicability."""
    _, t = _tir()
    if isinstance(expression, (t.And, t.Or)):
        return _safe_relation(expression.a, context) and _safe_relation(expression.b, context)
    if isinstance(expression, t.Not):
        return _safe_relation(expression.a, context)
    if isinstance(expression, (t.EQ, t.NE, t.LT, t.LE, t.GT, t.GE)):
        return safe_rank(expression.a, context) and safe_rank(expression.b, context)
    return safe_rank(expression, context)


def _physical(domain):
    axes = tuple(sorted((a for a in domain.axes if a.execution == 'thread'),
                        key=lambda a: a.physical_tag))
    bounds = tuple(_bounds(domain, a) for a in axes)
    if not axes or any(b is None for b in bounds):
        raise _Unknown('transaction_issuer_box_not_interpreted')
    return ParticipantBox(axes, bounds)


def _cells(support, partition):
    target = _physical(support.effect.domain)
    total = issuer_lane_cardinality(support, target)
    if total is None:
        raise _Unknown('transaction_issuer_support_not_interpreted')
    selected, counts = [], []
    for cell in partition:
        count = issuer_lane_cardinality(support, cell.participants)
        if count is None:
            raise _Unknown('transaction_issuer_partition_axis_mismatch')
        if count:
            selected.append(cell.participants)
            counts.append(count)
    for a, b in combinations(selected, 2):
        if any(x is not y for x, y in zip(a.axes, b.axes)):
            raise _Unknown('transaction_issuer_partition_axis_mismatch')
        overlap = ParticipantBox(a.axes, tuple((max(x, u), min(y, v))
            for (x, y), (u, v) in zip(a.intervals, b.intervals)))
        if issuer_lane_cardinality(support, overlap):
            raise _Unknown('transaction_issuer_partition_overlaps')
    if sum(counts) != total:
        raise _Unknown('transaction_issuer_partition_incomplete')
    return tuple(selected)


class _Source:
    def __init__(self, effect):
        self.effect, self.domain = effect, effect.domain
        self.context = effect.domain.expression_context.fork()
        if domain_gaps(self.domain):
            raise _Unknown('transaction_source_domain_not_interpreted')
        self.image = self.image_of(self.domain)

    def image_of(self, domain):
        _, t = _tir()
        terms = []
        for axis in domain.axes:
            if axis.execution == 'thread':
                continue
            if not any(axis is a for a in self.domain.axes):
                raise _Unknown('transaction_reference_foreign_axis')
            bounds = _bounds(domain, axis)
            if bounds is None:
                raise _Unknown('transaction_source_bounds_not_interpreted')
            x = t.Cast('int64', axis.variable)
            terms.extend((x >= _int(bounds[0]), x < _int(bounds[1])))
        return _and(terms)

    def expr(self, expression):
        _, t = _tir()
        # Check actual variable identity before a range substitution could
        # accidentally hide an invalid or physically varying reference.
        variables = []
        t.stmt_functor.post_order_visit(expression,
            lambda v: variables.append(v) if isinstance(v, t.Var) else None)
        allowed = [a.variable for a in self.domain.axes if a.execution != 'thread']
        if any(not any(v.same_as(a) for a in allowed) for v in variables):
            raise _Unknown('transaction_reference_free_or_physical_coordinate')
        value, reason = expand_preserving_evaluation(expression, self.domain)
        if reason:
            raise _Unknown('transaction_reference_expression:' + reason)
        value = _int(value) if type(value) is int else value
        if not _safe_relation(value, self.context):
            raise _Unknown('transaction_reference_expression_not_interpreted')
        return value

    def false(self, expression):
        return bool(self.context.analyzer.can_prove(_tir()[1].Not(expression)))

    def qualify(self, reference, generations):
        _, t = _tir()
        family, cohort = reference.family, reference.cohort
        streams = generations.memory.candidates.streams
        if (family is None or family.effect is not self.effect or
                not any(family is f for s in streams.summaries for f in s.families)):
            raise _Unknown('transaction_reference_source_not_identified')
        if cohort is None:
            if reference.cases:
                raise _Unknown('transaction_reference_cohort_not_identified')
            return ()
        if (not any(cohort is c for c in generations.memory.candidates.cohorts) or
                cohort.identity is not self.effect.identity or cohort.slot != family.slot or
                len(cohort.epoch_axes) != len(family.epoch_axes) or
                any(a is not b for a, b in zip(cohort.epoch_axes, family.epoch_axes))):
            raise _Unknown('transaction_reference_address_or_epoch_mismatch')
        domain = self.image_of(family.domain)
        if family.visit is not None:
            v = family.visit
            if not any(v.axis is a for a in self.domain.axes):
                raise _Unknown('transaction_reference_foreign_axis')
            domain = _and((domain, t.EQ(t.floormod(t.Cast('int64', v.axis.variable),
                                      _int(v.period)), _int(v.residue))))
        return tuple(TransactionSourceCase(cohort, self.expr(c.generation),
            _and((self.image, domain, self.expr(c.condition)))) for c in reference.cases)


def _join(record, references, generations):
    facts = generations.facts
    effect = record.expectation if isinstance(record, CopyTransaction) else record.effect
    original = record.effect
    support = (issuer_support(original, facts.inventory) if isinstance(record, CopyTransaction)
               else executing_thread_support(original))
    result = TransactionSourceAssociation(record, support, references)
    reasons = list(support.gaps) + [g for r in references for g in r.gaps]
    try:
        source = _Source(original)
        result = replace(result, residual=source.image)
        if (facts.inventory is not generations.memory.candidates.streams.inventory or
                facts.participants is not generations.memory.candidates.streams.participants):
            raise _Unknown('transaction_obligation_input_mismatch')
        if support.gaps or support.count is None:
            raise _Unknown('transaction_issuer_support_not_interpreted')
        if support.count == 0 or original.domain.empty:
            return replace(result, residual=_tir()[1].const(False, 'bool'),
                           gaps=tuple(dict.fromkeys(reasons)))
        if effect is None or (isinstance(record, CopyTransaction) and record.gaps):
            raise _Unknown('transaction_original_endpoints_not_interpreted')
        boxes = _cells(support, facts.participants.cells)
        cells = tuple(TransactionIssuerCell(box, tuple(r for r in references
            if r.family is not None and _same_box(r.family.participants, box))) for box in boxes)
        result = replace(result, cells=cells)
        # An unlocated reference is structural, unlike a located empty proof.
        if any(r.family is None for r in references):
            raise _Unknown('transaction_reference_source_not_identified')
        if any(r.family is not None and
               issuer_lane_cardinality(support, r.family.participants) and
               not any(_same_box(r.family.participants, box) for box in boxes)
               for r in references):
            raise _Unknown('transaction_reference_outside_partition')
        # Implicit expect and complete share the same source/domain; use the
        # actual expect endpoint for qualified reference identity checks.
        source.effect = effect
        cell_cases = [tuple(c for r in cell.references for c in source.qualify(r, generations))
                      for cell in cells]
        candidates = [c for values in cell_cases for c in values]
        _, t = _tir()
        cases = []
        for candidate in candidates:
            coverage, conflicts = [], []
            for values in cell_cases:
                same_address = [c for c in values if c.cohort is candidate.cohort]
                coverage.append(_or(_and((c.condition, t.EQ(c.generation, candidate.generation)))
                                    for c in same_address))
                conflicts.append(_or(_and((c.condition, t.NE(c.generation, candidate.generation)))
                                     for c in same_address))
            guard = _and((source.image, candidate.condition, *coverage, t.Not(_or(conflicts))))
            if not source.false(guard):
                cases.append(TransactionSourceCase(candidate.cohort, candidate.generation, guard))
        residual = _and((source.image, t.Not(_or(c.condition for c in cases))))
        if source.false(residual):
            residual = t.const(False, 'bool')
        else:
            reasons.append('transaction_source_generation_not_associated')
        return replace(result, cases=tuple(cases), residual=residual,
                       gaps=tuple(dict.fromkeys(reasons)))
    except _Unknown as error:
        return replace(result, gaps=tuple(dict.fromkeys((*reasons, str(error)))))


def collect_transaction_obligations(generations):
    """One ledger row/source/kind; cases are relations, not extra executions."""
    associations, obligations, gaps = [], [], list(generations.gaps)
    facts = generations.facts
    seen = set()
    for record in (*facts.copies, *facts.expectations):
        if id(record) in seen:
            continue
        seen.add(id(record))
        refs = tuple(r for r in generations.references if r.transaction is record)
        association = _join(record, refs, generations)
        associations.append(association)
        gaps.extend(_gap(record.effect.source, reason) for reason in association.gaps)
        endpoints = (('expected_byte_addition', record.expectation),
                     ('completion_payload_obligation', record.completion)) if isinstance(
                         record, CopyTransaction) else (('expected_byte_addition', record.effect),)
        for kind, endpoint in endpoints:
            obligations.append(TransactionByteObligation(association, kind, endpoint, record.amount))
    return TransactionObligations(generations, tuple(associations), tuple(obligations),
                                  tuple(dict.fromkeys(gaps)))
