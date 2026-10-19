"""Count-qualified ordinal candidates, without claiming barrier completion.

Generation lifting and async completion are subsequent interpretation steps.
No candidate here is exported as a scheduling dependency.
"""
from math import prod

from ..contracts import (CohortContribution, BarrierCohortCandidate,
                         CohortAttachment, SyncCohortCandidates)
from .domains import constant
from .participants import _bounds
from .sequence import _gap


def _same_epoch(left, right):
    return len(left) == len(right) and all(a is b for a, b in zip(left, right))


def _equivalent_cursor(left, right):
    """Reference cells do not divide one original transaction's identity."""
    from tilelang import tvm
    # References originate from exactly the same effect/domain. Their dynamic
    # axes therefore must agree; only reference-cell physical ranges may differ.
    la = tuple(a for a in left.domain.axes if a.execution != 'thread')
    ra = tuple(a for a in right.domain.axes if a.execution != 'thread')
    if not _same_epoch(la, ra):
        return False
    analyzer = tvm.arith.Analyzer()
    for axis in la:
        l, r = _bounds(left.domain, axis), _bounds(right.domain, axis)
        if l is None or r is None:
            return False
        lo, hi = max(l[0], r[0]), min(l[1], r[1])
        if lo >= hi:
            return True  # Different dynamic executions, not a cell separation.
        t = tvm.tirx
        analyzer.bind(axis.variable, tvm.ir.Range.from_min_extent(
            t.IntImm(axis.variable.dtype, lo), t.IntImm('int64', hi-lo)))
    return analyzer.can_prove(left.rank == right.rank)


def build_cohort_candidates(streams):
    from tilelang import tvm
    t = tvm.tirx
    integer = lambda n: t.IntImm('int64', n)
    simplify = tvm.arith.Analyzer().simplify
    declarations = {id(d.identity): d for d in streams.inventory.declarations}
    gaps = list(streams.gaps)
    groups = {}
    for summary in streams.summaries:
        gaps.extend(summary.gaps)
        for family in summary.families:
            key = (id(family.effect.identity), family.slot)
            groups.setdefault(key, []).append((summary, family))
    cohorts, attachments, unassociated = [], [], []

    for (identity_id, slot), refs in groups.items():
        declaration = declarations[identity_id]
        identity = declaration.identity
        advancing = [(s, f) for s, f in refs
                     if f.channel == 'arrival' and f.advances]
        if not advancing:
            unassociated.extend(f for _, f in refs)
            continue
        epoch = advancing[0][1].epoch_axes
        if any(not _same_epoch(f.epoch_axes, epoch) for _, f in refs):
            gaps.append(_gap(identity.scope, 'cohort_initialization_epoch_mismatch'))
            unassociated.extend(f for _, f in refs)
            continue
        if identity.kind == 'mbarrier':
            operand = (declaration.original_counts[slot]
                       if slot < len(declaration.original_counts) else None)
            target = constant(operand, declaration.domain) if operand is not None else None
        else:
            counts = []
            for _, f in advancing:
                index = 1 if f.effect.call == 'tl.named_barrier_arrive' else 2
                operand = f.effect.operands[index] if len(f.effect.operands) > index else None
                if operand is None:
                    # An omitted storage-sync count means the original launch,
                    # never the current branch or partition-cell population.
                    axes = tuple(a for a in f.domain.axes if a.execution == 'thread')
                    counts.append(prod(a.extent for a in axes) if axes else None)
                else:
                    counts.append(constant(operand, f.domain))
            target = counts[0] if all(c == counts[0] for c in counts) else None
        if target is None or not 0 < target <= 2**63-1:
            gaps.append(_gap(identity.scope, 'cohort_target_not_interpreted'))
            unassociated.extend(f for _, f in refs)
            continue
        contributions = []
        seen = set()
        for summary, family in advancing:
            if id(summary) in seen:
                continue
            seen.add(id(summary))
            members = tuple(f for s, f in advancing if s is summary)
            totals = [c for c in summary.totals if c.identity is identity and
                      c.slot == slot and c.channel == 'arrival']
            weight = prod(hi-lo for lo, hi in summary.participants.intervals)
            valid = (len(totals) == 1 and bool(summary.participants.axes) and
                     weight > 0 and all(f.effect.contribution == 'each_participating_thread'
                                        for f in members))
            # Cell boundaries are derived from all source participation domains.
            # Refuse to silently use a full cell for a narrower occurrence.
            valid = valid and all(all(_bounds(f.domain, axis) == bounds
                  for axis, bounds in zip(summary.participants.axes,
                                          summary.participants.intervals)) for f in members)
            if not valid:
                gaps.append(_gap(family.effect.source, 'cohort_contribution_not_interpreted'))
                break
            contributions.append(CohortContribution(summary.participants, weight,
                                                    totals[0].value, members))
        else:
            if sum(c.weight for c in contributions) > 2**63-1:
                gaps.append(_gap(identity.scope, 'cohort_count_exceeds_int64'))
                unassociated.extend(f for _, f in refs)
                continue
            ordinal = t.Var('cohort_%d_slot_%d' % (identity.token, slot), 'int64')
            maximum, initial, count = integer(0), integer(0), integer(0)
            for c in contributions:
                maximum = t.Max(maximum, c.total)
                initial += t.Select(c.total > 0, integer(c.weight), integer(0))
                count += t.Select(t.And(ordinal >= 0, ordinal < c.total),
                                  integer(c.weight), integer(0))
            support = t.And(ordinal >= 0, ordinal < maximum)
            aligned = initial == target
            satisfied = t.And(t.And(support, aligned), count == target)
            pending = t.And(t.And(support, aligned), t.And(count > 0, count < target))
            unmatched = t.And(support, t.Not(aligned))
            cohort = BarrierCohortCandidate(identity, slot, epoch, ordinal, target,
                tuple(contributions), simplify(count), simplify(support), simplify(aligned),
                simplify(satisfied), simplify(pending), simplify(unmatched),
                ordinal_gaps=tuple(dict.fromkeys(
                    list(streams.gaps) + [gap for s, _ in refs for gap in s.gaps])))
            cohorts.append(cohort)
            transactions = {}
            for _, f in refs:
                if f.effect.kind == 'wait':
                    # D2c.2 must lift memory waits; their ordinal is not a cohort.
                    unassociated.append(f)
                    continue
                if f.effect.kind in ('expect_transaction', 'transaction_complete'):
                    transactions.setdefault(id(f.effect), []).append(f)
                    continue
                relation = simplify(t.And(t.And(support, aligned), ordinal == f.rank))
                kind = 'named_wait_candidate' if f.effect.kind == 'arrive_wait' else 'arrival_candidate'
                attachments.append(CohortAttachment(cohort, (f,), relation, kind))
            for families in transactions.values():
                if any(not _equivalent_cursor(a, b) for i, a in enumerate(families)
                       for b in families[i+1:]):
                    gaps.append(_gap(families[0].effect.source, 'transaction_cohort_cursor_mismatch'))
                    unassociated.extend(families)
                    continue
                # All refs are the same original occurrence and dynamic domain;
                # preserve them together, not one byte obligation per cell.
                relation = simplify(t.And(t.And(support, aligned), ordinal == families[0].rank))
                attachments.append(CohortAttachment(cohort, tuple(families), relation,
                                                    families[0].effect.kind))
            continue
        # A missing contribution must not make a smaller union appear aligned.
        unassociated.extend(f for _, f in refs)

    return SyncCohortCandidates(streams, tuple(cohorts), tuple(attachments),
                               tuple(unassociated), tuple(dict.fromkeys(gaps)))
