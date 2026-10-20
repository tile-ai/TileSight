"""Join existing arrival occurrences at a wait's symbolic generation.

No counters, participant weights, transaction bytes or generations are inferred
here. The source ledger supplies them; source alternatives remain conditional.
"""
from .sync_occurrences import _Unknown, _tir, _or


def arrival_conjunctions(index, query, cohort, generation, active):
    """Return (guard, ((contributor, source_piece), ...)) alternatives."""
    _, t = _tir()
    # Demand must not be intersected with closure: doing so would silently
    # discard the very occurrences whose contributions are missing.
    closed = t.stmt_functor.substitute(cohort.count_satisfied, {cohort.ordinal: generation})
    if not query.proves(closed, active):
        raise _Unknown("barrier_arrival_count_not_satisfied")
    if query.proves(t.Not(active)):
        return ()
    if not cohort.contributions:
        raise _Unknown("barrier_arrival_contributions_missing")
    joined = [(active, ())]
    for contribution in cohort.contributions:
        pieces = index.locate(query.in_summary(index.summary(contribution)),
                              cohort, "arrival", generation, active)
        alternatives = []
        for guard, members in joined:
            for piece in pieces:
                intersection = t.And(guard, piece[2])
                if not query.proves(t.Not(intersection)):
                    alternatives.append((intersection, members+((contribution, piece),)))
        joined = alternatives
    if not query.proves(_or(guard for guard, _ in joined), active):
        raise _Unknown("barrier_arrival_join_not_covered")
    return tuple(joined)


def progression_union_covers(pieces, begin, end):
    """Exact finite coverage by common-period progressions [lo, hi], inclusive.

    Singleton pieces use the same period as their source slot family. Merge
    intervals *within* each residue before counting. Never count duplicate
    evidence twice or fill the holes between different residues.
    """
    pieces = tuple(pieces)
    if not pieces:
        return begin >= end
    period = next((step for step, lo, hi, count in pieces if count > 1), pieces[0][0])
    if type(period) is not int or period <= 0:
        return False
    residues = {}
    for step, lo, hi, count in pieces:
        if any(type(x) is not int for x in (step, lo, hi, count)) or step <= 0:
            return False
        if count == 0:
            continue
        if (count < 0 or (count > 1 and step != period) or hi < lo or (hi-lo) % period or
                count != (hi-lo)//period+1 or not begin <= lo <= hi < end):
            return False
        residue = lo % period
        residues.setdefault(residue, []).append(((lo-residue)//period, (hi-residue)//period+1))
    total = 0
    for intervals in residues.values():
        right = None
        for lo, hi in sorted(intervals):
            total += hi-lo if right is None or lo >= right else max(0, hi-right)
            right = hi if right is None else max(right, hi)
    # Every counted point is already inside [begin,end); exact cardinality
    # therefore establishes coverage without materializing any iterations.
    return total == max(0, end-begin)
