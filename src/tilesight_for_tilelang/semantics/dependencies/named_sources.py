"""Named release/arrival source order, without assigning hardware generations.

Read existing recursive stream cursors and channel-qualified occurrence inverses.
No statement walk, iteration expansion, or inferred completion is introduced.
"""
from fractions import Fraction

from ..contracts import (NamedReleasePrecondition, NamedBlockingEndpoint,
                         NamedSourceRelations)
from .sequence import _gap
from .sync_occurrences import _Index, _Unknown, _tir, _int, _and, _project
from .ordinal_arithmetic import safe_rank as _safe_rank, affine_coefficients as _coefficients
from .sync_streams import _visible


def _support(cohort, generation):
    _, t = _tir()
    return t.stmt_functor.substitute(cohort.count_satisfied,
                                    {cohort.ordinal: generation})


def _constant_distance(frame, generation, guard):
    """Exact checked affine algebra, including an explicit equality in a guard.

    A split source occurrence may constrain q to a single value even when TVM's
    interval bound remains wide. Solve that equality algebraically, then verify
    it in the original guarded domain; never sample a point or try distances.
    """
    _, t = _tir()
    variables = [frame.q] + [a.variable for a in frame.parameters()]

    def affine(value):
        return _coefficients(value, variables) if _safe_rank(value, frame.context) else None

    def equalities(value):
        if isinstance(value, t.And):
            yield from equalities(value.a)
            yield from equalities(value.b)
        elif isinstance(value, t.EQ):
            yield value

    delta = frame.q - generation
    if not _safe_rank(delta, frame.context):
        return None
    analyzer = frame.context.analyzer
    with analyzer.constraint_scope(frame.view.image):
        with analyzer.constraint_scope(guard):
            terms = affine(analyzer.simplify(delta))
            if terms is None:
                return None
            if not any(terms[1]):
                return terms[0] if 0 <= terms[0] < 2**63 else None
            for equation in equalities(_and((frame.view.image, guard))):
                left, right = affine(equation.a), affine(equation.b)
                if left is None or right is None:
                    continue
                coefficients = tuple(a-b for a,b in zip(left[1],right[1]))
                pivot = next((i for i,c in enumerate(coefficients) if c), None)
                if pivot is None:
                    continue
                factor = Fraction(terms[1][pivot], coefficients[pivot])
                if any(a != factor*b for a,b in zip(terms[1],coefficients)):
                    continue
                distance = terms[0] - factor*(left[0]-right[0])
                if distance.denominator == 1 and 0 <= distance < 2**63:
                    if analyzer.can_prove(delta == _int(int(distance))):
                        return int(distance)
    return None


def extract_named_sources(candidates):
    """Keep every interpreted prior release, even when it cannot complete.

    Local unresolved families are explicit. A consumer must not treat absence
    of a relation for such a family as a source seed. No generation certificate
    is issued here, including for count-supported endpoints.
    """
    _, t = _tir()
    index = _Index(candidates, kinds=('named',))
    cohorts = [c for c in candidates.cohorts if c.identity.kind == 'named']
    by_identity = {id(c.identity): c for c in cohorts}
    declarations = [d for d in index.streams.inventory.declarations
                    if d.identity.kind == 'named']
    relations, blocking, gaps = [], [], []
    unresolved = {}

    def missing(family, reason):
        unresolved[id(family)] = family
        gaps.append(_gap(family.effect.source, reason))

    # Keep uncounted named families visible as well. They cannot become seeds
    # merely because no count-qualified cohort was constructed for them.
    for summary in index.streams.summaries:
        for family in summary.families:
            if family.effect.identity.kind == 'named' and family.advances:
                if id(family.effect.identity) not in by_identity:
                    missing(family, 'named_source_cohort_not_interpreted')

    for target in cohorts:
        for contribution in target.contributions:
            summary = index.summary(contribution)
            for family in contribution.families:
                try:
                    frame = index.frame(summary, family)
                except _Unknown as error:
                    missing(family, 'named_source_frame:' + str(error))
                    continue
                if target.ordinal_gaps:
                    missing(family, 'named_source_ordinal_not_interpreted')
                if family.effect.kind == 'arrive_wait':
                    supported = _support(target, frame.q)
                    blocking.append(NamedBlockingEndpoint(
                        family, target, frame.q, frame.shared_domain(), supported))
                    if not frame.proves(supported):
                        missing(family, 'named_blocking_release_outside_count_support')

                for declaration in declarations:
                    if not _visible(declaration, family):
                        continue  # Another lifetime, not a zero-count inference.
                    source = by_identity.get(id(declaration.identity))
                    if source is None:
                        # We cannot discard a prior unresolved named release.
                        # Query its original cursor before deciding relevance.
                        from .sync_streams import lookup_sync_cursor
                        count, reasons = lookup_sync_cursor(
                            index.streams, summary, family, declaration.identity, 0, 'release')
                        try:
                            if reasons:
                                raise _Unknown(reasons[0])
                            if frame.proves(frame.expr(count.value) == 0):
                                continue
                        except _Unknown:
                            pass
                        missing(family, 'named_prior_release_cohort_not_interpreted')
                        continue
                    try:
                        if len(source.epoch_axes) != len(target.epoch_axes) or any(
                                a is not b for a, b in zip(source.epoch_axes, target.epoch_axes)):
                            raise _Unknown('named_source_epoch_not_composed')
                        before = frame.expr(frame.cursor(source, 'release'))
                        pieces = index.locate(frame, source, 'release', before - 1, before > 0)
                        for piece in pieces:
                            previous = piece[0].family
                            generation = _project(piece, previous.rank)
                            supported = _support(source, generation)
                            distance = _constant_distance(frame, generation, piece[2])
                            relations.append(NamedReleasePrecondition(
                                previous, family, source, target, frame.q, generation,
                                _and((frame.shared_domain(), piece[2])), supported, distance))
                            if distance is None:
                                missing(family, 'named_source_distance_not_interpreted')
                            if not frame.proves(supported, piece[2]):
                                missing(family, 'named_prior_release_outside_count_support')
                    except _Unknown as error:
                        missing(family, 'named_source_occurrence:' + str(error))
    return NamedSourceRelations(candidates, tuple(relations), tuple(blocking),
                                tuple(unresolved.values()), tuple(dict.fromkeys(gaps)))
