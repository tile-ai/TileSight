"""P1 cyclic access facts. These facts do not establish dependency edges.

Residues are compared in the original storage coordinates. Equal physical
regions merge; overlapping bounding intervals are never declared disjoint.
"""
from dataclasses import dataclass, field
from math import gcd, lcm


@dataclass(frozen=True)
class SlotResidue:
    residue: int
    slot: int
    byte_start: object = field(compare=False)
    byte_end: object = field(compare=False)


@dataclass(frozen=True)
class SlotRegionFact:
    pipeline_source: str
    operation_id: str
    operand: str
    storage_ref: str | None
    view_ref: str | None
    status: str
    period: int | None = None
    slot_count: int | None = None
    residues: tuple = ()
    reason: str = ''
    access: object = field(default=None, repr=False, compare=False)
    pipeline_occurrence: tuple = ()


def _contains(expression, variable, t):
    found = []
    t.stmt_functor.post_order_visit(expression, lambda n: found.append(n)
                                   if isinstance(n, t.Var) and n.same_as(variable) else None)
    return bool(found)


def _affine_coefficient(expression, variable, t, analyzer):
    """Integer coefficient, allowing coordinate-independent symbolic offsets."""
    expression = analyzer.simplify(expression)
    if not _contains(expression, variable, t):
        return 0
    if isinstance(expression, t.Var):
        return 1 if expression.same_as(variable) else 0
    if isinstance(expression, (t.Add, t.Sub)):
        left = _affine_coefficient(expression.a, variable, t, analyzer)
        right = _affine_coefficient(expression.b, variable, t, analyzer)
        return None if left is None or right is None else left + (right if isinstance(expression, t.Add) else -right)
    if isinstance(expression, t.Mul):
        for factor, other in ((expression.a, expression.b), (expression.b, expression.a)):
            if isinstance(factor, t.IntImm):
                coefficient = _affine_coefficient(other, variable, t, analyzer)
                return None if coefficient is None else int(factor) * coefficient
    return None


def _period(expressions, variable, t, analyzer):
    candidates = []
    unsupported = []

    def inspect(part):
        if isinstance(part, (t.FloorMod, t.Mod)) and _contains(part, variable, t):
            modulus = analyzer.simplify(part.b)
            coefficient = _affine_coefficient(part.a, variable, t, analyzer)
            if isinstance(modulus, t.IntImm) and int(modulus) > 0 and coefficient is not None:
                candidates.append(int(modulus) // gcd(abs(coefficient), int(modulus)))
            else:
                unsupported.append(True)

    for expression in expressions:
        t.stmt_functor.post_order_visit(expression, inspect)
    if unsupported:
        return None, 'period_expression_unresolved'
    return (lcm(*candidates), '') if candidates else (None, '')


def inspect_slot_access(access, variable, *, pipeline_source='', operation_id='', max_residues=256):
    """Return a fact for a modulo candidate, or None for an unrelated access.

    The enumeration limit is diagnostic, never a truncated period. Raw source
    expressions are retained; unresolved aliases remain local missing facts.
    """
    from tilelang import tvm
    t, analyzer = tvm.tirx, tvm.arith.Analyzer()

    def expr(value):
        return t.IntImm(variable.dtype, value) if type(value) is int else value

    def result(status, reason='', period=None, residues=(), slot_count=None):
        return SlotRegionFact(pipeline_source, operation_id, access.operand,
                              access.storage_ref, access.view_ref, status, period,
                              slot_count, residues, reason, access)

    if access.buffer is None or not access.offsets:
        return None
    offsets = tuple(expr(v) for v in access.offsets)
    extents = tuple(expr(v) for v in access.extents)
    strides = tuple(expr(v) for v in access.strides)
    elem_offset = expr(0) if access.element_offset is None else expr(access.element_offset)
    expressions = offsets + extents + strides + (elem_offset,)
    period, reason = _period(expressions, variable, t, analyzer)
    if reason:
        return result('unresolved', reason)
    if period is None:
        return None
    if period > max_residues:
        return result('unresolved', 'period_enumeration_limit', period)
    if access.diagnostics:
        return result('unresolved', 'source_access_diagnostics', period)
    if not strides:
        running, reverse = expr(1), []
        for dimension in reversed(tuple(access.buffer.shape)):
            reverse.append(running)
            running = analyzer.simplify(running * dimension)
        strides = tuple(reversed(reverse))
    if len(strides) != len(offsets):
        return result('unresolved', 'stride_rank_mismatch', period)
    geometry = offsets + extents + strides + (elem_offset,)
    for value in geometry:
        shifted = t.stmt_functor.substitute(value, {variable: variable + period})
        if not analyzer.can_prove(shifted == value):
            return result('noncyclic', 'region_does_not_repeat', period)
    dtype = tvm.DataType(str(access.buffer.dtype))
    width = max(1, (dtype.bits + 7) // 8) * dtype.lanes
    regions, residues = [], []

    def same(left, right):
        return len(left) == len(right) and all(analyzer.can_prove(a == b) for a, b in zip(left, right))

    for residue in range(period):
        def bound(value):
            return analyzer.simplify(t.stmt_functor.substitute(value, {variable: expr(residue)}))
        starts, sizes, steps = tuple(map(bound, offsets)), tuple(map(bound, extents)), tuple(map(bound, strides))
        if any(not analyzer.can_prove(v >= 1) for v in sizes) or any(not analyzer.can_prove(v >= 0) for v in steps):
            return result('unresolved', 'nonpositive_or_unknown_region_geometry', period)
        start = analyzer.simplify((bound(elem_offset) + sum((a * b for a, b in zip(starts, steps)), expr(0))) * width)
        if access.form == 'linear_span' and len(sizes) == 1:
            end = analyzer.simplify(start + sizes[0] * width)
            signature = (start, sizes[0], expr(1))
        elif len(sizes) == len(steps):
            end = analyzer.simplify(start + (sum(((n - 1) * s for n, s in zip(sizes, steps)), expr(0)) + 1) * width)
            signature = (start,) + sizes + steps
        else:
            return result('unresolved', 'region_rank_mismatch', period)
        remaining = []
        for value in (start, end):
            t.stmt_functor.post_order_visit(value, lambda part: remaining.append(part)
                                           if isinstance(part, t.Var) else None)
        if remaining:
            # Comparing residues with the *same* j proves only pointwise
            # separation, not separation of the unions over independent j.
            return result('unresolved', 'region_requires_other_coordinate_domain', period)
        slot = next((i for i, (previous, _, _) in enumerate(regions) if same(signature, previous)), None)
        if slot is None:
            for _, old_start, old_end in regions:
                if not (analyzer.can_prove(end <= old_start) or analyzer.can_prove(old_end <= start)):
                    return result('unresolved', 'distinct_regions_not_proven_disjoint', period)
            slot = len(regions)
            regions.append((signature, start, end))
        residues.append(SlotResidue(residue, slot, start, end))
    return result('identified' if len(regions) > 1 else 'single_region', period=period,
                  residues=tuple(residues), slot_count=len(regions))


def identify_slot_regions(pipeline_node, operations):
    """Inspect PlannedOperation records within one original Pipeline subtree.

    Each access is a separate fact, keyed by storage/view identity. Facts from
    aliasing views are never asserted disjoint merely because their names differ.
    """
    variable = pipeline_node.loop.variable
    prefix = tuple(pipeline_node.occurrence)
    facts = []
    for operation in operations:
        occurrence = tuple(operation.site.occurrence)
        if occurrence[:len(prefix)] != prefix:
            continue
        if operation.disposition == 'inactive':
            continue
        for access in operation.site.accesses:
            fact = inspect_slot_access(access, variable, pipeline_source=pipeline_node.source.node_id,
                                       operation_id=operation.operation_id)
            if fact is not None:
                facts.append(fact)
    return tuple(facts)
