"""P2 integer coordinates with explicit quotient provenance.

Bounds are outer images, not Cartesian must-write sets. Time variables are
never enumerated or assigned a representative value here.
"""
from dataclasses import dataclass

from ...dependency_pass.relative import Affine, Modulo


@dataclass(frozen=True)
class QuotientTerm:
    numerator: Affine
    divisor: int
    coefficient: int = 1

    def __post_init__(self):
        if type(self.divisor) is not int or self.divisor <= 0 or type(self.coefficient) is not int:
            raise ValueError('quotient terms require a positive integer divisor and integer coefficient')


@dataclass(frozen=True)
class QuotientSum:
    base: Affine
    quotients: tuple


def combine(base, quotients=()):
    merged = {}
    for term in quotients:
        numerator, divisor = term.numerator, term.divisor
        if all(coefficient % divisor == 0 for _, coefficient in numerator.terms):
            base = base.add(Affine(tuple((s, c // divisor) for s, c in numerator.terms),
                                   numerator.constant // divisor).scale(term.coefficient))
        else:
            key = (numerator, divisor)
            merged[key] = merged.get(key, 0) + term.coefficient
    terms = tuple(QuotientTerm(n, d, c) for (n, d), c in sorted(
        merged.items(), key=lambda p: (p[0][0].terms, p[0][0].constant, p[0][1])) if c)
    return QuotientSum(base, terms) if terms else base


def add(left, right):
    if isinstance(left, Affine) and isinstance(right, Affine):
        return left.add(right)
    if not isinstance(left, (Affine, QuotientSum)) or not isinstance(right, (Affine, QuotientSum)):
        raise ValueError('nested_modular_expression_unresolved')
    a = left if isinstance(left, QuotientSum) else QuotientSum(left, ())
    b = right if isinstance(right, QuotientSum) else QuotientSum(right, ())
    return combine(a.base.add(b.base), (*a.quotients, *b.quotients))


def scale(value, coefficient):
    if isinstance(value, Affine):
        return value.scale(coefficient)
    if isinstance(value, QuotientSum):
        return combine(value.base.scale(coefficient), tuple(
            QuotientTerm(q.numerator, q.divisor, q.coefficient * coefficient) for q in value.quotients))
    raise ValueError('nested_modular_expression_unresolved')


def symbols(value):
    if isinstance(value, Affine):
        return frozenset(s for s, _ in value.terms)
    if isinstance(value, Modulo):
        return symbols(value.value)
    if isinstance(value, QuotientSum):
        return symbols(value.base).union(*(symbols(q.numerator) for q in value.quotients))
    return frozenset()


def shift(value, axis, offset):
    if isinstance(value, Affine):
        return Affine(value.terms, value.constant + dict(value.terms).get(axis, 0) * offset)
    if isinstance(value, Modulo):
        return Modulo(shift(value.value, axis, offset), value.modulus)
    if isinstance(value, QuotientSum):
        return combine(shift(value.base, axis, offset), tuple(
            QuotientTerm(shift(q.numerator, axis, offset), q.divisor, q.coefficient) for q in value.quotients))
    return value


def quotient_delta(left, right, equal_symbols):
    if not isinstance(left, QuotientSum) or not isinstance(right, QuotientSum):
        return None
    if (left.quotients == right.quotients and left.base.terms == right.base.terms
            and symbols(left) <= frozenset(equal_symbols)):
        return right.base.constant - left.base.constant
    return None


def parse_coordinate(value, symbol_ids):
    """Native parser hook; normalize_access checks dtype/finite-width safety."""
    from tilelang import tvm
    t = tvm.tirx
    def parse(node):
        if type(node) is int or isinstance(node, t.IntImm):
            return Affine(constant=int(node))
        if isinstance(node, t.Var):
            if node not in symbol_ids:
                raise ValueError('coordinate_symbol_unregistered')
            return Affine(((symbol_ids[node], 1),))
        if isinstance(node, t.Cast):
            return parse(node.value)
        if isinstance(node, t.Call) and getattr(node.op, 'name', '').split('.')[-1] == 'bitwise_xor' and len(node.args) == 2:
            # A binary residue xor 1 is the other slot. Normalize in symbolic
            # integer algebra, without introducing a finite-width k+1 IR op.
            for value, mask in (node.args, tuple(reversed(node.args))):
                if isinstance(mask, t.IntImm) and int(mask) == 1:
                    slot = parse(value)
                    if isinstance(slot, Modulo) and slot.modulus == 2:
                        return Modulo(add(slot.value, Affine(constant=1)), 2)
            raise ValueError('bitwise_coordinate_unresolved')
        if isinstance(node, (t.Add, t.Sub, t.Mul, t.FloorDiv, t.FloorMod)):
            a, b = parse(node.a), parse(node.b)
            if isinstance(node, (t.Add, t.Sub)):
                return add(a, b if isinstance(node, t.Add) else scale(b, -1))
            if isinstance(node, t.Mul):
                if isinstance(a, Affine) and not a.terms:
                    return scale(b, a.constant)
                if isinstance(b, Affine) and not b.terms:
                    return scale(a, b.constant)
                raise ValueError('nonlinear_coordinate_unresolved')
            if not isinstance(b, Affine) or b.terms or b.constant <= 0:
                raise ValueError('coordinate_divisor_unresolved')
            if not isinstance(a, Affine):
                raise ValueError('nested_quotient_or_modular_expression_unresolved')
            if isinstance(node, t.FloorDiv):
                return combine(Affine(), (QuotientTerm(a, b.constant),))
            return Affine(constant=a.constant % b.constant) if not a.terms else Modulo(a, b.constant)
        raise ValueError('coordinate_form_unresolved')
    try:
        return parse(value), ()
    except ValueError as error:
        return None, (str(error),)


def bounds(value, domains):
    """Return (symbolic lower, constant width), or None. Width is inclusive delta.

Mixed temporal/element quotients are supported only when temporal coefficients
divide exactly. Otherwise the quotient is retained if no domain was eliminated,
or returned unknown. No time coordinate is sampled to manufacture a width.
"""
    if isinstance(value, Affine):
        lo = hi = value.constant
        retained = []
        for key, coefficient in value.terms:
            if key not in domains:
                retained.append((key, coefficient))
                continue
            domain = domains[key]
            if domain.lower is None or domain.upper is None or domain.upper <= domain.lower:
                return None
            a, b = coefficient * domain.lower, coefficient * (domain.upper - 1)
            lo += min(a, b); hi += max(a, b)
        return Affine(tuple(retained), lo), hi - lo
    if isinstance(value, Modulo):
        inner = bounds(value.value, domains)
        if inner is None:
            return None
        lo, width = inner
        if not isinstance(lo, Affine) or lo.terms:
            return None
        if lo.constant // value.modulus == (lo.constant + width) // value.modulus:
            return Affine(constant=lo.constant % value.modulus), width
        return Affine(), value.modulus - 1
    if isinstance(value, QuotientSum):
        base = bounds(value.base, domains)
        if base is None:
            return None
        lower, width = base
        for q in value.quotients:
            inner = bounds(q.numerator, domains)
            if inner is None:
                return None
            lo, delta = inner
            if not all(c % q.divisor == 0 for _, c in lo.terms):
                if symbols(q.numerator) & domains.keys():
                    return None
                lower = add(lower, combine(Affine(), (q,)))
                continue
            base = Affine(tuple((s, c // q.divisor) for s, c in lo.terms))
            a = (lo.constant // q.divisor) * q.coefficient
            b = ((lo.constant + delta) // q.divisor) * q.coefficient
            lower = add(lower, base.scale(q.coefficient).add(Affine(constant=min(a, b))))
            width += abs(b - a)
        return lower, width
    return None
