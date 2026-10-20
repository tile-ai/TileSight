"""The shared arithmetic works without a barrier declaration or queue identity."""
from itertools import product

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm

from tilesight_for_tilelang.semantics.contracts import OccurrenceTerm, SlotVisit
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, leaves
from tilesight_for_tilelang.semantics.dependencies.ordinal_arithmetic import (
    count_occurrences, invert_ordinal, visit_count)
from test_sync_streams import evaluate
from test_recursive_kernel_context import binding

t = tvm.tirx


def domain(stmt):
    root = interpret(extract_structure(stmt), lambda node, current: (node.source,))
    leaf, = tuple(leaves(root))
    return leaf.domain


def loop(i, begin, extent, body):
    return t.For(i, t.IntImm(i.dtype, begin), t.IntImm(i.dtype, extent),
                 t.ForKind.SERIAL, body)


def at(view, expression, q, **parameters):
    value = t.stmt_functor.substitute(expression,
                                    {view.ordinal: t.IntImm('int64', q)})
    return evaluate(value, **parameters)


def test_shared_count_composes_nested_prefixes_without_sync_objects():
    i, j = t.Var('i', 'int32'), t.Var('j', 'int32')
    d = domain(loop(i, 4, 2, loop(j, -2, 3, t.Evaluate(1))))
    outer, inner = d.axes
    terms = (OccurrenceTerm(d),)
    whole, bound = count_occurrences(terms, ())
    assert evaluate(whole) == bound == 6
    outer_prefix, _ = count_occurrences(terms, (), outer)
    inner_prefix, _ = count_occurrences(terms, (outer,), inner)
    for a, b in product(range(4, 6), range(-2, 1)):
        assert evaluate(outer_prefix + inner_prefix, i=a, j=b) == (a-4)*3 + b+2


def test_restricted_count_keeps_guard_when_used_outside_its_branch():
    i = t.Var('i', 'int32')
    d = domain(loop(i, 0, 10, t.IfThenElse(t.And(i >= 3, i < 7), t.Evaluate(1), None)))
    axis, = d.axes
    term = OccurrenceTerm(d)
    total, bound = count_occurrences((term,), ())
    active, _ = count_occurrences((term,), (axis,))
    prefix, _ = count_occurrences((term,), (), axis)
    assert evaluate(total) == bound == 4
    for k in range(10):
        assert evaluate(active, i=k) == int(3 <= k < 7)
        assert evaluate(prefix, i=k) == max(0, min(k, 7)-3)


@pytest.mark.parametrize('residue', [0, 1, 2])
def test_residue_count_and_inverse_share_original_negative_coordinates(residue):
    i = t.Var('i', 'int32')
    d = domain(loop(i, -7, 13, t.Evaluate(1)))
    axis, = d.axes
    visit = SlotVisit(axis, d, residue, -7, 6, residue, 3)
    term = OccurrenceTerm(d, visit)
    total, _ = count_occurrences((term,), ())
    prefix, _ = count_occurrences((term,), (), axis)
    expected = [x for x in range(-7, 6) if x % 3 == residue]
    assert evaluate(total) == visit_count(visit) == len(expected)
    view = invert_ordinal(d, prefix, visit=visit)
    assert not view.gaps, view.gaps
    for q, coordinate in enumerate(expected):
        assert at(view, view.image, q) == 1
        assert at(view, view.coordinates[0][1], q) == coordinate
    assert not at(view, view.image, len(expected))


@pytest.mark.parametrize('stride', [1, 2, 7])
def test_inverse_membership_keeps_holes_not_only_bounds(stride):
    i = t.Var('i', 'int32')
    d = domain(loop(i, 5, 4, t.Evaluate(1)))
    view = invert_ordinal(d, (t.Cast('int64', i)-5)*stride+3)
    assert not view.gaps and view.domain is d
    for q in range(0, 4*stride+5):
        valid = q in [3+k*stride for k in range(4)]
        assert bool(at(view, view.image, q)) == valid
        if valid:
            assert at(view, view.coordinates[0][1], q) == 5+(q-3)//stride


def test_coherent_axis_and_epoch_remain_original_parameters():
    b, i, j = (t.Var(x, 'int32') for x in ('b', 'i', 'j'))
    d = domain(binding(b, 'blockIdx.x', 4,
        t.IfThenElse(b < 2, loop(i, 0, 5, loop(j, 0, 3, t.Evaluate(1))), None)))
    epoch = next(a for a in d.axes if a.variable.same_as(i))
    view = invert_ordinal(d, t.Cast('int64', j), epoch_axes=(epoch,))
    assert not view.gaps and len(view.coordinates) == 1
    assert view.coordinates[0][0].variable.same_as(j)
    assert view.domain is d  # Parameter condition is not replaced by q bounds.


def test_physical_thread_domain_does_not_multiply_group_occurrences():
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    d = domain(binding(tx, 'threadIdx.x', 128, loop(i, 0, 7, t.Evaluate(1))))
    count, bound = count_occurrences((OccurrenceTerm(d),), ())
    assert evaluate(count) == bound == 7
    view = invert_ordinal(d, t.Cast('int64', i))
    assert not view.gaps and len(view.coordinates) == 1


def test_billion_round_inverse_is_one_symbolic_coordinate():
    i = t.Var('i', 'int32')
    d = domain(loop(i, -500_000_000, 1_000_000_000, t.Evaluate(1)))
    count, bound = count_occurrences((OccurrenceTerm(d),), ())
    assert evaluate(count) == bound == 1_000_000_000
    view = invert_ordinal(d, t.Cast('int64', i)+500_000_000)
    assert not view.gaps and len(view.coordinates) == 1
    for q in (0, 500_000_000, 999_999_999):
        assert at(view, view.coordinates[0][1], q) == q-500_000_000


@pytest.mark.parametrize('kind', ['nonlinear', 'constant', 'overflow'])
def test_invalid_inverse_keeps_diagnostic_and_no_coordinates(kind):
    i = t.Var('i', 'int32')
    d = domain(loop(i, 0, 300, t.Evaluate(1)))
    raw = {'nonlinear': i*i, 'constant': t.IntImm('int64', 0),
           'overflow': t.Cast('int8', i)-t.Cast('int8', i)}[kind]
    view = invert_ordinal(d, raw)
    assert view.gaps and not view.coordinates and view.bounds is None
    assert all(x.startswith('ordinal_') for x in view.gaps)


def test_count_overflow_is_not_silently_wrapped():
    i, j = t.Var('i', 'int64'), t.Var('j', 'int64')
    d = domain(loop(i, 0, 2**32, loop(j, 0, 2**32, t.Evaluate(1))))
    with pytest.raises(OverflowError, match='ordinal_count_exceeds_int64'):
        count_occurrences((OccurrenceTerm(d),), ())
