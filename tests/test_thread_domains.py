"""Nested thread predicates must never widen the enclosing participation set."""

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import ThreadDomain
from tilesight_for_tilelang.semantics.structure import extract_structure


@pytest.mark.parametrize("bounds, expected", [
    ((0, 256), (64, 128)), ((80, 100), (80, 100)),
    ((200, 256), (128, 128)), ((-20, 0), (64, 64)),
    ((90, 80), (90, 90)),
])
def test_domain_intersection_is_contained(bounds, expected):
    parent = ThreadDomain(64, 128)
    result = parent.intersect(*bounds)
    assert (result.start, result.stop) == expected
    assert parent.start <= result.start <= result.stop <= parent.stop


def test_complement_is_relative_to_parent():
    parent = ThreadDomain(64, 192)
    assert parent.without(ThreadDomain(64, 128)) == (ThreadDomain(128, 192),)
    assert parent.without(ThreadDomain(80, 100)) == (ThreadDomain(64, 80), ThreadDomain(100, 192))
    assert parent.without(ThreadDomain(200, 256)) == (parent,)
    assert parent.without(ThreadDomain(0, 256)) == ()
    assert ThreadDomain(10, 10).without(ThreadDomain(0, 256)) == ()


def test_invalid_domains_are_rejected():
    with pytest.raises(ValueError):
        ThreadDomain(-1, 10)
    with pytest.raises(ValueError):
        ThreadDomain(10, 9)


def role_walker():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.analyze import _Walker

    walker = _Walker.__new__(_Walker)
    walker.tirx = tvm.tirx
    walker.thread_var = tvm.tirx.Var("tx", "int32")
    walker.thread_extent = 256
    walker.thread_select = None
    walker.env = ExpressionContext({})
    walker.ws = False
    # Route these unit tests through the role-branch interpreter. Element
    # predicate participation has a separate test below.
    walker._element_body = lambda stmt: False
    walker._evaluate = lambda value, actor, out: out.append((int(value), actor))
    return walker


@needs_tilelang
def test_nested_else_excludes_threads_outside_outer_then():
    walker = role_walker()
    t, tx = walker.tirx, walker.thread_var
    inner = t.IfThenElse(tx < 64, t.Evaluate(1), t.Evaluate(2))
    walker.structure = extract_structure(t.IfThenElse(tx < 128, inner, t.Evaluate(3)))
    assert walker.walk() == [(1, (0, 64)), (2, (64, 128)), (3, (128, 256))]


@needs_tilelang
def test_unreachable_thread_arm_is_not_visited():
    walker = role_walker()
    t, tx = walker.tirx, walker.thread_var
    inner = t.IfThenElse(tx >= 200, t.Evaluate(1), t.Evaluate(2))
    walker.structure = extract_structure(t.IfThenElse(tx < 128, inner, None))
    assert walker.walk() == [(2, (0, 128))]


@needs_tilelang
def test_two_sided_complement_is_checked_against_parent():
    from tilesight_for_tilelang.errors import Refusal

    walker = role_walker()
    t, tx = walker.tirx, walker.thread_var
    node = extract_structure(t.IfThenElse(t.And(tx >= 64, tx < 128), t.Evaluate(1), t.Evaluate(2)))
    out = []
    walker._stmt(node, (64, 192), out)
    assert out == [(1, (64, 128)), (2, (128, 192))]
    with pytest.raises(Refusal, match="two-sided"):
        walker._stmt(node, None, [])


@needs_tilelang
def test_element_predicate_intersects_existing_selection_and_actor():
    walker = role_walker()
    t, tx = walker.tirx, walker.thread_var
    walker.thread_select = (0, 32, 8)
    walker._stmt = lambda node, actor, out: out.append((int(node.statement.value), walker.thread_select))
    node = extract_structure(t.IfThenElse(tx % 64 == 0, t.Evaluate(1), t.Evaluate(2)))
    out = []
    walker._predicated(node, (64, 128), out)
    assert out == [(1, (64, 1, 1)), (2, (96, 1, 1))]
    assert walker.thread_select == (0, 32, 8)
