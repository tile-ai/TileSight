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
    """Retained only for the unmigrated positive stride-selection obligation."""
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


def interpret_roles(t, tx, statement):
    """Observe the actual recursive domains; do not interpret predicates here."""
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    syntax = extract_structure(t.AttrStmt(iv, 'thread_extent', 256, statement))
    initial, observed = root_domain(), []
    def record(node, domain):
        bound = domain.expression_context.ranges[tx]
        begin, count = int(bound.min), int(bound.extent)
        observed.append((int(node.statement.value), (begin, begin + count), node.source))
        return ()
    result = interpret(syntax, record, domain=initial)
    def nodes(node):
        yield node
        for _, child in node.children:
            yield from nodes(child)
    assert not [(n.source, n.gaps) for n in nodes(result) if n.gaps]
    assert not initial.axes and not initial.expression_context.ranges
    return observed, tuple(nodes(result)), syntax


@needs_tilelang
def test_nested_else_excludes_threads_outside_outer_then():
    from tilelang import tvm
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    inner = t.IfThenElse(tx < 64, t.Evaluate(1), t.Evaluate(2))
    outer = t.IfThenElse(tx < 128, t.SeqStmt([inner, t.Evaluate(5)]), t.Evaluate(3))
    observed, _, _ = interpret_roles(t, tx, t.SeqStmt([outer, t.Evaluate(4)]))
    # Parallel branch traversal order is not inter-thread execution order.
    assert {(value, bounds) for value, bounds, _ in observed} == {
        (1, (0, 64)), (2, (64, 128)), (3, (128, 256)),
        (5, (0, 128)), (4, (0, 256)),
    }
    assert len(observed) == 5


@needs_tilelang
def test_unreachable_thread_arm_is_not_visited():
    from tilelang import tvm
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    inner = t.IfThenElse(tx >= 200, t.Evaluate(1), t.Evaluate(2))
    observed, nodes, _ = interpret_roles(t, tx, t.IfThenElse(tx < 128, inner, None))
    assert [(value, bounds) for value, bounds, _ in observed] == [(2, (0, 128))]
    inactive, = [n for n in nodes if n.kind == 'evaluate' and int(n.syntax.statement.value) == 1]
    assert inactive.domain.empty and inactive.interpretation_status == 'empty'


@needs_tilelang
def test_two_sided_complement_is_checked_against_parent():
    from tilelang import tvm
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    central = t.IfThenElse(t.And(tx >= 64, tx < 128), t.Evaluate(1), t.Evaluate(2))
    narrowed = t.IfThenElse(t.And(tx >= 64, tx < 192), central, None)
    observed, _, _ = interpret_roles(t, tx, narrowed)
    assert {(value, bounds) for value, bounds, _ in observed} == {(1, (64, 128)), (2, (128, 192))}
    assert len(observed) == 2
    observed, _, _ = interpret_roles(t, tx, central)
    yes = [(bounds, source) for value, bounds, source in observed if value == 1]
    no = sorted((bounds, source) for value, bounds, source in observed if value == 2)
    assert len(yes) == 1 and yes[0][0] == (64, 128)
    assert [bounds for bounds, _ in no] == [(0, 64), (128, 256)]
    # One original else occurrence, two disjoint domain invocations. Neither
    # interpretation claims they form one WS actor or complete kernel latency.
    assert no[0][1] == no[1][1] and no[0][1] != yes[0][1]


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
