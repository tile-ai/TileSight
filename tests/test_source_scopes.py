"""Scope registration consumes explicit traversal state and entry snapshots."""
from contextlib import contextmanager
import pytest
from conftest import needs_tilelang
from test_source_invocations import native, event, branch_tree
from test_source_hydration import sample, walk
from tilesight_for_tilelang.semantics.collector import EventCollector
from tilesight_for_tilelang.semantics.contracts import Op, ParticipationDomain, SourceRef
from tilesight_for_tilelang.semantics.dependencies.source_input import collect_source


def interpret(tree, context):
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
    return interpret(tree, lambda n, d: (), domain=root_domain(context))


@needs_tilelang
@pytest.mark.parametrize("kind", ["branch", "scalar", "selector", "escape", "empty", "retained"])
def test_status_controls_hooks_without_changing_original_structure(kind):
    tree, context = sample(kind)
    root, collector, visits = interpret(tree, context), EventCollector(), []
    @contextmanager
    def scope(node, domain, ancestors):
        assert node.interpretation_status == "interpreted"
        assert not node.children and not node.products
        visits.append(("enter", node.source, node.kind))
        event(collector, node.source, ())
        try:
            yield
        finally:
            visits.append(("exit", node.source, node.kind))
    def vocabulary(node, domain, ancestors):
        visits.append(("leaf", node.source, node.kind))
        return event(collector, node.source, ())
    result = collect_source(tree, context, collector, vocabulary, scope=scope)
    expected = []
    def trace(node):
        eligible = node.interpretation_status == "interpreted" and node.kind != "identity"
        leaf = node.kind in ("store", "evaluate")
        if eligible:
            expected.append(("leaf" if leaf else "enter", node.source, node.kind))
        for _, child in node.children:
            trace(child)
        if eligible and not leaf:
            expected.append(("exit", node.source, node.kind))
    trace(root)
    assert visits == expected
    assert len(result.invocations) == len(collector.events)
    for old, new in zip(walk(root), walk(result.root), strict=True):
        assert old.interpretation_status == new.interpretation_status
        assert old.gaps == new.gaps and old.source == new.source
    if kind == "retained":
        assert root.interpretation_status == "reached_unresolved"
        assert root.children[0][1].interpretation_status == "retained"
        assert not visits
    if kind == "empty":
        assert root.interpretation_status == "interpreted"
        assert root.children[0][1].interpretation_status == "empty"
    if kind == "selector":
        assert sum(v[0] == "enter" and v[2] == "selector" for v in visits) == 1


@needs_tilelang
def test_standalone_binding_and_deferred_declaration_use_entry_context_once():
    _, t, Context, extract, _ = native()
    scalar = t.decl_buffer((1,), "int32", name="s", scope="local.var")
    v = t.Var("v", "int32")
    barrier = t.Var("barrier", "handle")
    block = t.SBlock([], [], [], "decl", t.Evaluate(v),
                     annotations={"barrier_init": {barrier: [128, 256]}})
    tree = extract(t.SeqStmt([t.BufferStore(scalar, 3, [0]),
        t.Bind(v, t.BufferLoad(scalar, [0]) + 1),
        t.SBlockRealize([], t.const(True, "bool"), block)]))
    root, collector, recorded = interpret(tree, Context({})), EventCollector(), []
    @contextmanager
    def scope(node, domain, ancestors):
        if node.kind == "binding":
            assert not node.children
            assert v not in domain.expression_context.vmap
            recorded.append(("binding", int(domain.expression_context.subst(node.syntax.attribute("value")))))
        elif node.kind == "block":
            assert "block_effect_deferred:barrier_init" in node.gaps
            counts = node.syntax.attribute("annotations")["barrier_init"][barrier]
            recorded.append(("block", tuple(int(n) for n in counts)))
            assert int(domain.expression_context.subst(v)) == 4
        yield
    result = collect_source(tree, Context({}), collector, lambda n, d, a: event(collector, n.source, ()), scope=scope)
    assert recorded == [("binding", 4), ("block", (128, 256))]
    assert len(result.invocations) == 2  # Store/evaluate; scope hooks emitted no events.


@needs_tilelang
def test_same_scope_source_in_disjoint_domains_keeps_launch_extent_and_invocation():
    tvm, t, Context, extract, _ = native()
    bx = t.Var("bx", "int32")
    binding = t.IterVar(tvm.ir.Range(0, 4), bx, t.IterVar.ThreadIndex, "blockIdx.x")
    block = t.SBlock([], [], [], "arm", t.Evaluate(1))
    tree = extract(t.AttrStmt(binding, "thread_extent", 4,
        t.IfThenElse(bx != 2, t.SBlockRealize([], t.const(True, "bool"), block), None)))
    root, collector, blocks = interpret(tree, Context({})), EventCollector(), []
    @contextmanager
    def scope(node, domain, ancestors):
        if node.kind == "block":
            axis, = domain.axes
            bounds = domain.expression_context.ranges[bx]
            assert axis.extent == 4
            blocks.append((node.source, int(bounds.min), int(bounds.extent)))
            event(collector, node.source, ())
        yield
    result = collect_source(tree, Context({}), collector, lambda n, d, a: event(collector, n.source, ()), scope=scope)
    assert len(blocks) == 2 and blocks[0][0] == blocks[1][0]
    assert sorted((b[1], b[2]) for b in blocks) == [(0, 2), (3, 1)]
    assert len(result.events[blocks[0][0]]) == 2


@needs_tilelang
def test_missing_else_identity_does_not_revalidate_branch_condition():
    _, tree, context, _ = branch_tree()
    # branch_tree includes both arms; replace with a missing else.
    _, t, _, extract, _ = native()
    branch = tree.statement.body
    tree = extract(t.AttrStmt(tree.statement.node, "thread_extent", 4,
                             t.IfThenElse(branch.condition, branch.then_case, None)))
    root, collector, kinds = interpret(tree, context), EventCollector(), []
    assert any(n.kind == "identity" and n.interpretation_status == "interpreted" for n in walk(root))
    @contextmanager
    def scope(node, domain, ancestors):
        kinds.append(node.kind)
        yield
    collect_source(tree, context, collector, lambda n, d, a: event(collector, n.source, ()), scope=scope)
    assert kinds.count("branch") == 1 and "identity" not in kinds


@needs_tilelang
@pytest.mark.parametrize("mistake", ["unfinished", "wrong_source", "work", "exit_event", "suppress"])
def test_invalid_scope_hooks_are_internal_errors(mistake):
    tree, context = sample("scalar")
    root, collector = interpret(tree, context), EventCollector()
    @contextmanager
    def scope(node, domain, ancestors):
        if mistake == "unfinished":
            collector.reserve(node.source, "expression", ParticipationDomain(), ())
        elif mistake == "wrong_source":
            event(collector, SourceRef(("alien",)), ())
        elif mistake == "work":
            event(collector, node.source, (Op("elementwise", "wrong"),))
        try:
            yield
        except ValueError:
            if mistake != "suppress":
                raise
        finally:
            if mistake == "exit_event":
                event(collector, node.source, ())
    def vocabulary(node, domain, ancestors):
        if mistake == "suppress":
            raise ValueError("leaf failed")
        return event(collector, node.source, ())
    with pytest.raises(RuntimeError, match="finalized|source|work|exit|suppressed"):
        collect_source(tree, context, collector, vocabulary, scope=scope)


@needs_tilelang
def test_scope_cleanup_runs_on_failure_and_no_later_leaf_is_collected():
    tree, context = sample("scalar")
    root, collector, trace = interpret(tree, context), EventCollector(), []
    @contextmanager
    def scope(node, domain, ancestors):
        trace.append("enter")
        try:
            yield
        finally:
            trace.append("exit")
    def vocabulary(node, domain, ancestors):
        trace.append("leaf")
        raise ValueError("stop")
    with pytest.raises(ValueError, match="stop"):
        collect_source(tree, context, collector, vocabulary, scope=scope)
    assert trace == ["enter", "leaf", "exit"]
    assert not collector.events


@needs_tilelang
@pytest.mark.parametrize('form', ['attribute', 'for'])
@pytest.mark.parametrize('selection', ['value', 'range'])
def test_unresolved_cta_selection_is_known_before_scope_registration(form, selection):
    tvm, t, Context, extract, _ = native()
    bx, unknown = t.Var('bx', 'int32'), t.Var('unknown', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 4), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    statement = (t.AttrStmt(axis, 'thread_extent', 4, t.Evaluate(1))
                 if form == 'attribute' else
                 t.For(bx, 0, 4, t.ForKind.THREAD_BINDING, t.Evaluate(1), thread_binding=axis))
    context = Context({})
    if selection == 'value':
        context.vmap[bx] = unknown
    else:
        context.ranges[bx] = tvm.ir.Range.from_min_extent(0, unknown)
    collector = EventCollector()
    @contextmanager
    def scope(*args):
        pytest.fail('unresolved physical scope must not register an invocation')
        yield
    def leaf(*args):
        pytest.fail('retained body must not execute')
    result = collect_source(extract(statement), context, collector, leaf, scope=scope)
    assert result.root.interpretation_status == 'reached_unresolved'
    assert 'cta_selection_' + selection + '_not_interpreted' in result.root.gaps
    assert result.root.children[0][1].interpretation_status == 'retained'
    assert not result.invocations and not collector.events
