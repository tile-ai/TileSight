"""Replacement P0 owner, tested directly before public-entry migration."""

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.context_traversal import normalize_context, classify_ws_structure
from tilesight_for_tilelang.semantics.structure import extract_structure, WS_SCOPE_ATTRIBUTE
from tilesight_for_tilelang.semantics.scoped_context import restore_expressions, snapshot_expressions

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def walk(node):
    yield node
    for _, child in node.children:
        yield from walk(child)


def parse(stmt, context=None):
    raw = extract_structure(stmt)
    result = normalize_context(raw, context)
    assert {n.source for n in walk(raw)} <= {n.source for n in walk(result)}
    return result


def engine(node):
    return restore_expressions(node.context.expressions)


def test_snapshot_detaches_tables_and_nested_input_values():
    _, t, Context = native()
    v = t.Var('v', 'int32')
    context = Context({v: 3})
    values = [1, 2]
    context.contents[v] = ((2,), values)
    snapshot = snapshot_expressions(context)
    context.vmap[v] = t.IntImm('int32', 9)
    values[0] = 99
    scratch = restore_expressions(snapshot)
    assert int(scratch.vmap[v]) == 3 and scratch.contents[v][1] == (1, 2)
    scratch.vmap.clear()
    assert int(restore_expressions(snapshot).vmap[v]) == 3


def test_nested_symbolic_loop_protects_coordinates_and_exit():
    tvm, t, _ = native()
    i, k, n = (t.Var(name, 'int32') for name in ('i', 'k', 'n'))
    value = t.decl_buffer((1,), 'int32', scope='local.var', name='value')
    inner = t.For(k, 2, i + 1, t.ForKind.SERIAL, t.BufferStore(value, k, [0]))
    root = parse(t.SeqStmt([t.For(i, 0, n, t.ForKind.SERIAL, inner),
        t.IfThenElse(t.BufferLoad(value, [0]) == 0, t.Evaluate(1), t.Evaluate(2))]))
    loops = [x for x in walk(root) if x.loop is not None]
    assert tvm.ir.structural_equal(loops[1].loop.extent.value, i + 1)
    assert loops[0].loop.numeric_extent is None and loops[1].loop.numeric_extent is None
    assert not any(x.status == 'unknown_context' for x in walk(root))
    assert root.children[-1][1].branch.condition.status == 'unresolved'


@pytest.mark.parametrize('count', [0, 1, 3, None])
def test_generic_iteration_does_not_reuse_first_iteration_control(count):
    _, t, _ = native()
    k, n = t.Var('k', 'int32'), t.Var('n', 'int32')
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    body = t.SeqStmt([t.IfThenElse(t.BufferLoad(s, [0]) == 0, t.Evaluate(1), t.Evaluate(2)),
                      t.BufferStore(s, 1, [0])])
    root = parse(t.SeqStmt([t.BufferStore(s, 0, [0]),
        t.For(k, 0, n if count is None else count, t.ForKind.SERIAL, body),
        t.IfThenElse(t.BufferLoad(s, [0]) == (0 if count == 0 else 1), t.Evaluate(1), t.Evaluate(2))]))
    loop = root.children[1][1]
    choice = loop.children[0][1].children[0][1]
    if count == 0:
        assert choice.status == 'inactive'
    elif count == 1:
        assert dict(choice.children)['else'].status == 'inactive'
    else:
        assert all(child.status != 'inactive' for _, child in choice.children)
    after = root.children[-1][1].branch.condition
    if count is None:
        assert after.status == 'unresolved'
    else:
        assert after.integer_value == 1


def test_both_branch_nesting_orders_keep_scope_and_conditions():
    tvm, t, _ = native()
    i, k, n = (t.Var(name, 'int32') for name in ('i', 'k', 'n'))
    # The inner loop is conditional; the inner branch remains iteration-dependent.
    root = parse(t.For(i, 0, n, t.ForKind.SERIAL,
        t.IfThenElse(i > 2, t.For(k, 0, i + 1, t.ForKind.SERIAL,
            t.IfThenElse(k < i, t.Evaluate(k), t.Evaluate(i))), t.Evaluate(0))))
    choices = [x for x in walk(root) if x.branch is not None]
    assert len(choices) == 2
    assert tvm.ir.structural_equal(choices[0].branch.condition.original, i > 2)
    assert tvm.ir.structural_equal(choices[0].branch.condition.value, tvm.arith.Analyzer().simplify(i > 2))
    assert tvm.ir.structural_equal(choices[1].branch.condition.value, k < i)
    assert len(choices[1].context.axes) == 2
    assert len(choices[1].context.predicates) == 1
    assert all(child.status != 'inactive' for _, child in choices[1].children)


def test_zero_count_with_symbolic_start_is_inactive_and_negative_count_is_reported():
    _, t, _ = native()
    k, n = t.Var('k', 'int32'), t.Var('n', 'int32')
    scalar = t.decl_buffer((1,), 'int32', scope='local.var')
    for count in (0, -1):
        root = parse(t.SeqStmt([t.BufferStore(scalar, 1, [0]),
            t.For(k, n, count, t.ForKind.SERIAL, t.BufferStore(scalar, 9, [0])),
            t.IfThenElse(t.BufferLoad(scalar, [0]) == 1, t.Evaluate(1), t.Evaluate(2))]))
        loop = root.children[1][1]
        after = root.children[-1][1].branch.condition
        if count == 0:
            assert loop.children[0][1].status == 'inactive'
            assert after.integer_value == 1
        else:
            assert 'negative_loop_extent_not_interpreted' in loop.diagnostics
            assert loop.children[0][1].status == 'unknown_context'
            assert after.status == 'unresolved'


def test_unresolved_binding_does_not_leave_stale_value():
    _, t, Context = native()
    n = t.Var('n', 'int32')
    root = parse(t.SeqStmt([t.Bind(n, t.call_extern('int32', 'unknown_value')),
        t.IfThenElse(n == 3, t.Evaluate(1), t.Evaluate(2))]), Context({n: 3}))
    branch = root.children[-1][1]
    assert branch.branch.condition.value is None
    assert all(child.status != 'inactive' for _, child in branch.children)


@pytest.mark.parametrize('attribute', ['async_scope', 'unknown_scope'])
def test_wrapper_exit_preserves_unknown_and_excludes_local_allocations(attribute):
    _, t, _ = native()
    outer = t.decl_buffer((1,), 'int32', scope='local.var', name='outer')
    inner = t.decl_buffer((1,), 'int32', scope='local.var', name='inner')
    body = t.SeqStmt([t.AllocBuffer(inner), t.BufferStore(inner, 3, [0]), t.BufferStore(outer, 4, [0])])
    root = parse(t.SeqStmt([t.BufferStore(outer, 1, [0]),
        t.AttrStmt(t.StringImm('default'), attribute, 1, body),
        t.IfThenElse(t.BufferLoad(outer, [0]) == 4, t.Evaluate(1), t.Evaluate(2))]))
    after = engine(root.children[-1][1])
    assert root.children[-1][1].branch.condition.status == 'unresolved'
    assert inner.data not in after.scalar_buffers


def test_unknown_wrapper_does_not_invalidate_unaffected_values_or_replace_prior_reason():
    _, t, Context = native()
    affected = t.decl_buffer((1,), 'int32', scope='local.var', name='affected')
    stable = t.decl_buffer((1,), 'int32', scope='local.var', name='stable')
    context = Context({})
    context.assign_scalar(stable, t.IntImm('int32', 7))
    context.invalidate_scalar(affected, 'prior_escape')
    root = parse(t.SeqStmt([
        t.AttrStmt(t.StringImm('x'), 'unknown', 1, t.BufferStore(affected, 3, [0])),
        t.IfThenElse(t.BufferLoad(affected, [0]) == 3, t.Evaluate(1), t.Evaluate(0)),
        t.IfThenElse(t.BufferLoad(stable, [0]) == 7, t.Evaluate(1), t.Evaluate(0))]), context)
    assert 'prior_escape' in root.children[-2][1].branch.condition.diagnostics
    assert root.children[-1][1].branch.condition.integer_value == 1


@pytest.mark.parametrize('tag', ['threadIdx.x', 'blockIdx.x'])
def test_physical_participants_are_not_temporal_iterations_of_private_state(tag):
    tvm, t, _ = native()
    coordinate = t.Var('index', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 32), coordinate, t.IterVar.ThreadIndex, tag)
    scalar = t.decl_buffer((1,), 'int32', scope='local.var')
    body = t.SeqStmt([t.IfThenElse(t.BufferLoad(scalar, [0]) == 0, t.Evaluate(1), t.Evaluate(2)),
                      t.BufferStore(scalar, 1, [0])])
    root = parse(t.SeqStmt([t.BufferStore(scalar, 0, [0]), t.AttrStmt(axis, 'thread_extent', 32, body)]))
    branch = next(node for node in walk(root) if node.branch is not None)
    assert dict(branch.children)['else'].status == 'inactive'


@pytest.mark.parametrize('marked', [False, True])
def test_thread_partitions_and_ws_groups_do_not_assume_serial_roles(marked):
    tvm, t, _ = native()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    thread = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.SeqStmt([t.Evaluate(99), t.IfThenElse(tx < 128,
        t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(k)), t.Evaluate(tx))])
    if marked:
        body = t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 0, body)
    root = parse(t.AttrStmt(thread, 'thread_extent', 256, body))
    branch = next(x for x in walk(root) if x.branch is not None)
    assert branch.branch.classification == 'participant_partition'
    assert all(not child.context.empty for _, child in branch.children)
    groups = classify_ws_structure(root)
    assert len(groups) == int(marked)
    if marked:
        assert len(groups[0].partitions) == 1 and len(groups[0].common) == 1
    ranges = [engine(child).ranges[tx] for _, child in branch.children]
    assert [(int(r.min), int(r.extent)) for r in ranges] == [(0, 128), (128, 128)]


def test_selected_cta_keeps_canonical_launch_domain():
    tvm, t, Context = native()
    bx = t.Var('bx', 'int32')
    block = t.IterVar(tvm.ir.Range(0, 8), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    root = parse(t.AttrStmt(block, 'thread_extent', 8, t.Evaluate(bx)), Context({bx: 3}))
    assert root.loop.numeric_extent == 8
    child = root.children[0][1]
    assert int(engine(child).ranges[bx].min) == 3
    assert child.context.predicates[0].value is not None
    assert bx not in engine(child).vmap


@pytest.mark.parametrize('boundary', ['minimum', 'extent', 'predicate'])
def test_control_header_escape_reaches_body_and_continuation(boundary):
    _, t, _ = native()
    scalar = t.decl_buffer((1,), 'int32', scope='local.var')
    k = t.Var('k', 'int32')
    escaped = t.call_extern('int32', 'control', t.address_of(t.BufferLoad(scalar, [0])))
    condition = t.BufferLoad(scalar, [0]) == 0
    choice = lambda: t.IfThenElse(condition, t.Evaluate(1), t.Evaluate(2))
    if boundary == 'predicate':
        control = t.SBlockRealize([], escaped != 0, t.SBlock([], [], [], 'body', choice()))
    else:
        control = t.For(k, escaped if boundary == 'minimum' else 0,
                        escaped if boundary == 'extent' else 1, t.ForKind.SERIAL, choice())
    root = parse(t.SeqStmt([t.BufferStore(scalar, 0, [0]), control, choice()]))
    choices = [node for node in walk(root) if node.branch is not None]
    assert len(choices) == 2
    for node in choices:
        assert node.branch.condition.status == 'unresolved'
        assert all(child.status != 'inactive' for _, child in node.children)


def test_one_bound_escape_cannot_freeze_other_bound_to_stale_zero():
    _, t, _ = native()
    scalar = t.decl_buffer((1,), 'int32', scope='local.var')
    k = t.Var('k', 'int32')
    escaped = t.call_extern('int32', 'minimum', t.address_of(t.BufferLoad(scalar, [0])))
    root = parse(t.SeqStmt([t.BufferStore(scalar, 0, [0]),
        t.For(k, escaped, t.BufferLoad(scalar, [0]), t.ForKind.SERIAL, t.Evaluate(1))]))
    loop = root.children[-1][1]
    assert loop.loop.extent.value is None
    assert loop.children[0][1].status != 'inactive'
    assert 'memory_version_unresolved' in loop.diagnostics


@pytest.mark.parametrize('condition_kind,classification', [
    ('thread', 'participant_partition'), ('literal', 'uniform'),
    ('private', 'runtime'), ('mixed', 'runtime')])
def test_branch_classification_does_not_assume_private_load_is_uniform(condition_kind, classification):
    tvm, t, _ = native()
    tx = t.Var('tx', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    private = t.decl_buffer((4,), 'int32', scope='local')
    load = t.BufferLoad(private, [0])
    condition = {'thread': tx < 16, 'literal': t.const(True, 'bool'),
                 'private': load > 0, 'mixed': tx < load}[condition_kind]
    root = parse(t.AttrStmt(axis, 'thread_extent', 32,
                          t.IfThenElse(condition, t.Evaluate(1), t.Evaluate(2))))
    branch = next(node for node in walk(root) if node.branch is not None)
    assert branch.branch.classification == classification
    if condition_kind in ('private', 'mixed'):
        assert branch.branch.condition.value is None
        assert len(branch.children) == 2
        assert all(child.status != 'inactive' for _, child in branch.children)


@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_primary_context_tree_without_backend(name, monkeypatch):
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.context import input_context
    from tilesight_for_tilelang import backend
    def forbidden(*args, **kwargs):
        raise AssertionError('context traversal called backend')
    monkeypatch.setattr(backend, 'load', forbidden)
    request = example_request(name)
    resolved = resolve(request)
    captured = capture(resolved.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(resolved.pass_configs))
    context, _, _ = input_context(captured.planned, request.bindings, require_complete=False)
    result = parse(captured.planned.body, context)
    assert not any(node.status == 'unknown_context' for node in walk(result))
    assert len(tuple(walk(extract_structure(captured.planned.body)))) == {
        'gemm': 53, 'gqa': 229, 'gelu': 14, 'sum': 17}[name]
