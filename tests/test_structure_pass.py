"""P0 is independently usable and never masquerades as semantic analysis."""

import json
import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import (
    ContextNode, ContextSnapshot, ExpressionSnapshot, SourceRef, StatementNode, StructureResult,
)
from tilesight_for_tilelang.semantics.scoped_context import restore_expressions
from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE, extract_structure
from tilesight_for_tilelang.semantics.structure_pass import (
    analyze_structure, normalize_structure, structure_report, structure_summary, walk_structure,
)


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def test_stage_summary_needs_no_compiler_and_does_not_invent_work():
    raw = StatementNode('evaluate', SourceRef(('root',)), object())
    normalized = ContextNode('evaluate', raw.source, (),
        ContextSnapshot(raw.source, ExpressionSnapshot((), ())), syntax=raw)
    summary = structure_summary(StructureResult(raw, normalized))
    assert json.loads(json.dumps(summary)) == summary
    assert summary['coverage_status'] == 'complete'
    assert summary['workload'] == summary['dependencies'] == 'not_analyzed'
    assert summary['ws_classification'] == 'absent'


@needs_tilelang
def test_structure_mode_has_no_semantic_hooks_counts_or_selector_rewrites(monkeypatch):
    _, t, _ = native()
    from tilesight_for_tilelang.semantics.dependencies import recursive
    def forbidden(*args, **kwargs):
        raise AssertionError('semantic work or selector normalization ran')
    monkeypatch.setattr(recursive, 'interpret', forbidden)
    monkeypatch.setattr(recursive, 'measure_domain', forbidden)
    monkeypatch.setattr(recursive.selectors, 'recognize', forbidden)
    monkeypatch.setattr(recursive, 'decode_swizzle', forbidden)
    k = t.Var('k', 'int32')
    body = t.IfThenElse(k == 1, t.Evaluate(k), None)
    result = analyze_structure(t.For(k, 0, 3, t.ForKind.SERIAL, body))
    assert result.normalized_root.kind == 'loop'
    assert not result.missing_sources
    report = json.loads(json.dumps(structure_report(result)))
    assert report['summary']['workload'] == 'not_analyzed'
    assert report['raw_tree']['children'][0]['role'] == 'body'
    for node in walk_structure(result.normalized_root):
        assert isinstance(node, ContextNode)
        assert not hasattr(node, 'products') and not hasattr(node, 'measure')


@needs_tilelang
def test_sequence_scalar_control_and_both_branch_arms_remain():
    _, t, _ = native()
    scalar = t.decl_buffer((1,), 'int32', name='control', scope='local.var')
    source = t.SeqStmt([
        t.BufferStore(scalar, 1, [0]),
        t.IfThenElse(t.BufferLoad(scalar, [0]) == 1, t.Evaluate(11), t.Evaluate(22)),
    ])
    result = analyze_structure(source)
    branch = result.normalized_root.children[1][1]
    arms = dict(branch.children)
    assert not arms['then'].context.empty and arms['else'].context.empty
    assert len(tuple(walk_structure(result.raw_root))) == 5
    assert not result.missing_sources


@needs_tilelang
def test_symbolic_loop_retains_range_and_does_not_publish_single_body_exit():
    _, t, _ = native()
    k, n = t.Var('k', 'int32'), t.Var('n', 'int32')
    scalar = t.decl_buffer((1,), 'int32', name='control', scope='local.var')
    source = t.SeqStmt([t.BufferStore(scalar, 0, [0]),
        t.For(k, 2, n, t.ForKind.SERIAL, t.BufferStore(scalar, 1, [0])),
        t.IfThenElse(t.BufferLoad(scalar, [0]) == 1, t.Evaluate(1), t.Evaluate(2))])
    result = analyze_structure(source)
    loop = result.normalized_root.children[1][1]
    assert loop.syntax.attribute('extent').same_as(n)
    assert int(loop.syntax.attribute('min')) == 2
    assert loop.status == 'interpreted'
    assert loop.loop.numeric_extent is None
    assert loop.children[0][1].status == 'interpreted'
    branch = result.normalized_root.children[2][1]
    assert branch.branch.condition.status == 'unresolved'
    assert branch.branch.condition.query_ref
    assert all(not child.context.empty for _, child in branch.children)
    assert result.coverage_status == 'limited' and not result.missing_sources


@needs_tilelang
def test_unknown_wrapper_children_have_no_guessed_context_and_exit_invalidates():
    _, t, Context = native()
    k = t.Var('k', 'int32')
    scalar = t.decl_buffer((1,), 'int32', name='s', scope='local.var')
    branch = t.IfThenElse(k == 4, t.Evaluate(1), t.Evaluate(2))
    wrapper = t.AttrStmt(k, 'unrecognized_scope', 1, branch)
    source = t.SeqStmt([t.BufferStore(scalar, 3, [0]), wrapper,
        t.IfThenElse(t.BufferLoad(scalar, [0]) == 3, t.Evaluate(3), t.Evaluate(4))])
    result = analyze_structure(source, Context({k: 4}))
    retained = result.normalized_root.children[1][1].children[0][1]
    assert retained.status == 'unknown_context'
    assert not restore_expressions(retained.context.expressions).vmap
    assert not restore_expressions(retained.context.expressions).loads
    assert all(not child.context.empty for _, child in retained.children)
    last = result.normalized_root.children[2][1]
    assert dict(last.children)['else'].context.empty  # wrapper has no effect on scalar
    assert not result.missing_sources


@needs_tilelang
@pytest.mark.parametrize('attribute', ['reduce_scope', 'async_scope'])
def test_registered_p0_scope_preserves_body_context_without_semantic_migration(attribute):
    tvm, t, _ = native()
    from tilesight_for_tilelang.semantics.dependencies.recursive import interpret
    tx, k, n = (t.Var(name, 'int32') for name in ('tx', 'k', 'n'))
    binding = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    lhs, rhs = t.Var('lhs', 'int32'), t.Var('rhs', 'int32')
    metadata = (t.CommReducer([lhs], [rhs], [lhs + rhs], [t.const(0, 'int32')])
                if attribute == 'reduce_scope' else t.StringImm('default'))
    loop = t.For(k, 0, n, t.ForKind.SERIAL, t.IfThenElse(tx < 16, t.Evaluate(k), None))
    wrapper = t.AttrStmt(metadata, attribute, 1, loop)
    source = t.AttrStmt(binding, 'thread_extent', 32, t.SeqStmt([t.Bind(n, 4), wrapper]))
    result = analyze_structure(source)
    nodes = tuple(walk_structure(result.normalized_root))
    wrapped = next(x for x in nodes if x.kind == 'attribute' and x.syntax.attribute('attr_key') == attribute)
    assert wrapped.syntax.attribute('node').same_as(metadata)
    parsed_loop = wrapped.children[0][1]
    assert parsed_loop.status == 'interpreted'
    assert parsed_loop.loop.numeric_extent == 4
    branch = parsed_loop.children[0][1]
    assert int(restore_expressions(branch.context.expressions).ranges[tx].extent) == 32
    assert branch.context.axes[-1].variable.same_as(k)
    assert not result.retained_sources and not result.missing_sources
    assert result.coverage_status == 'complete'
    assert all(isinstance(x, ContextNode) and not hasattr(x, 'products') for x in nodes)
    # The ordinary semantic route still owns its separate migration checkpoint.
    old = interpret(result.raw_root)
    old_scope = next(x for x in walk_structure(old) if x.source == wrapped.source)
    assert old_scope.interpretation_status == 'reached_unresolved'


@needs_tilelang
@pytest.mark.parametrize('initialized', [False, True])
def test_async_scope_does_not_export_first_or_existing_scalar_write_as_completed(initialized):
    _, t, _ = native()
    scalar = t.decl_buffer((1,), 'int32', name='pending', scope='local.var')
    stable = t.decl_buffer((1,), 'int32', name='stable', scope='local.var')
    items = [t.BufferStore(stable, 7, [0])]
    if initialized:
        items.append(t.BufferStore(scalar, 0, [0]))
    items += [t.AttrStmt(t.StringImm('default'), 'async_scope', 1, t.BufferStore(scalar, 1, [0])),
        t.IfThenElse(t.BufferLoad(scalar, [0]) == 1, t.Evaluate(1), t.Evaluate(2)),
        t.IfThenElse(t.BufferLoad(stable, [0]) == 7, t.Evaluate(3), t.Evaluate(4))]
    result = analyze_structure(t.SeqStmt(items))
    pending = result.normalized_root.children[-2][1]
    assert all(not child.context.empty for _, child in pending.children)
    assert pending.branch.condition.status == 'unresolved'
    assert 'definition_rule_unavailable:scope_exit' in pending.branch.condition.diagnostics
    known = result.normalized_root.children[-1][1]
    assert dict(known.children)['else'].context.empty
    assert not result.retained_sources and not result.missing_sources


@needs_tilelang
def test_async_scope_export_does_not_reintroduce_block_local_scalar():
    _, t, _ = native()
    inner = t.decl_buffer((1,), 'int32', name='inner', scope='local.var')
    block = t.SBlockRealize([], t.const(True, 'bool'), t.SBlock([], [], [], 'inner',
        t.BufferStore(inner, 3, [0]), alloc_buffers=[inner]))
    source = t.SeqStmt([t.AttrStmt(t.StringImm('default'), 'async_scope', 1, block),
        t.IfThenElse(t.BufferLoad(inner, [0]) == 3, t.Evaluate(1), t.Evaluate(0))])
    result = analyze_structure(source)
    following = restore_expressions(result.normalized_root.children[-1][1].context.expressions)
    assert inner.data not in following.scalar_buffers
    assert inner.data not in following.unknown_loads
    assert result.normalized_root.children[-1][1].branch.condition.status == 'unresolved'
    assert not result.retained_sources


@needs_tilelang
@pytest.mark.parametrize('attribute', ['reduce_scope', 'async_scope'])
def test_scope_sequence_allocation_is_visible_inside_but_does_not_escape(attribute):
    _, t, _ = native()
    inner = t.decl_buffer((1,), 'int32', name='inner', scope='local.var')
    outer = t.decl_buffer((1,), 'int32', name='outer', scope='local.var')
    lhs, rhs = t.Var('lhs', 'int32'), t.Var('rhs', 'int32')
    metadata = (t.CommReducer([lhs], [rhs], [lhs + rhs], [t.const(0, 'int32')])
                if attribute == 'reduce_scope' else t.StringImm('default'))
    body = t.SeqStmt([t.AllocBuffer(inner), t.BufferStore(inner, 3, [0]),
        t.IfThenElse(t.BufferLoad(inner, [0]) == 3, t.Evaluate(1), t.Evaluate(2)),
        t.BufferStore(outer, 5, [0])])
    source = t.SeqStmt([t.AttrStmt(metadata, attribute, 1, body),
        t.IfThenElse(t.BufferLoad(inner, [0]) == 3, t.Evaluate(1), t.Evaluate(2)),
        t.IfThenElse(t.BufferLoad(outer, [0]) == 5, t.Evaluate(1), t.Evaluate(2))])
    result = analyze_structure(source)
    wrapper = result.normalized_root.children[0][1]
    inside = wrapper.children[0][1].children[2][1]
    assert dict(inside.children)['else'].context.empty
    following = restore_expressions(result.normalized_root.children[-1][1].context.expressions)
    assert inner.data not in following.scalar_buffers
    assert inner.data not in following.unknown_loads
    assert result.normalized_root.children[-2][1].branch.condition.status == 'unresolved'
    condition = result.normalized_root.children[-1][1].branch.condition
    if attribute == 'async_scope':
        assert condition.status == 'unresolved'
    else:
        assert condition.integer_value == 1
    assert not result.retained_sources and not result.missing_sources


@needs_tilelang
def test_async_scope_keeps_existing_pointer_escape_diagnostic():
    _, t, _ = native()
    scalar = t.decl_buffer((1,), 'int32', name='escaped', scope='local.var')
    pointer = t.Var('pointer', 'handle')
    body = t.SeqStmt([t.Bind(pointer, t.call_intrin('handle', 'tirx.address_of', t.BufferLoad(scalar, [0]))),
                     t.Evaluate(t.call_extern('int32', 'opaque', pointer))])
    source = t.SeqStmt([t.BufferStore(scalar, 1, [0]),
        t.AttrStmt(t.StringImm('default'), 'async_scope', 1, body),
        t.IfThenElse(t.BufferLoad(scalar, [0]) == 1, t.Evaluate(1), t.Evaluate(2))])
    result = analyze_structure(source)
    branch = result.normalized_root.children[-1][1]
    assert branch.branch.condition.status == 'unresolved' and branch.branch.condition.diagnostics
    assert all(not child.context.empty for _, child in branch.children)
    assert not result.retained_sources


@needs_tilelang
def test_lexical_binding_shadow_does_not_escape_scope():
    _, t, _ = native()
    outer, inner = t.Var('v', 'int32'), t.Var('v', 'int32')
    # Name equality must not override opaque variable identity.
    scope = t.SBlockRealize([], t.const(True, 'bool'), t.SBlock([], [], [], 'inner',
        t.SeqStmt([t.Bind(inner, 9), t.IfThenElse(inner == 9, t.Evaluate(1), t.Evaluate(2))])))
    source = t.SeqStmt([t.Bind(outer, 4), scope,
        t.IfThenElse(outer == 4, t.Evaluate(3), t.Evaluate(4))])
    result = analyze_structure(source)
    last = result.normalized_root.children[2][1]
    assert dict(last.children)['else'].context.empty
    assert not result.missing_sources


@needs_tilelang
@pytest.mark.parametrize('marked', [False, True])
def test_thread_partition_is_not_automatically_ws(marked):
    tvm, t, _ = native()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    binding = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    choice = t.IfThenElse(tx < 128,
        t.For(k, 0, 8, t.ForKind.SERIAL, t.Evaluate(k)), t.Evaluate(tx))
    body = t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 0, choice) if marked else choice
    result = analyze_structure(t.AttrStmt(binding, 'thread_extent', 256, body))
    assert any(p.status == 'thread_partition' for p in result.partitions)
    report = structure_summary(result)
    assert report['ws_classification'] == ('identified' if marked else 'unresolved')
    branch = next(n for n in walk_structure(result.normalized_root) if n.kind == 'branch')
    ranges = [restore_expressions(child.context.expressions).ranges[tx] for _, child in branch.children]
    assert [(int(r.min), int(r.extent)) for r in ranges] == [(0, 128), (128, 128)]
    assert not result.missing_sources
    full = structure_report(result)
    for fact in full['summary']['partitions'] + full['summary']['issues']:
        node = full['normalized_tree']
        for index in fact['occurrence']:
            node = node['children'][index]['node']
        assert node['source'] == fact['source']


@needs_tilelang
def test_unknown_call_is_preserved_without_work_interpretation():
    _, t, _ = native()
    statement = t.Evaluate(t.call_extern('int32', 'some_unknown_operation'))
    result = analyze_structure(statement)
    assert result.raw_root.statement.same_as(statement)
    assert result.coverage_status == 'complete'
    assert not hasattr(result.normalized_root, 'products')


@needs_tilelang
def test_data_dependent_branch_report_does_not_claim_resolved_context():
    _, t, _ = native()
    flags = t.decl_buffer((1,), 'int32', name='flags')
    result = analyze_structure(t.IfThenElse(t.BufferLoad(flags, [0]) != 0,
                                          t.Evaluate(1), t.Evaluate(2)))
    report = structure_report(result)
    assert report['normalized_tree']['branch']['classification'] == 'runtime'
    assert all(arm['node']['activation_status'] in ('symbolic', 'unresolved')
               for arm in report['normalized_tree']['children'])
    assert report['summary']['coverage_status'] == 'complete'
    assert not result.missing_sources


@needs_tilelang
def test_assumption_annotation_does_not_hide_body_or_assert_a_known_branch():
    _, t, _ = native()
    n = t.Var('n', 'int32')
    result = analyze_structure(t.AttrStmt(n > 0, 'tl.assume', t.StringImm('positive'),
        t.IfThenElse(n > 0, t.Evaluate(1), t.Evaluate(2))))
    branch = result.normalized_root.children[0][1]
    assert branch.status != 'unknown_context'
    assert all(not child.context.empty for _, child in branch.children)
    assert not result.missing_sources


@needs_tilelang
def test_ws_marker_elsewhere_does_not_classify_unrelated_partition():
    tvm, t, _ = native()
    tx = t.Var('tx', 'int32')
    binding = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    source = t.SeqStmt([t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 0, t.Evaluate(1)),
        t.IfThenElse(tx < 16, t.Evaluate(2), t.Evaluate(3))])
    result = analyze_structure(t.AttrStmt(binding, 'thread_extent', 32, source))
    assert structure_summary(result)['ws_classification'] == 'unresolved'


@needs_tilelang
def test_declaration_and_block_initialization_remain_in_tree():
    _, t, _ = native()
    b = t.decl_buffer((4,), 'float32', name='b', scope='shared')
    source = t.SeqStmt([t.AllocBuffer(b), t.Evaluate(1)])
    result = analyze_structure(source)
    assert result.normalized_root.children[0][1].kind == 'declaration'
    assert not result.missing_sources


@needs_tilelang
def test_schema_two_preserves_distinct_axis_identity_without_rendering_queries(monkeypatch):
    _, t, _ = native()
    from tilesight_for_tilelang.semantics import context_traversal, dependencies
    outer, inner, n = t.Var('i', 'int32'), t.Var('i', 'int32'), t.Var('n', 'int32')
    result = analyze_structure(t.For(outer, 0, n, t.ForKind.SERIAL,
        t.For(inner, 0, outer + 1, t.ForKind.SERIAL,
              t.IfThenElse(inner < outer, t.Evaluate(inner), t.Evaluate(outer)))))
    def forbidden(*args, **kwargs):
        raise AssertionError('renderer reinterpreted context')
    monkeypatch.setattr(context_traversal, 'normalize_context', forbidden)
    monkeypatch.setattr(dependencies.domains, 'resolve', forbidden)
    report = json.loads(json.dumps(structure_report(result)))
    assert report['schema_version'] == 5
    tree = report['normalized_tree']
    second = tree['children'][0]['node']
    branch = second['children'][0]['node']
    assert tree['loop']['axis_ref'] != second['loop']['axis_ref']
    assert branch['axes'][0]['variable'] == branch['axes'][1]['variable'] == 'i'
    assert len({axis['axis_ref'] for axis in branch['axes']}) == 2
    assert tree['loop']['numeric_extent'] is None
    assert 'i' in second['loop']['extent']['value']


@needs_tilelang
def test_report_helpers_return_builtin_json_values_even_before_payload():
    _, t, _ = native()
    from tilesight_for_tilelang.semantics.structure_pass import syntax_report
    k = t.Var('k', 'int32')
    result = analyze_structure(t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(k)))
    def builtin(value):
        if type(value) is dict:
            assert all(type(key) is str for key in value)
            for child in value.values():
                builtin(child)
        elif type(value) is list:
            for child in value:
                builtin(child)
        else:
            assert type(value) in (str, int, float, bool, type(None))
    builtin(syntax_report(result.raw_root))
    builtin(structure_report(result))


@needs_tilelang
def test_unrelated_context_diagnostic_is_not_a_ws_classification():
    _, t, _ = native()
    result = analyze_structure(t.AttrStmt(t.StringImm('x'), 'unknown_scope', 1, t.Evaluate(0)))
    assert result.coverage_status == 'limited'
    assert structure_summary(result)['ws_classification'] == 'absent'


@needs_tilelang
@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_primary_example_structure_without_tilesight(name, tmp_path, monkeypatch):
    from time import perf_counter
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang import backend
    _, t, Context = native()
    def forbidden(*args, **kwargs):
        raise AssertionError('structure pass called TileSight')
    monkeypatch.setattr(backend, 'load', forbidden)
    request = example_request(name)
    started = perf_counter()
    resolved = resolve(request)
    captured = capture(resolved.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(resolved.pass_configs))
    capture_seconds = perf_counter() - started
    # Shape symbols can live in buffer declarations rather than func.params.
    # Test setup supplies opaque symbol bindings; public request hydration is a
    # separate entry milestone, not delegated to the semantic Walker here.
    symbols = {p for p in captured.planned.params if str(p.dtype).startswith(('int', 'uint'))}
    for buffer in captured.planned.buffer_map.values():
        for dim in tuple(buffer.shape) + tuple(buffer.strides):
            t.stmt_functor.post_order_visit(dim,
                lambda x: symbols.add(x) if isinstance(x, t.Var) else None)
    context = Context({p: request.bindings[p.name] for p in symbols if p.name in request.bindings})
    started = perf_counter()
    result = analyze_structure(captured.planned.body, context)
    structure_seconds = perf_counter() - started
    report = structure_report(result)
    report.update(example=name, capture_seconds=capture_seconds, structure_seconds=structure_seconds,
                  planned_ir_sha256=captured.planned_sha256, compiler=dict(captured.compiler))
    (tmp_path / 'structure.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert not result.missing_sources
    assert report['summary']['source_nodes'] > 1
    assert all(isinstance(n, ContextNode) and not hasattr(n, 'products')
               for n in walk_structure(result.normalized_root))
    expected_nodes = {'gemm': 53, 'gqa': 229, 'gelu': 14, 'sum': 17}
    assert report['summary']['source_nodes'] == expected_nodes[name]
    if name in ('gemm', 'gqa'):
        assert any(p.status == 'thread_partition' for p in result.partitions)
        assert not result.retained_sources
    else:
        assert report['summary']['ws_classification'] == 'absent'
