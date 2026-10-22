"""Entry, reaching definition and scope exit share one demand-driven contract."""

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
from tilesight_for_tilelang.semantics.expression_index import build_query_index
from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure, structure_report

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def ask(statement, context=None, *, which=-1, stage='structure'):
    _, _, Context = native()
    index = build_query_index(extract_structure(statement))
    use = [u for u in index.uses if u.operand == 'condition'][which]
    return ExpressionResolver(index).resolve(ExpressionQuery(use.use_id, stage), context or Context({}))


@pytest.mark.parametrize('initial', [None, 0])
@pytest.mark.parametrize('count', [0, 1, 3, 10**9])
def test_overwrite_exit_and_generic_state_are_separate(initial, count):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    k = t.Var('k', 'int32')
    read = t.BufferLoad(s, [0])
    choice = lambda: t.IfThenElse(read == 4, t.Evaluate(1), t.Evaluate(2))
    prefix = [] if initial is None else [t.BufferStore(s, initial, [0])]
    statement = t.SeqStmt(prefix + [t.For(k, 0, count, t.ForKind.SERIAL,
        t.SeqStmt([choice(), t.BufferStore(s, 4, [0])])), choice()])
    result = ask(statement)
    if count == 0 and initial is None:
        assert result.status == 'unresolved'
    else:
        assert result.status == 'constant' and int(result.value) == int(count > 0)
    if count > 1:
        assert result.loop_summaries[0].kind == 'constant_overwrite_exit'
        assert result.loop_summaries[0].initial is None
        assert ask(statement, which=0).status == 'unresolved'


@pytest.mark.parametrize('effect_position', ['before', 'after', 'conditional'])
def test_only_definite_exit_overwrite_can_replace_state(effect_position):
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    k, flag = t.Var('k', 'int32'), t.Var('flag', 'bool')
    effect = t.Evaluate(t.call_extern('int32', 'opaque', s.data))
    store = t.BufferStore(s, 4, [0])
    body = (t.IfThenElse(flag, store, None) if effect_position == 'conditional' else
            t.SeqStmt([effect, store] if effect_position == 'before' else [store, effect]))
    result = ask(t.SeqStmt([t.For(k, 0, 4, t.ForKind.SERIAL, body),
        t.IfThenElse(t.BufferLoad(s, [0]) == 4, t.Evaluate(1), t.Evaluate(0))]))
    assert result.status == ('constant' if effect_position == 'before' else 'unresolved')
    if effect_position == 'before':
        assert int(result.value) == 1


@pytest.mark.parametrize('mode', ['annotation', 'init', 'iterator', 'wrapper'])
def test_unknown_scope_cannot_publish_body_value_but_keeps_unaffected_storage(mode):
    tvm, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    stable = t.decl_buffer((1,), 'int32', scope='local.var', name='stable')
    body = t.BufferStore(s, 9, [0])
    iv = t.IterVar(tvm.ir.Range(0, 1), t.Var('i', 'int32'), t.IterVar.DataPar)
    block = t.SBlock([iv] if mode == 'iterator' else [], [], [], 'scope', body,
        init=t.BufferStore(s, 3, [0]) if mode == 'init' else None,
        annotations={'unknown': 1} if mode == 'annotation' else {})
    scope = (t.AttrStmt(t.StringImm('x'), 'unknown_scope', 1, body) if mode == 'wrapper' else
             t.SBlockRealize([t.IntImm('int32', 0)] if mode == 'iterator' else [], t.const(True, 'bool'), block))
    branch = lambda buf, value: t.IfThenElse(t.BufferLoad(buf, [0]) == value, t.Evaluate(1), t.Evaluate(2))
    statement = t.SeqStmt([t.BufferStore(s, 0, [0]), t.BufferStore(stable, 7, [0]),
                          scope, branch(s, 9), branch(stable, 7)])
    result = analyze_structure(statement)
    conditions = [n.branch.condition for n in walk_structure(result.normalized_root) if n.branch]
    assert conditions[-2].status == 'unresolved'
    assert 'definition_rule_unavailable:scope_exit' in conditions[-2].diagnostics
    assert conditions[-1].integer_value == 1
    exits = [d for d in result.queries.index.definitions if d.kind == 'scope_exit']
    assert exits and all({key for key, _ in d.alternatives} == {'entry', 'body_exit'} for d in exits)
    assert result.retained_sources and not result.missing_sources


@pytest.mark.parametrize('alias', [False, True])
@pytest.mark.parametrize('stage', ['structure', 'workload', 'dependency'])
def test_entry_scalar_is_a_shared_frozen_fact(alias, stage):
    _, t, Context = native()
    s = t.decl_buffer((1,), 'int64', scope='local.var', name='seed')
    x = t.Var('alias', 'int64')
    context = Context({})
    context.assign_scalar(s, t.IntImm('int64', 2**40), evaluation_scope='caller')
    read = t.BufferLoad(s, [0])
    branch = t.IfThenElse((x if alias else read) == t.IntImm('int64', 2**40), t.Evaluate(1), t.Evaluate(0))
    result = ask(t.SeqStmt([t.Bind(x, read), branch]) if alias else branch, context, stage=stage)
    assert result.status == 'constant' and int(result.value) == 1
    assert len(result.entry_facts) == 1 and result.entry_facts[0].view.same_as(s)
    assert str(result.entry_facts[0].value.dtype) == 'int64'


@pytest.mark.parametrize('mode', ['invalidated', 'write', 'effect', 'wrong_view', 'wrong_index', 'predicate'])
def test_entry_seed_never_bypasses_read_contract_or_intervening_definition(mode):
    _, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='seed')
    context = Context({})
    context.assign_scalar(s, t.IntImm('int32', 7))
    prefix = []
    view = s
    if mode == 'invalidated':
        context.invalidate_scalar(s, 'prior_escape')
        context.loads[s.data] = t.IntImm('int32', 7)  # Stale value cannot override invalidation.
    if mode == 'write':
        prefix.append(t.BufferStore(s, 9, [0]))
    if mode == 'effect':
        prefix.append(t.Evaluate(t.call_extern('int32', 'opaque', s.data)))
    if mode == 'wrong_view':
        view = t.decl_buffer((1,), 'int64', data=s.data, scope='local.var')
    read = t.BufferLoad(view, [1 if mode == 'wrong_index' else 0],
                        predicate=t.const(False, 'bool') if mode == 'predicate' else None)
    branch = t.IfThenElse(read == 7, t.Evaluate(1), t.Evaluate(0))
    result = ask(t.SeqStmt(prefix + [branch]) if prefix else branch, context)
    assert result.status == ('constant' if mode == 'write' else 'unresolved')
    if mode == 'write':
        assert int(result.value) == 0 and not result.entry_facts
    if mode == 'invalidated':
        assert 'prior_escape' in result.reasons


@pytest.mark.parametrize('boundary', ['zero_loop', 'unchanged_arm'])
def test_missing_entry_alternative_uses_seed_snapshot(boundary):
    _, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    k, flag = t.Var('k', 'int32'), t.Var('flag', 'bool')
    ctx = Context({})
    ctx.assign_scalar(s, t.IntImm('int32', 7))
    ctx.vmap[flag] = t.const(False, 'bool')
    store = t.BufferStore(s, 9, [0])
    boundary = t.For(k, 0, 0, t.ForKind.SERIAL, store) if boundary == 'zero_loop' else t.IfThenElse(flag, store, None)
    result = ask(t.SeqStmt([boundary, t.IfThenElse(t.BufferLoad(s, [0]) == 7, t.Evaluate(1), t.Evaluate(0))]), ctx)
    assert result.status == 'constant' and int(result.value) == 1 and result.entry_facts


def test_local_allocation_masks_seed_inside_and_restores_outer_visibility():
    _, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    ctx = Context({})
    ctx.assign_scalar(s, t.IntImm('int32', 7))
    branch = lambda value: t.IfThenElse(t.BufferLoad(s, [0]) == value, t.Evaluate(1), t.Evaluate(0))
    block = t.SBlock([], [], [], 'local', t.SeqStmt([branch(7), t.BufferStore(s, 3, [0]), branch(3)]), alloc_buffers=[s])
    result = analyze_structure(t.SeqStmt([t.SBlockRealize([], t.const(True, 'bool'), block), branch(7)]), ctx)
    conditions = [n.branch.condition for n in walk_structure(result.normalized_root) if n.branch]
    assert conditions[0].status == 'unresolved'
    assert conditions[1].integer_value == conditions[2].integer_value == 1
    report = structure_report(result)['expression_queries']
    symbols = {s['symbol_id'] for s in report['symbols']}
    assert all(e['symbol_id'] in symbols for r in report['results'] for e in r['entry_facts'])


def test_loop_rule_working_context_does_not_replace_entry_seed():
    _, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var', name='s')
    seed = t.decl_buffer((1,), 'int32', scope='local.var', name='external')
    k = t.Var('k', 'int32')
    context = Context({})
    context.assign_scalar(seed, t.IntImm('int32', 7))
    statement = t.SeqStmt([t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(s, t.BufferLoad(seed, [0]), [0])),
        t.IfThenElse(t.BufferLoad(s, [0]) == 7, t.Evaluate(1), t.Evaluate(0))])
    result = ask(statement, context)
    assert result.status == 'constant' and int(result.value) == 1
    assert len(result.entry_facts) == 1 and result.entry_facts[0].view.same_as(seed)


def test_entry_expression_is_not_rebound_by_later_caller_binding():
    tvm, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    k = t.Var('k', 'int32')
    ctx = Context({})
    ctx.bind_range(k, tvm.ir.Range(0, 10))
    ctx.assign_scalar(s, k + 1)
    ctx.bind_value(k, t.IntImm('int32', 99))
    result = ask(t.IfThenElse(t.BufferLoad(s, [0]) > 4, t.Evaluate(1), t.Evaluate(0)), ctx)
    assert result.status == 'symbolic' and 'k' in str(result.value)
    assert tvm.ir.structural_equal(result.entry_facts[0].value, k + 1)


def test_entry_scalar_answers_do_not_leak_between_contexts():
    _, t, Context = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    statement = t.IfThenElse(t.BufferLoad(s, [0]) == 7, t.Evaluate(1), t.Evaluate(0))
    index = build_query_index(extract_structure(statement))
    use = next(u for u in index.uses if u.operand == 'condition')
    resolver = ExpressionResolver(index)
    for value in (7, 9, 7):
        ctx = Context({})
        ctx.assign_scalar(s, t.IntImm('int32', value))
        result = resolver.resolve(ExpressionQuery(use.use_id), ctx)
        assert result.status == 'constant' and int(result.value) == int(value == 7)


def test_match_buffer_scope_uses_same_static_contract_in_index_and_traversal():
    from tilesight_for_tilelang.semantics.contracts import SourceRef, StatementNode
    from tilesight_for_tilelang.semantics.structure_pass import normalize_structure
    _, t, _ = native()
    s = t.decl_buffer((1,), 'int32', scope='local.var')
    # Scope classification is intentionally independent of a compiler-specific
    # MatchBufferRegion constructor; neither owner may interpret this body exit.
    block = StatementNode('block', SourceRef(('root', 'block')), object(),
        (('iter_vars', ()), ('match_buffers', (object(),)), ('alloc_buffers', ()), ('annotations', {})),
        (('body', extract_structure(t.BufferStore(s, 9, [0]), ('root', 'block', 'body'))),))
    after = extract_structure(t.IfThenElse(t.BufferLoad(s, [0]) == 9, t.Evaluate(1), t.Evaluate(0)), ('root', 'after'))
    tree = StatementNode('sequence', SourceRef(('root',)), object(), children=(('item:0', block), ('item:1', after)))
    result = normalize_structure(tree)
    assert result.normalized_root.children[0][1].status == 'unknown_context'
    assert result.normalized_root.children[1][1].branch.condition.status == 'unresolved'
