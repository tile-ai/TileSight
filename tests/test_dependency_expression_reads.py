"""Possible expression reads do not imply eager execution or memory writes."""
import pytest
from conftest import needs_tilelang
from test_operation_work import native
from test_dependency_ordinary import run
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies
from tilesight_for_tilelang.semantics.workload import extract_operation_work, operation_work_report

pytestmark = needs_tilelang


def fixture():
    _, t = native()
    a, b, out = [t.decl_buffer((2,), 'float32', name=n, scope='local') for n in ('A', 'B', 'O')]
    return t, a, b, out, t.Var('p', 'bool')


def write(t, buf, index=0):
    return t.BufferStore(buf, t.FloatImm('float32', 1), [index])


def loads(result, buf):
    return [e.endpoint_id for e in result.endpoints if e.site.kind == 'load' and
            any(a.buffer is not None and a.buffer.same_as(buf) for a in e.site.accesses)]


def test_two_read_arms_keep_raw_war_and_unconditional_output():
    t, a, b, out, p = fixture()
    choice = t.if_then_else(p, a[0] + 1, b[0] * 2)
    stmt = t.SeqStmt([write(t, a), write(t, b), t.BufferStore(out, choice, [0]),
                      write(t, a), write(t, b), t.Evaluate(out[0])])
    _, result, report = run(stmt)
    arm_reads = loads(result, a) + loads(result, b)
    assert len(arm_reads) == 2
    for e in arm_reads:
        assert any(r.kind == 'RAW' and r.target == e and r.interpretation == 'conservative'
                   for r in result.relations)
        assert any(r.kind == 'WAR' and r.source == e and r.interpretation == 'conservative'
                   for r in result.relations)
    assert not any(r.source in arm_reads and r.target in arm_reads for r in result.relations)
    assert any(r.kind == 'RAW' and r.target in loads(result, out) and r.interpretation == 'precise'
               for r in result.relations)
    assert not any(i.code == 'operation_guard_retained' for i in result.issues)
    assert report['ordinary']['expression_reads']['affects_workload'] is False


def test_predicate_read_is_not_an_arm_read():
    t, a, b, out, _ = fixture()
    stmt = t.SeqStmt([write(t, a), write(t, b),
        t.BufferStore(out, t.if_then_else(a[0] > 0, a[1], b[0]), [0])])
    _, result, report = run(stmt)
    pred = next(e for e in result.endpoints if e.site.kind == 'load' and not e.site.guards)
    assert any(r.kind == 'RAW' and r.target == pred.endpoint_id and r.interpretation == 'precise'
               for r in result.relations)
    assert all(r['endpoint'] != pred.endpoint_id for r in report['ordinary']['expression_reads']['records'])


@pytest.mark.parametrize('truth', [True, False])
def test_constant_arm_has_no_dead_candidates_value_or_issue_edges(truth):
    t, a, b, out, _ = fixture()
    # Explicit Call preserves the test's unchosen expression for the inventory.
    expr = t.call_intrin('float32', 'tirx.if_then_else', t.IntImm('bool', truth), a[0], b[0])
    _, result, report = run(t.SeqStmt([write(t, a), write(t, b), t.BufferStore(out, expr, [0]), t.Evaluate(out[0])]))
    dead = loads(result, b if truth else a)
    assert dead
    assert all(r.source not in dead and r.target not in dead for r in result.relations)
    assert all(c['source'] not in dead and c['target'] not in dead for c in report['ordinary']['candidates'])
    states = {r['endpoint']:r['activation']['state'] for r in report['ordinary']['expression_reads']['records']}
    assert all(states[e] == 'inactive' for e in dead)


def test_nested_false_guard_does_not_query_inner_runtime_selector():
    t, a, b, out, p = fixture()
    inner = t.call_intrin('float32', 'tirx.if_then_else', p, a[0], a[1])
    outer = t.call_intrin('float32', 'tirx.if_then_else', t.IntImm('bool', False), inner, b[0])
    _, result, report = run(t.BufferStore(out, outer, [0]))
    records = {r['endpoint']:r for r in report['ordinary']['expression_reads']['records']}
    for e in loads(result, a):
        assert records[e]['activation']['state'] == 'inactive'
        assert len(records[e]['activation']['query_refs']) == 1
        assert all(r.source != e and r.target != e for r in result.relations)


def test_numerical_choice_does_not_poison_unrelated_later_order():
    t, a, b, out, p = fixture()
    _, result, _ = run(t.SeqStmt([t.BufferStore(out, t.if_then_else(p, a[0], a[1]), [0]),
                                write(t, b), t.Evaluate(b[0])]))
    assert any(r.kind == 'RAW' and r.target in loads(result, b) and r.interpretation == 'precise'
               for r in result.relations)
    assert any(r.kind == 'issue_order' for r in result.relations)


def test_may_read_is_removed_after_war_without_deleting_writer():
    t, a, _, out, p = fixture()
    _, result, report = run(t.SeqStmt([write(t, a),
        t.BufferStore(out, t.if_then_else(p, a[0], t.FloatImm('float32', 0)), [0]),
        write(t, a), write(t, a), t.Evaluate(a[0])]))
    may = next(e.endpoint_id for e in result.endpoints if e.site.kind == 'load' and e.site.guards)
    wars = [r for r in result.relations if r.kind == 'WAR' and r.source == may]
    assert len(wars) == 1 and wars[0].interpretation == 'conservative'
    assert any(r.kind == 'WAW' for r in result.relations)
    assert report['ordinary']['scopes'][-1]['opaque_effect'] is False


def test_loop_export_and_relative_candidates_keep_may_read():
    t, a, _, out, p = fixture()
    k = t.Var('k', 'int32')
    body = t.SeqStmt([t.BufferStore(out, t.if_then_else(p, a[(k-1)%2], t.FloatImm('float32',0)), [0]),
                     write(t, a, k%2)])
    _, result, report = run(t.SeqStmt([t.For(k,0,4,t.ForKind.SERIAL,body), write(t,a)]))
    carries = [c for c in report['ordinary']['candidates'] if c['iteration_scope']=='relative' and c['kind']=='RAW']
    assert carries and all(c['target_may_read'] for c in carries)
    wars = [r for r in result.relations if r.kind=='WAR' and r.iteration_scope=='scope_boundary']
    assert wars and all(r.interpretation=='conservative' and r.conditions[0]['source_may_read'] for r in wars)


def test_unknown_side_effect_arm_still_has_diagnostic():
    t, a, _, out, p = fixture()
    call = t.call_extern('float32','unknown_effect')
    _, result, _ = run(t.BufferStore(out,t.if_then_else(p,call,a[0]),[0]))
    assert any(i.code=='operation_effect_unresolved' for i in result.issues)
    assert any(i.code=='operation_guard_retained' for i in result.issues)


@pytest.mark.parametrize('index_kind', ['unknown_call', 'nested_load', 'atomic'])
def test_hidden_index_effect_is_not_a_pure_read(index_kind):
    t, a, _, out, p = fixture()
    indices = t.decl_buffer((1,), 'int32', name='I', scope='local')
    if index_kind == 'unknown_call':
        index = t.call_extern('int32', 'unknown_index_effect')
    elif index_kind == 'nested_load':
        index = indices[0]
    else:
        tvm, _ = native()
        index = t.call_intrin('int32', tvm.ir.Op.get('tl.atomic_add_ret_elem_op'), t.address_of(indices[0]), 1)
    _, result, report = run(t.BufferStore(out,t.if_then_else(p,a[index],t.FloatImm('float32',0)),[0]))
    e = next(e for e in result.endpoints if e.site.kind=='load')
    policy = next(r['activation'] for r in report['ordinary']['expression_reads']['records'] if r['endpoint']==e.endpoint_id)
    assert policy['state']=='retained'
    assert policy['reason']==('index_read_not_in_operation_inventory' if index_kind=='nested_load' else 'index_call_effect_not_interpreted')
    assert any(i.code=='operation_guard_retained' for i in result.issues)


def test_workload_unchanged_by_dependency_read_union():
    t, a, b, out, p = fixture()
    structure = analyze_structure(t.BufferStore(out,t.if_then_else(p,a[0]+1,b[0]*2),[0]))
    before = operation_work_report(extract_operation_work(structure))
    analyze_dependencies(structure)
    after = operation_work_report(extract_operation_work(structure))
    assert before == after
