"""Verified conditional effects share geometry and selector identities."""
import pytest
from conftest import needs_tilelang
from test_operation_work import native, region
from test_dependency_ordinary import run
from tilesight_for_tilelang.semantics.access_effects import clear_schema
from tilesight_for_tilelang.semantics.workload import extract_operation_work

pytestmark = needs_tilelang


def operation(name, clear):
    tvm, t = native()
    a = t.decl_buffer((2, 4), 'float32', name='A', scope='local')
    b = t.decl_buffer((4, 2), 'float32', name='B', scope='local')
    c = t.decl_buffer((2, 2) if name != 'tl.tileop.reduce' else (2,), 'float32', name='C', scope='local')
    args = ([region(a), region(c), 'sum', 1, clear] if name == 'tl.tileop.reduce' else
            [region(a), region(b), region(c), False, False, 2, 2, 4, 0, clear, 4, 2, 0, 0, 1, 0, 0, 0, 0])
    return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get(name), *args)), c


@pytest.mark.parametrize('name', ['tl.tileop.gemm', 'tl.tileop.wgmma_gemm', 'tl.tileop.reduce'])
@pytest.mark.parametrize('clear', [True, False])
def test_clear_effects_keep_one_geometry_and_exact_read_write(name, clear):
    tvm, t = native()
    op, c = operation(name, clear)
    idx = [0] * len(c.shape)
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(c), 0))
    structure, result, report = run(t.SeqStmt([fill, op, t.Evaluate(t.BufferLoad(c, idx)), fill]))
    endpoint = next(e for e in result.endpoints if e.site.name == name)
    dest = next(a for a in endpoint.site.accesses if a.effects)
    assert len(endpoint.site.accesses) == (2 if name == 'tl.tileop.reduce' else 3)
    assert [e.mode for e in dest.effects] == ['read', 'write']
    assert not any(i.code == 'conditional_access_effect_retained' for i in result.issues)
    incoming = [r for r in result.relations if r.target == endpoint.endpoint_id and r.kind == 'RAW']
    assert bool(incoming) is (not clear)
    assert any(r.kind == 'WAW' and r.target == endpoint.endpoint_id for r in result.relations)
    assert any(r.kind == 'RAW' and r.source == endpoint.endpoint_id for r in result.relations)
    assert any(r.kind == 'WAR' for r in result.relations)
    workload = extract_operation_work(structure)
    fact = next(o for o in workload.operations if o.name == name or o.family == 'reduction')
    metric = 'write_bytes' if name == 'tl.tileop.reduce' else 'declared_write_bytes'
    assert [q.formula for q in fact.quantities if q.metric == metric] == [8 if name == 'tl.tileop.reduce' else 16]
    read_metric = 'read_bytes' if name == 'tl.tileop.reduce' else 'declared_read_bytes'
    base_read, destination_read = (32, 8) if name == 'tl.tileop.reduce' else (64, 16)
    assert sum(q.formula for q in fact.quantities if q.metric == read_metric) == base_read + (0 if clear else destination_read)
    destination_queries = [a for a in report['access_queries']['accesses'] if a['effect_selectors']]
    assert len(destination_queries) == 1 and destination_queries[0]['effect_selectors'][0]['status'] == 'constant'


@pytest.mark.parametrize('name', ['tl.tileop.gemm', 'tl.tileop.reduce'])
def test_symbolic_clear_stays_pending_and_retains_read(name):
    tvm, t = native()
    flag = t.Var('clear', 'bool')
    op, c = operation(name, flag)
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(c), 0))
    _, result, report = run(t.SeqStmt([fill, op]))
    assert any(i.code == 'conditional_access_effect_retained' for i in result.issues)
    assert any(a['effect_selectors'] for a in report['access_queries']['accesses'])
    raw = [c for c in report['ordinary']['candidates'] if c['kind'] == 'RAW']
    assert raw and all(c['event_projection'] != 'emitted' for c in raw)


@pytest.mark.parametrize('name', ['tl.tileop.gemm', 'tl.tileop.wgmma_gemm', 'tl.tileop.reduce'])
def test_tile_completion_projects_across_loop_boundary(name):
    _, t = native()
    op, c = operation(name, True)
    k = t.Var('k', 'int32')
    _, result, _ = run(t.SeqStmt([t.For(k, 0, 2, t.ForKind.SERIAL, op),
                                t.Evaluate(t.BufferLoad(c, [0] * len(c.shape)))]))
    raw = [r for r in result.relations if r.kind == 'RAW' and r.iteration_scope == 'scope_boundary']
    assert raw and all(r.conditions[0]['source_event_basis'] == 'tile_operation_completion' for r in raw)
    assert all(r.conditions[0]['synchronization_validation'] == 'not_assessed' for r in raw)


def test_unverified_schemas_are_not_promoted():
    assert clear_schema('tl.tileop.gemm_py', 19) is None
    assert clear_schema('tl.tileop.gemm', 18) is None
    assert clear_schema('tl.tileop.reduce', 4) is None
    assert clear_schema('tl.tileop.copy', 2) is None
