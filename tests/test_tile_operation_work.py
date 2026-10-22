"""Declared single-tile work; no loop totals, effective traffic or timing."""

import json
import pytest

from conftest import needs_tilelang
from test_operation_work import native, region, run, amounts, assert_detached
from tilesight_for_tilelang.semantics.contracts import LocalWorkFormula
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.workload import extract_operation_work, operation_work_report

pytestmark = needs_tilelang


def gemm(m=2, n=3, k=4, *, spelling='tl.tileop.gemm', clear=False,
         ta=False, tb=False, dtypes=('float16', 'float16', 'float32'), annotations=None):
    tvm, t = native()
    a = t.decl_buffer((k, m) if ta else (m, k), dtypes[0], name='A', scope='shared')
    b = t.decl_buffer((n, k) if tb else (k, n), dtypes[1], name='B', scope='shared')
    c = t.decl_buffer((m, n), dtypes[2], name='C', scope='local.fragment')
    return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get(spelling), region(a), region(b), region(c),
        ta, tb, m, n, k, 0, clear, k, n, 0, 0, 1, 0, 0, 0, 0, annotations=annotations))


def tile_call(name, *args):
    tvm, t = native()
    return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get(name), *args))


@pytest.mark.parametrize('spelling', ['tl.tileop.gemm', 'tl.tileop.wgmma_gemm'])
@pytest.mark.parametrize('ta,tb', [(False, False), (True, False), (False, True)])
def test_gemm_declared_mnk_and_operand_bytes(spelling, ta, tb):
    _, r = run(gemm(spelling=spelling, ta=ta, tb=tb))
    assert len(r.operations) == 1 and not r.operations[0].diagnostics
    assert amounts(r, 'flops')[0].formula == 48
    assert [q.formula for q in amounts(r, 'declared_read_bytes')] == [16, 24, 24]
    assert amounts(r, 'declared_write_bytes')[0].formula == 24
    assert dict(r.operations[0].attributes)['transpose_a'] == int(ta)
    assert all(q.basis == 'collective_invocation' for q in r.operations[0].quantities)


@pytest.mark.parametrize('clear,expected,status', [(0, 24, 'exact_numeric'), (1, 0, 'exact_numeric'),
                                                 (2, None, 'unresolved')])
def test_gemm_clear_only_controls_c_read(clear, expected, status):
    _, r = run(gemm(clear=clear))
    q = amounts(r, 'declared_read_bytes')[-1]
    assert q.formula == expected and q.availability == status
    assert amounts(r, 'flops')[0].formula == 48


def test_gemm_symbolic_dimensions_and_clear_keep_loop_coordinate():
    _, t = native()
    k = t.Var('k', 'int32')
    _, r = run(t.For(k, 1, 8, t.ForKind.SERIAL, gemm(k=k, clear=k == 1)))
    q = amounts(r, 'flops')[0]
    assert isinstance(q.formula, LocalWorkFormula) and q.availability == 'exact_symbolic'
    assert str(q.formula.operands[-1]) == 'k'
    q = amounts(r, 'declared_read_bytes')[-1]
    assert q.availability == 'exact_symbolic' and q.formula.operator == 'if_then_else'
    report = operation_work_report(r)
    assert_detached(report)
    json.dumps(report)
    assert all(q.basis == 'collective_invocation' for q in r.operations[0].quantities)


@pytest.mark.parametrize('mode', ['runtime', 'unsafe'])
def test_gemm_unavailable_flag_preserves_independent_work(mode):
    _, t = native()
    flags = t.decl_buffer((1,), 'int32', name='flags')
    k = t.Var('k', 'int32')
    flag = flags[0] if mode == 'runtime' else t.EQ(t.Add(k, 2147483647), 0)
    _, r = run(gemm(clear=flag))
    assert amounts(r, 'declared_read_bytes')[-1].availability == 'unresolved'
    assert amounts(r, 'flops')[0].availability == 'exact_numeric'
    assert amounts(r, 'declared_write_bytes')[0].formula == 24


@pytest.mark.parametrize('k', [0, -1])
def test_gemm_zero_and_negative_dimensions(k):
    _, r = run(gemm(k=k))
    q = amounts(r, 'flops')[0]
    assert q.availability == ('exact_numeric' if k == 0 else 'unresolved')
    if k == 0:
        assert q.formula == 0


def test_gemm_unsafe_dimensions_do_not_become_exact_after_cancellation():
    _, t = native()
    k = t.Var('k', 'int32')
    overflow = t.Add(k, 2147483647)
    _, r = run(gemm(k=t.Add(t.Sub(overflow, overflow), 4)))
    assert amounts(r, 'flops')[0].availability == 'unresolved'
    assert amounts(r, 'declared_write_bytes')[0].availability == 'exact_numeric'


@pytest.mark.parametrize('dtypes,availability', [
    (('int8', 'int8', 'int32'), 'exact_numeric'),
    (('int8', 'float16', 'float32'), 'unresolved'),
    (('float16x2', 'float16x2', 'float32x2'), 'unresolved'),
    (('bool', 'bool', 'bool'), 'unresolved')])
def test_gemm_nonfloating_and_unsupported_arithmetic(dtypes, availability):
    _, r = run(gemm(dtypes=dtypes))
    assert not amounts(r, 'flops')
    q = amounts(r, 'arithmetic_operation_count')[0]
    assert q.availability == availability
    assert amounts(r, 'declared_write_bytes')[0].availability == 'exact_numeric'


def test_multi_cta_work_is_not_divided_by_two():
    _, r = run(gemm(annotations={'use_2cta': 1}))
    assert amounts(r, 'flops')[0].formula == 48
    assert 'gemm_per_cta_apportionment_not_evaluated' in r.operations[0].diagnostics


@pytest.mark.parametrize('spelling', ['tl.tileop.copy', 'tl.tileop.tma_copy', 'tl.tileop.async_copy'])
def test_copy_partial_regions_use_own_dtypes_not_buffer_or_thread_size(spelling):
    _, t = native()
    a, b = t.decl_buffer((32,), 'float16'), t.decl_buffer((32,), 'float32', scope='shared')
    _, r = run(tile_call(spelling, region(a, [7]), region(b, [7])))
    assert [q.formula for q in amounts(r, 'declared_read_bytes')] == [14]
    assert [q.formula for q in amounts(r, 'declared_write_bytes')] == [28]
    assert not r.operations[0].diagnostics and not amounts(r, 'flops')
    assert dict(r.operations[0].attributes)['effective_accesses'] == 'not_evaluated'


def test_copy_scalar_same_buffer_and_mismatched_ranges():
    _, t = native()
    a = t.decl_buffer((32,), 'float32')
    _, scalar = run(tile_call('tl.tileop.copy', a[3], a[9]))
    assert amounts(scalar, 'declared_read_bytes')[0].formula == 4
    assert amounts(scalar, 'declared_write_bytes')[0].formula == 4
    _, mismatch = run(tile_call('tl.tileop.copy', region(a, [7]), region(a, [8])))
    assert amounts(mismatch, 'declared_read_bytes')[0].formula == 28
    assert amounts(mismatch, 'declared_write_bytes')[0].formula == 32
    assert not mismatch.operations[0].diagnostics
    assert dict(mismatch.operations[0].attributes)['effective_accesses'] == 'not_evaluated'


def test_copy_known_side_survives_unknown_extent():
    _, t = native()
    flags = t.decl_buffer((1,), 'int32')
    a = t.decl_buffer((32,), 'float32')
    _, r = run(tile_call('tl.tileop.copy', region(a, [flags[0]]), region(a, [8])))
    assert amounts(r, 'declared_read_bytes')[0].availability == 'unresolved'
    assert amounts(r, 'declared_write_bytes')[0].formula == 32


@pytest.mark.parametrize('wrapped', [False, True])
@pytest.mark.parametrize('index_kind', ['ramp', 'broadcast'])
def test_vector_index_is_not_mistaken_for_one_region_cell(wrapped, index_kind):
    tvm, t = native()
    a = t.decl_buffer((32,), 'float32')
    index = t.Ramp(0, 1, 4) if index_kind == 'ramp' else t.Broadcast(0, 4)
    source = t.BufferLoad(a, [index])
    if wrapped:
        source = t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), source, 3, 4)
    _, r = run(tile_call('tl.tileop.copy', source, region(a, [4])))
    assert amounts(r, 'declared_read_bytes')[0].availability == 'unresolved'
    assert amounts(r, 'declared_write_bytes')[0].formula == 16
    assert 'copy_vector_region_unavailable' in r.operations[0].diagnostics


def test_unverified_legacy_gemm_spelling_is_not_assigned_a_call_schema(monkeypatch):
    from tilesight_for_tilelang.semantics.workload import operations
    s = analyze_structure(gemm())
    original = operations._op_name
    monkeypatch.setattr(operations, '_op_name', lambda c:
        'tl.tileop.gemm_py' if original(c) == 'tl.tileop.gemm' else original(c))
    r = extract_operation_work(s)
    assert r.operations[0].diagnostics == ('gemm_call_schema_unverified',)
    assert not r.operations[0].quantities


def test_fill_does_not_resolve_or_count_fill_value_as_a_load():
    _, t = native()
    a, value = t.decl_buffer((32,), 'float16', scope='shared'), t.decl_buffer((1,), 'float16')
    _, r = run(tile_call('tl.tileop.fill', region(a, [7]), value[0]))
    assert len(r.operations) == 1 and not r.operations[0].diagnostics
    assert amounts(r, 'declared_write_elements')[0].formula == 7
    assert amounts(r, 'declared_write_bytes')[0].formula == 14
    assert all(q.request.child_path[0] == 'arg:0' for q in r.queries.results)
    assert not amounts(r, 'read_bytes') and not amounts(r, 'flops')


def test_unsupported_region_and_arity_are_local():
    _, t = native()
    a = t.decl_buffer((32,), 'float32')
    stmt = t.SeqStmt([tile_call('tl.tileop.copy', 0, region(a, [4])),
                      tile_call('tl.tileop.fill', region(a, [4])),
                      tile_call('tl.tileop.fill', region(a, [4]), 0)])
    _, r = run(stmt)
    assert len(r.operations) == 3
    assert 'copy_region_unavailable' in r.operations[0].diagnostics
    assert 'fill_arguments_unavailable' in r.operations[1].diagnostics
    assert not r.operations[2].diagnostics


def test_tile_work_retains_inactive_and_unknown_issuer_contexts():
    from dataclasses import replace
    from tilesight_for_tilelang.semantics.issuers import bind_issuers
    _, t = native()
    statement = gemm()
    _, inactive = run(t.IfThenElse(t.const(False, 'bool'), statement, None))
    assert inactive.operations[0].execution_status == 'inactive'
    # The retained 48 is a candidate's single invocation, not executed work.
    assert amounts(inactive, 'flops')[0].formula == 48
    s = analyze_structure(statement)
    root = replace(s.normalized_root, status='unknown_context')
    unknown = extract_operation_work(replace(s, normalized_root=root, issuers=bind_issuers(root)))
    assert unknown.operations[0].execution_status == 'unresolved_context'
    assert unknown.operations[0].issuer_ref is None


@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_primary_local_tile_work_without_later_passes(name, monkeypatch, tmp_path):
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.context import input_context
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang import backend
    request = example_request(name)
    resolved = resolve(request)
    captured = capture(resolved.prim_func, target_arch=request.target_arch, pass_configs=dict(resolved.pass_configs))
    context, _, _ = input_context(captured.planned, request.bindings, require_complete=False)
    def forbidden(*args, **kwargs):
        raise AssertionError('single operation work invoked later analysis')
    monkeypatch.setattr(_Walker, '_stmt', forbidden)
    monkeypatch.setattr(backend, 'load', forbidden)
    s = analyze_structure(captured.planned.body, context)
    r = extract_operation_work(s)
    report = operation_work_report(r)
    assert_detached(report)
    (tmp_path / 'operation-work.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert r.operations and not any('operation_rule_pending' in o.diagnostics for o in r.operations)
    if name in ('gemm', 'gqa'):
        matrix = [o for o in r.operations if o.family == 'gemm']
        assert matrix and all(any(q.metric == 'flops' and q.availability == 'exact_numeric'
                                 and q.formula > 0 for q in o.quantities) for o in matrix)
    assert all(o.context_ref for o in r.operations)
