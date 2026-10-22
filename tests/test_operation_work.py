"""Local source work has no dependency, hardware or aggregation prerequisites."""

from dataclasses import replace
import json
import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import StructureIssue, LocalWorkFormula
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, normalize_structure
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.workload import extract_operation_work, operation_work_report

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    return tvm, tvm.tirx


def region(buf, extents=None):
    tvm, t = native()
    shape = list(buf.shape) if extents is None else extents
    return t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'),
                         t.BufferLoad(buf, [0] * len(buf.shape)), 3, *shape)


def reduce_statement(shape=(2, 4), output=(2,), kind='sum', axis=1, clear=True, dtype='float32'):
    tvm, t = native()
    a, b = t.decl_buffer(shape, dtype, name='A'), t.decl_buffer(output, dtype, name='B')
    return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.reduce'),
        region(a), region(b), kind, axis, clear))


def run(statement):
    structure = analyze_structure(statement)
    return structure, extract_operation_work(structure)


def amounts(result, metric):
    return [q for o in result.operations for q in o.quantities if q.metric == metric]


def assert_detached(value):
    assert type(value) in (dict, list, str, int, float, bool, type(None))
    if type(value) is dict:
        assert all(type(k) is str for k in value)
        for child in value.values():
            assert_detached(child)
    elif type(value) is list:
        for child in value:
            assert_detached(child)


@pytest.mark.parametrize('kind', ['sum', 'max', 'min', 'abssum', 'absmax'])
@pytest.mark.parametrize('clear,expected', [(True, 6), (False, 8)])
def test_explicit_reduction_uses_original_axis_and_per_invocation_units(kind, clear, expected):
    _, r = run(reduce_statement(kind=kind, clear=clear))
    assert len(r.operations) == 1
    op = r.operations[0]
    assert op.family == 'reduction' and op.name == kind and not op.diagnostics
    assert amounts(r, 'combine_count')[0].formula == expected
    assert [q.formula for q in amounts(r, 'read_bytes')] == ([32] if clear else [32, 8])
    assert amounts(r, 'write_bytes')[0].formula == 8
    assert all(q.basis == 'collective_invocation' for q in op.quantities)
    assert [q.formula for q in amounts(r, 'flops')] == ([expected] if kind in ('sum', 'abssum') else [])
    assert [q.formula for q in amounts(r, 'abs_count')] == ([8] if kind.startswith('abs') else [])


@pytest.mark.parametrize('shape,out,axis,combines,writes', [
    ((2, 1), (2,), 1, 0, 8), ((2, 0), (2,), 1, 0, 8), ((0, 4), (0,), 1, 0, 0),
    ((1, 2, 4), (1, 4), 1, 4, 16)])
def test_reduction_zero_unit_and_original_dimensions(shape, out, axis, combines, writes):
    _, r = run(reduce_statement(shape, out, axis=axis))
    assert amounts(r, 'combine_count')[0].formula == combines
    assert amounts(r, 'write_bytes')[0].formula == writes
    assert not r.operations[0].diagnostics


@pytest.mark.parametrize('axis,out', [(3, (2,)), (1, (3,))])
def test_reduction_shape_limit_does_not_erase_known_access_work(axis, out):
    _, r = run(reduce_statement(axis=axis, output=out))
    assert amounts(r, 'combine_count')[0].availability == 'unresolved'
    assert amounts(r, 'read_bytes')[0].formula == 32
    assert amounts(r, 'read_bytes')[0].availability == 'exact_numeric'
    assert r.operations[0].diagnostics


def test_single_element_regions_and_integer_reduction_are_not_float_work():
    tvm, t = native()
    a, b = t.decl_buffer((1,), 'int32'), t.decl_buffer((1,), 'int32')
    _, r = run(t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.reduce'),
        a[0], b[0], 'sum', 0, False)))
    assert amounts(r, 'combine_count')[0].formula == 1
    assert not amounts(r, 'flops')


def test_source_scalar_count_does_not_invoke_legacy_work_or_dependency(monkeypatch):
    _, t = native()
    from tilesight_for_tilelang.semantics import operations
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang import backend
    def forbidden(*args, **kwargs):
        raise AssertionError('later or legacy analysis was invoked')
    a, b, c = (t.decl_buffer((8,), 'float32', name=n) for n in 'ABC')
    statement = t.BufferStore(c, t.Add(a[0], t.Mul(b[0], t.FloatImm('float32', 2))), [0])
    structure = analyze_structure(statement)
    monkeypatch.setattr(operations, '_count_ops', forbidden)
    monkeypatch.setattr(_Walker, '_stmt', forbidden)
    monkeypatch.setattr(backend, 'TileSight', forbidden)
    r = extract_operation_work(structure)
    assert [o.name for o in r.operations] == ['load', 'load', 'mul', 'add', 'store']
    assert sum(q.formula for q in amounts(r, 'flops')) == 2
    assert [q.formula for q in amounts(r, 'read_bytes')] == [4, 4]
    assert amounts(r, 'write_bytes')[0].formula == 4


def test_binding_rhs_is_counted_once_without_consumer_var_expansion():
    _, t = native()
    x = t.Var('x', 'float32')
    a = t.decl_buffer((2,), 'float32')
    stmt = t.SeqStmt([t.Bind(x, t.Add(a[0], a[1])), t.BufferStore(a, t.Mul(x, x), [0])])
    _, r = run(stmt)
    assert [o.name for o in r.operations].count('add') == 1
    assert [o.name for o in r.operations].count('load') == 2
    assert [o.name for o in r.operations].count('mul') == 1


def test_body_bearing_binding_counts_rhs_once_then_its_body():
    _, t = native()
    a = t.decl_buffer((2,), 'float32')
    x = t.Var('x', 'float32')
    # Pinned TIRx uses Bind. Exercise the existing body-bearing structural
    # contract without inventing a compiler-level LetStmt constructor.
    root = extract_structure(t.Bind(x, t.Add(a[0], a[1])))
    body = extract_structure(t.BufferStore(a, t.Mul(x, x), [0]), root.source.path + ('body',))
    structure = normalize_structure(replace(root, children=(('body', body),)))
    r = extract_operation_work(structure)
    assert [o.name for o in r.operations].count('add') == 1
    assert [o.name for o in r.operations].count('mul') == 1
    assert [o.name for o in r.operations].count('load') == 2


@pytest.mark.parametrize('dtype,width', [('float16', 2), ('float32', 4), ('int64', 8), ('bool', 1)])
def test_scalar_access_bytes_use_dtype_not_thread_count(dtype, width):
    _, t = native()
    a = t.decl_buffer((1,), dtype)
    _, r = run(t.BufferStore(a, a[0], [0]))
    assert [q.formula for q in amounts(r, 'read_bytes')] == [width]
    assert [q.formula for q in amounts(r, 'write_bytes')] == [width]


def test_fixed_vector_load_and_arithmetic_count_their_own_lanes():
    _, t = native()
    a = t.decl_buffer((4,), 'float32')
    load = t.BufferLoad(a, [t.Ramp(0, 1, 4)])
    _, r = run(t.Evaluate(t.Add(load, load)))
    assert [q.formula for q in amounts(r, 'read_bytes')] == [16, 16]
    assert amounts(r, 'flops')[0].formula == 4


def test_unknown_context_preserves_candidate_status_and_issuer_limit():
    _, t = native()
    from tilesight_for_tilelang.semantics.issuers import bind_issuers
    a = t.decl_buffer((1,), 'float32')
    s = analyze_structure(t.BufferStore(a, t.Add(a[0], a[0]), [0]))
    root = replace(s.normalized_root, status='unknown_context')
    r = extract_operation_work(replace(s, normalized_root=root, issuers=bind_issuers(root)))
    assert r.operations and all(o.execution_status == 'unresolved_context' for o in r.operations)
    assert all(o.issuer_ref is None for o in r.operations)


def test_zero_length_accumulate_reports_logical_accumulator_access_convention():
    _, r = run(reduce_statement((2, 0), (2,), clear=False))
    assert amounts(r, 'combine_count')[0].formula == 0
    assert [q.formula for q in amounts(r, 'read_bytes')] == [0, 8]
    assert amounts(r, 'write_bytes')[0].formula == 8


def test_duplicate_syntax_is_not_cse_and_handwritten_accumulation_stays_scalar():
    _, t = native()
    a = t.decl_buffer((4,), 'float32')
    acc = t.decl_buffer((1,), 'float32', scope='local.var')
    k = t.Var('k', 'int32')
    _, r = run(t.For(k, 0, 4, t.ForKind.SERIAL, t.BufferStore(acc, t.Add(acc[0], a[k]), [0])))
    assert all(o.family == 'scalar' for o in r.operations)
    assert sum(q.formula for q in amounts(r, 'flops')) == 1  # Not multiplied by 4 here.
    same = t.Add(a[0], a[1])
    _, duplicate = run(t.Evaluate(t.Mul(same, same)))
    assert [o.name for o in duplicate.operations].count('add') == 2


@pytest.mark.parametrize('lazy', [False, True])
def test_conditional_expression_guards_survive_report(lazy):
    _, t = native()
    a = t.decl_buffer((4,), 'float32')
    cond = t.Var('cond', 'bool')
    arms = [cond, t.Add(a[0], a[1]), t.Mul(a[2], a[3])]
    value = t.if_then_else(*arms) if lazy else t.Select(*arms)
    _, r = run(t.Evaluate(value))
    arithmetic = [o for o in r.operations if o.name in ('add', 'mul')]
    assert len(arithmetic) == 2
    assert [len(o.guards) for o in arithmetic] == ([1, 1] if lazy else [0, 0])
    report = json.loads(json.dumps(operation_work_report(r)))
    assert report['aggregation'] == report['dependencies'] == report['analysis'] == 'not_run'
    if lazy:
        guarded = [o for o in report['operations'] if o['name'] in ('add', 'mul')]
        assert [o['guards'][0]['polarity'] for o in guarded] == [True, False]
        assert all(o['guards'][0]['path'] == ['arg:0'] for o in guarded)


def test_unknown_call_and_inherited_limits_do_not_erase_known_work():
    _, t = native()
    a = t.decl_buffer((1,), 'float32')
    stmt = t.Evaluate(t.call_extern('float32', 'unknown', t.Add(a[0], a[0])))
    structure = analyze_structure(stmt)
    issue = StructureIssue(structure.raw_root.source, 'deferred_structure_gap', 'unknown_context')
    structure = replace(structure, issues=(issue,))
    r = extract_operation_work(structure)
    assert r.inherited_issues == (issue,)
    assert r.operations[-1].family == 'unknown'
    assert all(o.guards[0].kind == 'unknown_call_evaluation' for o in r.operations[:-1])
    assert len(amounts(r, 'flops')) == 1
    json.dumps(operation_work_report(r))


def test_inactive_body_retains_candidates_not_unconditional_totals():
    _, t = native()
    a = t.decl_buffer((1,), 'float32')
    _, r = run(t.IfThenElse(t.const(False, 'bool'), t.BufferStore(a, t.Add(a[0], a[0]), [0]), None))
    assert r.operations and all(o.execution_status == 'inactive' for o in r.operations)


def test_symbolic_reduction_size_is_queried_without_data_execution():
    _, t = native()
    n = t.Var('n', 'int32')
    _, r = run(t.For(n, 1, 8, t.ForKind.SERIAL, reduce_statement((2, n), (2,))))
    q = amounts(r, 'combine_count')[0]
    assert isinstance(q.formula, LocalWorkFormula)
    assert any(x.request.child_path for x in r.queries.results)
    assert any(x.status == 'symbolic' for x in r.queries.results)
    report = operation_work_report(r)
    assert_detached(report)
    assert report['operations'][0]['name'] == 'sum'
    assert report['operations'][0]['quantities'][0]['memory_scope'] == 'global'


def test_work_quantities_do_not_compare_symbolic_or_excluded_formulas():
    from tilesight_for_tilelang.semantics.contracts import LocalWorkQuantity
    a = LocalWorkQuantity('flops', 'flops', 1, 'exact_numeric', 'scalar_invocation')
    b = replace(a, formula=2)
    assert a == a and a != b


def test_unchecked_extent_cancellation_never_reaches_nonnegative_proof():
    from types import SimpleNamespace
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.workload.operations import _nonnegative_extent
    _, t = native()
    k = t.Var('k', 'int32')
    overflow = t.Add(k, t.IntImm('int32', 2147483647))
    extent = t.Add(t.Sub(overflow, overflow), t.IntImm('int32', 4))
    context = ExpressionContext({})
    def forbidden(*args, **kwargs):
        raise AssertionError('unchecked extent passed to algebraic proof')
    proxy = SimpleNamespace(analyzer=SimpleNamespace(
        const_int_bound=context.analyzer.const_int_bound, can_prove=forbidden))
    assert not _nonnegative_extent(extent, proxy)
    _, r = run(reduce_statement((2, extent), (2,)))
    assert amounts(r, 'read_bytes')[0].availability == 'unresolved'
    assert amounts(r, 'combine_count')[0].availability == 'unresolved'
    assert 'reduction_extent_unverified' in r.operations[0].diagnostics
    assert amounts(r, 'write_bytes')[0].availability == 'exact_numeric'
