"""Cost normalization preserves source endpoints and explicit value reuse."""
from types import SimpleNamespace as NS
from collections import Counter
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def normalized(expr, guards=()):
    from tilesight_for_tilelang.semantics.contracts import SourceRef, OperationFact, OperationWorkResult, LocalWorkQuantity
    from tilesight_for_tilelang.semantics.expression_index import expression_children
    from tilesight_for_tilelang.semantics.workload.expression_costs import normalize_expression_costs
    from tilelang import tvm
    t = tvm.tirx
    sites, facts = [], []
    def visit(e, path):
        if isinstance(e, (t.Var, t.IntImm, t.FloatImm)):
            return
        if not isinstance(e, t.BufferLoad):  # source inventory excludes index arithmetic
            for key, child in expression_children(e):
                visit(child, path + (key,))
        site = NS(source=SourceRef(('root',)), occurrence=(0,), expression_path=path, kind='scalar', expression=e, guards=guards)
        sites.append(site)
        name = type(e).__name__.lower()
        quantities = () if isinstance(e, t.BufferLoad) else (
            LocalWorkQuantity('operation_count', 'operations', 1, 'exact_numeric', 'scalar_invocation'),)
        facts.append(OperationFact(site.source, site.occurrence, path, 'ctx', 'issuer', 'bound', 'scalar', name, quantities))
    visit(expr, ('value',))
    return normalize_expression_costs(NS(operation_sites=sites), OperationWorkResult(tuple(facts), None))


def counts(result):
    c = Counter()
    for w in result.operations:
        for q in w.quantities:
            if q.metric == 'operation_count':
                c[w.name] += q.formula
    return +c


def test_repeated_polynomial_preserves_endpoints_and_reuses_value():
    from tilelang import tvm
    t = tvm.tirx
    x, y = t.Var('x', 'float32'), t.Var('y', 'float32')
    result = normalized(t.Add(t.Mul(x, y), t.Mul(x, y)))
    assert len(result.operations) == 3
    assert counts(result) == {'mul': 1, 'add': 1}  # multiply has two uses; no FMA
    aliases = [w for w in result.operations if 'reuse_source' in dict(w.attributes)]
    assert len(aliases) == 1
    assert aliases[0].quantities[0].formula == 0


def test_single_use_float_multiply_fuses_but_integer_does_not():
    from tilelang import tvm
    t = tvm.tirx
    for dtype, expected in [('float32', {'fma': 1}), ('int32', {'mul': 1, 'add': 1})]:
        a, b, c = [t.Var(n, dtype) for n in 'abc']
        result = normalized(t.Add(t.Mul(a, b), c))
        assert counts(result) == expected
        if dtype == 'float32':
            assert 'fused_into' in dict(result.operations[0].attributes)


def test_unknown_call_disables_statement_cost_assumptions():
    from tilelang import tvm
    t = tvm.tirx
    x = t.Var('x', 'float32')
    call = t.call_extern('float32', 'opaque_update', x)
    result = normalized(t.Add(t.Mul(x, x), call))
    assert counts(result)['mul'] == 1
    assert all(not w.attributes for w in result.operations)


def test_unknown_call_in_local_address_disables_reuse():
    from tilelang import tvm
    t = tvm.tirx
    buffer = t.decl_buffer((16,), 'float32', scope='local')
    index = t.call_extern('int32', 'next_index')
    x = t.Var('x', 'float32')
    result = normalized(t.Add(t.Mul(buffer[index], x), t.Mul(buffer[index], x)))
    assert counts(result) == {'mul': 2, 'add': 1}
    assert all(not w.attributes for w in result.operations)


def test_guarded_expression_is_not_reused_or_fused():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import WorkGuard
    t = tvm.tirx
    x = t.Var('x', 'float32')
    guard = WorkGuard('lazy_branch', 'value', ('arg:0',), True)
    result = normalized(t.Add(t.Mul(x, x), t.Mul(x, x)), (guard,))
    assert counts(result) == {'mul': 2, 'add': 1}
    assert all(not w.attributes for w in result.operations)


def test_reuse_projects_to_same_expanded_iteration():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.value_binding import operation_identity
    from tilesight_for_tilelang.semantics.workload.binding import BoundWorkload, SourceWork
    from tilesight_for_tilelang.semantics.workload.projection import project_instance_work
    from tilesight_for_tilelang.semantics.scheduling_plan.instance_inputs import InstanceInput
    t = tvm.tirx
    x = t.Var('x', 'float32')
    result = normalized(t.Add(t.Mul(x, x), t.Mul(x, x)))
    source = BoundWorkload(tuple(SourceWork(operation_identity(w), w, 'logical_elements', 1,
                                tuple(q.formula for q in w.quantities)) for w in result.operations))
    inputs = tuple(InstanceInput(w.source_id + str(k), w.source_id, (), (1, 1), scope_key=str(k))
                   for k in range(2) for w in source.operations)
    rows = project_instance_work(source, inputs)
    for row in rows:
        attrs = dict(row.attributes)
        if 'reuse_instance' in attrs:
            assert attrs['reuse_instance'] == attrs['reuse_source'] + row.instance_id[-1]
