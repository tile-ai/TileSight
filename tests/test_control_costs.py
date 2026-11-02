"""Bookkeeping is identified by uses, never by kernel/variable/operator name."""
import pytest
from conftest import needs_tilelang
pytestmark = needs_tilelang


def bind(variable, value, body):
    from tilelang import tvm
    return tvm.tirx.SeqStmt([tvm.tirx.Bind(variable, value), body])


def classify(body, selected=False):
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.workload.operations import extract_operation_work
    from tilesight_for_tilelang.semantics.workload.control_costs import classify_control_costs
    structure = analyze_structure(body)
    if selected:
        from tilesight_for_tilelang.semantics.branch_selection import select_branches
        structure = select_branches(structure)
    local = extract_operation_work(structure)
    from tilesight_for_tilelang.semantics.value_binding import operation_identity
    return local, classify_control_costs(structure, local,
        eligible_source_ids=frozenset(operation_identity(o) for o in local.operations))


def test_ordinary_structure_does_not_enable_ws_cost_policy():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.workload.operations import extract_operation_work
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    t = tvm.tirx
    k, v = t.Var('k', 'int32'), t.Var('v', 'int32')
    out = t.decl_buffer((16,), 'int32', name='out')
    body = t.For(k, 0, 8, t.ForKind.SERIAL, bind(v, k + 1, t.BufferStore(out, 7, [v])))
    _, eligible = classify(body)
    assert any(dict(o.attributes).get('cost_policy') for o in eligible.operations)
    structure = analyze_structure(body)
    bound = bind_source_work(structure, extract_operation_work(structure))
    assert not any(dict(o.fact.attributes).get('cost_policy') for o in bound.operations)


@pytest.mark.parametrize('numeric_use', [False, True])
def test_counter_recurrence_and_alias_preserve_mixed_numeric_use(numeric_use):
    from tilelang import tvm
    t = tvm.tirx
    counter = t.decl_buffer((1,), 'int32', scope='local.var', name='arbitrary')
    output = t.decl_buffer((16,), 'int32', name='output')
    k, alias = t.Var('k', 'int32'), t.Var('alias', 'int32')
    body = t.SeqStmt([t.BufferStore(counter, 0, [0]),
        t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
            bind(alias, counter[0] % 3,
                t.BufferStore(output, counter[0] + 1 if numeric_use else 7, [alias])),
            t.BufferStore(counter, counter[0] + 1, [0])]))])
    before, after = classify(body)
    tagged = [o for o in after.operations if dict(o.attributes).get('cost_policy')]
    assert 'mod' in {o.name for o in tagged}
    assert ('add' in {o.name for o in tagged}) == (not numeric_use)
    assert [o.quantities for o in before.operations] == [o.quantities for o in after.operations]


def test_integer_tensor_computation_used_as_condition_remains_costed():
    from tilelang import tvm
    t = tvm.tirx
    src = t.decl_buffer((1,), 'int32', name='src')
    value = t.Var('value', 'int32')
    output = t.decl_buffer((1,), 'int32', name='out')
    _, after = classify(bind(value, src[0] + 1,
        t.IfThenElse(value > 0, t.BufferStore(output, 1, [0]), None)))
    assert not any(dict(o.attributes).get('cost_policy') for o in after.operations)


def test_unclassified_external_use_keeps_arithmetic_costed():
    from tilelang import tvm
    t = tvm.tirx
    k, v = t.Var('k', 'int32'), t.Var('v', 'int32')
    _, after = classify(t.For(k, 0, 8, t.ForKind.SERIAL,
        bind(v, k + 1, t.Evaluate(t.call_extern('int32', 'opaque', v)))))
    assert not any(dict(o.attributes).get('cost_policy') for o in after.operations)


def test_coordinate_arithmetic_mixed_into_data_predicate_remains_costed():
    from tilelang import tvm
    t = tvm.tirx
    k, v, c = (t.Var(n, 'int32') for n in ('k', 'v', 'c'))
    src, out = (t.decl_buffer((16,), 'int32', name=n) for n in ('src', 'out'))
    _, after = classify(t.For(k, 0, 8, t.ForKind.SERIAL,
        bind(v, k + 1, bind(c, src[k] + v,
            t.IfThenElse(c > 0, t.BufferStore(out, 7, [v]), None)))))
    assert not any(dict(o.attributes).get('cost_policy') for o in after.operations)


def test_shadowed_names_follow_definition_identity():
    from tilelang import tvm
    t = tvm.tirx
    a, b, k = t.Var('same', 'int32'), t.Var('same', 'int32'), t.Var('k', 'int32')
    out = t.decl_buffer((16,), 'int32', name='out')
    _, after = classify(t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
        bind(a, k + 1, t.BufferStore(out, 7, [a])),
        bind(b, k + 2, t.BufferStore(out, b, [k]))])))
    additions = [o for o in after.operations if o.name == 'add']
    assert len(additions) == 2
    assert sum(bool(dict(o.attributes).get('cost_policy')) for o in additions) == 1


def test_selected_condition_heads_and_phase_bitwise_are_control_uses():
    from tilelang import tvm
    t = tvm.tirx
    k, slot, phase = (t.Var(n, 'int32') for n in ('k', 'slot', 'phase'))
    out = t.decl_buffer((8,), 'int32', name='out')
    _, after = classify(t.For(k, 0, 8, t.ForKind.SERIAL,
        bind(slot, k % 3, bind(phase, (k // 3) ^ 1,
            t.IfThenElse(slot == 0, t.BufferStore(out, 7, [phase]), None)))), selected=True)
    tagged = {o.name for o in after.operations if dict(o.attributes).get('cost_policy')}
    assert {'mod', 'div', 'bitwise'} <= tagged


@pytest.mark.parametrize('escape', ['view', 'pointer'])
def test_private_counter_alias_or_pointer_escape_keeps_numeric_use(escape):
    from tilelang import tvm
    t = tvm.tirx
    cell = t.decl_buffer((1,), 'int32', scope='local.var', name='counter')
    view = t.decl_buffer((2,), 'int32', data=cell.data, scope='local.var')
    out = t.decl_buffer((16,), 'int32', name='out')
    k = t.Var('k', 'int32')
    use = (t.BufferStore(out, view[0], [0]) if escape == 'view' else
           t.Evaluate(t.call_extern('int32', 'opaque', cell.data)))
    _, after = classify(t.SeqStmt([t.BufferStore(cell, 0, [0]),
        t.For(k, 0, 8, t.ForKind.SERIAL, t.SeqStmt([
            t.BufferStore(cell, cell[0] + 1, [0]),
            t.BufferStore(out, 7, [cell[0]]), use]))]))
    assert not any(dict(o.attributes).get('cost_policy') for o in after.operations if o.name == 'add')

