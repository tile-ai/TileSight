"""Control bindings require original use/witness identity, not equal values."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from test_access_facts import fixture
from test_vocabulary_adapter import collect, forbid_old_visitor, launch, region, nodes
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import aggregate_element_work
from tilesight_for_tilelang.semantics.recursive_program import lower_program

pytestmark = needs_tilelang


def control_source(*, alias=False, extra_value_use=False, repeated=False):
    from tilelang import tvm
    t, walker = fixture()
    bx, tx, k, flag, other = [t.Var(n, 'int32') for n in ('bx', 'tx', 'k', 'flag', 'other')]
    output = t.decl_buffer((16,), 'float32', name='output', scope='shared')
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(t, output), 0))
    bindings = [t.Bind(flag, t.IntImm('int32', 1))]
    if alias:
        bindings.append(t.Bind(other, flag))
    body = bindings + [t.IfThenElse((other if alias else flag) == 1, fill, None)]
    if extra_value_use:
        i = t.Var('i', 'int32')
        body.append(t.For(i, 0, 16, t.ForKind.PARALLEL,
                          t.BufferStore(output, t.Cast('float32', flag), [i])))
    statement = t.SeqStmt(body)
    if repeated:
        statement = t.IfThenElse(bx != 2, statement, None)
    statement = launch(t, bx, 'blockIdx.x', 4, launch(t, tx, 'threadIdx.x', 32, statement))
    forbid_old_visitor(walker)
    adapter, source = collect(walker, statement)
    return adapter, source


@pytest.mark.parametrize('alias', [False, True])
def test_control_alias_uses_actual_parent_witness(alias):
    adapter, source = control_source(alias=alias)
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert not lowered.gaps
    assert len({b.binding_event for b in lowered.bindings}) == (2 if alias else 1)


def test_same_value_different_definition_is_not_the_binding():
    adapter, source = control_source()
    binding = next(n for n in nodes(source.root) if n.kind == 'binding')
    branch = next(n for n in nodes(source.root) if n.kind == 'branch')
    context = branch.domain.expression_context.fork()
    context.definitions[binding.binding_output.variable] = replace(binding.binding_output.definition)
    def rewrite(n):
        if n is branch:
            return replace(n, domain=replace(n.domain, expression_context=context))
        return replace(n, children=tuple((r, rewrite(c)) for r, c in n.children))
    changed = replace(source, root=rewrite(source.root))
    lowered = lower_program(changed, aggregate_element_work(changed), adapter)
    assert any(g.startswith('recursive_binding_not_consumed:') for g in lowered.gaps)


def test_control_use_does_not_hide_additional_data_use():
    adapter, source = control_source(extra_value_use=True)
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert not lowered.gaps, lowered.gaps
    assert {b.basis for b in lowered.bindings} == {'interpreted_execution_coordinate', 'captured_data_value_use'}
    adapter.values.uses.clear()
    unlinked = lower_program(source, aggregate_element_work(source), adapter)
    assert any(g.startswith('recursive_binding_not_consumed:') for g in unlinked.gaps)


def test_same_source_invocations_keep_separate_bindings():
    adapter, source = control_source(repeated=True)
    # General CTA choices are not flattened by the WS consumer, while their
    # already interpreted control bindings are still inventoried separately.
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert any(g.startswith('recursive_branch_not_consumed:') for g in lowered.gaps)
    assert len({b.binding_event for b in lowered.bindings}) == 2


def test_extra_active_use_must_belong_to_an_actual_binding_invocation():
    from tilesight_for_tilelang.semantics.recursive_bindings import consume_bindings
    adapter, source = control_source(repeated=True)
    inventory = list(nodes(source.root))
    bindings = [n for n in inventory if n.kind == 'binding']
    assert len(bindings) == 2
    variable = bindings[0].binding_output.variable
    use = next(n for n in inventory if n.kind == 'branch' and
               variable in n.domain.expression_context.definitions)
    context = use.domain.expression_context.fork()
    context.definitions[variable] = replace(bindings[0].binding_output.definition)
    orphan = replace(use, domain=replace(use.domain, expression_context=context))
    inventory.append(orphan)
    events = {e.event_id: e for e in adapter.vocabulary._events().events}
    _, gaps = consume_bindings(inventory, source.root.syntax, events,
                              {id(n) for n in inventory if n.kind == 'branch'})
    assert 'recursive_binding_not_consumed:' + bindings[0].source.node_id in gaps


@pytest.mark.parametrize('annotation_use', [False, True])
def test_inactive_uses_are_accounted_but_opaque_annotations_are_not(annotation_use):
    from tilelang import tvm
    t, walker = fixture()
    bx, tx, k, flag = [t.Var(n, 'int32') for n in ('bx', 'tx', 'k', 'flag')]
    a = t.decl_buffer((8,), 'float32', name='a', scope='shared')
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(t, a), 0))
    use = (t.For(k, 0, flag, t.ForKind.SERIAL, fill,
                 annotations={'opaque_execution_hint': flag}) if annotation_use else
           t.IfThenElse(t.const(False, 'bool'), t.IfThenElse(flag == 1, fill, None), None))
    body = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32,
        t.SeqStmt([t.Bind(flag, t.IntImm('int32', 1)), use, fill])))
    adapter, source = collect(walker, body)
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    if annotation_use:
        assert any(g.startswith('recursive_binding_not_consumed:') for g in lowered.gaps)
    else:
        assert not lowered.gaps
        assert any(b.basis == 'inactive_use' for b in lowered.bindings)


def test_disjoint_thread_union_is_not_two_collective_roles():
    from tilelang import tvm
    t, walker = fixture()
    bx, tx = t.Var('bx', 'int32'), t.Var('tx', 'int32')
    a = t.decl_buffer((8,), 'float32', name='a', scope='shared')
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(t, a), 0))
    body = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 96,
        t.IfThenElse(t.Or(tx < 32, tx >= 64), fill, None)))
    adapter, source = collect(walker, body)
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert any(g.startswith('recursive_branch_not_consumed:') for g in lowered.gaps)


def test_disjoint_empty_complement_does_not_duplicate_a_role():
    from tilelang import tvm
    t, walker = fixture()
    bx, tx = t.Var('bx', 'int32'), t.Var('tx', 'int32')
    a = t.decl_buffer((8,), 'float32', name='a', scope='shared')
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(t, a), 0))
    body = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 96,
        t.IfThenElse(t.And(tx >= 32, tx < 64), fill, None)))
    adapter, source = collect(walker, body)
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert not lowered.gaps
    assert len(lowered.product_keys) == 1
    assert [role for role, _ in lowered.walked] == [(32, 64)]


def test_float_local_scalar_is_not_an_interpreted_control_store():
    t, walker = fixture()
    bx, tx = t.Var('bx', 'int32'), t.Var('tx', 'int32')
    scalar = t.decl_buffer((1,), 'float32', name='scalar', scope='local.var')
    body = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32,
        t.BufferStore(scalar, t.FloatImm('float32', 1.0), [0])))
    adapter, source = collect(walker, body)
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert any(g.startswith('recursive_zero_product_semantics_not_consumed:') for g in lowered.gaps)


def test_known_input_content_cannot_hide_a_binding_memory_read():
    from tilelang import tvm
    t, walker = fixture()
    bx, tx, flag = t.Var('bx', 'int32'), t.Var('tx', 'int32'), t.Var('flag', 'int32')
    flags = t.decl_buffer((1,), 'int32', name='flags')
    walker.env.contents[flags.data] = ((1,), (1,))
    a = t.decl_buffer((8,), 'float32', name='a', scope='shared')
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(t, a), 0))
    body = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32,
        t.SeqStmt([t.Bind(flag, t.BufferLoad(flags, [0])), t.IfThenElse(flag == 1, fill, None)])))
    adapter, source = collect(walker, body)
    binding = next(n for n in nodes(source.root) if n.kind == 'binding')
    assert str(binding.binding_output.definition.value) == '1'
    lowered = lower_program(source, aggregate_element_work(source), adapter)
    assert any(g.startswith('recursive_binding_not_consumed:') for g in lowered.gaps)
