"""Original use inventory survives retirement of group admission/materialization."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.definitions import DefinitionInventory
from tilesight_for_tilelang.semantics.structure import extract_structure

pytestmark = needs_tilelang


def inventory(statement):
    return DefinitionInventory(extract_structure(statement))


def test_alias_parents_and_same_printed_names_keep_original_variables():
    from tilelang import tvm
    t = tvm.tirx
    value, alias, other = [t.Var(name, 'float32') for name in ('v', 'alias', 'v')]
    out = t.decl_buffer((2,), 'float32', name='out')
    statement = t.SeqStmt([
        t.Bind(value, t.FloatImm('float32', 2)), t.Bind(alias, value),
        t.Bind(other, t.FloatImm('float32', 3)),
        t.BufferStore(out, alias + 1, [0]), t.BufferStore(out, other - 1, [1]),
    ])
    result = inventory(statement)
    parent, = result.uses[value]
    assert parent.role == 'parent' and parent.parent.same_as(alias)
    first, = result.terminal_uses(value)
    second, = result.terminal_uses(other)
    assert first.role == second.role == 'value'
    assert first.variable.same_as(alias) and second.variable.same_as(other)
    assert first.source != second.source
    assert result.root.statement.same_as(statement) and not result.incomplete


@pytest.mark.parametrize('extra,role', [
    ('evaluate', 'external'), ('branch', 'metadata'), ('address', 'address'),
    ('attribute', 'metadata'), ('unknown_call', 'call'),
])
def test_two_data_consumers_do_not_hide_an_additional_reference(extra, role):
    from tilelang import tvm
    t = tvm.tirx
    value, alias = [t.Var(name, 'int32') for name in ('v', 'alias')]
    out = t.decl_buffer((8,), 'int32', name='out')
    tail = {
        'evaluate': lambda: t.Evaluate(alias),
        'branch': lambda: t.IfThenElse(alias > 0, t.Evaluate(0), None),
        'address': lambda: t.BufferStore(out, t.IntImm('int32', 0), [alias]),
        'attribute': lambda: t.AttrStmt(out.data, 'unknown_annotation', alias, t.Evaluate(0)),
        'unknown_call': lambda: t.Evaluate(t.call_extern('int32', 'unknown_call', alias)),
    }[extra]()
    result = inventory(t.SeqStmt([
        t.Bind(value, t.IntImm('int32', 1)), t.Bind(alias, value),
        t.BufferStore(out, alias + 1, [0]), t.BufferStore(out, alias - 1, [1]), tail,
    ]))
    uses = result.terminal_uses(value)
    assert [use.role for use in uses] == ['value', 'value', role]
    assert all(use.variable.same_as(alias) for use in uses)
    assert len({use.source for use in uses}) == 3 and not result.incomplete


def test_buffer_predicate_shape_stride_and_offset_are_not_data_uses():
    from tilelang import tvm
    t = tvm.tirx
    size, stride, offset, index = [t.Var(name, 'int32') for name in ('size', 'stride', 'offset', 'index')]
    predicate = t.Var('predicate', 'bool')
    data = t.decl_buffer((size,), 'float32', name='data', strides=(stride,), elem_offset=offset)
    result = inventory(t.Evaluate(t.BufferLoad(data, [index], predicate=predicate)))
    for variable in (size, stride, offset):
        assert {use.role for use in result.uses[variable]} == {'metadata'}
    assert {use.role for use in result.uses[index]} == {'address'}
    assert {use.role for use in result.uses[predicate]} == {'predicate'}
    assert not result.incomplete


def test_call_annotations_are_inventoried_separately_from_unknown_arguments():
    from tilelang import tvm
    t = tvm.tirx
    argument, annotation = [t.Var(name, 'int32') for name in ('argument', 'annotation')]
    call = t.Call('int32', tvm.ir.Op.get('tirx.call_extern'),
                  [t.StringImm('unknown_call'), argument], annotations={'hint': annotation})
    result = inventory(t.Evaluate(call))
    assert {use.role for use in result.uses[argument]} == {'call'}
    assert {use.role for use in result.uses[annotation]} == {'metadata'}
    assert not result.incomplete


def test_unexamined_metadata_is_localized_without_losing_alias_uses():
    from tilelang import tvm
    t = tvm.tirx
    value, alias = [t.Var(name, 'int32') for name in ('v', 'alias')]
    root = extract_structure(t.SeqStmt([
        t.Bind(value, t.IntImm('int32', 1)), t.Bind(alias, value), t.Evaluate(alias),
    ]))
    role, leaf = root.children[-1]
    opaque = replace(leaf, kind='attribute', attributes=(('unknown', object()),), children=())
    root = replace(root, children=(*root.children, ('extra', replace(
        opaque, source=replace(opaque.source, path=(*opaque.source.path, 'opaque'))))))
    result = DefinitionInventory(root)
    assert result.incomplete == [root.children[-1][1].source]
    use, = result.terminal_uses(value)
    assert use.role == 'external' and use.variable.same_as(alias)
