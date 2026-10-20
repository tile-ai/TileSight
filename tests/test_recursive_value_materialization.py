"""Real recursive captures and operand links, without the retired group proof."""
from collections import Counter

import pytest
from conftest import needs_tilelang
from test_access_facts import fixture
from test_vocabulary_adapter import collect, forbid_old_visitor, launch, nodes
from tilesight_for_tilelang.semantics.dependencies.ordinary_input import aggregate_element_work, interpret_ordinary
from tilesight_for_tilelang.semantics.recursive_program import lower_program

pytestmark = needs_tilelang


def case(family='basic', *, start=0, known=False, physical=False, index_alias=False, index_lookup=False):
    t, walker = fixture()
    bx, tx, i = [t.Var(name, 'int32') for name in ('bx', 'tx', 'i')]
    n = 256 if physical else 8
    q = 128 * i + tx if physical else i
    a = t.decl_buffer((start + n,), 'float16' if family == 'cast' else 'float32', name='a')
    s, z = [t.decl_buffer((n,), 'float32', name=name, scope='shared') for name in ('s', 'z')]
    v, left, right = [t.Var(name, 'float32') for name in ('v', 'left', 'right')]
    prelude, read_index = [], q
    if index_alias or index_lookup:
        read_index = t.Var('original_index_alias', 'int32')
        index = q
        if index_lookup:
            table = t.decl_buffer((n,), 'int32', name='indices')
            walker.env.contents[table.data] = ((n,), tuple(range(n)))
            index = t.BufferLoad(table, [q])
        prelude.append(t.Bind(read_index, index))
    load = t.BufferLoad(a, [read_index])
    raw = load if family in ('load', 'load_identity') else t.FloatImm('float32', 2) if family == 'literal' else load * 2
    if family == 'cast':
        raw = t.Cast('float32', load)
    elif family == 'parameter':
        raw = t.Var('scalar', 'float32')
    elif family == 'same_name':
        left = t.Var('v', 'float32')
    body = [*prelude, t.Bind(v, raw)]
    lhs, rhs = v + 1, v - 1
    if family == 'diamond':
        body += [t.Bind(left, v + 3), t.Bind(right, v - 5)]
        lhs, rhs = left * 7, right * 11
    elif family in ('alias', 'literal', 'parameter'):
        body += [t.Bind(left, v), t.Bind(right, left)]
        lhs, rhs = left + 1, right - 1
    elif family in ('identity', 'load_identity'):
        lhs, rhs = v, v
    elif family == 'overwrite':
        body += [t.BufferStore(a, t.FloatImm('float32', 9), [i]), t.Bind(left, load * 3)]
        lhs, rhs = v + left, v - left
    elif family == 'same_name':
        body += [t.Bind(left, load * 3)]
        lhs, rhs = v + left, v - left
    body += [t.BufferStore(s, lhs, [q - start])]
    if family == 'interleaved':
        body += [t.Bind(left, v)]
        rhs = left - 1
    body += [t.BufferStore(z, rhs, [q - start])]
    statement = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 128 if physical else 32,
        t.For(i, start, 2 if physical else n, t.ForKind.SERIAL if physical else t.ForKind.PARALLEL,
              t.SeqStmt(body))))
    if known:
        walker.env.contents[a.data] = ((start + n,), ('fill', 1.0))
    forbid_old_visitor(walker)
    adapter, source = collect(walker, statement)
    return walker, adapter, source


def counts(walker, source):
    total = Counter()
    for op in source.originals.values():
        if op.ops:
            size = 1
            for n in walker.bufs[op.output].shape:
                size *= n
            for name, number, engine in op.ops:
                total[name] += number * size
    return dict(total)


@pytest.mark.parametrize('family,expected', [
    ('basic', {'mul': 8, 'add': 8, 'sub': 8}),
    ('diamond', {'mul': 24, 'add': 8, 'sub': 8}),
    ('alias', {'mul': 8, 'add': 8, 'sub': 8}),
    ('load', {'add': 8, 'sub': 8}),
    ('identity', {'mul': 8}),
])
@pytest.mark.parametrize('start', [0, 4])
def test_actual_recursive_definition_and_use_accounting(family, expected, start):
    walker, adapter, source = case(family, start=start)
    assert counts(walker, source) == expected
    assert sum(op.kind == 'load' for op in source.originals.values()) == 1
    aggregate = aggregate_element_work(source)
    assert not aggregate.gaps, aggregate.gaps
    lowered = lower_program(source, aggregate, adapter)
    assert not lowered.gaps, lowered.gaps
    assert lowered.bindings and all(b.basis == 'captured_data_value_use' for b in lowered.bindings)
    assert set(lowered.product_keys) == set(source.originals)
    assert all(op.name for op in source.originals.values())
    definitions = [node for node in nodes(source.root) if node.kind == 'binding']
    for definition in definitions:
        record = adapter.values.captured(definition.binding_output.definition)
        assert record.record.event_id == definition.event_ids[0]
        assert record.value.buffer is not None
        assert any(use.producer_event == record.record.event_id for use in adapter.values.uses)
    if family == 'identity':
        assert sum(op.kind == 'move' for op in source.originals.values()) == 2
        assert not any(name == 'mov' for op in source.originals.values() for name, _, _ in op.ops)


def test_known_contents_do_not_erase_capture_load_or_compute():
    w, a, s = case(known=True)
    assert counts(w, s) == {'mul': 8, 'add': 8, 'sub': 8}
    assert sum(op.kind == 'load' for op in s.originals.values()) == 1
    assert not lower_program(s, aggregate_element_work(s), a).gaps


def test_literal_aliases_add_no_capture_work():
    w, a, s = case('literal')
    definitions = [n for n in nodes(s.root) if n.kind == 'binding']
    assert len(definitions) == 3
    assert all(not n.products for n in definitions)
    assert all(a.values.captured(n.binding_output.definition).value.scalar is not None for n in definitions)
    assert not lower_program(s, aggregate_element_work(s), a).gaps


def test_later_read_of_same_physical_input_cannot_overwrite_captured_value():
    w, a, s = case('overwrite')
    loads = [p for p in s.originals.values() if p.kind == 'load']
    assert len(loads) == 2 and loads[0].dst != loads[1].dst
    captures = [a.values.captured(n.binding_output.definition) for n in nodes(s.root) if n.kind == 'binding']
    assert captures[0].value.buffer.name != captures[1].value.buffer.name
    uses = [p for n in nodes(s.root) if n.kind == 'store' for p in n.products if p.kind == 'elementwise']
    consumers = [p for p in uses if captures[0].value.buffer.name in p.inputs]
    assert len(consumers) == 2
    assert all(captures[1].value.buffer.name in p.inputs for p in consumers)
    aggregate = aggregate_element_work(s)
    assert not aggregate.gaps, aggregate.gaps
    assert not lower_program(s, aggregate, a).gaps


@pytest.mark.parametrize('same_input', [False, True])
def test_physical_reads_are_not_alpha_renamed_by_work_cse(same_input):
    t, w = fixture()
    bx, tx, i = [t.Var(name, 'int32') for name in ('bx', 'tx', 'i')]
    a, b = [t.decl_buffer((8,), 'float32', name=name) for name in ('a', 'b')]
    s = t.decl_buffer((8,), 'float32', name='s', scope='shared')
    v = t.Var('v', 'float32')
    value = t.sqrt(t.BufferLoad(a, [i])) + t.sqrt(t.BufferLoad(a if same_input else b, [i]))
    body = t.For(i, 0, 8, t.ForKind.PARALLEL,
                 t.SeqStmt([t.Bind(v, value), t.BufferStore(s, v, [i])]))
    adapter, source = collect(w, launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32, body)))
    assert counts(w, source) == {'sqrt': 8 if same_input else 16, 'add': 8}
    assert sum(p.kind == 'load' for p in source.originals.values()) == (1 if same_input else 2)
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps


def test_same_shape_distinct_buffers_keep_both_scaled_operands():
    """GQA alpha: exp2(previous_max * scale - current_max * scale)."""
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.operations import _count_ops
    t, w = fixture()
    i = t.Var('i', 'int32')
    a, b = [t.decl_buffer((64,), 'float32', name=n, scope='local.fragment')
            for n in ('previous_max', 'current_max')]
    scale = t.FloatImm('float32', .125)
    value = t.call_intrin('float32', tvm.ir.Op.get('tirx.exp2'),
                         t.BufferLoad(a, [i]) * scale - t.BufferLoad(b, [i]) * scale)
    work, _ = _count_ops(value, w.env)
    assert {name: count for name, count, _ in work} == {'exp2': 1, 'fma': 1, 'mul': 1}


def test_disjoint_invocations_of_same_source_var_do_not_share_a_capture():
    t, w = fixture()
    bx, tx, i = [t.Var(name, 'int32') for name in ('bx', 'tx', 'i')]
    a = t.decl_buffer((8,), 'float32', name='a')
    s = t.decl_buffer((8,), 'float32', name='s', scope='shared')
    v = t.Var('v', 'float32')
    body = t.IfThenElse(bx != 2, t.For(i, 0, 8, t.ForKind.PARALLEL,
        t.SeqStmt([t.Bind(v, t.BufferLoad(a, [i]) * 2), t.BufferStore(s, v + 1, [i])])), None)
    adapter, source = collect(w, launch(t, bx, 'blockIdx.x', 4, launch(t, tx, 'threadIdx.x', 32, body)))
    bindings = [n for n in nodes(source.root) if n.kind == 'binding' and n.event_ids]
    assert len(bindings) == 2 and bindings[0].source == bindings[1].source
    records = [adapter.values.captured(n.binding_output.definition) for n in bindings]
    assert records[0].operand.variable.same_as(records[1].operand.variable)
    assert records[0].record.definition is not records[1].record.definition
    assert records[0].value.buffer.name != records[1].value.buffer.name
    for record in records:
        uses = [u for u in adapter.values.uses if u.definition is record.record.definition]
        assert len(uses) == 1 and uses[0].producer_event == record.record.event_id
        assert uses[0].value == record.value.buffer.name


@pytest.mark.parametrize('guarded', [True, False])
def test_definition_access_is_checked_at_capture_not_at_a_later_use(guarded):
    from tilelang import tvm
    from tilesight_for_tilelang.errors import Refusal
    t, w = fixture()
    bx, tx, i = [t.Var(name, 'int32') for name in ('bx', 'tx', 'i')]
    a = t.decl_buffer((8,), 'float32', name='a')
    s, z = [t.decl_buffer((16,), 'float32', name=name, scope='shared') for name in ('s', 'z')]
    v = t.Var('v', 'float32')
    load = t.BufferLoad(a, [i])
    value = t.call_intrin('float32', tvm.ir.Op.get('tirx.if_then_else'), i < 8, load, 0.0) if guarded else load
    uses = t.SeqStmt([t.BufferStore(s, v * 2, [i]), t.BufferStore(z, v * 3, [i])])
    body = t.For(i, 0, 16, t.ForKind.PARALLEL,
                 t.SeqStmt([t.Bind(v, value), uses if guarded else t.IfThenElse(i < 8, uses, None)]))
    statement = launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32, body))
    if not guarded:
        with pytest.raises(Refusal, match='BOUNDS|bounds|out of'):
            collect(w, statement)
        return
    adapter, source = collect(w, statement)
    load, = [p for p in source.originals.values() if p.kind == 'load']
    assert load.accesses[0].executed_elements == 8
    assert load.accesses[0].predicate is not None
    assert len(adapter.values.uses) == 2
    assert counts(w, source)['mul'] == 32
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps
    ordinary = interpret_ordinary(source)
    assert not ordinary.gaps, ordinary.gaps
    assert ordinary.summary.local_complete, ordinary.summary.gaps
    edges = [d for cell in ordinary.summary.cells for case in cell.summary.cases
             for d in case.transfer.dependencies]
    capture = next(p for p in source.originals.values()
                   if p.kind == 'elementwise' and load.dst in p.inputs)
    key = lambda op: next(k for k, p in source.originals.items() if p is op)
    assert any(d.kind == 'RAW' and d.source.operation_key == key(load)
               and d.target.operation_key == key(capture) for d in edges)
    # Work and provenance keep the original guard after transfer projection.
    assert load.accesses[0].predicate_expressions


@pytest.mark.parametrize('same_input', [False, True])
def test_guarded_physical_reads_and_work_preserve_allocation_identity(same_input):
    from tilelang import tvm
    t, w = fixture()
    bx, tx, i = [t.Var(name, 'int32') for name in ('bx', 'tx', 'i')]
    a, b = [t.decl_buffer((8,), 'float32', name=name) for name in ('a', 'b')]
    s = t.decl_buffer((16,), 'float32', name='s', scope='shared')
    v = t.Var('v', 'float32')
    expression = t.sqrt(t.BufferLoad(a, [i])) + t.sqrt(t.BufferLoad(a if same_input else b, [i]))
    value = t.call_intrin('float32', tvm.ir.Op.get('tirx.if_then_else'), i < 8, expression, 0.0)
    body = t.For(i, 0, 16, t.ForKind.PARALLEL,
                 t.SeqStmt([t.Bind(v, value), t.BufferStore(s, v, [i])]))
    adapter, source = collect(w, launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32, body)))
    loads = [p for p in source.originals.values() if p.kind == 'load']
    assert len(loads) == (1 if same_input else 2)
    assert all(p.accesses[0].executed_elements == 8 for p in loads)
    assert counts(w, source)['sqrt'] == (8 if same_input else 16)
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps


@pytest.mark.parametrize('family', ['alias_cse', 'data_condition'])
def test_alias_identity_and_data_expression_conditions(family):
    from tilelang import tvm
    t, w = fixture()
    bx, tx, i = [t.Var(name, 'int32') for name in ('bx', 'tx', 'i')]
    a = t.decl_buffer((8,), 'float32', name='a')
    s = t.decl_buffer((8,), 'float32', name='s', scope='shared')
    v, q = [t.Var(name, 'float32') for name in ('v', 'q')]
    value = v if family == 'alias_cse' else t.call_intrin(
        'float32', tvm.ir.Op.get('tirx.if_then_else'), v > 0, 1.0, 0.0)
    use = t.sqrt(v) + t.sqrt(q) if family == 'alias_cse' else q * 2
    body = t.For(i, 0, 8, t.ForKind.PARALLEL,
        t.SeqStmt([t.Bind(v, t.BufferLoad(a, [i]) * 2), t.Bind(q, value), t.BufferStore(s, use, [i])]))
    adapter, source = collect(w, launch(t, bx, 'blockIdx.x', 1, launch(t, tx, 'threadIdx.x', 32, body)))
    records = [adapter.values.captured(n.binding_output.definition) for n in nodes(source.root) if n.kind == 'binding']
    assert all(records)
    if family == 'alias_cse':
        assert records[0].operand.symbol.same_as(records[1].operand.symbol)
        assert counts(w, source) == {'mul': 8, 'sqrt': 8, 'add': 8}
    else:
        assert records[0].value.buffer.name in records[1].products[0][1].inputs
        assert counts(w, source) == {'mul': 16, 'cmp': 8, 'select': 8}
    assert not lower_program(source, aggregate_element_work(source), adapter).gaps
