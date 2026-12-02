"""Cost inference respects sealed execution domains and compiler switches."""
from types import SimpleNamespace as NS
from tilesight_for_tilelang.frontend.compiler_cost import infer, apply
from tilesight_for_tilelang.frontend.dependency.model import ModelOperation, EventFacts
from tilesight_for_tilelang.frontend.dependency.contracts import Event, Region, DependencyPlan
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.semantics.model_facts import Operation, Quantity
from conftest import needs_tilelang


def plan_of(specs):
    ops, facts, events = {}, {}, {}
    for eid, opcode, key, inputs in specs:
        evidence = dict(statement='statement:1', expression=key, result_ref=eid,
                        opcode=opcode, dtype='float32', inputs=tuple((i, i) for i in inputs))
        ops[eid] = ModelOperation({}, (), (), {'disposition': 'costed'}, evidence)
        facts[eid] = EventFacts(eid, ((dict(metric='flops', unit='operations'), 32),), (), {})
        events[eid] = Event(eid, eid, eid, 'ctx', Fact.known({'threads': 32}), (), {}, ())
    model = NS(operations=ops, event_facts=facts,
               layout=NS(event_regions={eid: 'r' for eid in events}))
    return DependencyPlan(regions={'r': Region('r', 'segment', 'n', 'test', events=events)}, model=model)


def test_reuse_is_scoped_and_disabled_mode_is_identity():
    p = plan_of([('a', 'Mul', 'xy', ['x', 'y']), ('b', 'Mul', 'xy', ['x', 'y'])])
    result = infer(p)
    assert [v['scale'] for v in result.changes.values()] == [.5, .5]
    op = Operation('a', 's', 'actor', 'scalar', 'mul', 'float32',
                   (Quantity('operation_count', 'operations', 32, 'closed_tile'),
                    Quantity('flops', 'flops', 32, 'closed_tile')))
    adjusted = apply(op, result)
    assert adjusted.quantities[0].value == 16
    assert adjusted.quantities[1] == op.quantities[1]
    assert apply(op, infer(p, enabled=False)) is op
    p.regions['r'].events['b'].bindings = {'k': 1}
    assert not infer(p).changes


def test_fma_requires_single_consumer_and_compile_permission():
    p = plan_of([('m', 'Mul', 'xy', ['x', 'y']), ('a', 'Add', 'xyz', ['xy', 'z'])])
    assert infer(p).changes['m']['scale'] == 0
    assert not infer(p, compile_flags=('--fmad=false',)).changes
    assert not infer(p, compile_flags=('--fmad', 'false')).changes
    assert not infer(p, target_arch='sm_80').changes
    assert not infer(p, compile_flags=('-G',)).changes
    assert not infer(p, compile_flags=('-O', '0')).changes
    p = plan_of([('m', 'Mul', 'xy', ['x', 'y']), ('a', 'Add', 'xyz', ['xy', 'z']),
                 ('b', 'Sub', 'xyw', ['xy', 'w'])])
    assert not infer(p).changes


def test_two_executions_of_same_occurrence_are_not_common_subexpressions():
    p = plan_of([('a', 'Mul', 'xy', ['x', 'y']), ('b', 'Mul', 'xy', ['x', 'y'])])
    p.model.operations['b'].compiler_evidence['result_ref'] = 'a'
    assert not infer(p).changes


def test_statement_and_participant_boundaries_are_not_crossed():
    p = plan_of([('a', 'Mul', 'xy', ['x', 'y']), ('b', 'Mul', 'xy', ['x', 'y'])])
    p.model.operations['b'].compiler_evidence['statement'] = 'other'
    assert not infer(p).changes
    p.model.operations['b'].compiler_evidence['statement'] = 'statement:1'
    p.regions['r'].events['b'].participants = Fact.known({'threads': 16})
    assert not infer(p).changes


def test_bit_composite_requires_exact_width_and_single_use():
    p = plan_of([('a', 'tirx.bitwise_and', 'ab', ['a', 'b']),
                 ('x', 'tirx.bitwise_xor', 'abc', ['ab', 'c'])])
    assert not infer(p).changes
    for op in p.model.operations.values():
        op.compiler_evidence['dtype'] = 'int32'
    assert infer(p).changes['a']['rules'] == ['bit32_and_xor_lop3']


@needs_tilelang
def test_evidence_matches_typed_reads_only_inside_effect_free_statement():
    from test_frontend_s3 import api, analyze
    from tilesight_for_tilelang.frontend.compiler_cost.evidence import EvidenceBuilder
    _, t = api()
    a = t.decl_buffer((8,), 'float32', name='a')
    b = t.decl_buffer((8,), 'float32', name='b')
    expr = t.Add(t.Mul(a[0], t.FloatImm('float32', 2)),
                 t.Mul(a[0], t.FloatImm('float32', 2)))
    m = analyze(t.BufferStore(b, expr, [0]), (a, b))
    builder = EvidenceBuilder(m)
    pairs = [builder.operation(o) for o in m.operations.values() if o.semantics['opcode'] == 'Mul']
    assert len(pairs) == 2 and all(pairs)
    assert pairs[0]['expression'] == pairs[1]['expression']
    # The same address after a write belongs to a distinct statement domain.
    m = analyze(t.SeqStmt([t.BufferStore(b, expr, [0]), t.BufferStore(a, 3., [0]),
                           t.BufferStore(b, expr, [1])]), (a, b))
    builder = EvidenceBuilder(m)
    pairs = [builder.operation(o) for o in m.operations.values() if o.semantics['opcode'] == 'Mul']
    assert len({p['statement'] for p in pairs}) == 2
    m = analyze(t.BufferStore(b, t.Add(expr, t.call_extern('float32', 'opaque', a.data)), [0]), (a, b))
    builder = EvidenceBuilder(m)
    assert all(builder.operation(o) is None for o in m.operations.values())
