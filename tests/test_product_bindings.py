"""Attribution records actual construction identities, never admission or edges."""
from dataclasses import replace
import json
from types import SimpleNamespace as NS

import pytest
from conftest import needs_tilesight

from tilesight_for_tilelang.semantics.contracts import Op, SourceProductBinding
from tilesight_for_tilelang.semantics.product_bindings import (
    product_sites, bind_operands, binding_payload)


def fixture():
    op = Op('gemm', 'same_printed_name')
    site = NS(launch='main', chain=('loop',), op=NS(op_id='actual'))
    neutral = NS(items=[op], source_events=(NS(event_id=7, products=(object(),)),),
                 source_product_bindings=(SourceProductBinding(7, 0, (0,)),))
    emitted = NS(program=NS(op_sites=lambda: (site,)))
    return neutral, emitted, {'actual': (op, None)}


def test_join_needs_no_ordinary_summary_and_uses_live_identity():
    neutral, emitted, products = fixture()
    result = product_sites(neutral, emitted, products)
    assert not result.gaps
    assert result.products[0].source_key == (7, 0)
    assert result.products[0].operation is neutral.items[0]
    products['actual'] = (replace(neutral.items[0]), None)
    assert product_sites(neutral, emitted, products).gaps


@pytest.mark.parametrize('mutation,reason', [
    ('ordinal', 'source_ordinal_missing'),
    ('event', 'source_ordinal_missing'),
    ('path', 'canonical_product_missing'),
    ('duplicate', 'canonical_product_ambiguous'),
    ('site', 'builder_site_missing'),
    ('scope', 'representation_crosses_scopes'),
])
def test_join_gaps_are_local_and_do_not_mutate_program(mutation, reason):
    n, e, p = fixture()
    original = e.program
    b, = n.source_product_bindings
    if mutation == 'ordinal':
        n.source_product_bindings = (replace(b, product_index=1),)
    elif mutation == 'event':
        n.source_events = ()
    elif mutation == 'path':
        n.items = []
    elif mutation == 'duplicate':
        n.source_product_bindings = (b, b)
    elif mutation == 'site':
        p.clear()
    else:
        first, = e.program.op_sites()
        other = NS(launch='other', chain=('loop',), op=NS(op_id='second'))
        e.program.op_sites = lambda: (first, other)
        p['second'] = p['actual']
    result = product_sites(n, e, p)
    assert not result.products and any(reason in g for g in result.gaps)
    assert e.program is original


def test_multiple_ordinals_and_events_do_not_join_by_name():
    n, e, p = fixture()
    n.items += [replace(n.items[0]), replace(n.items[0])]
    n.source_events = (NS(event_id=7, products=(0, 1)), NS(event_id=8, products=(0,)))
    n.source_product_bindings = tuple(SourceProductBinding(a, b, (i,))
        for i, (a, b) in enumerate(((7, 0), (7, 1), (8, 0))))
    sites = tuple(NS(launch='main', chain=('loop',), op=NS(op_id=str(i))) for i in range(3))
    e.program.op_sites = lambda: sites
    p = {str(i): (op, None) for i, op in enumerate(n.items)}
    result = product_sites(n, e, p)
    assert not result.gaps and len(result.products) == 3
    assert [b.sites[0].op.op_id for b in result.products] == ['0', '1', '2']


def test_actual_reference_delegation_survives_ssa_casts_and_carried_updates():
    n, e, p = fixture()
    def access(scope, value, mode):
        return NS(storage=NS(scope=scope, storage_id='original_' + scope), value=value, mode=mode)
    n.items[0].accesses = (access('local', 'acc__v1', 'write'),
        access('shared', 'tile', 'read'), access('global', 'A@0', 'read'))
    first, = e.program.op_sites()
    # Real carried writes need not appear in the operation's writes field.
    first.op.writes = ()
    cast = NS(launch='main', chain=('loop',), op=NS(op_id='cast'))
    derived = NS(launch='main', chain=('loop',), op=NS(op_id='derived'))
    e.program.op_sites = lambda: (first, cast, derived)
    p['cast'] = p['actual']
    p['derived'] = (Op('elementwise', 'template'), None)
    refs = {'acc__v1': NS(name='acc__v1', carried=True), 'tile': NS(name='tile', carried=False)}
    tensors = {'A@0': NS(name='A@0')}
    delegations = {id(n.items[0]): tuple(refs.values()) + tuple(tensors.values())}
    result = bind_operands(product_sites(n, e, p), refs, tensors, delegations)
    assert not result.gaps and len(result.products) == 1
    assert [b.consumer for b in result.operands] == [
        'official_carried_state', 'official_buffer_flow', 'official_tensor_access']
    assert result.operands[0].reference is refs['acc__v1']
    assert result.operands[0].representation_sites == (('main', 'actual'), ('main', 'cast'))
    payload = json.loads(json.dumps(binding_payload(result)))
    assert payload['observed_dag_edges'] is False
    assert payload['operands'][0]['target_reference'] == 'acc__v1'
    assert 'complete' not in payload and '0x' not in json.dumps(payload)
    missing = bind_operands(product_sites(n, e, p), {}, tensors, delegations)
    assert len(missing.operands) == 1 and len(missing.gaps) == 2
    assert e.program.op_sites()[0].op.writes == ()


@pytest.mark.parametrize('scope', ['global', 'shared', 'local'])
def test_declared_other_products_reference_is_not_delegation(scope):
    n, e, p = fixture()
    a, b = NS(name='A'), NS(name='B')
    n.items[0].accesses = (NS(storage=NS(scope=scope, storage_id='source'), value='B', mode='read'),)
    refs = {'A': a, 'B': b}
    result = bind_operands(product_sites(n, e, p), refs, refs, {id(n.items[0]): (a,)})
    assert not result.operands
    assert result.gaps == ('target_operand_binding:(7, 0):0:reference_not_delegated',)


def test_retired_source_products_do_not_get_invented_keys():
    n, e, p = fixture()
    n.source_product_bindings = ()
    result = product_sites(n, e, p)
    assert result.products == () and result.gaps == ()


@needs_tilesight
@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_real_four_example_delegations_and_report_trace_envelope(name):
    from test_recursive_ws import intake
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.emission import emitted_payload, annotate_trace
    from tilesight_for_tilelang.semantics.dependencies.queue_input import interpret_queues
    _, captured, adapter, source, _, lowered = intake(name)
    assert not lowered.gaps
    neutral = lowered.prepare(captured, adapter)
    neutral.queue_interpretation = interpret_queues(adapter.vocabulary.structure,
        adapter.vocabulary.env.fork(), adapter.vocabulary._events(), source=source)
    emitted = emit_program(neutral, backend.load().sight, residency=1,
                           mechanisms=captured.device.mechanisms)
    bindings = emitted.operand_bindings
    assert not bindings.gaps, bindings.gaps
    assert len(bindings.products) == len(neutral.source_product_bindings)
    assert len(bindings.operands) == sum(len(p.operation.accesses) for p in bindings.products)
    assert len(bindings.operands) > 0
    payload = emitted_payload(emitted)['operand_bindings']
    assert json.loads(json.dumps(payload))['observed_dag_edges'] is False
    # Exercise report/trace attribution against actual emitted operation ids.
    intervals = [NS(path='actual/' + s.operation, op_id=s.operation) for s in emitted.sources]
    result = NS(regions={'main': NS(groups=[NS(service_trace=intervals, completion_trace=[])])})
    trace = {'traceEvents': [{'args': {'path': i.path}} for i in intervals]}
    annotate_trace(trace, result, emitted)
    assert trace['adapter_operand_bindings'] == payload
    assert any(e['args'].get('adapter_operand_bindings') for e in trace['traceEvents'])
    if name in ('gemm', 'gqa'):
        assert any(b.consumer == 'official_carried_state' for b in bindings.operands)
    if name == 'gqa':
        assert any('__v' in b.value for b in bindings.operands)
        assert any(len(p.sites) > 1 for p in bindings.products)
