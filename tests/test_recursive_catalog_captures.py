"""Real catalog producer obligations, without injecting the retired visitor.

Prefix cost checks are explicitly fragment checks, not complete-kernel claims.
"""
from collections import Counter

import pytest

from conftest import needs_tilelang, needs_tilesight
from test_vocabulary_adapter import forbid_old_visitor
from tilesight_for_tilelang.errors import Refusal

pytestmark = needs_tilelang


def interrupted_case(case_id, operand):
    from tools.tileops_cases.core import load_suite, build_source
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.semantics.vocabulary_adapter import VocabularyAdapter
    from tilesight_for_tilelang.semantics.dependencies.source_input import collect_source

    suite, _ = load_suite()
    item = next(c for c in suite['cases'] if c['id'] == case_id)
    jit, prim = build_source(item)
    cap = capture(prim, target_arch='sm_90a', pass_configs=dict(getattr(jit, 'pass_configs', None) or {}))
    walker = _Walker(cap.planned, cap, {})
    forbid_old_visitor(walker)
    adapter = VocabularyAdapter(walker)
    checkpoints = []
    with pytest.raises(Refusal, match='ACCESS_REGION_UNSUPPORTED: ' + operand + ' does not prove full on-chip address coverage'):
        collect_source(walker.structure, walker.env.fork(), walker._events(), adapter.leaf,
                       scope=adapter.scope, binding=adapter.binding,
                       classify_loop=adapter.classify_loop,
                       checkpoint=lambda node, occurrence, state:
                           checkpoints.append((node, occurrence, state)))
    assert any(state == 'completed' for _, _, state in checkpoints)
    assert any(state == 'interrupted' for _, _, state in checkpoints)
    assert all(not node.children for node, _, state in checkpoints if state == 'entered')
    collector = walker._events()
    assert collector.original_products
    assert any(e.event_id not in collector.original_products for e in collector.events)
    return walker, adapter


@needs_tilesight
def test_batchnorm_actual_capture_two_consumers_and_official_prefix_cost():
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics.contracts import Program

    walker, adapter = interrupted_case('batchnorm-infer-f16-c256-s8192', 'scale')
    capture, = adapter.values.produced.values()
    assert capture.record.statement.var.name == 'sc'
    assert capture.record.participation.physical_threads == (0, 128)
    assert [(n, kind) for _v, n, kind in capture.record.lanes] == [(2, 'serial')]
    assert capture.value.buffer.shape == (128, 2)
    uses = [u for u in adapter.values.uses if u.producer_event == capture.record.event_id]
    assert len(uses) == 2 and len({u.consumer_event for u in uses}) == 2
    selected = {capture.record.event_id, *(u.consumer_event for u in uses)}
    products = walker._events().original_products
    ops = [op for e in walker._events().events if e.event_id in selected for op in products[e.event_id]]
    assert Counter(op.kind for op in ops) == {'load': 4, 'elementwise': 2, 'move': 2}
    assert {name: count for _, op in capture.products for name, count, _engine in op.ops} == {
        'add': 1, 'div': 1, 'sqrt': 1}
    assert all(a.executed_elements == a.footprint_elements == 256 for op in ops for a in op.accesses)
    assert all(a.normalized_expressions for op in ops if op.kind == 'load' for a in op.accesses if a.mode == 'read')
    assert len([op for op in ops if capture.value.buffer.name in op.inputs or op.src == capture.value.buffer.name]) == 2
    # Price only these source-owned prefix products. The unresolved selected
    # read above still prevents a complete kernel result.
    program = Program({'x': 2048}, 128, walker.tensors, walker.bufs, ops, (), False)
    ts = backend.load()
    emitted = emit_program(program, ts.sight, residency=1)
    assert len(emitted.program.op_sites()) == 8
    result = backend.analyze(ts, emitted.program, backend.arch(ts))
    for op in ops:
        measured = result.ops['main/' + op.name]
        if op.kind in ('load', 'move'):
            assert measured.executed_bytes == 1024 * 2048
        if op.kind == 'move':
            assert measured.traffic_total.value('smem_write_bytes') == 1024 * 2048


def test_mamba_keeps_actual_prefix_and_selected_read_gap():
    walker, adapter = interrupted_case('mamba-state-passing', 'scale_shared')
    assert not adapter.values.produced
    ops = [op for products in walker._events().original_products.values() for op in products]
    # The shared arithmetic store now has a register Compute and a physical
    # Store, rather than leaving its write hidden inside Compute.
    assert [op.kind for op in ops] == ['load', 'elementwise', 'move', 'load', 'elementwise']
    compute, store = ops[1:3]
    assert {name: count for name, count, _engine in compute.ops} == {'exp': 1}
    assert store.src == compute.output
    physical_write, = [a for a in store.accesses if a.mode == 'write']
    assert physical_write.value == 'scale_shared' and physical_write.executed_elements == 4
    assert all(a.storage.synthetic for a in compute.accesses if a.mode == 'write')
    load, fragment = ops[3:]
    assert load.src.tensor == 'initial_states' and fragment.inputs == (load.dst,)
    assert all(a.executed_elements == 64 for op in (load, fragment) for a in op.accesses)
    pending = [e for e in walker._events().events if e.event_id not in walker._events().original_products]
    assert len(pending) == 1 and pending[0].kind == 'binding'
