"""Public Program emission and provenance contracts, not timing calibration."""

from collections import OrderedDict
import copy
from dataclasses import replace
import json
import hashlib

import pytest

from conftest import example_profile, needs_tilesight
from tilesight_for_tilelang import backend
from tilesight_for_tilelang.emit import emit_program
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.contracts import (
    Buf, LoopN, Op, Program, RelationEndpoint, Slice, SourceRef, Tensor, TypedRelation)
from tilesight_for_tilelang.semantics.emission import annotate_trace, inject_relations, with_residency
from tilesight_for_tilelang.semantics.target import copy_mechanisms, mapped_input_descriptor


def test_copy_choice_separates_evidence_and_assumption():
    p = Program(OrderedDict(x=1), 128, {}, {'s': Buf('s', 'smem', (16,), 'fp16')},
                [Op('load', 'a', dst='s')], (), False)
    assert copy_mechanisms(p, ('tma',))['a'].assumption
    assert copy_mechanisms(p, ('tma', 'cp_async'))['a'].engine == 'ldst'
    p.items[0].engine = 'cp_async'
    assert not copy_mechanisms(p, ('tma',))['a'].assumption
    assert copy_mechanisms(p, ('tma',))['a'].engine == 'cp_async'


def test_mapped_input_preserves_map_and_domain_not_only_count():
    from tilesight_for_tilelang.semantics.contracts import AccessFact, ParticipationDomain, SourceBuffer
    source = SourceRef(('body',))
    access = AccessFact(SourceBuffer('buffer:x', 'register', 'fp32', (8,)), 'x', 'read',
                        ('i % 8',), ('i % 8',), (1,),
                        ParticipationDomain(logical_lanes=(('i', 16, 'parallel'),)),
                        'full', 'fixture', 16, 8, (source,), normalized_expressions=(object(),))
    op = Op('elementwise', 'use', inputs=('x',), mapped_inputs=('x',), accesses=(access,))
    descriptor = mapped_input_descriptor(op, 'x')
    assert 'elements' not in descriptor
    record = descriptor['accesses'][0]
    assert record['normalized_indices'] == ['i % 8']
    assert record['executed_elements'] == 16 and record['footprint_elements'] == 8
    assert record['participation']['logical_lanes'] == [('i', 16, 'parallel')]
    for invalid in ((), (replace(access, coverage='partial'),),
                    (replace(access, normalized_expressions=()),)):
        op.accesses = invalid
        with pytest.raises(Refusal, match='no proved full-input map'):
            mapped_input_descriptor(op, 'x')


def test_mapped_descriptor_keeps_producer_source_separate():
    from tilesight_for_tilelang.semantics.contracts import AccessFact, ParticipationDomain, SourceBuffer, ValueProjection
    domain = ParticipationDomain(logical_lanes=(('i', 32, 'parallel'),))
    source = AccessFact(SourceBuffer('buffer:A', 'global', 'fp32', (8,)), 'A', 'read',
                        ('i // 4',), ('i // 4',), (1,), domain, 'full', 'fixture', 32, 8)
    value = AccessFact(SourceBuffer('synthetic:x', 'register', 'fp32', (8,), synthetic=True),
                       'x', 'read', (), (), (8,), domain, 'full', 'fixture', 32, 8,
                       projection=ValueProjection('load_A', source, ('A', (('full',),)), (8,)))
    op = Op('elementwise', 'use', inputs=('x',), mapped_inputs=('x',), accesses=(value,))
    record = mapped_input_descriptor(op, 'x')['accesses'][0]
    assert record['synthetic'] and record['normalized_indices'] == []
    projected = record['projection']
    assert projected['producer_op'] == 'load_A'
    assert projected['source_access']['storage_id'] == 'buffer:A'
    assert projected['source_access']['normalized_indices'] == ['i // 4']
    assert projected['logical_shape'] == (8,)


@needs_tilesight
@pytest.mark.parametrize('name', ['gemm', 'gemm_pipelined', 'gqa', 'gelu', 'sum'])
def test_emitted_identity_and_residency_reuse(name):
    profile = example_profile(name)
    assert profile.status == 'complete', profile.refusal
    emitted = profile.emitted
    sites = emitted.program.op_sites()
    assert {(s.launch, s.operation) for s in emitted.sources} == {(s.launch, s.op.op_id) for s in sites}
    assert all(s.source_nodes for s in emitted.sources)
    for residency in (1, 2):
        rebuilt = emit_program(profile.program, profile.tilesight.sight, residency=residency,
                               mechanisms=profile.capture.device.mechanisms)
        assert with_residency(emitted, residency) == rebuilt.program
        assert emitted.sources == rebuilt.sources
    assert all(op['source'] for op in profile.payload()['ops'])


@needs_tilesight
@pytest.mark.parametrize('reverse,window', [(False, 0), (False, 1), (True, 0), (True, 1)])
def test_explicit_conversion_matches_public_copy_expansion(reverse, window):
    sight = backend.load().sight
    source = SourceRef(('body',))
    first, last = ('r', 's') if reverse else ('s', 'r')
    a_dtype, b_dtype = ('fp32', 'fp16') if reverse else ('fp16', 'fp32')
    engine = 'ldst' if reverse else 'tma'
    p = Program(OrderedDict(x=1), 128,
                {'A': Tensor('A', (16,), a_dtype), 'B': Tensor('B', (16,), b_dtype)},
                {'s': Buf('s', 'smem', (16,), 'fp16', slots=2),
                 'r': Buf('r', 'register', (16,), 'fp32')},
                [LoopN('k', 3, 2, [
                    Op('load', 'load', src=Slice('A', (('tile', 'x'),)), dst=first, engine=engine, sources=(source,)),
                    Op('move', 'move', src=first, dst=last, window=window, actor='worker', sources=(source,)),
                    Op('store', 'store', src=last, dst=Slice('B', (('tile', 'x'),)), window=window, sources=(source,))])], (), False)
    emitted = emit_program(p, sight, residency=1)
    kb = sight.KernelBuilder('main', grid={'x': 1}, threads=128, residency=1)
    a, b = kb.tensor('A', (16,), a_dtype), kb.tensor('B', (16,), b_dtype)
    s, r = kb.shared('s', (16,), 'fp16', stages=2), kb.fragment('r', (16,), 'fp32')
    first_ref, last_ref = (r, s) if reverse else (s, r)
    with kb.loop('k', 3, stages=2):
        kb.copy(a[sight.tiles('x')], first_ref, engine=engine, name='load')
        kb.copy(first_ref, last_ref, engine='ldst', name='move', window_offset=window, actor='worker')
        kb.copy(last_ref, b[sight.tiles('x')], engine='ldst', name='store', window_offset=window)
    assert emitted.program == kb.program(name='kernel')
    products = [s for s in emitted.sources if s.adapter_operation == 'move']
    assert len(products) == 2
    assert {s.origin for s in products} == {'tile_operation', 'representation_conversion'}
    p.items[0].issue_order = {'worker': ['move']}
    ordered = emit_program(p, sight, residency=1)
    pipeline = ordered.program.launches[0].loop('k').body
    worker = next(a for a in pipeline.actors if a.name == 'worker')
    assert tuple(o.op_id for o in worker.ops) == tuple(s.operation for s in products)
    assert worker.sequence == tuple((s.operation, window) for s in products)


@needs_tilesight
def test_public_relation_scope_and_event_checks():
    profile = example_profile('gemm')
    sight, program = profile.tilesight.sight, profile.emitted.program
    body = [site for site in program.op_sites() if site.in_pipeline]
    a, b = body[:2]
    relation = TypedRelation(RelationEndpoint(a.op.op_id, 'start'), RelationEndpoint(b.op.op_id, 'start'),
                             a.chain, distance=1, rule='test_fixture')
    changed = inject_relations(program, (relation,), sight)
    pipeline = changed.launches[0].loop(a.chain[-1][0]).body
    edge = pipeline.dependencies[-1]
    assert edge.source.kind == 'start' and edge.target.kind == 'start' and edge.distance == 1
    assert changed != program
    assert inject_relations(changed, (relation,), sight) == changed
    for invalid, code in (
        (replace(relation, scope=((a.chain[-1][0], 'prologue'),)), 'TARGET_RELATION_SCOPE_UNSUPPORTED'),
        (replace(relation, target=RelationEndpoint(b.op.op_id, 'done')), 'TARGET_RELATION_EVENT_UNSUPPORTED'),
        (replace(relation, target=RelationEndpoint('absent', 'start')), 'TARGET_RELATION_ENDPOINT_MISSING'),
    ):
        with pytest.raises(Refusal) as error:
            inject_relations(program, (invalid,), sight)
        assert error.value.code == code


@needs_tilesight
@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_trace_annotation_does_not_change_schedule(name, tmp_path):
    from tilesight_for_tilelang.report import write_bundle
    profile = example_profile(name)
    original = profile.tilesight.sight.perfetto.perfetto_trace(profile.result)
    changed = annotate_trace(copy.deepcopy(original), profile.result, profile.emitted)
    def schedule(trace):
        return [{k: v for k, v in event.items() if k != 'args'} for event in trace['traceEvents']]
    assert schedule(original) == schedule(changed)
    assert any('adapter_source' in event.get('args', {}) for event in changed['traceEvents'])
    write_bundle(profile, tmp_path)
    payload = json.loads((tmp_path / 'report.json').read_text())
    assert payload['emission']['sources']
    assert 'Source attribution' in (tmp_path / 'report.html').read_text()
    assert 'source_nodes' in (tmp_path / 'tables/ops.csv').read_text()


@needs_tilesight
@pytest.mark.parametrize('name', ['gemm', 'gemm_pipelined', 'gqa', 'gelu', 'sum'])
def test_joint_reuses_structure_with_synthetic_feedback(name, tmp_path):
    """Plumbing test only: these generated values are not GPU measurements."""
    from tilesight_for_tilelang.joint import joint
    from tilesight_for_tilelang.report import write_bundle
    profile = example_profile(name)
    launch = profile.result.launches['main']
    original_program = copy.deepcopy(profile.emitted.program)
    values = dict(grid_x=launch.physical_ctas, grid_y=1, grid_z=1,
                  block_x=profile.capture.device.thread_count, block_y=1, block_z=1,
                  smem_dynamic=profile.capture.device.dynamic_shared_bytes, smem_static=0,
                  sm_count=launch.sm_count, sm_frequency_hz=1.6e9,
                  duration_s=profile.estimate.kernel_body_s,
                  dram_read_bytes=launch.traffic_total.ddr_read_bytes * 1.1,
                  dram_write_bytes=launch.traffic_total.ddr_write_bytes * 1.1,
                  l2_read_sectors=launch.traffic_total.l2_read_request_bytes * 1.1 / 32,
                  l2_write_sectors=launch.traffic_total.l2_write_request_bytes * 1.1 / 32,
                  cta_limit_blocks=1, cta_limit_registers=1, cta_limit_shared_mem=1,
                  cta_limit_warps=1, cta_limit_barriers=1, local_read_sectors=0, local_write_sectors=0)
    observation = {'request_digest': 'synthetic-interface-test-not-a-measurement',
                   'launch': {'Kernel Name': profile.capture.device.symbol},
                   'metrics': {key: {'status': 'supported', 'value': value} for key, value in values.items()},
                   'provenance': {'synthetic': True, 'driver_receipt': {
                       'device_name': 'synthetic interface test',
                       'kernel_source_sha256': hashlib.sha256(profile.capture.kernel_source.encode()).hexdigest()}}}
    result = joint(profile, observation)
    assert result.observation['association']['status'] == 'matched'
    assert result.emitted is profile.emitted
    assert profile.emitted.program == original_program
    assert result.payload()['emission'] == profile.payload()['emission']
    assert {'sm_clock_hz', 'traffic_scale'} <= result.observation['adopted'].keys()
    assert result.estimate.residency == 1
    write_bundle(result, tmp_path)
    assert 'synthetic-interface-test-not-a-measurement' in (tmp_path / 'report.json').read_text()
