from dataclasses import replace
from types import SimpleNamespace as S

import pytest
from conftest import needs_tilesight
from tilesight_for_tilelang.frontend.work.shared_service import (
    warp_service_bytes, uniform_ratio, discard_changed_model, POLICY)


def test_bank_words_and_read_broadcast_are_distinct_from_payload():
    assert warp_service_bytes([4*i for i in range(32)], 4) == 128
    assert warp_service_bytes([0]*32, 4) == 128
    assert warp_service_bytes([2*i for i in range(32)], 2) == 128
    assert warp_service_bytes([256*2*i for i in range(32)], 2) == 4096
    assert warp_service_bytes([128*i for i in range(32)], 4) == 4096


def test_uniform_conflict_ratio_and_partial_warp_refusal():
    points = [(256+i, 0, i*512) for i in range(32)]
    assert uniform_ratio(points, 2) == 64
    assert uniform_ratio(points[:-1], 2) is None
    assert uniform_ratio(points + [points[0]], 2) is None
    assert uniform_ratio([(i, 0, i*4) for i in range(32)], 4) is None


def test_potential_vectorization_cannot_borrow_scalar_issue_count():
    points = [(i, slot, i*512+slot*2) for slot in range(2) for i in range(32)]
    assert uniform_ratio(points, 2) is None
    scattered = [(i, slot, i*512+slot*8) for slot in range(2) for i in range(32)]
    assert uniform_ratio(scattered, 2) == 64


def test_s6_changed_model_drops_layout_proof_without_mutating_s5():
    p = dict(quantity=dict(shared_read_service_ratio=64, work_cost_assumptions=(POLICY,)))
    updated = discard_changed_model(p)
    assert 'shared_read_service_ratio' not in updated['quantity']
    assert p['quantity']['shared_read_service_ratio'] == 64


def layout_fixture():
    tvm = pytest.importorskip('tilelang').tvm
    t = tvm.tirx
    from tilesight_for_tilelang.capture_access_layouts import SharedReadLayout
    from tilesight_for_tilelang.frontend.contracts import Fact
    i, j, fused = (t.Var(name, 'int32') for name in ('i', 'j', 'fused'))
    buffer = t.decl_buffer((32, 16), 'float16', scope='shared')
    fact = SharedReadLayout(buffer, (fused % 32, fused // 32 * 4),
        ((fused, t.IntImm('int32', 0), t.IntImm('int32', 128)),),
        fused % 32, fused // 32, (fused % 32, fused // 32 * 4), (32, 16))
    op = S(semantics=dict(opcode='buffer_load'), source_id='read',
           participants=Fact.known(dict(exact_points=tuple((n, 0, 0) for n in range(32)))))
    m = S(expressions={'e': S(raw=buffer[i, j*4])}, source_operations={'read': {'expr_ref': 'e'}},
          shared_read_layouts=(fact,), symbol_objects={'i': i, 'j': j}, device=S(threads=(32, 1, 1)))
    p = dict(quantity=dict(metric='read_bytes'), unresolved_fields=[],
        domains=[dict(kind='logical_element', axis_id=name, lower=t.IntImm('int32', 0),
                      extent=t.IntImm('int32', n)) for name, n in (('i', 32), ('j', 4))],
        activation_expr=t.IntImm('int64', 1))
    return m, op, p


def test_layout_binding_survives_native_graph_transport(tmp_path):
    from tilesight_for_tilelang.frontend.work.shared_service import read_ratio
    from tilesight_for_tilelang.frontend.s4_deadline import dump, load
    m, op, p = layout_fixture()
    assert read_ratio(m, op, p) == 16
    # All native expressions, source buffers and compiler facts share one graph.
    dump((m, op, p), tmp_path/'graph.bin')
    restored = load(tmp_path/'graph.bin')
    assert read_ratio(*restored) == 16


def test_same_name_is_not_layout_identity_and_ambiguous_reads_decline():
    from tilesight_for_tilelang.frontend.work.shared_service import read_ratio
    m, op, p = layout_fixture()
    t = pytest.importorskip('tilelang').tvm.tirx
    f = m.shared_read_layouts[0]
    m.shared_read_layouts = (replace(f, buffer=t.decl_buffer((32, 16), 'float16', scope='shared', name=f.buffer.name)),)
    assert read_ratio(m, op, p) is None
    m.shared_read_layouts = (f, f)
    assert read_ratio(m, op, p) is None


def test_partial_thread_mask_and_temporal_domains_decline_layout_pricing():
    from tilesight_for_tilelang.frontend.work.shared_service import read_ratio
    m, op, p = layout_fixture()
    t = pytest.importorskip('tilelang').tvm.tirx
    p['activation_expr'] = t.if_then_else(m.symbol_objects['i'] < 16, 1, 0)
    assert read_ratio(m, op, p) is None
    p['domains'][0]['kind'] = 'temporal_loop'
    assert read_ratio(m, op, p) is None


@needs_tilesight
def test_public_traffic_binding_preserves_payload_register_and_observation():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.shared_service import context_with_shared_service
    sight = load().sight
    from tilesight.modeling.program.options import Context, TrafficAssumption
    from tilesight.modeling.program.traffic import Traffic
    op = sight.Load('read', 'smem', 'register', 'ldst', bytes=64,
                    metadata=(('shared_read_service_bytes', 4096.),))
    program = sight.Program(name='test', launches=(sight.Launch('launch', sight.Sequence((op,)),
                                                work_axes=(sight.WorkAxis('x', 1),), threads=32),))
    original = Context(traffic_assumptions=(('global-read', TrafficAssumption(
        Traffic(payload_read_bytes=4096, ddr_read_bytes=1024), 'ncu')),))
    result = context_with_shared_service(program, original)
    traffic = dict(result.traffic_assumptions)['launch/read'].traffic
    assert traffic.smem_read_bytes == 4096
    assert traffic.register_write_bytes == 64
    assert op.bytes == 64 and op.timing is None
    assert dict(result.traffic_assumptions)['global-read'] == dict(original.traffic_assumptions)['global-read']
    assert len(original.traffic_assumptions) == 1
    assert context_with_shared_service(program, result) == result


def check_real_cost_consumption(ts, schedule_backend):
    """Run in each backend's isolated test process with real public costs."""
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.scheduling.tilesight_adapter import analyze
    from tilesight_for_tilelang.semantics.program_binding.shared_service import context_with_shared_service
    s = ts.sight
    arch = backend.arch(ts)
    settings = backend.options(ts)

    def run(op, priced=False):
        program = s.Program(name='cost', launches=(s.Launch('launch', s.Sequence((op,)),
            work_axes=(s.WorkAxis('x', 1),), threads=32, residency=1),))
        context = context_with_shared_service(program) if priced else None
        if schedule_backend == 'tilesight':
            return s.analyze(program, arch, options=settings, context=context)
        return analyze(program, ts, arch, options=settings, context=context,
                       schedule_backend=schedule_backend)[0]

    shared = s.Load('read', 'smem', 'register', 'ldst', bytes=64,
                    metadata=(('shared_read_service_bytes', 4096.),))
    baseline, priced = run(shared), run(shared, True)
    assert priced.launches['launch'].kernel_body_s > baseline.launches['launch'].kernel_body_s
    assert priced.program.traffic_total.smem_read_bytes == 4096
    assert priced.program.traffic_total.register_write_bytes == 64
    # Completion latency is consumed independently of service and payload.
    delayed = run(replace(shared, latency_extra_s=235e-9), True)
    assert delayed.launches['launch'].kernel_body_s - priced.launches['launch'].kernel_body_s == pytest.approx(235e-9)
    assert delayed.program.traffic_total == priced.program.traffic_total


@needs_tilesight
def test_inherited_operation_traffic_is_scoped_before_service_override():
    from tilesight_for_tilelang.backend import load
    from tilesight_for_tilelang.semantics.program_binding.shared_service import context_with_shared_service
    from tilesight.modeling.program.options import Context, TrafficAssumption
    from tilesight.modeling.program.traffic import Traffic
    s = load().sight
    plain = s.Load('read', 'smem', 'register', 'ldst', bytes=64)
    priced = replace(plain, metadata=(('shared_read_service_bytes', 4096.),))
    program = s.Program(name='alias', launches=tuple(s.Launch(name, s.Sequence((op,)),
        work_axes=(s.WorkAxis('x', 1),), threads=32)
        for name, op in [('priced', priced), ('plain', plain)]))
    inherited = TrafficAssumption(Traffic(smem_read_bytes=128, register_write_bytes=96), 'external')
    context = Context(traffic_assumptions=(('read', inherited),))
    result = context_with_shared_service(program, context)
    values = dict(result.traffic_assumptions)
    assert 'read' not in values
    assert values['plain/read'] == inherited
    assert values['priced/read'].traffic.smem_read_bytes == 4096
    assert values['priced/read'].traffic.register_write_bytes == 96
    assert context.traffic_assumptions == (('read', inherited),)
    assert context_with_shared_service(program, result) == result


@needs_tilesight
def test_native_backend_consumes_shared_service_and_completion():
    from tilesight_for_tilelang.backend import load
    check_real_cost_consumption(load(), 'tilesight')
