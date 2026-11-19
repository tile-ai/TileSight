"""Im2col geometry, issuer counting and caller-managed completion agree."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api
from test_frontend_s5 import bind, profile
from test_frontend_transfer_work import threaded
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.work.integrate import number

pytestmark = needs_tilelang


def fixture(managed=True):
    tvm, t = api()
    src = t.decl_buffer((1, 128, 128, 64), 'float16', name='src')
    dst = t.decl_buffer((3, 64, 32), 'float16', name='dst', scope='shared')
    bar = t.decl_buffer((3,), 'uint64', name='bar', scope='shared.barrier')
    region = lambda b, idx, mask, ext: intrin(t, 'handle', 'tl.tileop.region', b[idx], mask, *ext)
    call = t.Call('handle', tvm.ir.Op.get('tl.tileop.im2col'), [
        region(src, (0, 0, 0, 0), 1, (1, 128, 128, 64)),
        region(dst, (1, 0, 0), 2, (1, 64, 32)),
        *[t.IntImm('int32', n) for n in (0, 0, 3, 1, 1, 1, 0)]],
        annotations={'barrier': bar[1], 'emit_arrive': t.IntImm('int32', 1)} if managed else {})
    tx = t.Var('tx', 'int32')
    return threaded(tvm, t, tx, t.Evaluate(call)), src


@pytest.mark.parametrize('managed', [False, True])
def test_destination_tile_counts_once_not_full_source_or_thread_count(managed):
    body, src = fixture(managed)
    m = bind(body, (src,))
    op = next(o for o in m.operations.values() if o.semantics['opcode'] == 'tl.tileop.im2col')
    assert op.semantics['effects'] == [(0, 'read'), (1, 'write')]
    assert op.semantics['completion'] == ('asynchronous' if managed else 'synchronous')
    assert not m.findings
    for metric in ('read_bytes', 'write_bytes'):
        p = profile(m, op, metric)
        assert p['quantity']['basis'] == 'tile_invocation'
        tvm, _ = api()
        assert number(tvm.arith.Analyzer().simplify(p['quantity']['value_expr'])) == 4096
        assert number(p['total'].value) == 4096
        assert p['quantity']['rule_ref'] == 'im2col/full_destination_tile_bytes/v1'


def test_completion_uses_same_tile_geometry_and_retains_barrier_slot():
    from test_frontend_s6 import analyze
    body, src = fixture()
    plan = analyze(body, (src,))
    contracts = [p['contract'] for r in plan.regions.values()
                 for p in r.boundary.get('tma_protocol_inputs', ())]
    assert len(contracts) == 1
    c = contracts[0]
    assert c['mechanism'] == 'mbarrier' and not c['missing_fields']
    assert tuple(map(int, c['transaction']['extents'])) == (64, 32)
    assert int(c['resource']['offsets'][0]) == 1
    assert int(c['annotations']['emit_arrive']['value'].value) == 1
    codes = [q['code'] for r in plan.regions.values() for q in r.requirements]
    assert 'tma_completion_generation_unresolved' in codes
    assert 'completion_not_lowered' not in codes


def test_internal_completion_does_not_create_external_protocol_obligation():
    from test_frontend_s6 import analyze
    body, src = fixture(False)
    plan = analyze(body, (src,))
    assert not [q for r in plan.regions.values() for q in r.requirements]
    assert not [p for r in plan.regions.values() for p in r.boundary.get('tma_protocol_inputs', ())]


def test_unregistered_signature_is_not_silently_accepted():
    from tilesight_for_tilelang.frontend.semantics import describe
    _, t = api()
    call = intrin(t, 'handle', 'tl.tileop.im2col', 0)
    semantic, _ = describe(call)
    assert semantic['kind'] == 'unknown'
