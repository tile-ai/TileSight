"""Rectangular copy payload tests, independent of operator/kernel families."""
import json
from dataclasses import asdict

import pytest

from tilesight_for_tilelang.contracts.work.valid_region import CopyValidRegion
from tilesight_for_tilelang.model.work.valid_region import uniform_intersection


@pytest.mark.parametrize("args,expected", [
    ((0, 0, 256, 128), 128), ((0, 256, 32, 288), 32),
    ((100, 100, 32, 128), 28), ((-4, -4, 32, 128), 28),
    ((128, 200, 32, 128), 0), ((-100, -32, 32, 128), 0),
    ((-100, 0, 256, 128), 128), ((0, 128, 32, 128), None),
    ((-32, 128, 32, 128), None),  # endpoints alone both zero are NOT sufficient
    ((None, 0, 32, 128), None), ((0, 0, 0, 128), 0),
])
def test_uniform_intersection(args, expected):
    assert uniform_intersection(*args) == expected


def test_record_roundtrip_and_units():
    record = CopyValidRegion('a', 'o', 'b', 'r', ('e',), 128, 64, 64,
                             'exact', 'uniform intersection', 3)
    assert CopyValidRegion(**json.loads(json.dumps(asdict(record)))) == record
    assert record.used_bytes * record.multiplier == 192
    with pytest.raises(ValueError):
        CopyValidRegion('a', 'o', 'b', 'r', (), 128, 64, 128, 'exact', '')


def _source(offset=0, output_size=64, shared=False, count=1, input_size=64, grid=2):
    pytest.importorskip('tilelang')
    import tilelang.language as T
    from tilesight_for_tilelang.model.analysis import build_source_dag

    @T.prim_func
    def anonymous(A: T.Tensor((input_size,), 'float32'), Y: T.Tensor((output_size,), 'float32')):
        with T.Kernel(grid, threads=32) as bx:
            a = T.alloc_fragment((32,), 'float32')
            s = T.alloc_shared((32,), 'float32')
            for k in range(count):
                T.copy(A[bx * 32 + offset:bx * 32 + offset + 32], a)
                if shared:
                    T.copy(a, s)
                    T.copy(s, a)
                T.copy(a, Y[bx * 32:bx * 32 + 32])
    return build_source_dag(anonymous, kernel_id='copy_regions')


def _work(dag):
    from tilesight_for_tilelang.model.work.source import project_source_work
    return project_source_work(dag, lift_periodic_axes=False)


def test_real_tir_nonuniform_tail_retains_requested_with_approximate_proof():
    work = _work(_source(offset=16))
    records = [r for o in work.interpreted_operations for r in o.access.value.valid_regions]
    assert any(r.status == 'approximate' and r.used_bytes == r.requested_bytes for r in records)
    assert any(e.proof_kind == 'approximate' for o in work.interpreted_operations for e in o.access.evidence)


@pytest.mark.parametrize('all_zero', [False, True])
def test_zero_global_payload_keeps_copy_and_shared_service(all_zero):
    from tilesight_for_tilelang.model.backends.tilesight.memory_costs import bind_source_memory_costs
    dag = _source(offset=64, output_size=0 if all_zero else 64, shared=True)
    work = _work(dag)
    for policy in ('auto', 'no_reuse_streaming'):
        result = bind_source_memory_costs(dag, source_work=work, cache_policy=policy)
        assert any(d.disposition == 'zero_valid_region' for d in result.access_dispositions)
        assert any(p.shared_read_bytes or p.shared_write_bytes for p in result.phases)
        assert any(o.work and o.work.kind == 'transfer' for o in work.interpreted_operations)
        if all_zero:
            assert result.cache_status == 'no_global_service'
            assert not any(r.resource == 'ddr' for p in result.phases for r in p.resources)


def test_copy_record_multiplier_matches_actual_work():
    work = _work(_source(count=3))
    for op in work.interpreted_operations:
        for proof in op.access.value.valid_regions:
            assert proof.multiplier == 3
            scope = next(record for record in op.access.value.access_footprints if record[1] == 'global')
            assert scope[3] == proof.used_bytes * proof.multiplier


def test_symbolic_slice_with_peer_witness_is_not_exact_valid_payload():
    from tests.test_typed_copy_conversion import copy_work
    from tilesight_for_tilelang.model.lowering.work import TileLangSemanticInterpreter
    _, facts, op = copy_work(src_shape=(32,), dst_shape=(32,))
    facts.buffers['a'].scope = 'global'
    facts.accesses['read'].region_shape = ('h1-h0',)
    projected = TileLangSemanticInterpreter()._transfer(op, facts, {})
    proof = projected.access.value.valid_regions[0]
    assert proof.status == 'approximate'
    assert proof.valid_bytes is None and proof.requested_bytes == proof.used_bytes == 128
    assert projected.access.evidence[0].proof_kind == 'approximate'


@pytest.mark.parametrize('predicate,expected_status,expected_bytes', [
    (False, 'exact', 0), (None, 'approximate', 128),
])
def test_explicit_predicate_is_not_silently_ignored(monkeypatch, predicate, expected_status, expected_bytes):
    from types import SimpleNamespace as NS
    from tests.test_typed_copy_conversion import copy_work
    from tilesight_for_tilelang.model.work import valid_region
    _, facts, op = copy_work(src_shape=(32,), dst_shape=(32,))
    facts.buffers['a'].scope = 'global'
    facts.semantic = object()
    facts.accesses['read'].predicate_expr_id = 'predicate'
    monkeypatch.setattr(valid_region, 'replay_workload_resolver', lambda *args: NS(
        evaluate=lambda *args: NS(exact=predicate)))
    proof, = valid_region.project_copy_valid_regions(op, facts, {}, {'read': 128, 'write': 64})
    assert (proof.status, proof.used_bytes) == (expected_status, expected_bytes)


@pytest.mark.parametrize('kind', ['arithmetic', 'atomic', 'memory', 'opaque'])
def test_noncopy_operations_are_not_reclassified(kind):
    from types import SimpleNamespace as NS
    from tilesight_for_tilelang.model.work.valid_region import project_copy_valid_regions
    assert project_copy_valid_regions(NS(kind=kind), None, {}, {}) == ()


@pytest.mark.parametrize('input_size,output_size', [(16, 64), (64, 16)])
def test_uniform_partial_copy_updates_both_memory_routes_not_local_tile(input_size, output_size):
    from tilesight_for_tilelang.model.backends.tilesight.memory_costs import bind_source_memory_costs, _phase_access_work
    dag = _source(input_size=input_size, output_size=output_size, grid=1)
    work = _work(dag)
    projected = [r for o in work.interpreted_operations for r in o.access.value.valid_regions]
    assert all(r.status == 'exact' for r in projected)
    assert sorted(r.used_bytes for r in projected) == [64, 128]
    assert all(r.requested_bytes == 128 for r in projected)
    assert all(a.region_shape == (32,) for a in dag.bundle.semantic.accesses)
    assert sorted(r.bytes_per_phase_occurrence for r in _phase_access_work(dag, work)
                  if r.access_id in {p.access_id for p in projected}) == [64, 128]
    for policy in ('auto', 'no_reuse_streaming'):
        result = bind_source_memory_costs(dag, source_work=work, cache_policy=policy)
        assert sum(r.bytes_per_phase_occurrence for p in result.phases for r in p.resources if r.resource == 'ddr') == 192
