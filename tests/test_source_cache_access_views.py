"""Real high-level TIR -> official cache keys; no GPU compilation or timing."""
from math import prod

import pytest

tilelang = pytest.importorskip('tilelang')
import tilelang.language as T

from tilesight_for_tilelang.model.analysis import build_source_dag
from tilesight_for_tilelang.model.backends.tilesight.capabilities import (
    load_official_tilesight,
)
from tilesight_for_tilelang.model.backends.tilesight.memory_costs import (
    _architecture,
    _model_config,
    _phase_access_work,
)
from tilesight_for_tilelang.model.lowering.cache import (
    CacheProjectionPolicy,
    CacheProjectionRequest,
)
from tilesight_for_tilelang.model.lowering.cache_projection import project_cache_problem
from tilesight_for_tilelang.source_work import project_source_work


def primfunc(batch, broadcast_a=False, transpose_b=False, broadcast_b=False):
    # Non-square operands ensure transpose is tested by geometry, not names.
    a_batch = 1 if broadcast_a else batch
    b_batch = 1 if broadcast_b else batch
    b_rows, b_cols = (96, 128) if transpose_b else (128, 96)
    bs_rows, bs_cols = (32, 64) if transpose_b else (64, 32)

    @T.prim_func
    def arbitrary_name(A: T.Tensor((a_batch, 128, 128), 'float16'),
                       B: T.Tensor((b_batch, b_rows, b_cols), 'float16'),
                       C: T.Tensor((batch, 128, 96), 'float16')):
        with T.Kernel(3, 2, batch, threads=128) as (bx, by, bz):
            As = T.alloc_shared((64, 64), 'float16')
            Bs = T.alloc_shared((bs_rows, bs_cols), 'float16')
            Cs = T.alloc_shared((64, 32), 'float16')
            acc = T.alloc_fragment((64, 32), 'float32')
            T.use_swizzle(10)
            T.clear(acc)
            for ki in T.Pipelined(2, num_stages=2):
                T.copy(A[0 if broadcast_a else bz, by * 64:by * 64 + 64, ki * 64:ki * 64 + 64], As)
                if transpose_b:
                    T.copy(B[0 if broadcast_b else bz, bx * 32:bx * 32 + 32, ki * 64:ki * 64 + 64], Bs)
                else:
                    T.copy(B[0 if broadcast_b else bz, ki * 64:ki * 64 + 64, bx * 32:bx * 32 + 32], Bs)
                T.gemm(As, Bs, acc, transpose_B=transpose_b)
            T.copy(acc, Cs)
            for i, j in T.Parallel(64, 32):
                C[bz, by * 64 + i, bx * 32 + j] = Cs[i, j]
    return arbitrary_name


def project(prim):
    loaded = load_official_tilesight()
    arch = loaded.modules['tilesight.arch.h200_sxm'].H200_SXM().set_to_microbench()
    dag = build_source_dag(prim, kernel_id='not_a_family')
    work = project_source_work(dag)
    request = CacheProjectionRequest(
        'test-source-cache-view/v1', dag.bundle, dag.graph.root_execution_region_id,
        _architecture(loaded, arch), _model_config(),
        CacheProjectionPolicy(sample_budget=None, seed=0, reduction_mode='auto',
                              unknown_traversal='row_major_if_proved', transaction_policy='payload_only'),
        multiplicity=work.multiplicity, phase_access_work=_phase_access_work(dag, work),
    )
    return dag, project_cache_problem(request)


@pytest.mark.parametrize('batch', [1, 3])
@pytest.mark.parametrize('broadcast', [False, True])
@pytest.mark.parametrize('transpose', [False, True])
def test_real_batch_cache_keys_keep_outer_identity(batch, broadcast, transpose):
    dag, result = project(primfunc(batch, broadcast, transpose))
    assert result.problem is not None, result.report
    problem = result.problem
    buffers = {b.id: b.name for b in dag.bundle.semantic.buffers}
    official_by_name = {a.name: a for a in problem.accesses}
    by_buffer = {buffers[b.buffer_id]: official_by_name[b.cache_access_name]
                 for b in result.bindings}
    payloads = {buffers[b.buffer_id]: b.payload_bytes_per_request for b in result.bindings}
    assert payloads == {'A': 64 * 64 * 2, 'B': 64 * 32 * 2, 'C': 64 * 32 * 2}
    if batch == 1:
        assert any('copy-view proof' in a for a in result.report.assumptions)
    else:
        # Assert on the actual official cache keys, not just adapter metadata.
        z = problem.grid.axes.index('z')
        first = [0] * len(problem.grid.shape)
        second = first.copy()
        second[z] = 1
        for name, access in by_buffer.items():
            same = access.region.index_map.key(tuple(first)) == access.region.index_map.key(tuple(second))
            assert same == (name == 'A' and broadcast), name
        assert any('non-panel traversal' in a for a in result.report.assumptions)


def test_output_only_outer_coordinate_is_not_lost_when_both_inputs_broadcast():
    dag, result = project(primfunc(3, broadcast_a=True, broadcast_b=True))
    assert result.problem is not None, result.report
    problem = result.problem
    assert 3 * 2 * 3 == prod(problem.grid.shape)
    z = problem.grid.axes.index('z')
    first = (0,) * len(problem.grid.shape)
    second = tuple(1 if i == z else 0 for i in range(len(first)))
    buffers = {b.id: b.name for b in dag.bundle.semantic.buffers}
    official = {a.name: a for a in problem.accesses}
    for binding in result.bindings:
        key = official[binding.cache_access_name].region.index_map.key
        assert (key(first) != key(second)) == (buffers[binding.buffer_id] == 'C')
