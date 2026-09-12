"""Real high-level IR -> proof -> official cache model. No GPU compilation."""
from dataclasses import replace
import json
import pytest

pytest.importorskip('tilelang')
import tilelang.language as T

from tilesight_for_tilelang.model.analysis import build_source_dag
from tilesight_for_tilelang.model.backends.tilesight.memory_costs import (
    bind_source_memory_costs, _architecture, _model_config, _phase_access_work,
)
from tilesight_for_tilelang.model.backends.tilesight.capabilities import load_official_tilesight
from tilesight_for_tilelang.model.lowering.cache import CacheProjectionRequest, CacheProjectionPolicy
from tilesight_for_tilelang.model.lowering.cache_projection import project_cache_problem, evaluate_cache_projection
from tilesight_for_tilelang.model.lowering.cache_read_region import ReadRegionProver
from tilesight_for_tilelang.source_work import project_source_work


def source(span=128, constant=False, offset=0):
    @T.prim_func
    def arbitrary(X: T.Tensor((256,), 'float32'), W: T.Tensor((256,), 'float32'), Y: T.Tensor((256,), 'float32')):
        with T.Kernel(8, threads=32) as bx:
            for i in T.Parallel(32):
                idx = bx * 32 + i
                w = W[offset if constant else (idx // span) % 2 + offset]
                Y[idx] = X[idx] * w
    return build_source_dag(arbitrary, kernel_id='arbitrary_no_family')


def facts(dag):
    semantic = dag.bundle.semantic
    buf = next(b for b in semantic.buffers if b.name == 'W')
    access = next(a for a in semantic.accesses if a.buffer_id == buf.id)
    operation = next(o for o in semantic.operations if access.id in o.access_ids)
    axes = tuple(a for a in semantic.axes if a.kind == 'block_binding' and a.extent > 1)
    return semantic, access, operation, axes


def prove(dag, **kwargs):
    semantic, access, operation, axes = facts(dag)
    return ReadRegionProver(semantic).prove(access, operation, axes, (8,), 128, 4, **kwargs)


@pytest.mark.parametrize('constant', [False, True])
def test_interval_proves_full_local_domain(constant):
    table, proof, reason = prove(source(constant=constant))
    assert reason is None
    assert proof.logical_access_bytes == 128 and proof.unique_region_bytes == 4
    assert table.key((0,)) == table.key((3,)) == (0,)
    assert table.key((4,)) == ((0,) if constant else (1,))


def test_crossing_channel_and_repetition_do_not_shrink():
    assert prove(source(span=16))[0] is None
    assert prove(source(), repeated=True)[0] is None
    assert prove(source(constant=True, offset=256))[0] is None


@pytest.mark.parametrize('kind', ['write', 'read_write', 'atomic', 'unknown'])
def test_nonreadonly_access_blocks_proof(kind):
    dag = source()
    semantic, access, operation, axes = facts(dag)
    other = replace(access, id='extra.access', access_kind=kind)
    semantic = replace(semantic, accesses=(*semantic.accesses, other))
    assert ReadRegionProver(semantic).prove(access, operation, axes, (8,), 128, 4)[0] is None


def test_budget_and_possible_intermediate_overflow(monkeypatch):
    import tilesight_for_tilelang.model.lowering.cache_read_region as module
    monkeypatch.setattr(module, 'MAX_READ_PROOF_GRID', 7)
    assert prove(source())[0] is None
    monkeypatch.setattr(module, 'MAX_READ_PROOF_GRID', 262144)
    @T.prim_func
    def nonlinear(W: T.Tensor((128,), 'float32'), Y: T.Tensor((1024,), 'float32')):
        with T.Kernel(32, threads=32) as bx:
            for i in T.Parallel(32):
                w = W[(bx * bx) // 16]
                Y[bx * 32 + i] = w
    dag = build_source_dag(nonlinear, kernel_id='nonlinear_address')
    semantic, access, operation, axes = facts(dag)
    # The intermediate square reaches 961, while the final index is only 60.
    deps = ReadRegionProver(semantic).resolver.values.value_dependencies(access.index_root_ids[0])
    assert any(e.opcode == 'mul' and e.id in deps for e in semantic.expressions)
    exprs = tuple(replace(e, dtype='int8') if e.opcode in {'mul', 'add'} else e
                  for e in semantic.expressions)
    semantic = replace(semantic, expressions=exprs)
    assert ReadRegionProver(semantic).prove(access, operation, axes, (32,), 128, 4)[0] is None


def test_axis_identity_not_display_name_and_nonparallel_domain():
    semantic, access, operation, axes = facts(source())
    changed = replace(semantic, axes=tuple(replace(a, name='all_names_equal') for a in semantic.axes))
    renamed_axes = tuple(a for a in changed.axes if a.id in {x.id for x in axes})
    result = ReadRegionProver(changed).prove(access, operation, renamed_axes, (8,), 128, 4)
    assert result[0].key((4,)) == (1,)
    for kind in ['serial', 'unrolled']:
        changed = replace(semantic, axes=tuple(replace(a, kind=kind) if a.kind == 'parallel' else a for a in semantic.axes))
        assert ReadRegionProver(changed).prove(access, operation, axes, (8,), 128, 4)[0] is None


def test_unknown_effect_without_access_and_missing_axis_start():
    semantic, access, operation, axes = facts(source(constant=True))
    unknown = replace(operation, id='opaque_op', side_effect_status='unknown', access_ids=())
    changed = replace(semantic, operations=(*semantic.operations, unknown))
    assert ReadRegionProver(changed).prove(access, operation, axes, (8,), 128, 4)[0] is None
    for missing in [None, 'symbolic']:
        details = dict(axes[0].source.details)
        if missing is None:
            details.pop('axis_min')
        else:
            details['axis_min'] = missing
        changed_axis = replace(axes[0], source=replace(axes[0].source, details=details))
        changed = replace(semantic, axes=tuple(changed_axis if a.id == changed_axis.id else a for a in semantic.axes))
        result = ReadRegionProver(changed).prove(access, operation, (changed_axis,), (8,), 128, 4)
        assert result[0] is None and 'start unavailable' in result[2]


@pytest.mark.parametrize('shift', [0, 1])
def test_only_full_equal_tables_share_official_value(shift):
    @T.prim_func
    def two_reads(W: T.Tensor((256,), 'float32'), Y: T.Tensor((256,), 'float32')):
        with T.Kernel(8, threads=32) as bx:
            for i in T.Parallel(32):
                first = W[bx // 4]
                second = W[(bx + shift) // 4]
                Y[bx * 32 + i] = first + second
    dag = build_source_dag(two_reads, kernel_id='two_read_views')
    loaded = load_official_tilesight()
    arch = loaded.modules['tilesight.arch.h200_sxm'].H200_SXM().set_to_microbench()
    work = project_source_work(dag)
    projection = project_cache_problem(CacheProjectionRequest(
        'test', dag.bundle, dag.graph.root_execution_region_id,
        _architecture(loaded, arch), _model_config(),
        CacheProjectionPolicy(sample_budget=None, transaction_policy='payload_only'),
        multiplicity=work.multiplicity, phase_access_work=_phase_access_work(dag, work),
    ))
    assert projection.problem is not None, projection.report
    names = {b.cache_access_name for b in projection.bindings if b.read_region_proof}
    regions = [a.region for a in projection.problem.accesses if a.name in names]
    assert len(regions) == 2
    assert regions[0].index_map.key((0,)) == regions[1].index_map.key((0,))
    assert (regions[0].value == regions[1].value) == (shift == 0)
    evaluate_cache_projection(projection, tilesight_revision=loaded.revision)


def test_nonzero_local_start_uses_declared_interval():
    @T.prim_func
    def shifted(W: T.Tensor((2,), 'float32'), Y: T.Tensor((256,), 'float32')):
        with T.Kernel(8, threads=32) as bx:
            for i in T.parallel(32, 64):
                w = W[(bx * 32 + i - 32) // 128]
                Y[bx * 32 + i - 32] = w
    dag = build_source_dag(shifted, kernel_id='nonzero_local_axis')
    assert prove(dag)[0].key((4,)) == (1,)


def test_lossy_cast_and_tensor_address_do_not_prove():
    @T.prim_func
    def casted(W: T.Tensor((512,), 'float32'), Y: T.Tensor((8192,), 'float32')):
        with T.Kernel(256, threads=32) as bx:
            for i in T.Parallel(32):
                w = W[T.Cast('int32', T.Cast('int8', bx)) + 128]
                Y[bx * 32 + i] = w
    dag = build_source_dag(casted, kernel_id='narrow_cast')
    semantic, access, operation, axes = facts(dag)
    assert ReadRegionProver(semantic).prove(access, operation, axes, (256,), 128, 4)[0] is None
    @T.prim_func
    def gather(W: T.Tensor((256,), 'float32'), Indices: T.Tensor((8,), 'int32'), Y: T.Tensor((256,), 'float32')):
        with T.Kernel(8, threads=32) as bx:
            for i in T.Parallel(32):
                w = W[Indices[bx]]
                Y[bx * 32 + i] = w
    assert prove(build_source_dag(gather, kernel_id='data_address'))[0] is None


def test_official_cache_consumes_exact_keys_and_preserves_work():
    dag = source()
    loaded = load_official_tilesight()
    arch = loaded.modules['tilesight.arch.h200_sxm'].H200_SXM().set_to_microbench()
    work = project_source_work(dag)
    request = CacheProjectionRequest(
        'test', dag.bundle, dag.graph.root_execution_region_id,
        _architecture(loaded, arch), _model_config(),
        CacheProjectionPolicy(sample_budget=None, transaction_policy='payload_only'),
        multiplicity=work.multiplicity, phase_access_work=_phase_access_work(dag, work),
    )
    projection = project_cache_problem(request)
    assert projection.problem is not None, projection.report
    proofs = [b for b in projection.bindings if b.read_region_proof]
    assert len(proofs) == 1
    assert proofs[0].payload_bytes_per_request == 4
    assert proofs[0].read_region_proof.logical_access_bytes == 128
    geometry = next(a.region for a in projection.problem.accesses if a.name == proofs[0].cache_access_name)
    assert geometry.tile_shape == (1,)
    assert geometry.index_map.key((0,)) == geometry.index_map.key((3,)) != geometry.index_map.key((4,))
    evaluated = evaluate_cache_projection(projection, tilesight_revision=loaded.revision)
    weight = next(a for a in evaluated.per_access if a.cache_access_name == proofs[0].cache_access_name)
    assert weight.ddr_read_bytes < 8 * 4
    memory = bind_source_memory_costs(dag, source_work=work)
    assert project_source_work(dag) == work
    data = json.loads(json.dumps(memory.payload()))
    records = [a for p in data['phases'] for a in p['cache_accesses'] if a['read_region_proof']]
    assert len(records) == 1 and records[0]['read_region_proof']['unique_region_bytes'] == 4
    assert len(memory.access_dispositions) == len({x.semantic_access_id for x in memory.access_dispositions})
