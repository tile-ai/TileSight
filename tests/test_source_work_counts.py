from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from tests.test_cache_projection_contracts import (
    _real_gemm_bundle, _periodic_pointwise_cache_bundle, _import_official_cache,
    _architecture, _model_config,
)
from tilesight_for_tilelang.source_dag import SourceDAG, assess_source_dag, assess_periodic_readiness
from tilesight_for_tilelang.source_work import project_source_work
from tilesight_for_tilelang.lowering.cache import CachePhaseAccessWork, CacheProjectionRequest
from tilesight_for_tilelang.lowering.cache_projection import project_cache_problem
from tilesight_for_tilelang.lowering.contracts import MultiplicityLedger, MultiplicityLedgerEntry


def source(bundle):
    return SourceDAG(bundle, assess_source_dag(bundle), assess_periodic_readiness(bundle), None, None)


def test_collective_work_and_access_repeat_together_without_changing_intrinsic_shape():
    dag = source(_real_gemm_bundle())
    lifted = project_source_work(dag)
    folded = project_source_work(dag, lift_periodic_axes=False)
    by_id = {item.operation_id: item for item in lifted.interpreted_operations}
    tested = 0
    for item in folded.interpreted_operations:
        if item.work is None or item.work.kind not in {'contraction', 'transfer'}:
            continue
        old = by_id[item.operation_id]
        assert item.work.flops == old.work.flops * 16
        assert item.work.bytes == old.work.bytes * 16
        assert item.access.value.read_bytes == old.access.value.read_bytes * 16
        assert item.access.value.write_bytes == old.access.value.write_bytes * 16
        assert dict(item.work.attrs).get('tl.work.shape') == dict(old.work.attrs).get('tl.work.shape')
        if item.work.kind == 'contraction':
            assert dict(item.work.attrs)['tl.work.official_repetitions'] == 16
        tested += 1
    assert tested == 3


@pytest.mark.parametrize('count', [1, 3, 9, 64, 512])
def test_cache_uses_supplied_phase_bytes_not_its_own_domain_multiplication(count):
    _import_official_cache()
    bundle = _periodic_pointwise_cache_bundle()
    access = bundle.semantic.accesses[0]
    operation = bundle.semantic.operations[0]
    phase = bundle.resolved_schedule.phases[0]
    ledger = MultiplicityLedger((MultiplicityLedgerEntry(
        'source.test.count', 'axis:k', {'kind': 'whole_axis'}, 64, 'finite_region', (), ('axis:k',),
    ),))
    request = CacheProjectionRequest(
        'source-cache-count-test/v1', bundle, bundle.resolved_schedule.root_execution_region_id,
        _architecture(), _model_config(), multiplicity=ledger,
        phase_access_work=(CachePhaseAccessWork(access.id, operation.id, phase.id, count * 4),),
    )
    result = project_cache_problem(request)
    assert result.problem is not None, result.report
    assert result.bindings[0].payload_bytes_per_request == count * 4
    assert result.problem.inner_iterations == 1
    assert result.bindings[0].inner_expansion_factor_for_kernel_report == 1
    assert any('finite-loop address' in item for item in result.report.assumptions)
    assert request.request_digest != replace(request, phase_access_work=None).request_digest
    # A folded Work loop owns all 64 accesses in the payload; its original
    # graph annotation must not expand that payload another 64 times.
    folded = replace(request, multiplicity=MultiplicityLedger((replace(
        ledger.entries[0], applied_multiplier_owner='work',
    ),)), phase_access_work=(CachePhaseAccessWork(access.id, operation.id, phase.id, 256),))
    folded_result = project_cache_problem(folded)
    assert folded_result.problem.inner_iterations == 1
    assert folded_result.bindings[0].payload_bytes_per_request == 256


def test_cache_missing_source_count_does_not_reconstruct_it_from_domain():
    _import_official_cache()
    bundle = _periodic_pointwise_cache_bundle()
    ledger = MultiplicityLedger((MultiplicityLedgerEntry(
        'source.test.count', 'axis:k', {'kind': 'whole_axis'}, 64, 'finite_region', (), ('axis:k',),
    ),))
    request = CacheProjectionRequest(
        'source-cache-count-test/v1', bundle, bundle.resolved_schedule.root_execution_region_id,
        _architecture(), _model_config(), multiplicity=ledger, phase_access_work=(),
    )
    result = project_cache_problem(request)
    assert result.problem is None
    assert any('resolved phase Work' in item.message for item in result.report.diagnostics)


def test_scalar_thread_count_is_not_applied_to_parallel_tile():
    from tilesight_for_tilelang.lowering.work import TileLangSemanticInterpreter
    from tilesight_for_tilelang.lowering.contracts import (
        WorkDomainOwnership, WorkFacet, WorkEvidence, LogicalWorkSpec, AccessProjectionSet, InterpretedWork,
    )
    evidence = (WorkEvidence('ev', ('op',), ('op',), '8 scalar loads', 'bytes', 'exact'),)
    base = InterpretedWork('op', WorkFacet('compute', 'complete', LogicalWorkSpec(
        'tl.work/v1', 'pointwise', 8, 0,
        {'tl.work.logical_elements': 8, 'tl.work.operation_histogram': (('arithmetic', 8),)}, ('op',),
    ), evidence), WorkFacet('access', 'complete', AccessProjectionSet(
        ('local', 'shared'), 16, 16, (('read', 'shared', 'float16', 16), ('write', 'local', 'float16', 16)),
    ), evidence))
    axes = {
        'tx': NS(id='tx', binding_tag='threadIdx.x', kind='thread_binding', extent=32),
        'ty': NS(id='ty', binding_tag='threadIdx.y', kind='thread_binding', extent=8),
        'i': NS(id='i', binding_tag=None, kind='vectorized', extent=8),
    }
    regions = tuple(NS(id=key, parent_id=parent, loop_axis_id=axis) for key, parent, axis in
                    [('rx', None, 'tx'), ('ry', 'rx', 'ty'), ('ri', 'ry', 'i'), ('op', 'ri', None)])
    facts = NS(semantic=NS(regions=regions), axes=axes,
               domains={'dom': NS(axis_ids=('i',))},
               accesses={'a': NS(buffer_id='b')}, buffers={'b': NS(scope='local')})
    operation = NS(id='op', region_id='op', domain_id='dom', access_ids=('a',))
    interpreter = TileLangSemanticInterpreter()
    counted = interpreter._with_execution_count(base, operation, facts, WorkDomainOwnership(()), {})
    assert counted.access.value.read_bytes == 4096
    assert counted.work.flops == 2048
    axes['i'].kind = 'parallel'
    assert interpreter._with_execution_count(base, operation, facts, WorkDomainOwnership(()), {}) == base

    # A collective thread reduction already counts its 32 reduction lanes.
    # Only the independent eight groups repeat the intrinsic operation.
    axes['i'].kind = 'vectorized'
    operation.region_id = 'ry'
    operation.domain_id = None
    reduced = replace(base, compute=replace(base.compute, value=replace(
        base.work, kind='reduction', flops=31,
        attrs={'tl.work.domain_shape': (32,), 'tl.work.reduction_axis': 0,
               'tl.work.intrinsic_execution_axis_ids': ('tx',),
               'tl.work.reduced_elements': 32, 'tl.work.output_elements': 1,
               'tl.work.combine_count': 31, 'tl.work.finalize_count': 1},
    )))
    counted = interpreter._with_execution_count(reduced, operation, facts, WorkDomainOwnership(()), {})
    assert counted.work.flops == 8 * 31
    attrs = dict(counted.work.attrs)
    assert attrs['tl.work.domain_shape'] == (32,)
    assert attrs['tl.work.official_repetitions'] == 8
    assert attrs['tl.work.combine_count'] == 248
    assert attrs['tl.work.finalize_count'] == 8


def test_official_mma_binding_preserves_work_repetitions():
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import load_official_tilesight
    from tilesight_for_tilelang.backends.tilesight_h200.operation_costs import _bind_operation
    import os
    root = os.environ.get('TILESIGHT_SOURCE_ROOT')
    if not root:
        pytest.skip('official pinned TileSight checkout required')
    loaded = load_official_tilesight(root)
    arch = loaded.modules['tilesight.arch.h200_sxm'].H200_SXM().set_to_microbench()
    dag = source(_real_gemm_bundle())
    a = next(x for x in project_source_work(dag).interpreted_operations if x.work and x.work.kind == 'contraction')
    b = next(x for x in project_source_work(dag, lift_periodic_axes=False).interpreted_operations if x.work and x.work.kind == 'contraction')
    first, first_op = _bind_operation(a, loaded, arch)
    repeated, repeated_op = _bind_operation(b, loaded, arch)
    assert first.status == repeated.status == 'complete'
    assert first_op == repeated_op
    for x, y in zip(first.bindings, repeated.bindings, strict=True):
        assert y.count == x.count * 16
        assert y.per_sm_service_s == pytest.approx(x.per_sm_service_s * 16)
        assert dict(y.provenance)['work_repetitions'] == 16
