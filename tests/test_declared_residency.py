"""Launch storage is independent of work replication and measured occupancy."""
from dataclasses import asdict, replace
from types import SimpleNamespace as NS
import json
import pytest
from conftest import needs_tilelang, needs_tilesight, example_request
from tilesight_for_tilelang.semantics.resource_facts import LaunchResources, ResourceAllocation, from_payload
from tilesight_for_tilelang.semantics.program_binding.residency import estimate, target_resources


LIMITS = dict(blocks=32, threads=2048, warps=64, warp_size=32,
              smem=233472, register=262144, tmem=0)


def resources(**changes):
    return replace(LaunchResources((), 0, 0, 0, 0, 128, (1, 1, 1),
        (('smem', True), ('register', True), ('tmem', True))), **changes)


@pytest.mark.parametrize('changes,value,binding', [
    ({}, 16, 'threads'), ({'threads_per_cta': 33}, 32, 'warps'),
    ({'declared_shared_bytes': 98352}, 2, 'smem'),
    ({'declared_register_bytes_proxy': 100000}, 2, 'register')])
def test_capacity_limits(changes, value, binding):
    decision = estimate(resources(**changes), LIMITS)
    assert decision.resident_ctas_per_sm == value
    assert binding in decision.binding_resources
    assert decision.mode == 'declared_resources'


@pytest.mark.parametrize('record,limits,reason', [
    (None, LIMITS, 'launch_resource_inventory_unavailable'),
    (resources(declared_shared_bytes=None), LIMITS, 'smem_declarations_unavailable'),
    (resources(cluster_dims=(2, 1, 1)), LIMITS, 'cluster_resource_accounting_unavailable'),
    (resources(), None, 'target_resource_profile_unavailable')])
def test_missing_is_not_zero(record, limits, reason):
    decision = estimate(record, limits)
    assert decision.mode == 'fallback' and decision.resident_ctas_per_sm == 1
    assert reason in decision.unchecked_limits


def test_over_capacity_and_explicit_conflicts_are_visible():
    record = resources(declared_shared_bytes=300000)
    assert estimate(record, LIMITS).conflicts == ('smem_over_capacity',)
    decision = estimate(record, LIMITS, 4)
    assert decision.resident_ctas_per_sm == 4 and decision.mode == 'explicit'
    assert 'smem_override_exceeds_modeled_limit' in decision.conflicts
    for value in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='positive integer'):
            estimate(record, LIMITS, value)


def test_target_profile_does_not_mutate_backend_or_guess_other_architecture():
    H200_SXM = type('H200_SXM', (), {})
    arch = H200_SXM()
    arch.max_blocks_per_sm = 24
    normalized, limits = target_resources(arch)
    assert normalized.max_blocks_per_sm == 32 and arch.max_blocks_per_sm == 24
    other = NS(max_blocks_per_sm=24)
    assert target_resources(other) == (other, None)


def test_table_roundtrip_and_old_inventory_remains_unavailable():
    from tilesight_for_tilelang.semantics.model_facts import Launch
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable, Region
    a = ResourceAllocation('a', 's', 'register', 'cta_tile', 32, 4, 1, 128, 'declared', None, 'n')
    record = resources(allocations=(a,), declared_register_bytes_proxy=128)
    assert from_payload(json.loads(json.dumps(asdict(record)))) == record
    table = ProgramTable('source', Region('root', 'sequence'), (), (),
                         Launch('kernel', (('bx', 1),), 128, 0, resources=record))
    assert ProgramTable.from_payload(json.loads(json.dumps(table.payload()))) == table
    old = table.payload(); del old['launch']['resources']
    assert ProgramTable.from_payload(old).launch.resources is None


@needs_tilelang
def test_allocation_declarations_not_views_or_event_replication():
    from tilelang import tvm
    from tilesight_for_tilelang.frontend.contracts import Module, Node
    from tilesight_for_tilelang.frontend.extraction import Extractor
    from tilesight_for_tilelang.frontend.pipeline import analyze_s3
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    from tilesight_for_tilelang.frontend.assembly.resources import launch_resources
    request = example_request('gemm')
    captured = capture(resolve(request).prim_func, target_arch=request.target_arch,
                       pass_configs=dict(request.pass_configs))
    module = select_scenarios(analyze_s3(captured.planned, device=captured.device))
    result = launch_resources(module)
    assert result.declared_shared_bytes == 98352
    assert result.declared_register_bytes_proxy == 65536 + 2 * 256 * 4
    assert result.lowered_dynamic_shared_bytes == 98304  # comparison, not another allocation
    fragment = [a for a in result.allocations if a.elements == 16384][0]
    assert fragment.owners == 1 and fragment.bytes_per_cta == 65536
    from tilesight_for_tilelang.frontend.work import bind_work
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    module = analyze_dependencies(bind_work(module))
    assert launch_resources(module) == result  # actor/event replication is not allocation replication
    # A storage view registered before its full declaration cannot determine size.
    module = Module('view-test')
    extractor = Extractor(module)
    buffer = tvm.tirx.decl_buffer((1024,), 'float32', scope='shared')
    view = tvm.tirx.decl_buffer((4,), 'float32', data=buffer.data, scope='shared')
    ref = extractor.storage(view)
    node = Node('node:root', 'block', None)
    extractor.allocation(buffer, node); extractor.allocation(buffer, node)
    assert int(module.allocations[ref]['shape'][0]) == 1024
    assert sum(r['storage_ref'] == ref for r in module.allocations.values()) == 1


@needs_tilesight
def test_auto_and_override_reuse_identical_detached_work_and_dependency_table():
    from tilesight_for_tilelang import backend, profile_frontend_request
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    profile = profile_frontend_request(example_request('sum'))
    assert profile.failure is None, profile.failure
    original = profile.table.payload()
    ts = backend.load()
    fixed = analyze_table(profile.table, ts, backend.arch(ts, 'H200_SXM', 'set_to_microbench'), residency=1)
    assert profile.binding.residency == 3 and fixed.residency == 1
    assert fixed.residency_decision.mode == 'explicit'
    assert profile.table.payload() == original
    assert fixed.result is not None and profile.binding.result is not None
