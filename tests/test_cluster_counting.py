from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from conftest import needs_tilesight
from tilesight_for_tilelang.semantics.program_binding.cluster import plan, POLICY
from tilesight_for_tilelang.runtime_identity import association_problems


def test_counting_uses_physical_grid_and_validates_complete_clusters():
    launch = NS(resources=NS(cluster_dims=(2, 2, 1)), grid=(('x', 8), ('y', 6), ('z', 1)))
    p = plan(launch)
    assert p['physical_ctas'] == 48 and p['cluster_count'] == 12
    assert p['cluster_grid'] == (4, 3, 1)
    launch.grid = (('x', 7), ('y', 6), ('z', 1))
    with pytest.raises(ValueError, match='complete clusters'):
        plan(launch)
    assert plan(NS(resources=None, grid=(('x', 7),))) is None


@needs_tilesight
@pytest.mark.parametrize('schedule_backend', ['tilesight', 'event_timeline'])
@pytest.mark.parametrize('serial', [False, True])
def test_both_backends_and_serial_path_preserve_work_and_reanalyze(schedule_backend, serial):
    # The two pinned TileSight providers cannot be loaded into one interpreter.
    import os
    import subprocess
    import sys
    if not os.environ.get('TILESIGHT_CLUSTER_TEST_CHILD'):
        node = f'{__file__}::test_both_backends_and_serial_path_preserve_work_and_reanalyze[{serial}-{schedule_backend}]'
        run = subprocess.run([sys.executable, '-m', 'pytest', '-q', node], capture_output=True, text=True,
                             env=dict(os.environ, TILESIGHT_CLUSTER_TEST_CHILD='1'), timeout=90)
        assert run.returncode == 0, run.stdout + run.stderr
        return
    from test_access_launch_binding import weighted_table
    from test_declared_residency import resources
    from tilesight_for_tilelang import backend, ncu
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    from tilesight_for_tilelang.semantics.program_binding.profile import AnalysisProfile
    from tilesight_for_tilelang.semantics.program_binding.joint import joint_profile
    from tilesight_for_tilelang.runtime_identity import INPUT_POLICY
    ts = backend.load(schedule_backend=schedule_backend)
    arch = backend.arch(ts, 'H200_SXM', 'set_to_microbench')
    draft = weighted_table()
    draft = replace(draft, launch=replace(draft.launch, grid=(('bx', 256), ('by', 1), ('bz', 1)),
                                        resources=resources(cluster_dims=(4, 1, 1))))
    if serial:
        from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Region
        draft = replace(draft, root=Region('body', 'serial', pipeline='p'),
                        pipelines=(replace(draft.pipelines[0], serial=True),))
    table = normalize_program(draft).table
    before = table.digest
    binding = analyze_table(table, ts, arch, schedule_backend=schedule_backend)
    result = binding.result
    launch = result.launches['main']
    assert binding.cluster_accounting['policy'] == POLICY
    assert table.digest == before and binding.residency == 1
    assert (launch.physical_ctas, launch.work_units, launch.slots) == (256, 64, launch.sm_count//4)
    assert launch.waves == (64+launch.slots-1)//launch.slots
    assert launch.traffic_total.payload_read_bytes == 16384*256
    assert result.program.traffic_total == launch.traffic_total
    assert sum(op.count for op in result.ops.values()) == 256
    assert sum(g.count for g in launch.groups) == 64
    for op in result.ops.values():
        assert sum(g.count for g in op.cost_groups) == op.count
    assert result.program.total_s == launch.total_s
    # No CTA timing multiplication or traffic shrinkage compared with a unit cluster.
    ordinary = replace(table, launch=replace(table.launch, resources=resources()))
    plain = analyze_table(ordinary, ts, arch, residency=1, schedule_backend=schedule_backend)
    assert plain.cluster_accounting is None
    assert launch.groups[0].per_unit_s == plain.result.launches['main'].groups[0].per_unit_s
    assert launch.traffic_total == plain.result.launches['main'].traffic_total
    # Whole-cluster placement leaves two of ten SMs unused: 64 clusters / 2 slots.
    from tilesight_for_tilelang.semantics.program_binding.cluster import apply
    constrained = replace(plain.result, launches=(('main', replace(plain.result.launches['main'], sm_count=10)),))
    counted = apply(constrained, 'main', binding.cluster_accounting)
    assert counted.launches['main'].slots == 2 and counted.launches['main'].waves == 32
    assert counted.launches['main'].kernel_body_s == pytest.approx(group_time := launch.groups[0].per_unit_s * 32)
    assert counted.program.total_s == pytest.approx(group_time + launch.launch_overhead_s + launch.host_dispatch_s)
    assert counted.ops is constrained.ops and counted.program.traffic_total == constrained.program.traffic_total

    identity = dict(kernel_symbol='kernel', kernel_source_sha256='cuda', target_arch='sm_90a',
        pass_configs={}, bindings_digest='inputs', input_policy=INPUT_POLICY,
        grid=[256, 1, 1], block=[128, 1, 1], dynamic_shared_bytes=0, cluster_dims=[4, 1, 1])
    request = dict(schema_version=ncu.REQUEST_SCHEMA, target=dict(symbol='kernel', name_base='function', launch_skip=0),
        device=dict(uuid='GPU-test'), capture=dict(cache_control='none', clock_control='none',
            replay_mode='application', warmup=0, profile_from_start='off'), command=['synthetic'])
    values = dict(grid_x=256, grid_y=1, grid_z=1, block_x=128, block_y=1, block_z=1,
        cluster_size=4, smem_dynamic=0, sm_count=launch.sm_count, duration_s=.001, sm_frequency_hz=1.3e9,
        local_read_sectors=0, local_write_sectors=0, cta_limit_blocks=8, cta_limit_registers=8,
        cta_limit_shared_mem=8, cta_limit_warps=8)
    from tilesight_for_tilelang.semantics.program_binding.joint import CHANNELS
    for field, key, unit in CHANNELS:
        values[key] = getattr(launch.traffic_total, field)*.75/unit
    observation = dict(schema_version=ncu.SCHEMA, status='complete', request=request,
        request_digest=ncu.digest(request), launch={'Kernel Name': 'kernel'},
        provenance={'driver_receipt': dict(identity, device_uuid='GPU-test')},
        metrics={k: dict(status='supported', value=v) for k, v in values.items()})
    profile = AnalysisProfile(table=table, binding=binding, identity=identity, backend_revision=ts.revision,
        backend_source_root=str(ts.root), arch_name='H200_SXM', arch_profile='set_to_microbench',
        schedule_backend=schedule_backend,
        approximation={'analysis_mode': 's4_timeout_coarse_serial/v1'} if serial else None)
    reported = profile.payload()['cluster_accounting']
    assert reported['slots'] == launch.slots and reported['waves'] == launch.waves
    assert reported['quantity_scope'] == 'all_physical_ctas'
    joint = joint_profile(profile, observation)
    assert joint.observation['status'] == 'complete', joint.observation
    assert joint.binding.program is binding.program and joint.binding.residency == 1
    assert 'occupancy_limit_ctas_per_sm' not in joint.observation['adopted']
    assert joint.observation['cluster_accounting'] == binding.cluster_accounting
    assert joint.observation['approximation'] == profile.approximation
    for row in joint.observation['comparison_rows'][1:]:
        assert row['joint'] == pytest.approx(row['measured'])
    observation['metrics']['cluster_size']['value'] = 2
    assert 'physical cluster launch missing or mismatched' in association_problems(
        identity, observation, launch.sm_count, cluster_accounting=binding.cluster_accounting)
