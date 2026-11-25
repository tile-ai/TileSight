"""Real S1-S7 and joint backend tests with explicitly synthetic NCU counters."""
import json
import os
import pytest
from conftest import needs_tilesight, example_request
from tilesight_for_tilelang import ncu, profile_frontend_request, joint_profile
from tilesight_for_tilelang.semantics.program_binding.joint import CHANNELS


def observation_for(profile):
    identity = profile.identity
    launch = profile.binding.result.launches[profile.table.launch.name]
    request = dict(schema_version=ncu.REQUEST_SCHEMA,
        target=dict(symbol=identity['kernel_symbol'], name_base='function', launch_skip=0),
        device=dict(uuid='GPU-synthetic'), capture=dict(cache_control='none', clock_control='none',
        replay_mode='application', warmup=0, profile_from_start='off'), command=['synthetic-test'])
    values = dict(smem_dynamic=identity['dynamic_shared_bytes'], sm_count=launch.sm_count,
        duration_s=.001, sm_frequency_hz=1.3e9, local_read_sectors=0, local_write_sectors=0,
        cta_limit_blocks=16, cta_limit_registers=2, cta_limit_shared_mem=2, cta_limit_warps=8)
    for kind in ('grid', 'block'):
        values.update({kind+'_'+axis: n for axis, n in zip('xyz', identity[kind])})
    for field, key, unit in CHANNELS:
        values[key] = getattr(launch.traffic_total, field)*.75/unit
    return dict(schema_version=ncu.SCHEMA, status='complete', request=request,
        request_digest=ncu.digest(request), launch={'Kernel Name': identity['kernel_symbol']},
        provenance=dict(collector='SYNTHETIC VALIDATION',
                        driver_receipt={**identity, 'device_uuid': 'GPU-synthetic'}),
        metrics={key: dict(status='supported', value=value) for key, value in values.items()})


@needs_tilesight
@pytest.mark.parametrize('case_name,coarse', [('sum', False), ('sum', True),
    ('gelu', False), ('gemm', False), ('gemm_pipelined', False), ('gqa', False)])
def test_frontend_joint_reuses_program_and_reports_policy(monkeypatch, tmp_path, case_name, coarse):
    selected = os.environ.get('TILESIGHT_JOINT_TEST_BACKEND', 'tilesight')
    if (coarse or case_name != 'sum') and selected != 'event_timeline':
        pytest.skip('coarse uses the separately pinned event provider')
    profile = profile_frontend_request(example_request(case_name),
        schedule_backend='tilesight' if coarse else selected,
        tilesight_source_root=os.environ['TILESIGHT_SOURCE_ROOT'] if coarse else None,
        s4_timeout_seconds=.000001 if coarse else None)
    assert profile.failure is None, profile.failure
    assert profile.binding.result is not None, profile.binding.requirements
    assert not profile.frontend_report['summary']['contract_errors']
    assert bool(profile.approximation) == coarse
    assert profile.model_route == 'frontend'
    assert profile.table.launch.name == 'kernel'
    before = profile.table.digest
    program = profile.binding.program
    observation = observation_for(profile)

    def forbidden(*args, **kwargs):
        raise AssertionError('joint analysis reopened frontend or Program emission')

    monkeypatch.setattr('tilesight_for_tilelang.frontend.entry.profile_frontend_request', forbidden)
    monkeypatch.setattr('tilesight_for_tilelang.frontend.assembly.assemble', forbidden)
    monkeypatch.setattr('tilesight_for_tilelang.semantics.program_binding.analysis.emit_operations', forbidden)
    joint = joint_profile(profile, observation)
    assert joint.observation['status'] == 'complete', joint.observation
    assert joint.binding.program is program and joint.table is profile.table
    assert joint.baseline_binding is profile.binding and profile.observation is None
    assert joint.table.digest == before
    assert joint.binding.schedule_backend == selected
    assert joint.backend_revision == profile.backend_revision
    assert joint.backend_source_root == profile.backend_source_root
    assert joint.observation['approximation'] == profile.approximation
    assert joint.binding.assumptions[:len(profile.table.assumptions)] == profile.table.assumptions
    expected = {'sm_clock_hz', 'traffic_scale'}
    if profile.binding.residency != 2:
        expected.add('occupancy_limit_ctas_per_sm')
    assert set(joint.observation['adopted']) == expected
    assert joint.observation['comparison']['baseline_residency'] == profile.binding.residency
    assert joint.payload()['baseline_estimate']['residency'] == profile.binding.residency
    for row in joint.observation['comparison_rows'][1:]:
        assert row['joint'] == pytest.approx(row['measured'], abs=1e-6)
    from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
    payload = write_staged_bundle(joint, tmp_path)
    assert payload['model_route'] == 'frontend'
    assert payload['approximation'] == profile.approximation
    assert json.loads((tmp_path/'joint.json').read_text())['model_route'] == 'frontend'
    assert 'S1-S7' in (tmp_path/'report.html').read_text()
    if coarse:
        assert 'Coarse approximation' in (tmp_path/'report.html').read_text()


def test_compatibility_exports_are_shared_implementations():
    from tilesight_for_tilelang import StagedProfile, AnalysisProfile, joint_staged
    assert StagedProfile is AnalysisProfile
    assert joint_staged is joint_profile


@needs_tilesight
def test_incomplete_occupancy_keeps_modeled_residency():
    selected = os.environ.get('TILESIGHT_JOINT_TEST_BACKEND', 'tilesight')
    profile = profile_frontend_request(example_request('sum'), schedule_backend=selected)
    assert profile.failure is None, profile.failure
    observation = observation_for(profile)
    del observation['metrics']['cta_limit_registers']
    joint = joint_profile(profile, observation)
    assert profile.binding.residency == 3
    assert joint.binding.residency == profile.binding.residency
    assert joint.observation['context']['residency'] == 3
    assert 'occupancy_limit_ctas_per_sm' not in joint.observation['adopted']


@pytest.mark.parametrize('attributes,expected', [({}, 0), ({'dyn_shared_memory_buf': 16384}, 16384)])
def test_final_device_dynamic_shared_launch_default(attributes, expected):
    from types import SimpleNamespace as NS
    from tilesight_for_tilelang.capture import _device_facts
    function = NS(attrs={'thread_extent': {'threadIdx.x': 128}, 'global_symbol': 'kernel', **attributes})
    artifact = NS(device_mod=NS(functions={'kernel': function}), kernel_source='')
    # Supply a global-symbol key whose name_hint is evaluated by dict.get.
    class Global:
        name_hint = 'kernel'
    artifact.device_mod.functions = {Global(): function}
    assert _device_facts(artifact).dynamic_shared_bytes == expected
