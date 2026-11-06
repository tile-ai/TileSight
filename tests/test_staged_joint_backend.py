"""Real staged/backend execution with SYNTHETIC counters, not NCU measurement."""
import json
from conftest import needs_tilesight, example_request
from tilesight_for_tilelang import ncu
from tilesight_for_tilelang.staged import profile_staged_request
from tilesight_for_tilelang.staged_joint import joint_staged, CHANNELS


@needs_tilesight
def test_real_public_program_reanalysis_without_reparsing(monkeypatch,tmp_path):
    profile=profile_staged_request(example_request('sum'))
    assert profile.failure is None and profile.binding.result is not None
    baseline=profile.binding.result.launches['main']
    identity=profile.identity
    request=dict(schema_version=ncu.REQUEST_SCHEMA,
        target=dict(symbol=identity['kernel_symbol'],name_base='function',launch_skip=0),
        device=dict(uuid='GPU-validation'),capture=dict(cache_control='none',clock_control='none',
            replay_mode='application',warmup=0,profile_from_start='off'),command=['synthetic-test'])
    values=dict(smem_dynamic=identity['dynamic_shared_bytes'],sm_count=baseline.sm_count,
        duration_s=.001,sm_frequency_hz=1.3e9,local_read_sectors=0,local_write_sectors=0,
        cta_limit_blocks=16,cta_limit_registers=2,cta_limit_shared_mem=2,cta_limit_warps=8)
    for kind in ('grid','block'):
        values.update({kind+'_'+axis:n for axis,n in zip('xyz',identity[kind])})
    for field,key,unit in CHANNELS:
        values[key]=getattr(baseline.traffic_total,field)*.75/unit
    observation=dict(schema_version=ncu.SCHEMA,status='complete',request=request,
        request_digest=ncu.digest(request),launch={'Kernel Name':identity['kernel_symbol']},
        provenance=dict(collector='SYNTHETIC VALIDATION',driver_receipt={**identity,'device_uuid':'GPU-validation'}),
        metrics={key:dict(status='supported',value=value) for key,value in values.items()})
    def forbidden(*args,**kwargs):raise AssertionError('joint analysis reopened the parser/emitter')
    monkeypatch.setattr('tilesight_for_tilelang.staged.profile_staged_request',forbidden)
    monkeypatch.setattr('tilesight_for_tilelang.semantics.program_binding.analysis.emit_operations',forbidden)
    before=profile.table.digest
    output=joint_staged(profile,observation)
    assert output.observation['status']=='complete',output.observation
    assert set(output.observation['adopted'])=={'sm_clock_hz','traffic_scale','occupancy_limit_ctas_per_sm'}
    assert output.binding.program is profile.binding.program and profile.table.digest==before
    assert output.binding.residency==2
    assert profile.observation is None
    for row in output.observation['comparison_rows'][1:]:
        assert abs(row['joint']-row['measured'])<=max(1,row['measured'])*1e-8
    from tilesight_for_tilelang.semantics.program_binding.reporting import write_staged_bundle
    payload=write_staged_bundle(output,tmp_path)
    assert payload['table_digest']==payload['consumed_table_digest']==before
    assert payload['estimate']['residency']==2
    assert payload['baseline_estimate']['residency']==1
    assert json.loads((tmp_path/'joint.json').read_text())['provenance']['collector']=='SYNTHETIC VALIDATION'
