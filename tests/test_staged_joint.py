"""Runtime overlays must not reparse, rebind, or mutate the staged baseline."""
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS
import copy
import pytest
from tilesight_for_tilelang import ncu
from tilesight_for_tilelang.runtime_identity import association_problems, bindings_digest, INPUT_POLICY
from tilesight_for_tilelang.staged import StagedProfile
from tilesight_for_tilelang.staged_joint import joint_staged, traffic_overlay
from tilesight_for_tilelang.semantics.program_binding.analysis import BoundAnalysis


@dataclass(frozen=True)
class Traffic:
    l2_read_request_bytes: float = 100
    l2_write_request_bytes: float = 50
    ddr_read_bytes: float = 80
    ddr_write_bytes: float = 40

    def scale(self, x):
        return Traffic(**{k: v*x for k, v in vars(self).items()})


@pytest.fixture
def inputs(monkeypatch):
    request = dict(schema_version=ncu.REQUEST_SCHEMA,
        target=dict(symbol='kernel', name_base='function', launch_skip=0),
        device=dict(uuid='GPU-test'), capture=dict(cache_control='none', clock_control='none',
            replay_mode='application', warmup=5, profile_from_start='off'), command=['driver'])
    identity = dict(kernel_symbol='kernel', kernel_source_sha256='source', target_arch='sm_90a',
        pass_configs={}, bindings_digest=bindings_digest({'sizes': [2, 3]}), input_policy=INPUT_POLICY,
        grid=[8, 2, 1], block=[128, 1, 1], dynamic_shared_bytes=0)
    values = dict(grid_x=8, grid_y=2, grid_z=1, block_x=128, block_y=1, block_z=1,
        smem_dynamic=0, sm_count=132, sm_frequency_hz=1e9, duration_s=.05,
        local_read_sectors=0, local_write_sectors=0, l2_read_sectors=4,
        l2_write_sectors=2, dram_read_bytes=160, dram_write_bytes=0,
        cta_limit_blocks=16, cta_limit_registers=4, cta_limit_shared_mem=8, cta_limit_warps=8)
    obs = dict(schema_version=ncu.SCHEMA, status='complete', request=request,
        request_digest=ncu.digest(request), launch={'Kernel Name': 'kernel'},
        provenance={'driver_receipt': {**identity, 'device_uuid': 'GPU-test'}},
        metrics={k:dict(status='supported', value=v) for k,v in values.items()})
    result = NS(launches={'main': NS(kernel_body_s=.1, sm_count=132, traffic_total=Traffic())},
                ops={'op': NS(count=2, traffic_total=Traffic())}, regions={})
    baseline = BoundAnalysis('digest', program=object(), result=result)
    profile = StagedProfile(table=NS(digest='digest'), binding=baseline, identity=identity,
        backend_revision='revision', arch_name='H200_SXM', arch_profile='set_to_microbench')
    sight = NS(Context=lambda **kw: NS(**kw), TrafficAssumption=lambda t, reason: NS(traffic=t, reason=reason))
    ts = NS(revision='revision', sight=sight)
    monkeypatch.setattr('tilesight_for_tilelang.staged_joint.backend.load', lambda _: ts)
    monkeypatch.setattr('tilesight_for_tilelang.staged_joint.backend.arch', lambda *_: None)
    calls=[]
    def run(table, original, _ts, arch, context, *, residency=1):
        assert table is profile.table and original is baseline
        calls.append(context)
        return replace(original, residency=residency, result=NS(
            launches={'main':NS(kernel_body_s=.08/len(calls), traffic_total=Traffic())}, ops={}, regions={}))
    monkeypatch.setattr('tilesight_for_tilelang.semantics.program_binding.analysis.reanalyze_bound', run)
    return profile, obs, calls, sight


def test_overlay_preserves_program_and_baseline(inputs):
    p, obs, calls, _ = inputs
    out=joint_staged(p,obs)
    assert len(calls)==3
    assert out.table is p.table and out.binding.program is p.binding.program
    assert out.baseline_binding is p.binding and p.observation is None
    assert out.observation['status']=='complete'
    assert out.observation['adopted']['traffic_scale']['ddr_write_bytes']==0
    assert out.observation['comparison']['baseline_kernel_s']==.1
    assert out.binding.residency==4 and p.binding.residency==1
    assert all('latency' not in vars(c) for c in calls)
    joint_staged(out,obs)
    assert len(calls)==6  # Restarted from the same baseline, not calibrated traffic.


def test_joint_uses_closed_table_launch_identity(inputs, monkeypatch):
    profile, observation, _, _ = inputs
    profile.table.launch = NS(name='kernel')
    result = profile.binding.result
    result.launches = {'kernel': result.launches['main']}
    contexts = []
    def reanalyze(table, baseline, ts, arch, context, *, residency=1):
        contexts.append(context)
        return replace(baseline, residency=residency)
    monkeypatch.setattr('tilesight_for_tilelang.semantics.program_binding.analysis.reanalyze_bound', reanalyze)
    output = joint_staged(profile, observation)
    assert output.observation['status'] == 'complete'
    assert contexts and all(c.residency_overrides[0][0] == 'kernel' for c in contexts)
    assert output.binding.program is profile.binding.program


@pytest.mark.parametrize('key', ['kernel_source_sha256','target_arch','pass_configs','bindings_digest','input_policy'])
def test_missing_identity_never_adopted(inputs,key):
    p,obs,calls,_=inputs
    del obs['provenance']['driver_receipt'][key]
    out=joint_staged(p,obs)
    assert out.observation['status']=='unassociated' and not calls
    assert out.binding is p.binding


def test_equal_volume_different_grid_rejected(inputs):
    p,obs,calls,_=inputs
    obs['metrics']['grid_x']['value']=4
    obs['metrics']['grid_y']['value']=4
    assert association_problems(p.identity,obs,132)==['grid XYZ missing or mismatched']
    assert joint_staged(p,obs).observation['adopted']=={}


def test_execution_provenance_allows_codegen_difference_but_not_input_difference(inputs, tmp_path):
    from tilesight_for_tilelang import KernelRequest
    from tilesight_for_tilelang.runtime.provenance import execution_input
    p, obs, calls, _ = inputs
    source = tmp_path / 'kernel.py'
    source.write_text('def factory(): pass')
    request = KernelRequest(str(source), 'factory', {}, bindings={'sizes': [2, 3]})
    prim = NS(script=lambda **kw: 'pre-lowering IR')
    compiler = {'tilelang_version': 'test'}
    p.identity['execution_input'] = execution_input(request, prim, compiler)
    receipt = obs['provenance']['driver_receipt']
    receipt['execution_input'] = execution_input(request, prim, compiler)
    receipt['kernel_source_sha256'] = 'different compiled output'
    output = joint_staged(p, obs)
    assert output.observation['status'] == 'complete'
    assert output.observation['association']['diagnostics'][0]['code'] == 'generated_cuda_differs'
    assert len(calls) == 3
    calls.clear()
    receipt['execution_input'] = execution_input(replace(request, factory_args={'n': 99}), prim, compiler)
    output = joint_staged(p, obs)
    assert output.observation['status'] == 'unassociated'
    assert not calls and output.binding is p.binding


@pytest.mark.parametrize('local', [None, 3])
def test_unknown_or_nonzero_local_traffic_not_adopted(inputs,local):
    p,obs,_,sight=inputs
    obs['metrics']['local_read_sectors']={'status':'missing' if local is None else 'supported','value':local}
    traffic,scales,notes=traffic_overlay(p.binding.result,obs,sight)
    assert not traffic and not scales and notes


def test_zero_support_cannot_absorb_measured_traffic(inputs):
    p,obs,_,sight=inputs
    p.binding.result.launches['main'].traffic_total=Traffic(ddr_read_bytes=0)
    traffic,scales,notes=traffic_overlay(p.binding.result,obs,sight)
    assert not traffic and 'no modeled support' in notes[0]


def test_rejected_step_preserves_last_successful_context(inputs,monkeypatch):
    p,obs,_,_=inputs
    contexts=[]
    def run(table,baseline,ts,arch,context,*,residency=1):
        contexts.append(context)
        if context.traffic_assumptions:raise RuntimeError('unsupported traffic')
        return replace(baseline,residency=residency)
    monkeypatch.setattr('tilesight_for_tilelang.semantics.program_binding.analysis.reanalyze_bound',run)
    out=joint_staged(p,obs)
    assert out.observation['status']=='partial'
    assert 'traffic_scale' not in out.observation['adopted']
    assert out.binding.residency==4 and contexts[-1].traffic_assumptions==()
    assert contexts[-1].clock_overrides==( ('sm',1e9), )


def test_runtime_content_validation():
    from tilesight_for_tilelang.driver import validate_content
    assert validate_content({'fill':2},4)=={'fill':2}
    assert validate_content([1,2],2)==[1,2]
    with pytest.raises(ValueError):validate_content([1],2)
    with pytest.raises(ValueError):validate_content({'fill':float('nan')},2)


def test_driver_explicit_contiguous_strides_are_supported():
    from tilesight_for_tilelang.driver import contiguous_layout
    assert contiguous_layout([8192,8192],[8192,1],0)
    assert contiguous_layout([8192,8192],[],0)
    assert not contiguous_layout([8192,8192],[8193,1],0)
    assert not contiguous_layout([8192,8192],[8192,1],1)


def test_input_digest_binds_values_not_only_shapes():
    assert bindings_digest({'a':[1,2]})!=bindings_digest({'a':[2,1]})


def test_ncu_permission_failure_keeps_stdout_reason(monkeypatch,tmp_path):
    monkeypatch.setattr(ncu,'_run',lambda *a,**k:NS(returncode=1,stderr='',stdout='ERR_NVGPUCTRPERM'))
    with pytest.raises(RuntimeError,match='ERR_NVGPUCTRPERM'):
        ncu._available_metrics('ncu',tmp_path,{},requested=['duration_s'],version='test')


def test_runtime_provenance_failure_does_not_block_pure_model():
    from tilesight_for_tilelang.runtime_identity import capture_identity
    captured=NS(device=NS(symbol='k',threads=(128,1,1),dynamic_shared_bytes=0),
        kernel_source='cuda',planned_sha256='ir',target_arch='sm_90a',pass_configs=(),compiler=(),selection={})
    identity=capture_identity(NS(bindings={'opaque':object()}),captured,NS(grid=(('x',1),('y',1),('z',1))))
    assert identity['bindings_digest'] is None and identity['issues']


@pytest.mark.parametrize('route', ['staged', 'frontend'])
@pytest.mark.parametrize('joint_status,exit_code',[('complete',0),('unassociated',3),('partial',3)])
def test_source_cli_staged_observation_never_calls_legacy(inputs,monkeypatch,tmp_path,joint_status,exit_code,route):
    import json
    from tilesight_for_tilelang import cli
    _,obs,_,_=inputs
    path=tmp_path/'observation.json';path.write_text(json.dumps(obs))
    payload=dict(status='complete',observation={'status':joint_status})
    fake=NS(binding=NS(result=object()),payload=lambda:payload)
    calls=[]
    def entry(*args, **kwargs):
        if route == 'frontend':
            assert kwargs['s4_timeout_seconds'] == 3
        return fake
    target = ('tilesight_for_tilelang.frontend.entry.profile_frontend_request' if route == 'frontend'
              else 'tilesight_for_tilelang.staged.profile_staged_request')
    monkeypatch.setattr(target, entry)
    def joint(profile,observation):
        calls.append((profile,observation));return fake
    monkeypatch.setattr('tilesight_for_tilelang.staged_joint.joint_staged',joint)
    def forbidden(*a,**k):raise AssertionError('legacy entry called')
    monkeypatch.setattr(cli,'profile_source_file',forbidden)
    status=cli.main(['unused.py:kernel','--target','sm_90a','--output',str(tmp_path/'report.json'),
                     '--model-route',route,'--observation',str(path)] +
                    (['--s4-timeout-seconds', '3'] if route == 'frontend' else []))
    assert status==exit_code and len(calls)==1


def test_frontend_example_joint_reuses_model_profile(inputs, monkeypatch, tmp_path):
    import json
    from examples import run
    profile, observation, calls, _ = inputs
    profile.model_route = 'frontend'
    args = NS(model_route='frontend', tilesight_source_root=None, pipeline_inner_loop_mode=None,
              schedule_backend='tilesight', s4_timeout_seconds=10, _staged_baselines={})
    def entry(request, **kwargs):
        assert kwargs['s4_timeout_seconds'] == 10
        return profile
    monkeypatch.setattr('tilesight_for_tilelang.frontend.entry.profile_frontend_request', entry)
    monkeypatch.setattr('tilesight_for_tilelang.semantics.program_binding.reporting.write_staged_bundle',
        lambda p, _: dict(status='complete', estimate={}, failure=None,
                         observation=p.observation, requirements=[]))
    run.run_model('sum', tmp_path/'model', args)
    assert args._staged_baselines['sum'] is profile
    def forbidden(*args, **kwargs):
        raise AssertionError('example joint reentered the frontend')
    monkeypatch.setattr('tilesight_for_tilelang.frontend.entry.profile_frontend_request', forbidden)
    path = tmp_path/'observation.json'
    path.write_text(json.dumps(observation))
    result = run.run_model('sum', tmp_path/'joint', args, path, baseline=args._staged_baselines['sum'])
    assert result['model_route'] == 'frontend' and result['joint_status'] == 'complete'
    assert len(calls) == 3 and profile.observation is None
