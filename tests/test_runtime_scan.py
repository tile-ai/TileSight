import hashlib
import json
import pytest
from conftest import needs_tilelang


def test_norm_catalog_respects_vector_and_affine_contracts():
    from pathlib import Path
    import yaml
    path = Path(__file__).resolve().parents[1] / 'tools/tileops_cases/suites/tileops-v0.1.0/cases.yaml'
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    cases = data['cases'] if isinstance(data, dict) else data
    checked = 0
    for case in cases:
        args = case.get('factory_arguments', {})
        if 'warp_vec' not in args:
            continue
        checked += 1
        vec = args['warp_vec']
        if vec is not None:
            assert vec * 2 == 16  # These fixed fixtures use float16.
            assert args['D'] % vec == 0
            assert args.get('channels_per_group', 1) == 1
        if 'channels_per_group' in args:
            channels = args['num_groups'] * args['channels_per_group']
            for item in case['inputs']:
                if item['name'] in ('weight', 'bias'):
                    assert item['shape'] == [channels]
    assert checked == 4


def test_retry_selection_requires_all_three_paths():
    from tools.tileops_cases.runtime_scan import failed_cases
    good = dict(model=dict(status='complete'), ncu=dict(status='partial', latency_s=1),
                joint=dict(status='complete', association=dict(status='matched')))
    assert failed_cases([dict(suite='new', case='ok', status='completed', paths=good)]) == set()
    bad = dict(good, joint=dict(status='unassociated'))
    assert failed_cases([dict(suite='new', case='bad', status='completed', paths=bad)]) == {('new','bad')}


def test_runtime_recipe_preserves_jit_options_without_ir_roundtrip(monkeypatch, tmp_path):
    from enum import Enum
    from types import SimpleNamespace
    from tools.tileops_cases import runtime_entry, core, suite_registry
    class Key(str, Enum):
        FAST = 'tl.enable_fast_math'
    builder = dict(path='src/tileops/kernel.py', symbol='make', arguments={'n': 16})
    prim = object()
    jit = SimpleNamespace(pass_configs={Key.FAST: True}, compile_flags=['-include', '/headers/helper.h'])
    case = dict(builder=builder, target={'architecture':'sm_90a'}, device_kernel='main_kernel')
    monkeypatch.setattr(runtime_entry, 'materialize', lambda *a: (case, {}, jit, prim))
    monkeypatch.setattr(suite_registry, 'suite_root', lambda *a: tmp_path)
    monkeypatch.setattr(core, 'bindings', lambda *a: {'n':16})
    prepared = runtime_entry.prepare('tileops-v0.1.0', 'case')
    assert prepared.prim_func is prim
    assert prepared.request.pass_configs == {'tl.enable_fast_math':True}
    assert prepared.request.compile_flags == ('-include', '/headers/helper.h')
    assert prepared.request.function == 'expanded_primfunc'
    assert prepared.request.factory_args == dict(builder=builder, source_root=str(tmp_path))
    monkeypatch.setattr(core, 'build_source', lambda c, root: (jit, prim) if c['builder']==builder and root==tmp_path else None)
    assert runtime_entry.expanded_primfunc(**prepared.request.factory_args) is prim


def test_resume_preserves_original_artifacts_and_completed_worker(tmp_path):
    from tools.tileops_cases.runtime_scan import resumed_rows
    (tmp_path / 'results.json').write_text(json.dumps([
        dict(suite='examples', case='sum', status='completed', artifact_directory='/original/sum')]))
    for case, status in [('gemm', 'completed'), ('gelu', 'running')]:
        dest = tmp_path / 'examples' / case
        dest.mkdir(parents=True)
        (dest / 'result.json').write_text(json.dumps(dict(suite='examples', case=case, status=status)))
    rows = resumed_rows(tmp_path)
    assert set(rows) == {('examples', 'sum'), ('examples', 'gemm')}
    assert rows[('examples', 'sum')]['artifact_directory'] == '/original/sum'
    assert rows[('examples', 'gemm')]['origin_manifest'] == str(tmp_path / 'manifest.json')


def test_scan_counts_measurement_without_claiming_joint_association():
    from tools.tileops_cases.runtime_scan import summary
    rows = [dict(status='timeout', paths=dict(ncu=dict(status='partial', latency_s=.001))),
            dict(status='completed', paths=dict(model=dict(status='complete',
                estimate=dict(kernel_body_s=.002)), joint=dict(status='unassociated',
                comparison=dict(joint_kernel_s=.003), association=dict(status='mismatched'))))]
    result = summary(rows)
    assert result['paths']['ncu']['latency_count'] == 1
    assert result['paths']['model']['latency_count'] == 1
    assert result['paths']['joint']['latency_count'] == 0


@needs_tilelang
def test_runtime_frozen_primfunc_is_exact_and_digest_checked(tmp_path):
    from tilelang import tvm
    from tools.tileops_cases.runtime_entry import detached_primfunc
    t = tvm.tirx
    prim = t.PrimFunc([], t.Evaluate(0)).with_attr('global_symbol', 'test_kernel')
    data = tvm.ir.save_json(prim).encode()
    path = tmp_path / 'primfunc.json'
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    assert tvm.ir.structural_equal(detached_primfunc(path, digest), prim)
    path.write_bytes(data + b' ')
    with pytest.raises(ValueError, match='digest mismatch'):
        detached_primfunc(path, digest)
