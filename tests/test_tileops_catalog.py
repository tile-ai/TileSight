import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

from tools.tileops_cases import core, run
from tools.tileops_cases.catalog import read_catalog
from tools.tileops_cases.suite_registry import suite_root


@pytest.fixture
def catalog(tmp_path):
    root = suite_root('tileops-v0.1.0')
    for name in ('cases.yaml', 'kernels.yaml', 'environment.yaml'):
        shutil.copyfile(root / name, tmp_path / name)
    ids = ['gelu-regcopy', 'bmm', 'gemm-ws', 'paged-cache-write']
    edit(tmp_path, 'cases.yaml', lambda value: value.update(
        cases=[c for c in value['cases'] if c['kernel_id'] in ids]))
    edit(tmp_path, 'kernels.yaml', lambda value: value.update(
        kernels=[next(k for k in value['kernels'] if k['id'] == key) for key in ids]))
    return tmp_path


def edit(root, name, change):
    path = root / name
    value = core.load_yaml(path)
    change(value)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def test_expanded_cases_match_pre_refactor_validated_inputs():
    evidence = Path(__file__).parent / 'fixtures/tileops-v010-explicit-cases.json'
    previous = json.loads(evidence.read_text(encoding='utf-8'))['cases']
    cases = read_catalog(suite_root('tileops-v0.1.0'))['cases']
    assert {c['id']: {k: v for k, v in c.items() if k not in ('kernel_id', 'outputs')}
            for c in cases if c['id'] in previous} == previous


def test_one_kernel_declaration_serves_multiple_explicit_cases(catalog):
    def add_case(value):
        case = copy.deepcopy(value['cases'][1])
        case['id'] = 'second-bmm'
        case['factory_arguments']['batch'] = 2
        value['cases'].append(case)
    edit(catalog, 'cases.yaml', add_case)
    edit(catalog, 'kernels.yaml', lambda v: v['kernels'][1]['builder'].update(symbol='another_factory'))
    cases = read_catalog(catalog)['cases']
    assert cases[1]['builder']['symbol'] == cases[-1]['builder']['symbol'] == 'another_factory'
    assert cases[1]['builder']['arguments']['batch'] == 1
    assert cases[-1]['builder']['arguments']['batch'] == 2


@pytest.mark.parametrize('filename,change,error', [
    ('cases.yaml', lambda v: v['cases'][0].update(kernel_id='missing'), 'unknown kernel_id'),
    ('cases.yaml', lambda v: v['cases'][0].update(builder={}), 'not override'),
    ('cases.yaml', lambda v: v['cases'][0].update(factory_argumnts={}), 'unsupported case'),
    ('cases.yaml', lambda v: v['cases'][0].update(skip={'reason': 'later'}), 'skip requires'),
    ('kernels.yaml', lambda v: v['kernels'].append(v['kernels'][0]), 'unique'),
    ('kernels.yaml', lambda v: v['kernels'][0]['builder'].update(arguments={}), 'defaults'),
])
def test_invalid_config_cannot_silently_override_or_fall_back(catalog, filename, change, error):
    edit(catalog, filename, change)
    with pytest.raises(ValueError, match=error):
        read_catalog(catalog)


def test_duplicate_yaml_keys_rejected(catalog):
    with (catalog / 'cases.yaml').open('a') as output:
        output.write('\nsnapshot: accidental-replacement\n')
    with pytest.raises(ValueError, match='duplicate YAML key'):
        read_catalog(catalog)


def test_declared_skip_is_reported_and_explicit_case_can_override(tmp_path, monkeypatch):
    reason = dict(reason='deferred cost investigation', issue='docs/open-question#cost')
    cases = [dict(id='run', op='test', kernel={'symbol': 'test'}),
             dict(id='skip', op='test', kernel={'symbol': 'test'}, skip=reason)]
    monkeypatch.setattr(run, 'load_suite', lambda root: ({'cases': cases}, {}))
    called = []
    def execute(cid, *args):
        called.append(cid)
        return dict(case_id=cid, status='complete', estimate_us=1)
    monkeypatch.setattr(run, 'run_isolated', execute)
    args = NS(suite='tileops-v0.1.0', output=tmp_path/'all', case=None,
              jobs=1, timeout=20, tilesight_source_root=None)
    run.coverage(args)
    result = json.loads((args.output/'coverage.json').read_text())
    assert called == ['run']
    assert result['deferred_cases'] == ['skip']
    assert result['declared_skips'] == {'skip': reason}
    args.output = tmp_path/'explicit'
    args.case = ['skip']
    run.coverage(args)
    assert called == ['run', 'skip']
