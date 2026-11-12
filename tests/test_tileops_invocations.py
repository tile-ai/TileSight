import copy
import json
from types import SimpleNamespace as NS

import pytest

from tools.tileops_cases.core import digest, load_suite, load_yaml
from tools.tileops_cases.invocations.contracts import (
    load_plans, validate_built_ports, validate_scenario,
)
from tools.tileops_cases.invocations.execution import execute_plan
from tools.tileops_cases.suite_registry import suite_root


@pytest.fixture(scope='module')
def catalog():
    root = suite_root('tileops-v0.1.0')
    suite, snapshot = load_suite(root)
    rows = load_yaml(root / 'op_scenarios.yaml')['scenarios']
    return root, snapshot, {c['id']: c for c in suite['cases']}, rows


def test_pilots_use_original_single_shared_and_chain_factories(catalog):
    root, _, _, _ = catalog
    plans = load_plans(root)
    assert [len(p['invocations']) for p in plans] == [1, 1, 2]
    assert plans[1]['invocations'][0]['case']['builder']['shim'] == 'registered_static_body'
    chain = plans[2]
    assert chain['invocations'][1]['inputs']['b'] == dict(
        invocation='transpose', output='dst', producer_occurrence=0,
        value_state='unknown', standalone_recipe_used_as_value=False)
    assert all(p['op_latency'] is None for p in plans)
    assert 'op_scenarios.yaml' in chain['catalog_hashes']
    assert all('source_sha256' in e for e in chain['evidence'])
    assert digest({k: v for k, v in chain.items() if k != 'digest'}) == chain['digest']


@pytest.mark.parametrize('change,match', [
    (lambda r,c: r['invocations'][1]['inputs']['b'].update(invocation='matmul'), 'earlier'),
    (lambda r,c: r['invocations'][1]['inputs'].pop('b'), 'exactly once'),
    (lambda r,c: r['invocations'][1].update(repeat=0), 'positive'),
    (lambda r,c: r['invocations'][1].update(id='transpose'), 'duplicate'),
    (lambda r,c: r['invocations'][0].update(id='../escape'), 'safe path'),
    (lambda r,c: r['invocations'][1].update(implementation='bmm'), 'registered'),
    (lambda r,c: r['invocations'][1].update(factory_arguments={}), 'invalid fields'),
    (lambda r,c: r['selection'].update(autotune=True), 'autotune'),
    (lambda r,c: r['evidence'][0]['required_calls'].append('not_a_source_call'), 'evidence'),
    (lambda r,c: r['outputs']['result'].update(output='missing'), 'scenario output'),
    (lambda r,c: c[r['invocations'][1]['case_id']]['inputs'][1].update(dtype='float16'), 'mismatch'),
    (lambda r,c: c[r['invocations'][1]['case_id']].update(mutated_inputs=['b']), 'in-place'),
    (lambda r,c: c[r['invocations'][1]['case_id']].update(skip={'reason':'deferred'}), 'deferred'),
    (lambda r,c: c[r['invocations'][1]['case_id']]['input_value_sources'].update(
        b=dict(kind='tensor_recipe',input='b')), 'intermediate contents'),
])
def test_ambiguous_or_inconsistent_wiring_is_rejected(catalog, change, match):
    root, snapshot, cases, rows = catalog
    row, cases = copy.deepcopy(rows[2]), copy.deepcopy(cases)
    change(row, cases)
    with pytest.raises(ValueError, match=match):
        validate_scenario(row, cases, root, snapshot)


def test_shared_external_inputs_must_have_identical_fixtures(catalog):
    root, snapshot, cases, rows = catalog
    row = copy.deepcopy(rows[0])
    row['invocations'][0]['inputs']['b'] = {'external':'a'}
    # Shapes happen to be identical in the square BMM pilot. Values must agree too.
    cases = copy.deepcopy(cases)
    cases[row['invocations'][0]['case_id']]['inputs'][1]['value'] = 0.25
    with pytest.raises(ValueError, match='external input'):
        validate_scenario(row, cases, root, snapshot)


def test_same_external_cannot_silently_alias_two_kernel_parameters(catalog):
    root, snapshot, cases, rows = catalog
    row = copy.deepcopy(rows[0])
    row['invocations'][0]['inputs']['b'] = {'external':'a'}
    with pytest.raises(ValueError, match='alias contract'):
        validate_scenario(row, cases, root, snapshot)


def test_repeated_invocations_retain_each_occurrence_and_final_output(catalog, tmp_path):
    root, snapshot, cases, rows = catalog
    row = copy.deepcopy(rows[2])
    row['invocations'][0]['repeat'] = 2
    plan = validate_scenario(row, cases, root, snapshot)
    plan['digest'] = digest(plan)
    calls = []
    def runner(cid, output, backend, timeout, **kwargs):
        calls.append((cid, output, kwargs))
        return dict(status='complete', case_id=cid, identity={'case':cases[cid]})
    result = execute_plan(plan, tmp_path/'run', suite='tileops-v0.1.0', runner=runner)
    assert [r['occurrence'] for r in result['records']] == [0,1,0]
    assert result['records'][2]['inputs']['b']['producer_occurrence'] == 1
    assert all(c[2]['stop_after'] == 'structure' for c in calls)
    assert result['op_latency'] is None
    assert json.loads((tmp_path/'run/result.json').read_text())['status'] == 'completed'
    with pytest.raises(FileExistsError):
        execute_plan(plan, tmp_path/'run', suite='tileops-v0.1.0', runner=runner)


def test_failure_does_not_fake_an_op_result_or_suppress_later_kernel_analysis(catalog, tmp_path):
    root, snapshot, cases, rows = catalog
    plan = validate_scenario(rows[2], cases, root, snapshot)
    plan['digest'] = digest(plan)
    def runner(cid, *args, **kwargs):
        return dict(case_id=cid,status='refused' if 'transpose' in cid else 'partial')
    report = execute_plan(plan,tmp_path/'run',suite='tileops-v0.1.0',analysis='staged',runner=runner)
    assert report['status'] == 'with_gaps'
    assert len(report['records']) == 2
    assert report['op_latency'] is None


def test_actual_primfunc_ports_are_checked_before_capture():
    meta = dict(shape=[2,3],dtype='float16',strides=[3,1],offset=0)
    case = dict(inputs=[dict(name='x',**meta)],outputs=[dict(name='y',**meta)])
    buffers = [NS(name=n,shape=[2,3],dtype='float16',strides=[],elem_offset=0) for n in ('x','y')]
    prim = NS(params=[],buffer_map=dict(enumerate(buffers)))
    validate_built_ports(case,prim)
    buffers[1].shape = [3,2]
    with pytest.raises(ValueError,match='port mismatch'):
        validate_built_ports(case,prim)


def test_worker_cannot_silently_substitute_a_different_case(catalog,tmp_path):
    root,snapshot,cases,rows=catalog
    plan=validate_scenario(rows[0],cases,root,snapshot)
    plan['digest']=digest(plan)
    report=execute_plan(plan,tmp_path/'run',suite='tileops-v0.1.0',runner=lambda *a,**kw:
                        dict(status='complete',identity=dict(case={})))
    assert report['status']=='with_gaps'
    assert report['records'][0]['result']['error']['type']=='InvocationIdentityMismatch'


@pytest.mark.parametrize('corruption', ['missing', 'snapshot', 'catalog'])
def test_completed_worker_requires_matching_plan_provenance(catalog,tmp_path,corruption):
    root,snapshot,cases,rows=catalog
    plan=validate_scenario(rows[0],cases,root,snapshot)
    plan.update(snapshot_id=snapshot['id'], catalog_hashes={'op_scenarios.yaml':'expected'})
    plan['digest']=digest(plan)
    call=plan['invocations'][0]
    identity=dict(case=call['case'],snapshot_id=snapshot['id'],catalog_files=plan['catalog_hashes'])
    if corruption=='missing': identity={}
    if corruption=='snapshot': identity['snapshot_id']='wrong'
    if corruption=='catalog': identity['catalog_files']={}
    report=execute_plan(plan,tmp_path/'run',suite='tileops-v0.1.0',runner=lambda *a,**kw:
                        dict(case_id=call['case_id'],status='complete',identity=identity))
    assert report['status']=='with_gaps'
