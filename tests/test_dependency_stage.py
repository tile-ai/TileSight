"""Standalone dependency inventory does not claim inferred relations."""
from dataclasses import replace
import json
from types import SimpleNamespace as NS

import pytest

from conftest import needs_tilelang, example_request
from tilesight_for_tilelang import api
from tilesight_for_tilelang.semantics.contracts import (
    SourceRef, StructureResult, OperationSite, AccessDescription, IssuerAnalysis,
    IssuerBinding, WorkGuard, WSStructureGroup)
from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies, dependency_report
from tilesight_for_tilelang.semantics.dependency_pass.contracts import DependencyRelation
from tilesight_for_tilelang.report import write_bundle
from tools.tileops_cases.run import coverage_summary, write_csv
from tools.tileops_cases.dependency_stage import write_ledger


def structure_fixture():
    source = SourceRef(('root', 'statement'))
    nodes = [NS(source=source, occurrence=(i,), context=NS(predicates=()), children=(),
                status='unknown_context' if i else 'interpreted') for i in range(2)]
    root = NS(source=SourceRef(('root',)), occurrence=(), children=tuple(('body', n) for n in nodes))
    sites = tuple(OperationSite(source, (i,), ('value',), 'use:' + str(i), 'call', 'load', None,
        (AccessDescription('input', 'read', 'point', None, 'storage:0', 'view:' + str(i),
                           offsets=(i,), extents=(1,)),),
        (WorkGuard('lazy_branch', 'value', ('condition',), bool(i)),)) for i in range(2))
    bindings = tuple(IssuerBinding(source, (i,), 'issuer:' + str(i), 'context:' + str(i),
                                  'unresolved_context' if i else 'bound') for i in range(2))
    return StructureResult(root, root, issuers=IssuerAnalysis(bindings=bindings), operation_sites=sites,
                           ws_groups=(WSStructureGroup(root.source, (), tuple(nodes), ()),))


def test_inventory_preserves_native_identity_activation_and_distinct_occurrences():
    structure = structure_fixture()
    result = analyze_dependencies(structure)
    report = dependency_report(result)
    assert result.endpoints[0].site is structure.operation_sites[0]
    assert result.endpoints[1].node is structure.normalized_root.children[1][1]
    first, second = report['endpoints']
    assert first['endpoint_id'] != second['endpoint_id']
    assert first['accesses'][0]['storage_ref'] == second['accesses'][0]['storage_ref']
    assert first['accesses'][0]['view_ref'] != second['accesses'][0]['view_ref']
    assert first['accesses'][0]['access_ref'] != second['accesses'][0]['access_ref']
    assert first['guards'][0]['polarity'] is False and second['guards'][0]['polarity'] is True
    assert second['activation_status'] == 'unknown_context'
    assert second['issuer_status'] == 'unresolved_context'
    assert first['event_point'] is None
    assert report['ws_groups'][0]['partitions'][1]['occurrence'] == [1]
    assert report['summary']['coverage_status'] == 'not_assessed'
    assert report['relation_analysis']['execution_status'] == 'not_run'
    assert report['relations'] == []
    json.dumps(report)
    first['name'] = 'changed'
    assert dependency_report(result)['endpoints'][0]['name'] == 'load'


def test_empty_and_unresolved_access_inventory_never_claim_independence():
    structure = structure_fixture()
    empty = dependency_report(analyze_dependencies(replace(structure, operation_sites=())))
    assert empty['summary']['operation_count'] == 0
    assert empty['summary']['coverage_status'] == 'not_assessed'
    site = structure.operation_sites[0]
    site = replace(site, accesses=(replace(site.accesses[0], diagnostics=('unknown_address',)),))
    report = dependency_report(analyze_dependencies(replace(structure, operation_sites=(site,))))
    assert report['summary']['diagnostic_codes'] == {'unknown_address': 1}
    assert report['summary']['coverage_status'] == 'not_assessed'


def test_contract_checks_internal_identity_not_kernel_admission():
    structure = structure_fixture()
    with pytest.raises(ValueError, match='duplicate dependency endpoint'):
        analyze_dependencies(replace(structure, operation_sites=(structure.operation_sites[0],) * 2))
    result = analyze_dependencies(structure)
    ids = [e.endpoint_id for e in result.endpoints]
    relation = DependencyRelation('edge', *ids, 'issue', 'start', 'issue_order',
                                  'same_execution', 'precise', 'test')
    with pytest.raises(ValueError, match='unexecuted'):
        replace(result, relations=(relation,))
    with pytest.raises(ValueError, match='event points'):
        replace(relation, source_point='')
    with pytest.raises(ValueError, match='unknown iteration'):
        replace(relation, iteration_scope='unresolved')
    with pytest.raises(ValueError, match='missing endpoint'):
        replace(result, relation_status='completed', relation_reason='',
                relations=(replace(relation, target='missing'),))


def report_profile():
    return api.Profile('complete', {}, stop_after='dependency',
        structure_report={'summary': {'coverage_status': 'limited', 'issues': [{'reason': 'inherited'}]}},
        dependency_report=dependency_report(analyze_dependencies(structure_fixture())),
        stage_results={'structure': {'execution_status': 'completed'},
                       'dependencies': {'execution_status': 'completed'}})


def test_payload_and_bundle_are_stage_only(tmp_path):
    profile = report_profile()
    payload = profile.payload()
    assert payload['analysis_scope'] == 'dependency'
    assert payload['passes']['dependencies']['execution_status'] == 'completed'
    assert 'dependency' not in payload['passes']
    for stage in ('workload', 'aggregation', 'semantics', 'program', 'analysis'):
        assert payload['passes'][stage]['execution_status'] == 'not_run'
    assert set(write_bundle(profile, tmp_path)) == {'json', 'html', 'markdown'}
    for suffix in ('html', 'md', 'json'):
        content = (tmp_path / ('report.' + suffix)).read_text(encoding='utf-8')
        assert 'not_assessed' in content and 'dependency_inference_not_implemented' in content
    assert not (tmp_path/'trace.perfetto.json').exists()


def test_cli_stage_stop_and_entry_failure(tmp_path, monkeypatch, capsys):
    from tilesight_for_tilelang import cli
    seen = []
    def profile(*args, **kwargs):
        seen.append(kwargs['stop_after'])
        return report_profile()
    monkeypatch.setattr(cli, 'profile_source_file', profile)
    assert cli.main(['kernel.py:kernel', '--target', 'sm_90a', '--stop-after', 'dependency',
                     '--output', str(tmp_path/'result.json')]) == 0
    assert seen == ['dependency'] and 'not_assessed' in capsys.readouterr().out
    payload = api.profile_request(api.KernelRequest('/missing/kernel.py', 'kernel'), stop_after='dependency').payload()
    assert payload['passes']['entry']['execution_status'] == 'failed'
    assert payload['passes']['dependencies']['execution_status'] == 'not_run'
    assert payload['dependency'] is None


def test_ledger_and_csv_do_not_count_inventory_as_coverage(tmp_path):
    rows = []
    for coverage, relation in [('not_assessed', 'not_run'), ('complete', 'completed'), ('limited', 'completed')]:
        rows.append(dict(case_id=coverage, op='TestOp', kernel='kernel', status='complete',
                         passes={'dependencies': {'execution_status': 'completed'}},
                         dependency={'coverage_status': coverage, 'relation_analysis': {'execution_status': relation}},
                         structure={'issues': [{'reason': 'inherited'}]}, report_status='completed'))
    for stage in ('entry', 'capture', 'structure', 'dependencies'):
        rows.append(dict(case_id=stage, op='TestOp', kernel='kernel', status='failed',
                         passes={stage: {'execution_status': 'failed'}}))
    rows += [dict(case_id='timeout', op='TestOp', kernel='kernel', status='failed', stage='timeout')]
    rows[0]['report_status'] = 'failed'
    counts = coverage_summary(rows, 'dependency')
    assert counts['outcomes'] == dict(dependency_not_assessed=1, dependency_complete=1, dependency_limited=1,
        entry_or_capture_failed=2, structure_failed=1, dependency_failed=1, timeout=1)
    assert counts['report_failures'] == 1
    assert counts['inherited_context_reasons'] == {'inherited': 3}
    write_ledger(rows, tmp_path/'coverage.md', counts)
    write_csv(rows, tmp_path/'coverage.csv')
    assert 'dependency_not_assessed' in (tmp_path/'coverage.md').read_text()
    assert 'relation_execution' in (tmp_path/'coverage.csv').read_text()


def test_fake_structure_entry_keeps_inherited_issues_and_failure_attribution(monkeypatch):
    from tilesight_for_tilelang.capture import Capture, DeviceFacts
    from tilesight_for_tilelang.semantics import context, structure, structure_pass, dependency_pass
    from tilesight_for_tilelang.semantics import branch_selection
    source = structure_fixture()
    prim = NS(body=object())
    monkeypatch.setattr(api, 'capture', lambda *a, **kw:
        Capture(prim, DeviceFacts('test', (1, 1, 1), (128, 1, 1), 0, ()), 'sm_90a', (), ()))
    monkeypatch.setattr(structure, 'extract_structure', lambda body: source.raw_root)
    monkeypatch.setattr(structure_pass, 'syntax_report', lambda tree: {'test': 'raw'})
    monkeypatch.setattr(structure_pass, 'normalize_structure', lambda *a: source)
    # This unit isolates failure attribution, not native selection. The actual
    # SelectedStructureResult identity is asserted in test_branch_selection.
    monkeypatch.setattr(branch_selection, 'select_branches', lambda value: value)
    monkeypatch.setattr(branch_selection, 'branch_selection_report', lambda value:
        dict(summary={'coverage_status': 'complete', 'issues': []}, selections=[]))
    monkeypatch.setattr(structure_pass, 'structure_report', lambda result:
        dict(summary={'coverage_status': 'complete', 'issues': []}))
    monkeypatch.setattr(context, 'input_context', lambda *a, **kw: (None, {}, [('provided_input_gap', 'test')]))
    profile = api.profile_primfunc(prim, stop_after='dependency')
    assert profile.status == 'complete', profile.refusal
    assert profile.dependency_report['inherited_context']['structure_coverage_status'] == 'limited'
    assert profile.dependency_report['inherited_context']['input_issues'][0]['code'] == 'provided_input_gap'
    def fail(*args, **kwargs):
        raise RuntimeError('test dependency failure')
    monkeypatch.setattr(dependency_pass, 'analyze_dependencies', fail)
    failed = api.profile_primfunc(prim, stop_after='dependency')
    assert failed.status == 'failed'
    assert failed.stage_results['structure']['execution_status'] == 'completed'
    assert failed.stage_results['dependencies']['execution_status'] == 'failed'
    assert failed.dependency_report is None
    assert failed.refusal['code'] == 'DEPENDENCIES_STAGE_ERROR'
    monkeypatch.setattr(structure_pass, 'normalize_structure', fail)
    upstream = api.profile_primfunc(prim, stop_after='dependency')
    assert upstream.stage_results['structure']['execution_status'] == 'failed'
    assert 'dependencies' not in upstream.stage_results
    assert upstream.dependency_report is None


def test_worker_keeps_summary_when_bundle_fails(tmp_path, monkeypatch):
    from tools.tileops_cases import run
    from tilesight_for_tilelang import report
    monkeypatch.setattr(run, 'find_case', lambda *args: ({}, {}))
    monkeypatch.setattr(run, 'build_source', lambda *args: (None, NS(script=lambda: 'test')))
    monkeypatch.setattr(run, 'identity', lambda *args: {'test': 'identity'})
    monkeypatch.setattr(run, 'profile_case', lambda *a, **kw: report_profile())
    def fail(*args, **kwargs):
        raise OSError('test bundle failure')
    monkeypatch.setattr(report, 'write_bundle', fail)
    assert run.model_worker(NS(case='test', output=tmp_path, tilesight_source_root=None, stop_after='dependency')) == 2
    row = json.loads((tmp_path/'result.json').read_text())
    assert row['report_status'] == 'failed' and row['analysis_status'] == 'complete'
    assert row['dependency']['coverage_status'] == 'not_assessed'
    assert coverage_summary([row], 'dependency')['outcomes'] == {'dependency_not_assessed': 1}


def test_dependency_option_reaches_isolated_worker(tmp_path, monkeypatch):
    from tools.tileops_cases import run
    calls = []
    def launch(command, **kwargs):
        calls.append(command)
        attempt = command[command.index('--attempt')+1]
        (tmp_path/'result.json').write_text(json.dumps(dict(attempt=attempt, status='complete', analysis_scope='dependency')))
    monkeypatch.setattr(run.subprocess, 'run', launch)
    assert run.run_isolated('test', tmp_path, None, 30, 'dependency')['analysis_scope'] == 'dependency'
    assert calls[0][-2:] == ['--stop-after', 'dependency']


def test_background_and_single_case_cli_preserve_dependency_selection(tmp_path, monkeypatch, capsys):
    from tools.tileops_cases import background, run
    commands = []
    monkeypatch.setattr(background, 'provenance', lambda _: {})
    monkeypatch.setattr(background.subprocess, 'Popen', lambda command, **kw: commands.append(command) or NS(pid=1))
    background.start(NS(output=tmp_path/'scan', jobs=1, timeout=30, tilesight_source_root=None,
                        case=['abs-regcopy-bf16-67108864'], stop_after='dependency'))
    assert commands[0][commands[0].index('--stop-after')+1] == 'dependency'
    capsys.readouterr()
    report = report_profile().dependency_report['summary']
    monkeypatch.setattr(run, 'run_isolated', lambda *args:
                        dict(case_id='test', status='complete', analysis_scope='dependency', dependency=report))
    assert run.main(['model', '--case', 'test', '--stop-after', 'dependency', '--output', str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)['dependency']['coverage_status'] == 'not_assessed'


@needs_tilelang
@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_primary_dependency_public_entry(name, monkeypatch, tmp_path):
    from tilesight_for_tilelang.semantics import workload
    def forbidden(*args, **kwargs):
        raise AssertionError('dependency stage invoked a different analysis path')
    monkeypatch.setattr(api, 'translate', forbidden)
    monkeypatch.setattr(api.backend, 'load', forbidden)
    monkeypatch.setattr(workload, 'extract_operation_work', forbidden)
    profile = api.profile_request(example_request(name), stop_after='dependency')
    payload = profile.payload()
    assert profile.status == 'complete', payload['refusal']
    assert payload['dependency']['endpoints']
    assert payload['dependency']['access_queries']['execution_status'] == 'completed'
    assert payload['dependency']['access_queries']['accesses']
    query_results = payload['dependency']['access_queries']['queries']['results']
    assert query_results
    assert not any('query_child_path_invalid' in r['reasons'] for r in query_results)
    ordinary = payload['dependency']['ordinary']
    if name in ('gemm', 'gqa'):
        assert ordinary['routing']['status'] == 'skipped_ws'
        assert payload['dependency']['relation_analysis']['execution_status'] == 'not_run'
        assert payload['passes']['dependencies']['coverage_status'] == 'not_assessed'
    else:
        assert ordinary['routing']['status'] == 'ordinary'
        assert payload['dependency']['relation_analysis']['execution_status'] == 'completed'
        assert ordinary['scopes']
    assert payload['passes']['workload']['execution_status'] == 'not_run'
    assert profile.estimate is None
    if name in ('gemm', 'gqa'):
        assert any(p['status'] == 'thread_partition' for p in payload['dependency']['thread_partitions'])
        assert any(e['issuer_ref'] not in (None, 'issuer:cta') for e in payload['dependency']['endpoints'])
    assert len(payload['dependency']['ws_groups']) == len(payload['structure']['ws_groups'])
    assert set(write_bundle(profile, tmp_path)) == {'json', 'html', 'markdown'}
