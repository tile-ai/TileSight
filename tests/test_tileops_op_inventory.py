import csv
import json

import pytest

from tools.tileops_cases.invocations.inventory import SourceIndex, build_inventory, write_inventory
from tools.tileops_cases.suite_registry import suite_root


@pytest.fixture(scope='module')
def report():
    return build_inventory(suite_root('tileops-v0.1.0'))


def test_release_manifest_is_complete_and_never_implies_scenario_coverage(report):
    rows = report['ops']
    assert len(rows) == len({r['op'] for r in rows}) == 206
    assert report['summary']['configured_cases'] == len(report['cases'])
    assert len(report['cases']) >= 75
    assert report['summary']['reviewed_scenarios'] == 3
    assert not [r for r in rows if r['status'] == 'registration_unresolved']
    reviewed = {p['id'] for p in report['scenarios']}
    assert reviewed == {s for r in rows for s in r['scenario_ids']}
    for row in rows:
        assert (row['status'] == 'scenario_mapped') == bool(row['scenario_ids'])
        for implementation in row['registered_implementations']:
            assert (implementation['status'] == 'configured') == bool(implementation['case_ids'])
            for cid in implementation['case_ids']:
                assert report['cases'][cid]['kernel_id'] == implementation['kernel_id']


def test_canonical_op_inherits_kernel_table_without_relying_on_old_case_label(report):
    rows = {r['op']: r for r in report['ops']}
    row = rows['GQADenseFwdOp']
    assert row['registration_owner']['symbol'] == '_GQADenseFwdOpBase'
    assert 'attention-sliding-f16-s8192' in row['case_ids']
    assert row['status'] == 'kernel_cases_only'
    assert row['registered_implementations'] == rows['GQADenseWithLSEFwdOp']['registered_implementations']
    assert not row['scenario_ids']  # shared registration alone proves no call scenario


def test_composite_delegates_are_listed_without_inventing_order_or_fixtures(report):
    rows = {r['op']: r for r in report['ops']}
    mamba = rows['Mamba2FwdOp']
    assert mamba['status'] == 'composite_pending'
    assert len(mamba['delegates']) == 6
    assert not mamba['registered_implementations']
    assert not mamba['scenario_ids']
    moe = rows['FusedMoESharedExpertFwdOp']
    assert {d['stage'] for d in moe['delegates']} == {'route_select', 'routed_experts', 'shared_expert'}


def test_export_keeps_complete_case_values_and_all_rows(report, tmp_path):
    output = tmp_path / 'list'
    write_inventory(report, output)
    data = json.loads((output / 'op-list.json').read_text(encoding='utf-8'))
    assert data == report
    with (output / 'op-list.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert {r['op'] for r in rows} == {r['op'] for r in report['ops']}
    with pytest.raises(FileExistsError):
        write_inventory(report, output)


def test_source_resolver_is_static_and_rejects_unknown_registration(tmp_path):
    package = tmp_path / 'src/tileops'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('from .defs import Child as Public\n', encoding='utf-8')
    (package / 'defs.py').write_text(
        "raise RuntimeError('must never execute')\n"
        "class K: pass\n"
        "class Base:\n    kernel_types = {'k': K}\n"
        "class Child(Base): pass\n"
        "class Dynamic:\n    kernel_types = make_table()\n", encoding='utf-8')
    index = SourceIndex(tmp_path)
    module, node = index.resolve('tileops', 'Public')
    owner, registrations = index.registrations(module, node)
    assert owner['symbol'] == 'Base'
    assert registrations[0]['kernel']['symbol'] == 'K'
    module, node = index.resolve('tileops.defs', 'Dynamic')
    with pytest.raises(ValueError, match='nonliteral'):
        index.registrations(module, node)


def test_source_registration_follows_c3_not_depth_first(tmp_path):
    package = tmp_path / 'src/tileops'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text(
        "class K: pass\n"
        "class Root:\n    kernel_types = {'root': K}\n"
        "class Left(Root): pass\n"
        "class Right(Root):\n    kernel_types = {'right': K}\n"
        "class Child(Left, Right): pass\n", encoding='utf-8')
    index = SourceIndex(tmp_path)
    module, node = index.resolve('tileops', 'Child')
    owner, registrations = index.registrations(module, node)
    assert owner['symbol'] == 'Right'
    assert registrations[0]['implementation'] == 'right'
