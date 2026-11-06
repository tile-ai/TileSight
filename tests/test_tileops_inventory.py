from collections import Counter

from tools.tileops_cases.core import load_yaml
from tools.tileops_cases.inventory import audit_catalog, source_inventory
from tools.tileops_cases.suite_registry import suite_root


def test_fixed_release_inventory_has_no_missing_or_duplicate_source_declarations():
    root = suite_root('tileops-v0.1.0')
    result = audit_catalog(root)
    assert result['declarations'] == 396
    assert sum(result['status'].values()) == result['declarations']
    assert result['status']['configured'] == len(result['kernel_cases'])
    assert result['cases'] == sum(map(len, result['kernel_cases'].values()))


def test_pending_declarations_remain_visible_with_traceable_workload_plans():
    root = suite_root('tileops-v0.1.0')
    definitions = load_yaml(root / 'kernels.yaml')['kernels']
    assert any(d['status'] == 'pending_configuration' for d in definitions)
    source = {(d['kernel']['path'], d['kernel']['symbol']): d for d in source_inventory(root)}
    for definition in definitions:
        plan = definition['planning']
        actual = source[(definition['kernel']['path'], definition['kernel']['symbol'])]
        assert plan['reason']
        assert plan['source_line'] == actual['line']
        assert plan['bases'] == actual['bases']
        if 'upstream_workload_candidate' in plan:
            ref = plan['upstream_workload_candidate']
            manifest = load_yaml(root/'sources'/ref['manifest'])
            assert ref['workload'] in manifest[ref['op']]['workloads']
    # These are not silently admitted as source-only fixtures.
    assert Counter(d['status'] for d in definitions)['torch_fallback'] == 6
