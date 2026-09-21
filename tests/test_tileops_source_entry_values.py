"""Fixed-suite entry comparison survives public KernelEntry freezing."""
import copy
from unittest.mock import patch

import pytest

from tilesight_for_tilelang.contracts.core import KernelEntry
from tools.tileops_cases import core, source_entry


def frozen_arguments(case_id, values):
    return dict(KernelEntry(
        file=source_entry.__file__, function='source_case',
        factory_args={'case_id': case_id, **values},
    ).factory_args)


VALUES = {
    'positions': {'kind': 'tensor', 'shape': [2], 'values': [0, 1]},
    'length': 2,
    'causal': True,
}


def test_frozen_nested_values_and_reordered_mapping_use_original_builder():
    case = {'id': 'fixed', 'input_values': copy.deepcopy(VALUES)}
    reordered = dict(reversed(list(VALUES.items())))
    reordered['positions'] = dict(reversed(list(VALUES['positions'].items())))
    prim = object()
    with patch('tools.tileops_cases.run.find_case', return_value=(case, {})), \
         patch.object(core, 'build_source', return_value=(None, prim)) as build:
        assert source_entry.source_case(**frozen_arguments('fixed', reordered)).prim_func is prim
        build.assert_called_once_with(case)
    assert case['input_values'] == VALUES


@pytest.mark.parametrize('path,replacement', [
    (('positions', 'shape'), [1, 2]),
    (('positions', 'values'), [0, 2]),
    (('positions', 'values'), [1, 0]),
    (('positions', 'values'), [0]),
    (('positions', 'kind'), 'uniform_tensor'),
    (('positions', 'shape'), [2.0]),
    (('length',), True),
    (('length',), '2'),
    (('causal',), 1),
])
def test_changed_content_is_rejected_before_builder(path, replacement):
    supplied = copy.deepcopy(VALUES)
    node = supplied
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = replacement
    case = {'id': 'fixed', 'input_values': VALUES}
    with patch('tools.tileops_cases.run.find_case', return_value=(case, {})), \
         patch.object(core, 'build_source') as build:
        with pytest.raises(ValueError, match='differ from the fixed suite'):
            source_entry.source_case(**frozen_arguments('fixed', supplied))
        build.assert_not_called()


@pytest.mark.parametrize('extra', [False, True])
def test_field_set_must_match(extra):
    supplied = copy.deepcopy(VALUES)
    if extra:
        supplied['positions']['unexpected'] = 0
    else:
        del supplied['positions']['shape']
    with patch('tools.tileops_cases.run.find_case', return_value=({'input_values': VALUES}, {})), \
         patch.object(core, 'build_source') as build:
        with pytest.raises(ValueError, match='differ from the fixed suite'):
            source_entry.source_case(**frozen_arguments('fixed', supplied))
        build.assert_not_called()


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), object()])
def test_invalid_direct_values_never_reach_builder(value):
    with patch('tools.tileops_cases.run.find_case', return_value=({'input_values': {'x': 0}}, {})), \
         patch.object(core, 'build_source') as build:
        with pytest.raises(TypeError):
            source_entry.source_case('fixed', x=value)
        build.assert_not_called()


def test_all_registered_cases_survive_freezing_without_building_kernels():
    suite = core.load_yaml(core.ROOT / 'cases.yaml')
    for case in suite['cases']:
        prim = object()
        with patch('tools.tileops_cases.run.find_case', return_value=(case, {})), \
             patch.object(core, 'build_source', return_value=(None, prim)) as build:
            assert source_entry.source_case(**frozen_arguments(
                case['id'], case.get('input_values', {}),
            )).prim_func is prim, case['id']
            build.assert_called_once_with(case)
