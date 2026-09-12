"""Access-view proof contracts, independent of TileLang or a GPU."""
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.model.lowering.cache_access_mapping import map_copy_operand


def fixture(src=(1, 64, 32), dst=(64, 32), operand=(64, 32)):
    expressions = {}

    def access(name, buffer, shape):
        roots = tuple(f'{name}.{i}' for i in range(len(shape)))
        for root in roots:
            expressions[root] = NS(opcode='intimm', literal=0, operand_ids=(), definition_id=None)
        return NS(id=name, buffer_id=buffer, region_shape=shape, index_root_ids=roots)

    accesses = {a.id: a for a in [access('src', 'global', src), access('dst', 'shared', dst),
                                 access('operand', 'shared', operand)]}
    copy = NS(id='copy', kind='copy', primitive_payload=NS(arguments=(
        NS(name='source', semantic_fact_ids=('src',)),
        NS(name='destination', semantic_fact_ids=('dst',)),
    )))
    return {'operand_access_id': 'operand', 'expected_shape': (64, 32),
            'operations': (copy,), 'accesses': accesses, 'global_buffer_ids': frozenset({'global'}),
            'expressions': expressions}


@pytest.mark.parametrize('src,dst,operand,dims', [
    ((64, 32), (64, 32), (64, 32), (0, 1)),
    ((1, 64, 32), (64, 32), (64, 32), (1, 2)),
    ((1, 1, 64, 32), (64, 32), (64, 32), (2, 3)),
    ((64, 32), (1, 64, 32), (1, 64, 32), (0, 1)),
    ((64, 1, 32), (1, 64, 32), (1, 64, 32), (0, 2)),
])
def test_unique_views_keep_global_coordinates(src, dst, operand, dims):
    request = fixture(src, dst, operand)
    result = map_copy_operand(**request)
    assert result.status == 'proved', result
    assert result.source.matrix_dimensions == dims
    assert result.source.index_root_ids == request['accesses']['src'].index_root_ids
    assert result.copy_operation_id == 'copy'


def test_outer_variable_is_preserved_not_used_as_workload_dimension():
    request = fixture()
    request['expressions']['src.0'] = NS(opcode='var:any_name', literal=None, operand_ids=(), definition_id='d1')
    result = map_copy_operand(**request)
    assert result.status == 'proved'
    assert result.source.outer_dimensions == (0,)
    assert result.source.index_root_ids[0] == 'src.0'


@pytest.mark.parametrize('which,shape', [('src', (2, 64, 32)), ('dst', (65, 32)),
                                       ('operand', (64, 33)), ('src', (32, 64))])
def test_inconsistent_extent_is_not_a_squeeze_or_transpose(which, shape):
    request = fixture()
    request['accesses'][which].region_shape = shape
    assert map_copy_operand(**request).status == 'contradiction'


def test_transpose_is_the_explicit_expected_physical_shape():
    request = fixture((1, 32, 64), (32, 64), (32, 64))
    request['expected_shape'] = (32, 64)
    assert map_copy_operand(**request).status == 'proved'


def test_matrix_dimension_of_size_one_is_not_dropped():
    request = fixture((1, 64, 1), (64, 1), (64, 1))
    request['expected_shape'] = (64, 1)
    result = map_copy_operand(**request)
    assert result.status == 'proved'
    assert result.source.matrix_dimensions == (1, 2)
    request = fixture((1, 1, 64), (1, 64), (1, 64))
    request['expected_shape'] = (1, 64)
    assert map_copy_operand(**request).status == 'unresolved'


@pytest.mark.parametrize('copies', [0, 2])
def test_no_unique_copy(copies):
    request = fixture()
    request['operations'] *= copies
    assert map_copy_operand(**request).status == 'unresolved'


@pytest.mark.parametrize('symbolic', [False, True])
def test_matrix_origin_mismatch(symbolic):
    request = fixture()
    request['expressions']['operand.0'] = NS(opcode='var:x' if symbolic else 'intimm',
                                             literal=None if symbolic else 1,
                                             operand_ids=(), definition_id=None)
    assert map_copy_operand(**request).status == ('unresolved' if symbolic else 'contradiction')


@pytest.mark.parametrize('linked', [False, True])
@pytest.mark.parametrize('relation', ['same_constant', 'different_constant', 'same_symbol', 'different_symbol'])
def test_shared_stage_pairing(relation, linked):
    request = fixture((64, 32), (1, 64, 32), (1, 64, 32))
    if 'symbol' in relation:
        for name in ['dst', 'operand']:
            definition = 'd' if relation == 'same_symbol' else name
            request['expressions'][f'{name}.0'] = NS(opcode='var:stage', literal=None,
                                                     operand_ids=(), definition_id=definition)
    elif relation == 'different_constant':
        request['expressions']['operand.0'].literal = 1
    if linked:
        request['pipeline_buffers'] = (NS(id='pipeline', semantic_buffer_ids=('shared',),
                                         evidence_ids=('dst', 'operand'),
                                         producer_phase_ids=('load',), consumer_phase_ids=('mma',)),)
        request['source_phase_ids'] = {'src': ('load',), 'operand': ('mma',)}
    result = map_copy_operand(**request)
    if relation == 'different_constant':
        assert result.status == 'contradiction'
    elif relation == 'different_symbol' and not linked:
        assert result.status == 'unresolved'
    else:
        assert result.status == 'proved'
        if relation == 'different_symbol':
            assert result.assumptions
            assert 'pipeline' in result.evidence_ids
