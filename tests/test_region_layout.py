"""P3-A containment/ownership contracts, independent of inference and backend."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest

from tilesight_for_tilelang.semantics.scheduling_plan.contracts import (
    ExecutionNode, ExecutionStructure, OperationInstance)
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_contracts import (
    PipelineAnalysis, PipelineRelations, ScopeBinding)
from tilesight_for_tilelang.semantics.scheduling_plan.composition import partition_regions


def node(name, kind='operation', children=(), ops=(), syntax=None):
    return ExecutionNode(name, kind, name, (), children, ops,
                         original=NS(syntax=NS(kind=syntax or kind), loop=None))


def walk(root):
    yield root
    for _, child in root.children:
        yield from walk(child)


def analysis(root, selected=()):
    instances = tuple(OperationInstance(op, op, n.node_id, None) for n in walk(root) for op in n.operations)
    bindings = tuple(ScopeBinding(n.node_id, 'innermost_serial',
                                 tuple(op for _, child in n.children for c in walk(child) for op in c.operations),
                                 n.operations) for n in selected)
    body = {op for b in bindings for op in b.body_instance_ids}
    execution = ExecutionStructure('test', None, root, (), (), instances=instances)
    return PipelineAnalysis(execution, tuple(PipelineRelations(n) for n in selected),
                            outside_instances=tuple(i for i in instances if i.instance_id not in body),
                            scope_bindings=bindings)


def test_containment_precedes_partition_and_preserves_header_execution():
    inner = node('k', 'serial_loop', (('body', node('work', ops=('w',))),), ('kh',))
    body = node('body', 'sequence', (('0', node('a', ops=('a',))), ('1', inner),
                                   ('2', node('b', ops=('b',)))))
    outer = node('j', 'serial_loop', (('body', body),), ('jh',))
    root = node('root', 'sequence', (('0', node('prepare', ops=('p',))), ('1', outer),
                                   ('2', node('finish', ops=('f',)))))
    result = partition_regions(analysis(root, (inner,)))
    assert [c.kind for _, c in result.root.children] == ['segment', 'outer_loop', 'segment']
    nested = result.root.children[1][1].children[0][1]
    assert [c.kind for _, c in nested.children] == ['segment', 'analyzed_loop', 'segment']
    assert [n.source_node.node_id for n in walk(result.root) if n.kind == 'outer_loop'] == ['j']
    assert [s.enclosing_loop_ids for s in result.segments] == [(), ('j',), ('j',), ()]
    ownership = {i.instance_id: (i.owner_id, i.placement) for i in result.ownership}
    assert ownership['w'] == ('region:k', 'p2_body')
    assert ownership['kh'] == ('region:k', 'loop_header')
    assert ownership['jh'] == ('region:j', 'loop_header')
    assert len(ownership) == 7
    assert {s.parent_region_id for s in result.segments} <= {n.region_id for n in walk(result.root)}


@pytest.mark.parametrize('kind', ['participant_group', 'guarded_group', 'element_domain', 'sequence'])
def test_group_with_loops_keeps_roles_and_local_placement(kind):
    left = node('left', 'serial_loop', (('body', node('a', ops=('a',))),))
    right = node('right', 'serial_loop', (('body', node('b', ops=('b',))),))
    root = node('group', kind, (('then', left), ('else', right)), ('predicate',), syntax='let')
    result = partition_regions(analysis(root, (left, right)))
    assert result.root.kind == 'group'
    assert [(r, c.kind) for r, c in result.root.children] == [('then', 'analyzed_loop'), ('else', 'analyzed_loop')]
    assert result.root.local_instance_ids == ('predicate',)
    assert not result.segments
    assert len(result.ownership) == 3


def test_no_loop_preserves_operand_group_and_ws_is_boundary():
    operands = node('add', 'sequence', (('lhs', node('x', ops=('x',))),
                                      ('rhs', node('y', ops=('y',)))), syntax='store')
    p2 = analysis(operands)
    result = partition_regions(p2)
    assert result.root.kind == 'segment'
    assert result.segments[0].body[0][1] is operands
    assert result.segments[0].parent_region_id is None
    deferred = node('ws', 'deferred_region', ops=('wsop',))
    root = node('root', 'sequence', (('a', operands), ('ws', deferred), ('b', node('z', ops=('z',)))))
    result = partition_regions(analysis(root))
    assert [c.kind for _, c in result.root.children] == ['segment', 'deferred', 'segment']
    assert next(o for o in result.ownership if o.instance_id == 'wsop').placement == 'deferred'


def test_foreign_p2_ownership_is_not_silently_accepted():
    loop = node('k', 'serial_loop', (('body', node('a', ops=('a',))),))
    p2 = analysis(loop, (loop,))
    with pytest.raises(ValueError, match='outside inventory'):
        partition_regions(replace(p2, outside_instances=p2.execution.instances))


def test_transparent_nested_sequence_does_not_split_maximal_segments():
    loop = node('k', 'serial_loop', (('body', node('work', ops=('w',))),))
    nested = node('nested', 'sequence', (('0', node('b', ops=('b',))),
                   ('1', loop), ('2', node('c', ops=('c',)))))
    root = node('root', 'sequence', (('0', node('a', ops=('a',))),
                 ('1', nested), ('2', node('d', ops=('d',)))))
    result = partition_regions(analysis(root, (loop,)))
    assert [c.kind for _, c in result.root.children] == ['segment', 'analyzed_loop', 'segment']
    assert [s.instance_ids for s in result.segments] == [('a', 'b'), ('c', 'd')]
    assert [r for r, _ in result.segments[0].body] == ['0', '1/0']
    assert len(result.ownership) == 5


def test_empty_tree_preserves_structure_without_pipeline_candidate():
    root = node('root', 'participant_group', (('then', node('yes')), ('else', node('no'))))
    result = partition_regions(analysis(root))
    assert result.root.kind == 'empty' and result.root.source_node is root
    assert [role for role, _ in result.root.children] == ['then', 'else']
    assert not result.segments and not result.ownership


def test_empty_run_keeps_all_sources_and_nonempty_run_keeps_empty_children():
    loop = node('loop', 'serial_loop', (('body', node('work', ops=('work',))),))
    root = node('root', 'sequence', (('0', node('a')), ('1', node('b')), ('2', loop),
                                   ('3', node('condition', ops=('compare',))), ('4', node('gap')),
                                   ('5', node('sync', ops=('barrier',)))))
    result = partition_regions(analysis(root, (loop,)))
    assert [c.kind for _, c in result.root.children] == ['empty', 'analyzed_loop', 'segment']
    empty = result.root.children[0][1]
    assert [(r, c.source_node.node_id) for r, c in empty.children] == [('0', 'a'), ('1', 'b')]
    segment, = result.segments
    assert segment.instance_ids == ('compare', 'barrier')
    assert [c.node_id for _, c in segment.body] == ['condition', 'gap', 'sync']
    assert len({n.region_id for n in walk(result.root)}) == len(list(walk(result.root)))


@pytest.mark.parametrize('kind, expected', [('serial_loop', 'outer_loop'),
    ('deferred_region', 'deferred'), ('excluded', 'inactive')])
def test_no_instance_does_not_erase_execution_boundaries(kind, expected):
    root = node('boundary', kind)
    result = partition_regions(analysis(root))
    assert result.root.kind == expected
    assert not result.segments
