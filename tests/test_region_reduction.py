from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import assemble_pipeline_output
"""Canonical A: reconstructible loop compression without dependency inference."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest

from test_region_layout import node, analysis
from tilesight_for_tilelang.semantics.scheduling_plan.composition import (
    reduce_regions, reduction_report, validate_reduction)


def test_nested_chains_keep_headers_and_opaque_p2_bodies():
    inner = node('k', 'serial_loop', (('body', node('work', ops=('w',))),), ('kh',))
    body = node('body', 'sequence', (('0', node('a', ops=('a',))), ('1', inner),
                                   ('2', node('b', ops=('b',)))))
    outer = node('j', 'serial_loop', (('body', body),), ('jh',))
    root = node('root', 'sequence', (('0', node('prepare', ops=('p',))), ('1', outer),
                                   ('2', node('finish', ops=('f',)))))
    p2 = analysis(root, (inner,))
    result = reduce_regions(assemble_pipeline_output(p2))
    assert result.pipeline_output.execution is p2.execution
    chain = result.chains[result.root_chain]
    assert [i.kind for i in chain.items] == ['operations', 'operations', 'loop_boundary', 'operations']
    assert [i.instance_ids for i in chain.items] == [('p',), ('jh',), (), ('f',)]
    j, k = result.loops['loop:j'], result.loops['loop:k']
    assert k.parent_loop == j.loop_id and k.p2_scope_ref == 'k' and k.body_chain is None
    assert k.body_instance_ids == ('w',)
    assert [i.instance_ids for i in result.chains[j.body_chain].items] == [('a',), ('kh',), (), ('b',)]
    assert next(o for o in result.ownership if o.instance_id == 'w').placement == 'p2_body'
    assert len(result.ownership) == len(p2.execution.instances)
    assert {r.node_id for r in result.reductions} == {'root','prepare','j','body','a','k','work','b','finish'}
    assert next(r for r in result.reductions if r.node_id == 'body').child_roles == (('0','a'),('1','k'),('2','b'))
    assert validate_reduction(result)


@pytest.mark.parametrize('kind,field', [('participant_group','participation'), ('guarded_group','execution_condition')])
def test_single_live_arm_becomes_context_without_losing_unknown_guard(kind,field):
    loop = node('loop','serial_loop',(('body',node('op',ops=('op',))),))
    predicate = NS(status='unresolved', value=None)
    root = node('if',kind,(('then',loop),('else',node('empty'))),('condition',))
    setattr(root.original,field,predicate)
    result = reduce_regions(assemble_pipeline_output(analysis(root,(loop,))))
    assert not result.groups
    assert [i.kind for i in result.chains[result.root_chain].items] == ['operations','loop_boundary']
    loop_record = result.loops['loop:loop']
    assert getattr(result.contexts[loop_record.context_refs[-1]],field) is predicate
    assert any(r.node_id=='empty' and r.action=='empty_structure' for r in result.reductions)


def test_participant_replicas_keep_independent_p2_scopes_and_complete_variant_chains():
    loops = tuple(node('k'+str(i),'serial_loop',(('body',node('w'+str(i),ops=('w'+str(i),))),)) for i in range(2))
    variants = tuple(node('v'+str(i),'sequence',(('0',node('p'+str(i),ops=('p'+str(i),))),
                            ('1',loop),('2',node('f'+str(i),ops=('f'+str(i),))))) for i,loop in enumerate(loops))
    for i,v in enumerate(variants):
        v.original.context = NS(participants=('thread',i*32),predicates=('captured',))
    root = node('participants','participant_group',tuple(('then',v) for v in variants))
    result = reduce_regions(assemble_pipeline_output(analysis(root,loops)))
    assert [i.kind for i in result.chains[result.root_chain].items] == ['group_boundary']
    group, = result.groups.values()
    assert group.composition == 'unordered_participant_variants'
    assert [v.ordinal for v in group.variants] == [0,1]
    for v in group.variants:
        assert [i.kind for i in result.chains[v.chain_ref].items] == ['operations','loop_boundary','operations']
        c=result.contexts[v.context_ref]
        assert c.child_node_id=='v'+str(v.ordinal)
        assert c.participants==('thread',v.ordinal*32) and c.predicates==('captured',)
    assert {l.p2_scope_ref for l in result.loops.values()} == {'k0','k1'}
    assert len(result.ownership) == 6


def test_same_source_sequential_loops_are_not_participant_variants():
    a = node('a','serial_loop',(('body',node('wa',ops=('a',))),))
    b = replace(node('b','serial_loop',(('body',node('wb',ops=('b',))),)),source=a.source)
    root = node('root','sequence',(('0',a),('1',b)))
    result = reduce_regions(assemble_pipeline_output(analysis(root,(a,b))))
    assert not result.groups
    assert [i.target_ref for i in result.chains[result.root_chain].items] == ['loop:a','loop:b']


def test_loop_free_groups_and_operand_order_remain_original_bundles():
    root = node('g','participant_group',(('then',node('a',ops=('a',))),('else',node('b',ops=('b',)))))
    result = reduce_regions(assemble_pipeline_output(analysis(root)))
    item, = result.chains[result.root_chain].items
    assert item.source_node is root and item.instance_ids == ('a','b')
    assert all(r.action=='operation_tree_bundle' for r in result.reductions)


def test_deferred_and_inactive_bodies_keep_ownership_without_opening():
    ws = node('ws','deferred_region',(('body',node('w',ops=('w',))),))
    dead = node('dead','excluded',(('body',node('d',ops=('d',))),))
    root = node('root','sequence',(('0',ws),('1',dead)))
    result = reduce_regions(assemble_pipeline_output(analysis(root)))
    assert [i.kind for i in result.chains[result.root_chain].items] == ['deferred','inactive']
    assert {o.placement for o in result.ownership} == {'deferred','inactive'}
    assert reduction_report(result)['summary']['deferred_region_count']==1


def test_no_instance_still_keeps_loop_and_immutable_records():
    result = reduce_regions(assemble_pipeline_output(analysis(node('loop','serial_loop'))))
    assert len(result.loops)==1 and not result.ownership
    assert result.chains[result.loops['loop:loop'].body_chain].items == ()
    with pytest.raises(TypeError): result.loops['new'] = None


def test_empty_participant_loop_variants_keep_explicit_domains_in_report():
    loops = (node('a','serial_loop'),node('b','serial_loop'))
    for i,loop in enumerate(loops):
        loop.original.context = NS(participants=('tx',i*32),predicates=('leader',))
    root=node('leaders','participant_group',tuple(('then',loop) for loop in loops))
    result=reduce_regions(assemble_pipeline_output(analysis(root,loops)));report=reduction_report(result)
    group,=report['groups'].values()
    assert [report['contexts'][v['context_ref']]['participants'] for v in group['variants']] == [['tx',0],['tx',32]]
    assert len(report['loops'])==2 and not result.ownership


def test_reference_audit_rejects_wrong_parent_and_missing_scope_inventory():
    loop = node('k','serial_loop',(('body',node('w',ops=('w',))),))
    p2=analysis(loop,(loop,)); result=reduce_regions(assemble_pipeline_output(p2))
    bad=replace(result,loops={'loop:k':replace(result.loops['loop:k'],parent_loop='foreign')})
    with pytest.raises(ValueError,match='reconstruction'):validate_reduction(bad)
    with pytest.raises(ValueError,match='outside inventory'):
        reduce_regions(assemble_pipeline_output(replace(p2,outside_instances=p2.execution.instances)))
