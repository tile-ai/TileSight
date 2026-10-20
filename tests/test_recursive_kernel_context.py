"""Kernel wrapper entry, not participant dependency or latency acceptance."""

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import (
    interpret, leaves, precedes, root_domain)
from tilesight_for_tilelang.semantics.dependencies.choices import selected_summary

t = tvm.tirx


def nodes(node):
    yield node
    for _,child in node.children:
        yield from nodes(child)


def block(body=None, **kwargs):
    return t.SBlock([],[],[],'root',body if body is not None else t.Evaluate(1),**kwargs)


def realize(body, predicate=True):
    return t.SBlockRealize([],t.const(predicate,'bool'),body)


def binding(var, tag, count, body):
    iv=t.IterVar(tvm.ir.Range(0,count),var,t.IterVar.ThreadIndex,tag)
    return t.AttrStmt(iv,'thread_extent',count,body)


def parse(stmt, context=None):
    return interpret(extract_structure(stmt),lambda n,d:(n.source,),domain=root_domain(context))


def test_plain_blocks_keep_source_allocation_identity_and_sequence_order():
    allocation=t.decl_buffer((8,),'float32',scope='shared',name='scratch')
    source=extract_structure(realize(block(t.SeqStmt([t.Evaluate(1),t.Evaluate(2)]),
                                           alloc_buffers=[allocation])))
    result=interpret(source,lambda n,d:(n.source,))
    assert result.syntax is source
    inner=result.children[0][1]
    assert inner.syntax is source.child('block')
    assert inner.syntax.attribute('alloc_buffers')[0].same_as(allocation)
    assert not [g for n in nodes(result) for g in n.gaps]
    left,right=tuple(leaves(result))
    assert bool(int(precedes(left,right,{},{})))
    # Traversal is not a promise of block allocation/transfer closure.
    assert not selected_summary(result).complete


@pytest.mark.parametrize('predicate',[False,True])
def test_constant_realization_controls_leaf_execution(predicate):
    result=parse(realize(block(),predicate))
    assert len(tuple(leaves(result)))==int(predicate)
    assert len(tuple(nodes(result)))==3


def test_symbolic_realization_retains_gap_without_running_children():
    pred=t.Var('p','bool')
    result=parse(t.SBlockRealize([],pred,block()))
    assert result.gaps==('block_predicate_not_interpreted',)
    assert not tuple(leaves(result))
    assert result.children[0][1].syntax is not None


@pytest.mark.parametrize('reason',['init','iterator','alias','annotation'])
def test_block_execution_semantics_are_not_silently_erased(reason):
    kwargs={}
    if reason=='init': kwargs['init']=t.Evaluate(0)
    if reason=='alias':
        a=t.decl_buffer((8,),'float32',name='a')
        view=t.decl_buffer((8,),'float32',name='v')
        kwargs['match_buffers']=[t.MatchBufferRegion(view,t.BufferRegion(a,[tvm.ir.Range(0,8)]))]
    if reason=='annotation': kwargs['annotations']={'layout_map':{},'unknown_execution_rule':1}
    b=block(**kwargs)
    if reason=='iterator':
        v=t.Var('v','int32')
        b=t.SBlock([t.IterVar(tvm.ir.Range(0,8),v,t.IterVar.DataPar,'')],[],[],'iter',t.Evaluate(v))
    result=parse(b if reason=='iterator' else realize(b))
    assert any(n.gaps for n in nodes(result))
    assert not tuple(leaves(result))


def test_iterator_realization_is_not_a_plain_wrapper():
    v=t.Var('v','int32')
    b=t.SBlock([t.IterVar(tvm.ir.Range(0,8),v,t.IterVar.DataPar,'')],[],[],'iter',t.Evaluate(v))
    result=parse(t.SBlockRealize([t.IntImm('int32',0)],t.const(True,'bool'),b))
    assert result.gaps==('block_iterator_binding_not_interpreted',)
    assert not tuple(leaves(result))


def test_known_block_metadata_is_retained_and_deferred_not_consumed():
    barrier=t.decl_buffer((2,),'uint64',scope='shared',name='barriers')
    result=parse(realize(block(alloc_buffers=[barrier],annotations={
        'layout_map':{},'barrier_init':{barrier:[32,32]}})))
    inner=result.children[0][1]
    assert set(inner.gaps)=={'block_effect_deferred:layout_map','block_effect_deferred:barrier_init'}
    assert len(tuple(leaves(result)))==1
    table=inner.syntax.attribute('annotations')['barrier_init']
    assert next(iter(table)).same_as(barrier)
    assert tuple(map(int,table[barrier]))==(32,32)
    assert not selected_summary(result).complete


@pytest.mark.parametrize('selection,expected',[
    (None,(0,8)),((2,1),(2,1)),((2,3),(2,3)),((-2,4),(0,2)),
    ((7,4),(7,1)),((9,1),None),((-3,1),None),((2,0),None)])
def test_cta_range_selection_intersects_without_expanding(selection,expected):
    bx,tx=t.Var('bx','int32'),t.Var('tx','int32')
    ctx=ExpressionContext({})
    if selection is not None: ctx.bind_range(bx,tvm.ir.Range.from_min_extent(*selection))
    stmt=binding(bx,'blockIdx.x',8,binding(tx,'threadIdx.x',128,t.Evaluate(1)))
    result=parse(stmt,ctx)
    items=tuple(leaves(result))
    if expected is None:
        assert not items
    else:
        item=items[0]
        a=item.domain.axes[0]
        assert (a.execution,a.start,a.extent,a.physical_tag)==('coherent_parameter',0,8,'blockIdx.x')
        bounds=item.domain.expression_context.ranges[bx]
        assert (int(bounds.min),int(bounds.extent))==expected
        assert item.measure.logical_elements==1 and item.measure.physical_threads==128
        assert not item.measure.gaps
    assert (tuple(ctx.ranges)==() if selection is None else
            (int(ctx.ranges[bx].min),int(ctx.ranges[bx].extent))==selection)
    assert tx not in ctx.ranges


@pytest.mark.parametrize('value,selection,expected',[(3,None,True),(9,None,False),
    (3,(2,3),True),(3,(5,2),False)])
def test_cta_constant_and_range_selection_must_agree(value,selection,expected):
    bx=t.Var('bx','int32')
    ctx=ExpressionContext({bx:value})
    if selection is not None: ctx.bind_range(bx,tvm.ir.Range.from_min_extent(*selection))
    result=parse(binding(bx,'blockIdx.x',8,t.Evaluate(1)),ctx)
    items=tuple(leaves(result))
    assert bool(items)==expected
    if items:
        bounds=items[0].domain.expression_context.ranges[bx]
        assert (int(bounds.min),int(bounds.extent))==(value,1)


def test_cta_membership_prevents_source_order_across_blocks():
    bx=t.Var('bx','int32')
    result=parse(binding(bx,'blockIdx.x',8,t.SeqStmt([t.Evaluate(1),t.Evaluate(2)])))
    a,b=tuple(leaves(result))
    assert bool(int(precedes(a,b,{bx:2},{bx:2})))
    assert not bool(int(precedes(a,b,{bx:2},{bx:3})))


def test_duplicate_cta_tags_are_not_independent_grid_axes():
    a,b=t.Var('a','int32'),t.Var('b','int32')
    result=parse(binding(a,'blockIdx.x',8,binding(b,'blockIdx.x',8,t.Evaluate(1))))
    assert not tuple(leaves(result))
    assert any('duplicate_physical_axis' in n.gaps for n in nodes(result))


@pytest.mark.parametrize('value',[None,-1,3])
def test_assumption_only_passes_when_proven_true(value):
    n=t.Var('n','int32')
    ctx=ExpressionContext({} if value is None else {n:value})
    result=parse(t.AttrStmt(n>0,'tl.assume',t.StringImm('positive shape'),t.Evaluate(1)),ctx)
    assert bool(tuple(leaves(result)))==(value==3)
    if value!=3: assert result.gaps==('attribute_condition_not_interpreted:tl.assume',)
    assert not ctx.ranges


def test_warp_marker_does_not_create_an_actor_or_an_edge():
    result=parse(t.AttrStmt(t.IntImm('int32',0),'warp_specialize',1,t.Evaluate(1)))
    item=next(leaves(result))
    assert not item.domain.axes and not item.order
    assert result.syntax.attribute('attr_key')=='warp_specialize'
    assert not selected_summary(result).complete


def compiler_scope(body, key='kWarpSpecializationScope'):
    return t.AttrStmt(tvm.runtime.convert([128,256]), key, 0, body)


def test_compiler_ws_scope_zero_value_preserves_real_thread_branches():
    tx=t.Var('tx','int32')
    body=t.IfThenElse(tx < 128,t.Evaluate(11),t.Evaluate(22))
    result=parse(binding(tx,'threadIdx.x',384,compiler_scope(body)))
    items=tuple(leaves(result))
    assert len(items)==2
    assert not [g for n in nodes(result) for g in n.gaps]
    assert [int(n.syntax.attribute('value')) for n in items]==[11,22]
    assert [(int(n.domain.expression_context.ranges[tx].min),
             int(n.domain.expression_context.ranges[tx].extent)) for n in items]==[(0,128),(128,256)]
    assert all(len(n.domain.axes)==1 for n in items)
    marker=next(n for n in nodes(result) if n.syntax.attribute('attr_key')=='kWarpSpecializationScope')
    assert int(marker.syntax.attribute('value'))==0
    assert tuple(map(int,marker.syntax.attribute('node')))==(128,256)


def test_compiler_ws_scope_keeps_symbolic_loop_and_scalar_exit():
    from tilesight_for_tilelang.semantics.dependencies.domains import constant
    s=t.decl_buffer((1,),'int32',name='s',scope='local.var')
    k=t.Var('k','int32')
    read=t.BufferLoad(s,[0])
    body=t.SeqStmt([t.BufferStore(s,read+1,[0]),t.Evaluate(k)])
    result=parse(t.SeqStmt([t.BufferStore(s,0,[0]),
        t.For(k,0,4,t.ForKind.SERIAL,compiler_scope(body)),t.Evaluate(read)]))
    items=tuple(leaves(result))
    assert not [g for n in nodes(result) for g in n.gaps]
    assert constant(read,items[-1].domain)==4
    symbolic=next(n for n in items if n.syntax.attribute('value') is not None
                  and isinstance(n.syntax.attribute('value'),t.Var))
    assert symbolic.domain.expression_context.subst(k).same_as(k)
    assert [(a.start,a.extent,a.execution) for a in symbolic.domain.axes]==[(0,4,'temporal')]


@pytest.mark.parametrize('outer_known',[False,True])
def test_compiler_ws_scope_does_not_erase_unknown_inner_semantics(outer_known):
    unknown=compiler_scope(t.Evaluate(1),key='unknown_compiler_scope')
    result=parse(compiler_scope(unknown) if outer_known else unknown)
    assert any('structure_not_interpreted:attribute' in n.gaps for n in nodes(result))
    assert not tuple(leaves(result))


def test_language_warp_marker_zero_is_not_compiler_scope_metadata():
    result=parse(t.AttrStmt(t.IntImm('int32',0),'warp_specialize',0,t.Evaluate(1)))
    assert result.gaps==('attribute_condition_not_interpreted:warp_specialize',)
    assert not tuple(leaves(result))


@pytest.mark.parametrize('name,threads,known_metadata',[
    ('gemm',256,True),('gqa',384,True),('gelu',128,False),('sum',128,False)])
def test_frozen_examples_reach_leaves_through_original_kernel_wrappers(name,threads,known_metadata):
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    request=example_request(name)
    source=resolve(request)
    captured=capture(source.prim_func,target_arch=request.target_arch,
                     pass_configs=dict(source.pass_configs))
    # Explicit entry bindings resolve named public parameters, not internal Var aliases.
    public_vars=list(captured.planned.params)
    for buffer in captured.planned.buffer_map.values():
        for dim in buffer.shape:
            t.stmt_functor.post_order_visit(dim,
                lambda n:public_vars.append(n) if isinstance(n,t.Var) else None)
    ctx=ExpressionContext({v:request.bindings[str(v.name)] for v in public_vars
                           if str(v.name) in request.bindings})
    tree=extract_structure(captured.planned.body)
    result=interpret(tree,lambda n,d:(n.source,),domain=root_domain(ctx))
    items=tuple(leaves(result))
    assert items, [(n.source.node_id,n.gaps) for n in nodes(result) if n.gaps]
    assert all(n.syntax is not None for n in nodes(result))
    assert any(any(a.execution=='thread' and a.extent==threads for a in n.domain.axes) for n in items)
    assert not any('structure_not_interpreted:block' in g for n in nodes(result) for g in n.gaps)
    effects=[g for n in nodes(result) for g in n.gaps if g.startswith('block_effect_deferred:')]
    assert set(effects)==({'block_effect_deferred:layout_map','block_effect_deferred:barrier_init'}
                          if known_metadata else set())
    assert not selected_summary(result).complete
    if name in ('gelu','sum'):
        assert not [g for n in nodes(result) for g in n.gaps]
    else:
        # Mutable counters / segmented loops and sync effects remain explicit work.
        assert any(g for n in nodes(result) for g in n.gaps)
