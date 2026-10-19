"""Participant-qualified state is not a second work counter or sync proof."""

from dataclasses import replace
from collections import OrderedDict

import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import Op, Buf, Program, SourceBuffer
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
from tilesight_for_tilelang.semantics.dependencies.participants import summarize_participants
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import scalar,store,read,walk,loop
from test_sequence_transfers import storage,access

t=tvm.tirx


def operand(buf,mode,begin=0,end=8,*,basis='collective_tile',expr=None):
    return replace(access(buf,mode,begin,end),participant_semantics=basis,
                   normalized_expressions=() if expr is None else (expr,))


def build(stmt,facts):
    calls=[]
    def leaf(node,domain):
        calls.append(node.source)
        return (Op('elementwise',str(int(node.statement.value)),
            accesses=facts[int(node.statement.value)],sources=(node.source,)),)
    root=interpret(extract_structure(stmt),leaf)
    before=len(calls);result=summarize_participants(root)
    assert len(calls)==before
    return result


def edges(cell):
    return [d for case in cell.summary.cases for d in case.transfer.dependencies]


def reasons(result):
    return [g.reason for c in result.cells for case in c.summary.cases for g in case.transfer.gaps]


def test_repeated_roles_have_local_edges_and_no_cross_role_source_order():
    tx=t.Var('tx','int32');s=storage()
    stmt=binding(tx,'threadIdx.x',64,t.SeqStmt([
        t.IfThenElse(tx<32,t.Evaluate(0),t.Evaluate(1)),
        t.IfThenElse(tx<32,t.Evaluate(2),t.Evaluate(3))]))
    result=build(stmt,{0:(operand(s,'write'),),1:(operand(s,'write'),),
                       2:(operand(s,'read'),),3:(operand(s,'read'),)})
    assert result.local_complete and result.complete
    assert [c.participants.intervals for c in result.cells]==[((0,32),),((32,64),)]
    assert [c.owners for c in result.cells]==[(0,2),(1,3)]
    assert [{(d.source.owner_id,d.target.owner_id,d.kind) for d in edges(c)} for c in result.cells]==[
        {(0,2,'RAW')},{(1,3,'RAW')}]
    assert all(d.source.participants==c.participants==d.target.participants for c in result.cells for d in edges(c))


def test_partial_overlap_partitions_state_but_does_not_duplicate_common_work():
    tx=t.Var('tx','int32');s=storage()
    stmt=binding(tx,'threadIdx.x',64,t.SeqStmt([
        t.IfThenElse(tx<32,t.Evaluate(0),None),
        t.IfThenElse(tx>=16,t.Evaluate(1),None),t.Evaluate(2)]))
    result=build(stmt,{0:(operand(s,'write'),),1:(operand(s,'read'),),2:(operand(s,'write'),)})
    assert len(result.cells)==3 and len(result.owners)==3
    common=result.owners[-1]
    assert common.measure.physical_threads==64
    assert all(common.owner_id in c.owners for c in result.cells)
    assert 'collective_participant_join_required' in reasons(result)
    assert not result.local_complete
    # No smaller cell is credited with overwriting the complete common tile.
    for cell in result.cells:
        for case in cell.summary.cases:
            for bucket in case.transfer.state.allocations:
                assert not any(f.occurrence.owner_id==common.owner_id for f in bucket.writers)


def test_shared_read_before_other_roles_writer_stays_open():
    tx=t.Var('tx','int32');s=replace(storage(),scope='shared')
    stmt=binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,t.Evaluate(0),t.Evaluate(1)))
    result=build(stmt,{0:(operand(s,'read'),),1:(operand(s,'write'),)})
    assert result.local_complete and not result.complete
    assert not any(edges(c) for c in result.cells)
    assert len(result.cells[0].summary.cases[0].transfer.entry_reads)==1
    assert [len(c.physical_accesses) for c in result.cells]==[1,1]


def test_same_cell_shared_raw_retains_both_endpoints_for_sync():
    tx=t.Var('tx','int32');s=replace(storage(size=33),scope='shared')
    stmt=binding(tx,'threadIdx.x',32,t.SeqStmt([t.Evaluate(0),t.Evaluate(1)]))
    result=build(stmt,{0:(operand(s,'write',0,1,basis='thread_indexed',expr=tx),),
                       1:(operand(s,'read',0,1,basis='thread_indexed',expr=tx+1),)})
    assert result.local_complete and not result.complete
    cell,=result.cells
    assert len(cell.physical_accesses)==2
    assert {d.kind for d in edges(cell)}=={'RAW'}
    assert tuple(map(int,edges(cell)[0].intersection.bounds[0]))==(1,32)


def test_reversing_independent_role_visitation_keeps_same_local_relations():
    tx=t.Var('tx','int32');s=storage();observed=[]
    facts={0:(operand(s,'write'),),1:(operand(s,'read'),),
           2:(operand(s,'write'),),3:(operand(s,'read'),)}
    left=t.SeqStmt([t.Evaluate(0),t.Evaluate(1)])
    right=t.SeqStmt([t.Evaluate(2),t.Evaluate(3)])
    for branch in (t.IfThenElse(tx<32,left,right),t.IfThenElse(tx>=32,right,left)):
        result=build(binding(tx,'threadIdx.x',64,branch),facts)
        assert result.complete
        names={o.owner_id:o.product.name for o in result.owners}
        observed.append({(c.participants.intervals,names[d.source.owner_id],names[d.target.owner_id],d.kind)
                         for c in result.cells for d in edges(c)})
    assert observed[0]==observed[1]


def test_thread_indexed_shared_images_are_narrowed_at_source_boundaries():
    tx=t.Var('tx','int32');s=replace(storage(size=64),scope='shared')
    stmt=binding(tx,'threadIdx.x',64,t.IfThenElse(tx<16,t.Evaluate(0),t.Evaluate(1)))
    result=build(stmt,{i:(operand(s,'write',0,1,basis='thread_indexed',expr=tx),) for i in (0,1)})
    assert result.local_complete and not result.complete
    assert [tuple(map(int,c.physical_accesses[0].region.bounds[0])) for c in result.cells]==[(0,16),(16,64)]


def test_same_printed_shared_names_do_not_alias_distinct_allocations():
    tx=t.Var('tx','int32')
    a,b=[t.decl_buffer((8,),'float32',name='S',scope='shared') for _ in range(2)]
    storages=[SourceBuffer('S','shared','float32',(8,),data=x.data,declaration=x) for x in (a,b)]
    result=build(binding(tx,'threadIdx.x',32,t.SeqStmt([t.Evaluate(0),t.Evaluate(1)])),
        {0:(operand(storages[0],'write'),),1:(operand(storages[1],'read'),)})
    assert result.local_complete and not edges(result.cells[0])
    assert len(result.cells[0].summary.cases[0].transfer.entry_reads)==1


@pytest.mark.parametrize('scope',['register','local.fragment','local','local.var'])
def test_private_thread_owner_is_not_collapsed_into_address_union(scope):
    tx=t.Var('tx','int32');s=replace(storage(size=2),scope=scope)
    stmt=binding(tx,'threadIdx.x',32,t.SeqStmt([t.Evaluate(0),t.Evaluate(1)]))
    result=build(stmt,{0:(operand(s,'write',0,1,basis='thread_indexed',expr=tx%2),),
                       1:(operand(s,'read',0,1,basis='thread_indexed',expr=(tx+1)%2),)})
    assert not result.local_complete and not any(edges(c) for c in result.cells)
    assert 'private_participant_image_not_interpreted' in reasons(result)


def test_unspecified_participant_mapping_is_not_a_full_tile_proof():
    tx=t.Var('tx','int32')
    result=build(binding(tx,'threadIdx.x',32,t.Evaluate(0)),{0:(access(storage(),'write'),)})
    assert not result.local_complete
    assert 'participant_access_semantics_not_interpreted' in reasons(result)


@pytest.mark.parametrize('extent',[64,10**7])
def test_partition_size_depends_on_source_boundaries_not_thread_count(extent):
    tx=t.Var('tx','int32');s=storage()
    stmt=binding(tx,'threadIdx.x',extent,t.IfThenElse(tx==0,t.Evaluate(0),t.Evaluate(1)))
    result=build(stmt,{0:(operand(s,'write'),),1:(operand(s,'write'),)})
    assert len(result.cells)==2 and len(result.owners)==2 and result.complete


def test_xy_thread_boxes_keep_opaque_axis_identity():
    x,y=t.Var('same','int32'),t.Var('same','int32');s=storage()
    stmt=binding(x,'threadIdx.x',8,binding(y,'threadIdx.y',4,
        t.IfThenElse(t.And(x<4,y<2),t.Evaluate(0),t.Evaluate(1))))
    result=build(stmt,{0:(operand(s,'write'),),1:(operand(s,'write'),)})
    assert len(result.cells)==4
    assert all(len(c.participants.axes)==2 for c in result.cells)
    # The complement has two original boxes; crossing a refinement retains
    # its original owner rather than treating every cell as a whole tile.
    assert len(result.owners)==3


def test_collective_ne_complement_is_not_two_independent_full_tiles():
    tx=t.Var('tx','int32')
    result=build(binding(tx,'threadIdx.x',4,t.IfThenElse(tx!=1,t.Evaluate(0),None)),
                 {0:(operand(storage(),'write'),)})
    assert len(result.owners)==2
    assert not result.complete and not result.local_complete
    assert 'collective_owner_domain_union_not_interpreted' in [g.reason for g in result.gaps]


def test_thread_indexed_ne_complement_keeps_exact_partitioned_images():
    tx=t.Var('tx','int32');s=replace(storage(size=4),scope='shared')
    result=build(binding(tx,'threadIdx.x',4,t.IfThenElse(tx!=1,t.Evaluate(0),None)),
                 {0:(operand(s,'write',0,1,basis='thread_indexed',expr=tx),)})
    assert not result.gaps and result.local_complete
    assert [tuple(map(int,a.region.bounds[0])) for c in result.cells for a in c.physical_accesses]==[(0,1),(2,4)]


def test_coherent_disjoint_collective_instances_are_not_unioned_by_source():
    tx,k=t.Var('tx','int32'),t.Var('k','int32')
    predicate=t.Or(t.And(k<2,tx<2),t.And(k>=2,tx>=2))
    result=build(binding(tx,'threadIdx.x',4,loop(k,4,t.IfThenElse(predicate,t.Evaluate(0),None))),
                 {0:(operand(storage(),'write'),)})
    assert len(result.owners)==2
    assert not result.gaps


@pytest.mark.parametrize('second_tag',['threadIdx.x','threadIdx.y'])
def test_sibling_physical_scopes_do_not_fabricate_a_launch_or_raw(second_tag):
    x,y=t.Var('x','int32'),t.Var('y','int32');s=storage()
    result=build(t.SeqStmt([binding(x,'threadIdx.x',4,t.Evaluate(0)),
                           binding(y,second_tag,8,t.Evaluate(1))]),
                 {0:(operand(s,'write'),),1:(operand(s,'read'),)})
    assert not result.cells and len(result.owners)==2 and not result.complete
    assert 'multiple_physical_scopes_not_composed' in [g.reason for g in result.gaps]


def test_nested_xy_bindings_form_one_launch_and_keep_local_raw():
    x,y=t.Var('x','int32'),t.Var('y','int32');s=storage()
    result=build(binding(x,'threadIdx.x',4,binding(y,'threadIdx.y',8,
                       t.SeqStmt([t.Evaluate(0),t.Evaluate(1)]))),
                 {0:(operand(s,'write'),),1:(operand(s,'read'),)})
    assert result.complete and len(result.cells)==1
    assert result.cells[0].participants.intervals==((0,4),(0,8))
    assert [d.kind for d in edges(result.cells[0])]==['RAW']


def test_thread_bound_for_is_a_participant_scope_not_temporal_loop():
    tx=t.Var('tx','int32');s=storage()
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    stmt=t.For(tx,0,64,t.ForKind.THREAD_BINDING,
        t.IfThenElse(tx<32,t.Evaluate(0),t.Evaluate(1)),thread_binding=iv)
    result=build(stmt,{0:(operand(s,'write'),),1:(operand(s,'read'),)})
    assert len(result.cells)==2 and result.local_complete
    assert all(not f.occurrence.iterations for c in result.cells for case in c.summary.cases
               for f in case.transfer.entry_reads)


def test_zero_extent_physical_scope_has_no_work_or_missing_cover():
    tx=t.Var('tx','int32')
    result=build(binding(tx,'threadIdx.x',0,t.Evaluate(0)),{0:(operand(storage(),'write'),)})
    assert not result.owners and result.complete


def test_temporal_closure_keeps_participant_and_owner_qualifiers():
    tx,k=t.Var('tx','int32'),t.Var('k','int32');s=storage()
    stmt=binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,
        loop(k,4,t.SeqStmt([t.Evaluate(0),t.Evaluate(1)])),None))
    result=build(stmt,{0:(operand(s,'read'),),1:(operand(s,'write'),)})
    assert result.complete
    active=result.cells[0]
    assert any(d.axis_relations and d.axis_relations[0].coordinate_delta==1 for d in edges(active))
    assert all(d.source.owner_id is not None and d.source.participants==active.participants for d in edges(active))
    assert result.cells[1].owners==()


def test_slot_varying_loop_preserves_original_body_and_closure_gap():
    tx,k=t.Var('tx','int32'),t.Var('k','int32');s=replace(storage(size=2),scope='shared')
    stmt=binding(tx,'threadIdx.x',32,loop(k,4,t.SeqStmt([t.Evaluate(0),t.Evaluate(1)])))
    result=build(stmt,{0:(operand(s,'write',0,1,expr=k%2),),1:(operand(s,'read',0,1,expr=k%2),)})
    assert not result.local_complete
    assert 'varying_loop_region_not_closed' in reasons(result)
    assert result.root.syntax is not None and len(result.owners)==2
    assert len(result.cells[0].physical_accesses)==2
    assert result.cells[0].summary.cases[0].transfer.children


def test_shared_endpoints_keep_refined_coherent_iteration_intervals():
    tx,k=t.Var('tx','int32'),t.Var('k','int32');s=replace(storage(),scope='shared')
    stmt=binding(tx,'threadIdx.x',32,loop(k,4,t.SeqStmt([
        t.IfThenElse(k<2,t.Evaluate(0),t.Evaluate(1)),t.Evaluate(2)])))
    result=build(stmt,{0:(operand(s,'write'),),1:(operand(s,'write'),),2:(operand(s,'read'),)})
    assert result.local_complete
    read_owner=next(o for o in result.owners if o.product.name=='2')
    refs=[a for a in result.cells[0].physical_accesses if a.owner_id==read_owner.owner_id]
    assert len(refs)==2
    assert {(int(a.domain.expression_context.ranges[k].min),int(a.domain.expression_context.ranges[k].extent))
            for a in refs}=={(0,2),(2,2)}


def test_local_allocation_exit_preserves_unmet_read_and_internal_relations():
    tx=t.Var('tx','int32');b=t.decl_buffer((8,),'float32',name='S',scope='shared')
    s=SourceBuffer('S','shared','float32',(8,),data=b.data,declaration=b)
    block=t.SBlock([],[],[],'local',t.SeqStmt([t.Evaluate(0),t.Evaluate(1),t.Evaluate(2)]),alloc_buffers=[b])
    stmt=binding(tx,'threadIdx.x',32,t.SBlockRealize([],t.const(True,'bool'),block))
    result=build(stmt,{0:(operand(s,'read'),),1:(operand(s,'write'),),2:(operand(s,'read'),)})
    cell,=result.cells;summary=cell.summary.cases[0].transfer
    assert not summary.state.allocations and not summary.entry_reads
    assert len(cell.local_demands)==1 and len(cell.physical_accesses)==3
    assert {d.kind for d in summary.dependencies}=={'WAR','RAW'}
    assert 'scope_local_read_unresolved' in reasons(result)


def test_scalar_information_lost_before_transfer_is_not_recreated():
    from tilesight_for_tilelang.semantics.dependencies.domains import constant
    tx=t.Var('tx','int32');x=scalar('x')
    stmt=binding(tx,'threadIdx.x',64,t.SeqStmt([
        t.IfThenElse(tx<32,store(x,1),store(x,2)),
        t.IfThenElse(tx<32,t.Evaluate(read(x)),None)]))
    root=interpret(extract_structure(stmt),lambda n,d:(n.source,))
    use=[n for n in walk(root) if n.kind=='evaluate' and not n.domain.empty][0]
    assert constant(read(x),use.domain) is None
    result=summarize_participants(root)
    assert not result.local_complete
    assert constant(read(x),use.domain) is None


def test_unknown_scope_is_not_made_transparent():
    tx=t.Var('tx','int32');s=storage()
    stmt=binding(tx,'threadIdx.x',32,t.AttrStmt(tx,'unknown',1,t.Evaluate(0)))
    result=build(stmt,{0:(operand(s,'write'),)})
    assert not result.local_complete
    assert any('structure_not_interpreted' in r for r in reasons(result))


@pytest.mark.parametrize('name,expected',[('gemm',2),('gqa',4),('gelu',1),('sum',1)])
def test_real_example_participant_inventory_keeps_original_work_owners(name,expected):
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    request=example_request(name);source=resolve(request)
    captured=capture(source.prim_func,target_arch=request.target_arch,pass_configs=dict(source.pass_configs))
    variables=list(captured.planned.params)
    for buffer in captured.planned.buffer_map.values():
        for dim in buffer.shape:
            t.stmt_functor.post_order_visit(dim,lambda n:variables.append(n) if isinstance(n,t.Var) else None)
    ctx=ExpressionContext({v:request.bindings[str(v.name)] for v in variables if str(v.name) in request.bindings})
    calls=[]
    def inventory(n,d):calls.append(n.source);return (n.source,)
    root=interpret(extract_structure(captured.planned.body),inventory,domain=root_domain(ctx))
    result=summarize_participants(root)
    assert len(result.cells)==expected and len(result.owners)==len(calls)
    assert all(o.domain is not None and o.source==o.product for o in result.owners)
    assert not result.local_complete  # inventory is deliberately not vocabulary
    if name in ('gemm','gqa'):
        assert any(reason=='block_effect_deferred:barrier_init' for _,reason in result.deferred)


def test_unique_work_registry_reaches_real_program_without_cell_multiplier():
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    tx=t.Var('tx','int32');s=storage()
    stmt=binding(tx,'threadIdx.x',64,t.SeqStmt([
        t.IfThenElse(tx<32,t.Evaluate(0),t.Evaluate(1)),t.Evaluate(2)]))
    result=build(stmt,{i:(operand(s,'write'),) for i in range(3)})
    assert len(result.owners)==3 and sum(len(c.owners) for c in result.cells)==4
    # This probes registry work only: the common collective data join remains
    # explicitly incomplete, so this is not production semantic acceptance.
    assert not result.local_complete
    ops=[Op('elementwise','owner_'+str(o.owner_id),inputs=('X',),output='Y'+str(o.owner_id),
            ops=(('add',1.,'cuda'),),sources=(o.source,)) for o in result.owners]
    buffers={n:Buf(n,'register',(8,),'fp32') for n in ('X','Y0','Y1','Y2')}
    neutral=Program(OrderedDict(cta=1),64,{},buffers,ops,(),False)
    ts=backend.load();emitted=emit_program(neutral,ts.sight,residency=1)
    report=backend.analyze(ts,emitted.program,backend.arch(ts))
    assert sum(op.executed_flops for op in report.ops.values())==24
    assert report.launch('main').kernel_body_s>0
    assert len(emitted.sources)==3 and all(s.op.timing is None for s in emitted.program.op_sites())


def test_local_participant_relations_are_consumed_by_official_program():
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    tx=t.Var('tx','int32');s=storage()
    stmt=binding(tx,'threadIdx.x',64,t.IfThenElse(tx<32,
        t.SeqStmt([t.Evaluate(0),t.Evaluate(1)]),t.SeqStmt([t.Evaluate(2),t.Evaluate(3)])))
    result=build(stmt,{i:(operand(s,'write' if i%2==0 else 'read'),) for i in range(4)})
    assert result.complete
    relations=[(d.source.owner_id,d.target.owner_id) for c in result.cells for d in edges(c)]
    assert set(relations)=={(0,1),(2,3)}
    # Logical private values are projected after (not to choose) their producer.
    inputs={b:'v'+str(a) for a,b in relations}
    ops=[Op('elementwise','owner_'+str(o.owner_id),inputs=(inputs.get(o.owner_id,'X'),),
            output='v'+str(o.owner_id),ops=(('add',1.,'cuda'),),sources=(o.source,)) for o in result.owners]
    buffers={n:Buf(n,'register',(8,),'fp32') for n in ('X','v0','v1','v2','v3')}
    ts=backend.load();p=ts.sight
    emitted=emit_program(Program(OrderedDict(cta=1),64,{},buffers,ops,(),False),p,residency=1)
    sites=tuple(emitted.program.op_sites());launch=emitted.program.launches[0]
    deps=tuple(p.Dependency(p.EventRef(sites[a].op.op_id,'done'),p.EventRef(sites[b].op.op_id,'start'))
               for a,b in relations)
    actors=tuple(p.Actor('role_'+str(i),tuple(replace(sites[j].op,actor='role_'+str(i))
                 for j in c.owners)) for i,c in enumerate(result.cells))
    pipeline=p.Pipeline(actors=actors,buffers=launch.buffers,dependencies=deps,stages=1)
    official=replace(emitted.program,launches=(replace(launch,body=p.Loop('participants',1,pipeline)),))
    report=backend.analyze(ts,official,backend.arch(ts))
    assert sum(op.executed_flops for op in report.ops.values())==32
    assert report.launch('main').kernel_body_s>0
    assert all(site.op.timing is None for site in official.op_sites())
