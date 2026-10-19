"""Control-channel positions reuse the single recursive stream interpretation."""
import pytest
pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.dependencies.sync_streams import rank_sync_streams, lookup_sync_cursor
from test_sync_facts import barrier, block, call, collect, frozen_inventory
from test_sync_streams import arrive, evaluate
from test_recursive_kernel_context import binding
from test_recursive_scalar_state import loop

t=tvm.tirx


def wait(b, slot=0, phase=0):
    return t.Evaluate(call('tl.mbarrier_wait_parity',b[slot],phase))


def streams(buffers,body,threads=32):
    tx=t.Var('tx','int32')
    inv,part=collect(block(buffers,binding(tx,'threadIdx.x',threads,body)))
    return rank_sync_streams(inv,part)


def lookup(result,summary,row,identity,slot=0,channel='arrival'):
    c,gaps=lookup_sync_cursor(result,summary,row,identity,slot,channel)
    assert not gaps,gaps
    return c.value


def test_repeated_waits_share_next_publication_cursor_until_publication_occurs():
    a,b=barrier('a',1),barrier('b',1)
    result=streams([a,b],t.SeqStmt([wait(a),wait(a),arrive(b),wait(a),arrive(b)]))
    s,=result.summaries; ident=result.inventory.declarations[1].identity
    waits=[f for f in s.families if f.effect.kind=='wait']
    assert [evaluate(lookup(result,s,f,ident)) for f in waits]==[0,0,1]
    assert [evaluate(f.rank) for f in waits]==[0,1,2]
    for f in s.families:
        own=lookup(result,s,f,f.effect.identity,f.slot,f.channel)
        assert evaluate(own)==evaluate(f.rank)


def test_named_release_is_after_own_arrival_and_never_extra_work():
    nonblock=t.Evaluate(call('tl.named_barrier_arrive',1,32))
    sync=t.Evaluate(call('tirx.tvm_storage_sync',t.StringImm('shared'),1,32))
    result=streams([],t.SeqStmt([nonblock,sync,nonblock,sync]))
    s,=result.summaries;identity=result.inventory.declarations[0].identity
    assert len(s.families)==4
    assert [evaluate(lookup(result,s,f,identity,channel='arrival')) for f in s.families]==[0,1,2,3]
    assert [evaluate(lookup(result,s,f,identity,channel='release')) for f in s.families]==[0,0,1,1]
    assert {c.channel:evaluate(c.value) for c in s.totals}=={'arrival':4,'release':2}


def test_wgmma_wait_is_not_an_addressed_barrier_release():
    a=barrier(slots=1)
    result=streams([a],t.SeqStmt([t.Evaluate(call('tl.wait_wgmma',0)),arrive(a)]))
    s,=result.summaries
    assert result.complete and not any(c.channel=='release' for c in s.totals)
    assert len(s.families)==1


def test_guarded_sibling_loops_keep_cross_channel_prefixes():
    a,b=barrier('a',1),barrier('b',1);k=t.Var('k','int32');j=t.Var('j','int32')
    body=t.SeqStmt([loop(k,8,t.IfThenElse(k<3,arrive(b),None)),
                   loop(j,4,t.SeqStmt([wait(a),arrive(b)]))])
    result=streams([a,b],body);s,=result.summaries
    f=next(f for f in s.families if f.effect.kind=='wait')
    value=lookup(result,s,f,result.inventory.declarations[1].identity)
    assert [evaluate(value,j=n) for n in range(4)]==[3,4,5,6]


def test_nested_slot_selector_has_no_extra_cursor_repetitions():
    a,b=barrier('a',2),barrier('b',2);i=t.Var('i','int32');k=t.Var('k','int32');sel=t.Var('s','int32')
    body=loop(i,3,loop(k,5,loop(sel,2,t.IfThenElse(sel==k%2,
        t.SeqStmt([wait(a,sel),arrive(b,sel)]),None))))
    result=streams([a,b],body);s,=result.summaries
    ident=result.inventory.declarations[1].identity
    for f in s.families:
        if f.effect.kind!='wait':continue
        value=lookup(result,s,f,ident,f.slot)
        for x in range(3):
            for y in range(f.slot,5,2):
                assert evaluate(value,i=x,k=y)==x*(3 if f.slot==0 else 2)+y//2


def test_branch_cells_have_independent_cursors_not_visited_sibling_counts():
    a,b=barrier('a',1),barrier('b',1);tx=t.Var('tx','int32');k=t.Var('k','int32')
    body=t.SeqStmt([t.IfThenElse(tx<32,loop(k,2,arrive(b)),loop(k,5,arrive(b))),wait(a)])
    inv,part=collect(block([a,b],binding(tx,'threadIdx.x',64,body)))
    result=rank_sync_streams(inv,part);ident=inv.declarations[1].identity
    assert [evaluate(lookup(result,s,s.families[-1],ident)) for s in result.summaries]==[2,5]


def test_non_temporal_inner_declaration_cursor_does_not_escape_lexical_scope():
    a,b=barrier('a',1),barrier('b',1)
    result=streams([a],t.SeqStmt([arrive(a),block([b],t.SeqStmt([arrive(b),wait(a)])),wait(a)]))
    s,=result.summaries;aid,bid=[d.identity for d in result.inventory.declarations]
    inner=next(f for f in s.families if f.effect.identity is bid)
    assert evaluate(lookup(result,s,inner,aid))==1
    outer=s.families[-1]
    assert not any(c.identity is bid for c in outer.cursors)
    value,gaps=lookup_sync_cursor(result,s,outer,bid,0,'arrival')
    assert value is None and gaps==('sync_cursor_outside_lifetime',)


def test_outer_counts_continue_across_inner_initializations_without_epoch_leak():
    a,b=barrier('a',1),barrier('b',1);k=t.Var('k','int32')
    body=t.SeqStmt([loop(k,4,t.SeqStmt([arrive(a),block([b],t.SeqStmt([wait(a),arrive(b)]))])),wait(a)])
    result=streams([a],body);s,=result.summaries
    aid,bid=[d.identity for d in result.inventory.declarations]
    inner=next(f for f in s.families if f.effect.identity is bid)
    assert [evaluate(lookup(result,s,inner,aid),k=n) for n in range(4)]==[1,2,3,4]
    assert evaluate(lookup(result,s,inner,bid))==0
    assert evaluate(lookup(result,s,s.families[-1],aid))==4
    assert not any(c.identity is bid for c in s.families[-1].cursors)


def test_known_empty_channel_zero_is_distinct_from_unknown_effect_gap():
    a,b=barrier('a',1),barrier('b',1)
    known=streams([a,b],wait(a));s,=known.summaries
    bid=known.inventory.declarations[1].identity
    assert lookup(known,s,s.families[0],bid)==0
    unknown=streams([a,b],t.SeqStmt([t.Evaluate(t.call_extern('int32','unknown_sync')),wait(a)]))
    s,=unknown.summaries;bid=unknown.inventory.declarations[1].identity
    value,gaps=lookup_sync_cursor(unknown,s,s.families[0],bid,0,'arrival')
    assert value is None and gaps


def test_cursor_lookup_rejects_unowned_rows_and_unknown_channels():
    a=barrier(slots=1);first=streams([a],wait(a));second=streams([a],wait(a))
    s,=first.summaries;identity=first.inventory.declarations[0].identity
    assert lookup_sync_cursor(first,s,second.summaries[0].families[0],identity,0,'arrival')[0] is None
    assert lookup_sync_cursor(first,s,s.families[0],identity,1,'arrival')[0] is None
    assert lookup_sync_cursor(first,s,s.families[0],identity,0,'release')[0] is None


def test_large_loop_cursor_maps_are_bounded_by_source_channels_not_rounds():
    a,b=barrier('a',1),barrier('b',1);k=t.Var('k','int32')
    result=streams([a,b],loop(k,10**9,t.SeqStmt([wait(a),arrive(b)])))
    s,=result.summaries
    assert len(s.families)==2 and all(len(f.cursors)==2 for f in s.families)
    value=lookup(result,s,s.families[0],result.inventory.declarations[1].identity)
    assert evaluate(value,k=10**9-1)==10**9-1


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_control_channel_anchors(name):
    inv,part=frozen_inventory(name);result=rank_sync_streams(inv,part)
    assert result.complete
    by_name={str(d.buffer.name):d.identity for d in inv.declarations if d.buffer is not None}
    names={id(v):k for k,v in by_name.items()}
    peers={'ab_full':'ab_empty','ab_empty':'ab_full',
           'kready':'kfree','kfree':'kready','vready':'vfree','vfree':'vready'}
    for summary in result.summaries:
        for f in summary.families:
            own=lookup(result,summary,f,f.effect.identity,f.slot,f.channel)
            assert tvm.arith.Analyzer().can_prove(own==f.rank)
            n=names.get(id(f.effect.identity),'')
            if f.effect.kind=='wait' and n in peers:
                anchor=lookup(result,summary,f,by_name[peers[n]],f.slot)
                assert tvm.arith.Analyzer().can_prove(anchor==f.rank),(name,n,str(anchor),str(f.rank))
            if name=='gqa' and f.effect.identity.kind=='named' and f.effect.identity.named_id==1 and f.effect.kind=='arrive':
                second=next(d.identity for d in inv.declarations if d.identity.kind=='named' and d.identity.named_id==2)
                released=lookup(result,summary,f,second,channel='release')
                assert tvm.arith.Analyzer().can_prove(released==f.rank)
    if name in ('gelu','sum'):assert not any(s.families for s in result.summaries)
