"""Exact element domains take precedence over representative sampling."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def api():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.workload.logical_domains import logical_element_domain
    return tvm.tirx, analyze_structure, walk_structure, select_branches, logical_element_domain


@pytest.mark.parametrize('limit', [1, 128, 256])
def test_exact_mask_keeps_count_and_symbolic_address(limit):
    t, analyze, walk, select, count = api()
    i = t.Var('i', 'int32')
    out = t.decl_buffer((512,), 'int32')
    chosen = select(analyze(t.For(i, 0, 512, t.ForKind.PARALLEL,
        t.IfThenElse(i < limit, t.BufferStore(out, 1, [i]), None))))
    for result in (chosen, select(chosen), select(select(chosen))):
        assert not result.selections[0].representative_bindings
        store, = [n for n in walk(result.normalized_root) if n.kind == 'store']
        assert str(store.syntax.attribute('indices')[0]) == 'i'
        assert count(store).count == limit
        assert store.context.axes[0].numeric_extent == 512
        assert not result.missing_sources
        assert all(not p.diagnostics for p in result.operation_projections)


def test_temporal_representative_keeps_exact_element_mask():
    t, analyze, walk, select, count = api()
    n, j = t.Var('n','int32'), t.Var('j','int32')
    out = t.decl_buffer((64,), 'int32')
    chosen = select(analyze(t.For(n,0,64,t.ForKind.PARALLEL,
        t.For(j,0,64,t.ForKind.SERIAL,
            t.IfThenElse(n <= j,t.BufferStore(out,j,[n]),None)))))
    assert [b[1:] for b in chosen.selections[0].representative_bindings] == [('j',0)]
    store, = [n for n in walk(chosen.normalized_root) if n.kind == 'store']
    assert count(store).count == 1
    assert str(store.syntax.attribute('value')) == 'j'


def test_both_exact_element_arms_keep_disjoint_counts():
    t, analyze, walk, select, count = api()
    i = t.Var('i','int32'); out = t.decl_buffer((8,), 'int32')
    chosen = select(analyze(t.For(i,0,8,t.ForKind.PARALLEL,
        t.IfThenElse(i<3,t.BufferStore(out,1,[i]),t.BufferStore(out,2,[i])))))
    assert sorted(count(n).count for n in walk(chosen.normalized_root) if n.kind=='store') == [3,5]
    assert not chosen.selections[0].representative_bindings


def test_disjoint_union_has_one_work_owner_and_is_not_counted_per_box():
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    from tilesight_for_tilelang.semantics.workload.instance_projection import build_instance_work_projection
    t, analyze, walk, select, count = api()
    i=t.Var('i','int32');out=t.decl_buffer((8,),'int32')
    chosen=select(analyze(t.For(i,0,8,t.ForKind.PARALLEL,
        t.IfThenElse(i!=3,t.BufferStore(out,1,[i]),t.BufferStore(out,2,[i])))))
    for result in (chosen,select(chosen),select(select(chosen))):
        stores=[n for n in walk(result.normalized_root) if n.kind=='store']
        assert len(stores)==2
        assert sorted(count(n).count for n in stores)==[1,7]
        assert all(not p.diagnostics for p in result.operation_projections)
    execution=normalize_execution_structure(chosen)
    store_ids={op.operation_id for op in execution.operations if op.site.kind=='store'}
    rows=[p for p in build_instance_work_projection(execution) if p.current_operation_id in store_ids]
    assert len(rows)==2 and sorted(p.logical_count for p in rows)==[1,7]
    assert all(not p.diagnostics for p in rows)


@pytest.mark.parametrize('union', [False,True])
def test_nested_fallback_samples_the_current_legal_domain(union):
    t, analyze, walk, select, count = api()
    i=t.Var('i','int32');out=t.decl_buffer((8,),'int32')
    guard=t.And(i>=3,i!=5) if union else i>=3
    chosen=select(analyze(t.For(i,0,8,t.ForKind.PARALLEL,
        t.IfThenElse(guard,t.IfThenElse(i%2==1,
            t.BufferStore(out,1,[i]),t.BufferStore(out,2,[i])),None))))
    choice=chosen.selections[1]
    assert choice.arm=='then' and choice.representative_bindings[0][1:]==('i',3)
    store,=[n for n in walk(chosen.normalized_root) if n.kind=='store']
    assert count(store).count==(4 if union else 5)
    assert store.context.axes[0].numeric_minimum==0


def test_mixed_thread_mask_keeps_existing_fallback_until_work_is_separable():
    t, analyze, walk, select, count = api()
    i,tx=t.Var('i','int32'),t.Var('tx','int32');out=t.decl_buffer((8,),'int32')
    axis=t.IterVar(None,tx,t.IterVar.ThreadIndex,'threadIdx.x')
    chosen=select(analyze(t.AttrStmt(axis,'thread_extent',32,t.For(i,0,8,t.ForKind.PARALLEL,
        t.IfThenElse(t.And(i<3,tx<4),t.BufferStore(out,1,[i]),None)))))
    assert chosen.selections[0].basis=='thread_domain'
    assert chosen.selections[0].representative_bindings[0][1:]==('i',0)
    store,=[n for n in walk(chosen.normalized_root) if n.kind=='store']
    assert store.context.participants.exact_membership
    assert store.context.participants.box.bounds==((0,4),)
    assert count(store).count==8  # Existing declared representative approximation.


def test_known_input_lookup_uses_exact_parent_domain_after_cta_reselection():
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t, analyze, walk, select, count = api()
    bx,i,j = [t.Var(n,'int32') for n in ('bx','i','j')]
    axis = t.IterVar(None,bx,t.IterVar.ThreadIndex,'blockIdx.x')
    ids=t.decl_buffer((128,),'int32',name='position_ids')
    status=t.decl_buffer((1,),'int32',name='status')
    ctx=ExpressionContext({});ctx.contents[ids.data]=((128,),tuple(range(128)))
    ctx.content_views[ids.data]=ids
    ctx.input_buffers.add(ids.data)
    seen=ids[bx*2048+i*8+j]
    # Use the captured/simplified middle-IR parent predicate, i < 16 at bx=0.
    stmt=t.AttrStmt(axis,'thread_extent',4,t.For(i,0,256,t.ForKind.PARALLEL,
        t.For(j,0,8,t.ForKind.PARALLEL,t.IfThenElse(bx*256+i<16,
            t.IfThenElse(seen!=t.Max(0,t.Min(seen,255)),t.BufferStore(status,1,[0]),None),None))))
    first=select(analyze(stmt,ctx))
    cta,=[c for c in first.queries.index.coordinates if c.kind=='cta']
    second=select(first,coordinate_bindings=((cta.symbol_id,0),))
    assert second.selections[0].arm=='preserve_domain'
    assert second.selections[1].arm=='else'
    assert not any(n.kind=='store' for n in walk(second.normalized_root))
    assert all(not p.diagnostics for p in second.operation_projections)
