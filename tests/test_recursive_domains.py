"""RI01-03: actual TIR structure -> scoped domains -> real target consumers."""

from collections import OrderedDict
from dataclasses import replace
from itertools import product

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import (
    AccessFact, Buf, Op, Program, LoopN, ParticipationDomain, SourceBuffer)
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import (
    interpret, leaves, precedes, root_domain)
from tilesight_for_tilelang.semantics.dependencies.regions import normalize, compare, subtract

t = tvm.tirx


def example(kind=t.ForKind.PARALLEL, condition=None, extent=8, scalar=False):
    i = t.Var('i', 'int32')
    x, a, b = [t.decl_buffer(() if scalar else (extent,), 'float32', name=n) for n in ('x', 'a', 'b')]
    indices = [] if scalar else [i]
    body = t.SeqStmt([t.BufferStore(a, t.BufferLoad(x, indices) + 1, indices),
                      t.BufferStore(b, t.BufferLoad(a, indices) + 1, indices)])
    if condition:
        body = t.IfThenElse(condition(i), body, None)
    return i, extract_structure(t.For(i, 0, extent, kind, body))


def leaf(node, domain):
    stmt = node.statement
    axis = domain.axes[-1]
    bounds = domain.expression_context.ranges[axis.variable]
    count = int(bounds.extent) if axis.execution == 'parallel_element' else 1
    loads = []
    t.stmt_functor.post_order_visit(stmt.value, lambda n: loads.append(n) if isinstance(n, t.BufferLoad) else None)
    records = []
    for buffer, indices, mode in [(x.buffer, x.indices, 'read') for x in loads] + [(stmt.buffer, stmt.indices, 'write')]:
        records.append(AccessFact(
            SourceBuffer(buffer.name, 'shared', 'fp32', tuple(int(x) for x in buffer.shape),
                         data=buffer.data, declaration=buffer),
            buffer.name, mode, tuple(map(str, indices)), tuple(map(str, indices)), (1,) * len(indices),
            ParticipationDomain(lane_bindings=((axis.variable, axis.extent, 'parallel'),)),
            'full', 'fixture_scalar', count, count, normalized_expressions=tuple(indices)))
    return (Op('elementwise', stmt.buffer.name, inputs=tuple(x.buffer.name for x in loads),
               output=stmt.buffer.name, ops=(('add', 1.0, 'cuda'),), accesses=tuple(records),
               sources=(node.source,)),)


def run_tree(tree):
    return interpret(tree, leaf, classify_loop=lambda n, d: 'parallel_element'
        if n.attribute('kind') == t.ForKind.PARALLEL else 'serial_element')


def all_nodes(node):
    yield node
    for _, child in node.children:
        yield from all_nodes(child)


def test_nested_effective_range_and_parent_restoration():
    i, tree = example(condition=lambda i:t.And(i>=2, i<5))
    root = root_domain()
    result = interpret(tree, leaf, domain=root)
    items = list(leaves(result))
    assert len(items) == 2 and not root.expression_context.ranges
    for item in items:
        bounds = item.domain.expression_context.ranges[i]
        assert (int(bounds.min), int(bounds.extent)) == (2, 3)
        region = normalize(item.products[0].accesses[-1], item.domain)
        assert tuple((int(a), int(b)) for a,b in region.bounds) == ((2,5),)
        assert item.products[0].sources == (item.source,)
    loop_body = result.children[0][1]
    assert int(loop_body.domain.expression_context.ranges[i].extent) == 8


@pytest.mark.parametrize('scalar', [False, True])
def test_empty_branch_and_rank_zero_region(scalar):
    _, tree = example(condition=lambda i:i>=8, scalar=scalar)
    result = run_tree(tree)
    assert not list(leaves(result))
    empty = next(n.domain for n in all_nodes(result) if n.domain.empty)
    _, original = example(scalar=scalar)
    live = next(leaves(run_tree(original)))
    fact = live.products[0].accesses[-1]
    absent = normalize(fact, empty)
    present = normalize(fact, live.domain)
    assert absent.empty and compare(absent, present).kind == 'disjoint'
    assert subtract(absent, present) == ((), '')


@pytest.mark.parametrize('kind', [t.ForKind.SERIAL, t.ForKind.PARALLEL])
def test_symbolic_order_matches_small_oracle(kind):
    i, tree = example(kind=kind, extent=3)
    a,b = list(leaves(run_tree(tree)))
    for x,y,left,right in product(range(3),range(3),range(2),range(2)):
        answer = precedes((a,b)[left], (a,b)[right], {i:x}, {i:y})
        expected = (x,left)<(y,right) if kind==t.ForKind.SERIAL else x==y and left<right
        assert bool(int(answer)) == expected


def test_symbolic_large_domain_is_not_expanded():
    _, tree = example(kind=t.ForKind.SERIAL, extent=10**9)
    result = run_tree(tree)
    assert len(list(leaves(result))) == 2
    assert len(list(all_nodes(result))) == 4


@pytest.mark.parametrize('parallel_outer',[False,True])
def test_nested_parallel_membership_qualifies_all_serial_order(parallel_outer):
    i,j=t.Var('i','int32'),t.Var('j','int32')
    body=t.SeqStmt([t.Evaluate(1),t.Evaluate(2)])
    specs=[(i,t.ForKind.SERIAL),(j,t.ForKind.PARALLEL)]
    if parallel_outer: specs.reverse()
    for var,kind in reversed(specs): body=t.For(var,0,2,kind,body)
    result=interpret(extract_structure(body),lambda node,domain:(node.source,),
        classify_loop=lambda n,d:'serial_element' if n.attribute('kind')==t.ForKind.SERIAL else 'parallel_element')
    nodes=list(leaves(result))
    for x,y,p,q,a,b in product(range(2),repeat=6):
        answer=precedes(nodes[a],nodes[b],{i:x,j:p},{i:y,j:q})
        assert bool(int(answer))==(p==q and (x,a)<(y,b))


def test_unknown_guard_keeps_local_gap_and_temporal_axis_is_structural():
    flag=t.Var('flag','bool')
    _,tree=example(condition=lambda _:flag)
    result=run_tree(tree)
    assert any('conditional_domain_not_rectangular' in n.gaps for n in all_nodes(result))
    _,tree=example(kind=t.ForKind.SERIAL)
    result=interpret(tree,leaf)
    assert any(a.execution == 'temporal' for n in all_nodes(result) for a in n.domain.axes)
    assert not any('temporal_transfer_not_implemented' in n.gaps for n in all_nodes(result))


def test_lexical_binding_refines_inner_branch():
    i,tree=example(condition=lambda i:i<3)
    # Pinned TIRx uses sequence-scoped Bind rather than LetStmt.
    n=t.Var('n','int32')
    stmt=tree.statement
    body=t.IfThenElse(i<n,stmt.body.then_case,None)
    tree=extract_structure(t.SeqStmt([t.Bind(n,t.IntImm('int32',3)),t.For(i,0,8,t.ForKind.PARALLEL,body)]))
    result=run_tree(tree)
    item=next(leaves(result))
    assert int(item.domain.expression_context.ranges[i].extent)==3
    assert n not in result.domain.expression_context.vmap


def project_for_test(result):
    """Mechanical test seam to the existing emitter, not a version resolver."""
    assert not [gap for n in all_nodes(result) for gap in n.gaps]
    buffers,rebases={},{}
    def convert(node):
        if node.domain.empty:
            return []
        if node.products:
            for op in node.products:
                size=op.accesses[-1].executed_elements
                for name in op.inputs+(op.output,):
                    buffers[name]=Buf(name,'register',(size,),'fp32')
                axis=node.domain.axes[-1]
                begin=int(node.domain.expression_context.ranges[axis.variable].min)
                origin=axis.variable if axis.execution=='serial_element' else t.IntImm(axis.variable.dtype,begin)
                # Explicit per-operand mechanical rebase for these contiguous
                # fixture fragments. Not a general R1b transformation algorithm.
                rebases[node.source.node_id]=tuple((access,origin,
                    node.domain.expression_context.analyzer.simplify(access.normalized_expressions[0]-origin),size)
                    for access in op.accesses)
            return list(node.products)
        children=[x for _,c in node.children for x in convert(c)]
        if node.kind=='loop' and children:
            body=node.children[0][1]
            axis=body.domain.axes[-1]
            if axis.execution=='serial_element':
                return [LoopN('serial_elements',axis.extent,None,body=children,sources=(node.source,))]
        return children
    items=convert(result)
    return Program(OrderedDict(cta=1),128,{},buffers,items,(),False),rebases


@pytest.mark.parametrize('kind,masked,expected', [(t.ForKind.PARALLEL,True,6),
    (t.ForKind.PARALLEL,False,16),(t.ForKind.SERIAL,False,16)])
def test_real_emitter_and_analyze_use_recursive_result(kind,masked,expected,monkeypatch):
    from conftest import needs_tilesight
    if needs_tilesight.args[0]:
        pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    import importlib.util
    from tilesight_for_tilelang.semantics import program
    def retired(*args,**kwargs):
        raise AssertionError('old dependency/structure authority must not run in this seam')
    for name in ('prepare_program','_ssa','_mark_carried','_structure_tagged'):
        if hasattr(program,name): monkeypatch.setattr(program,name,retired)
    if importlib.util.find_spec('tilesight_for_tilelang.semantics.reaching_versions'):
        from tilesight_for_tilelang.semantics import reaching_versions
        monkeypatch.setattr(reaching_versions,'analyze_versions',retired)
    i,tree=example(kind=kind,condition=(lambda i:t.And(i>=2,i<5)) if masked else None)
    result=run_tree(tree)
    # Check the actual source access, not merely the count or rebased tile size.
    for node in leaves(result):
        region=normalize(node.products[0].accesses[-1],node.domain)
        assert tuple((int(a),int(b)) for a,b in region.bounds)==(((2,5),) if masked else ((0,8),))
    neutral,rebases=project_for_test(result)
    ts=backend.load()
    emitted=emit_program(neutral,ts.sight,residency=1)
    analysis=backend.analyze(ts,emitted.program,backend.arch(ts))
    assert sum(op.executed_flops for op in analysis.ops.values())==expected
    assert analysis.launch('main').kernel_body_s>0
    # Inspect real target execution structure: serial repeats the A/B body,
    # whereas parallel is two aggregated operations, each with domain-sized work.
    body=emitted.program.launches[0].body
    if kind==t.ForKind.SERIAL:
        assert isinstance(body,ts.sight.Loop) and body.trip_count==8
        assert isinstance(body.body,ts.sight.Sequence)
        assert [op.op_id for op in body.body.children]==['a','b']
    else:
        assert not isinstance(body,ts.sight.Loop)
    sites=list(emitted.program.op_sites())
    assert [site.op.op_id for site in sites]==['a','b']
    assert all(op.timing is None for op in (site.op for site in sites))
    by_id={site.op.op_id:site.op for site in sites}
    for source in emitted.sources:
        assert len(source.source_nodes)==1
        mappings=rebases[source.source_nodes[0]]
        target=by_id[source.operation]
        assert tuple(a.value for a,_,_,_ in mappings if a.mode=='read')==target.reads
        assert tuple(a.value for a,_,_,_ in mappings if a.mode=='write')==target.writes
        for access,origin,coordinate,size in mappings:
            assert neutral.buffers[access.value].shape==(size,)
            for index in range(2,5) if masked else range(8):
                evaluate=lambda expr:int(tvm.arith.Analyzer().simplify(
                    t.stmt_functor.substitute(expr,{i:t.IntImm('int32',index)})))
                assert evaluate(origin+coordinate)==index
                assert evaluate(coordinate)==(0 if kind==t.ForKind.SERIAL else index-(2 if masked else 0))
    # Read the real native execution structure, not only flat op_sites/work.
    from tilesight.modeling.program.lowering import lower_launch
    lowered=lower_launch(emitted.program.launches[0],'domain_probe',ts.sight.WorkGroup(),backend.options(ts))
    region=lowered.region
    if kind==t.ForKind.SERIAL:
        assert type(region).__name__=='LoopRegion' and region.trip_count==8
        native_names=[child.phase.name for child in region.body.children]
        assert native_names==['a','b']
        assert [(k,n) for k in range(region.trip_count) for n in native_names]==[
            (k,n) for k in range(8) for n in ('a','b')]
