"""Task wrappers and carrier coordinates must not be conflated."""
import pytest
from conftest import needs_tilelang


@needs_tilelang
@pytest.mark.parametrize('tasks', [2, 7])
def test_next_task_prefetch_is_proved_before_average_task_projection(tasks):
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm, t = api()
    tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((2,), 'uint64', name='bar', scope='shared.barrier')
    pw,pk,cw,ck=[t.Var(n,'int32') for n in ('pw','pk','cw','ck')]
    def wait(phase, slot=0):
        return t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[slot],phase))
    def arrive(slot):
        return t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[slot]))
    producer=t.For(pw,0,tasks,t.ForKind.SERIAL,
        t.For(pk,0,4,t.ForKind.SERIAL,t.SeqStmt([wait((pw*4+pk-1)%2,1),arrive(0)])))
    consumer=t.SeqStmt([wait(0),arrive(1),t.For(cw,0,tasks,t.ForKind.SERIAL,t.SeqStmt([
        t.For(ck,1,3,t.ForKind.SERIAL,t.SeqStmt([wait((cw*4+ck)%2),arrive(1)])),
        t.IfThenElse(cw+1<tasks,t.SeqStmt([wait(((cw+1)*4)%2),arrive(1)]),None)]))])
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,
        t.IfThenElse(tx<128,producer,consumer))
    source=bind(t.AttrStmt(iv,'thread_extent',256,scope))
    storage=next(s for s in source.storages.values() if s['name']=='bar')
    source.nodes[source.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(128,128)),)
    result=analyze_dependencies(source)
    p=next(iter(result.dependency_plan.preparations.values()))
    assert not p.protocol_analysis['requirements'],p.protocol_analysis['requirements']
    evidence=p.task_analysis['protocol_boundary_projection']
    assert not evidence['source_analysis']['requirements']
    assert evidence['source_analysis']['channels'][0]['exit_state']['next_generation']==4*tasks
    channel,=evidence['channels']
    assert any(r['task_distance']==-1 and r['resolution']=='finite_boundary_rebase'
               for r in channel['projection'])
    assert not p.projection_analysis['output_requirements'],p.projection_analysis['output_requirements']
    assert source.operations is result.operations and source.work_profiles is result.work_profiles
    assert p.task_analysis['averaging']['means'][0]['modeled_round_count']==4
    assert any('persistent_finite_task_boundary_serialized' in r.assumptions
               for r in result.dependency_plan.regions.values())


@needs_tilelang
def test_variable_task_prefetch_uses_closed_model_proof_with_odd_slot_frame():
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm,t=api()
    tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    bar=t.decl_buffer((4,),'uint64',name='bar',scope='shared.barrier')
    out=t.decl_buffer((256,),'int32',name='out')
    def wait(index,phase):
        return t.Evaluate(intrin(t,'handle','tl.mbarrier_wait_parity',bar[index],phase))
    def arrive(index):
        return t.Evaluate(intrin(t,'handle','tirx.ptx_arrive_barrier',bar[index]))
    def role(producer):
        task,k=[t.Var(('p' if producer else 'c')+n,'int32') for n in ('task','k')]
        g=t.decl_buffer((1,),'int32',name='pg' if producer else 'cg',scope='local')
        n=task+3
        point=g[0]+k
        pair=([wait(2+point%2,t.bitwise_xor(point//2%2,1)),arrive(point%2)] if producer else
              [wait(point%2,point//2%2),arrive(2+point%2)])
        inner=t.For(k,0 if producer else 1,n if producer else n-1,t.ForKind.SERIAL,
            t.SeqStmt([t.BufferStore(out,k,[tx]),*pair]))
        tail=[] if producer else [t.IfThenElse(task+1<4,t.SeqStmt([
            wait((g[0]+n)%2,(g[0]+n)//2%2),arrive(2+(g[0]+n)%2)]),None)]
        prefix=[] if producer else [wait(0,0),arrive(2)]
        return t.SeqStmt([t.BufferStore(g,0,[0]),*prefix,
            t.For(task,0,4,t.ForKind.SERIAL,t.SeqStmt([inner,*tail,t.BufferStore(g,g[0]+n,[0])]))])
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,
        t.IfThenElse(tx<128,role(True),role(False)))
    source=bind(t.AttrStmt(iv,'thread_extent',256,scope),(out,))
    storage=next(s for s in source.storages.values() if s['name']=='bar')
    source.nodes[source.root_ref].attributes['barrier_initialization']=((storage['symbol_ref'],(128,)*4),)
    result=analyze_dependencies(source)
    p=next(iter(result.dependency_plan.preparations.values()))
    assert not p.protocol_analysis['requirements'],p.protocol_analysis['requirements']
    evidence=p.task_analysis['protocol_boundary_projection']
    assert evidence['proof_domain']=='repeated_average_task'
    assert not evidence['source_analysis']['requirements']
    assert any(row['resource_frame_rebased'] for c in evidence['channels'] for row in c['projection'])
    assert not p.projection_analysis['output_requirements'],p.projection_analysis['output_requirements']
    assert source.work_profiles is result.work_profiles


@needs_tilelang
@pytest.mark.parametrize('known_count', [True, False])
def test_instruction_submission_loop_does_not_hide_enclosing_handoff(known_count):
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency.facts import Facts
    from tilesight_for_tilelang.frontend.dependency.ws.prepare import prepare
    from tilesight_for_tilelang.frontend.dependency.ws.averaging import model
    tvm, _ = api()
    t, mma, wait, wrap = setup()
    task, k, instruction = [t.Var(n, 'int32') for n in ('task', 'k', 'instruction')]
    counts = t.decl_buffer((1,), 'int32', name='counts')
    count = 4 if known_count else counts[0]
    inner = t.For(k, 0, count, t.ForKind.SERIAL, t.SeqStmt([
        t.For(instruction, 0, 8, t.ForKind.SERIAL, mma()), wait(0)]))
    scope = t.AttrStmt(tvm.runtime.convert([128]), 'kWarpSpecializationScope', 0,
                      t.For(task, 0, 3, t.ForKind.SERIAL, inner))
    m = bind(wrap(scope), (counts,))
    f = Facts(m)
    p = prepare(f, m.nodes[m.root_ref])
    result = model(f, p)
    carrier = next(r for r, loop in p.loops.items() if m.symbols[loop['axis']['axis_id']]['name'] == 'k')
    assert result is not None
    if known_count:
        assert result['status'] == 'ready' and result['task_count'] == 3
        assert [r['loop_ref'] for r in result['means']] == [carrier]
        assert result['means'][0]['modeled_round_count'] == 4
    else:
        assert result['status'] == 'pending'
        assert result['reason'] == 'persistent_inner_count_formula_unresolved'
        assert result['owner'] == carrier


@needs_tilelang
def test_negated_task_guard_has_the_operand_period():
    from types import SimpleNamespace
    from test_frontend_s3 import api
    from tilesight_for_tilelang.frontend.dependency.ws.normalize import period
    _, t = api()
    k = t.Var('task', 'int32')
    assert period(SimpleNamespace(t=t), t.Not(k < 6), k) == 1
    assert period(SimpleNamespace(t=t), t.Not(k % 3 == 0), k) == 3


@needs_tilelang
@pytest.mark.parametrize('rounds', [7, 64, 8192])
def test_periodic_source_alternatives_share_one_async_commit_rank(rounds):
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm, _ = api()
    t, mma, wait, wrap = setup()
    k = t.Var('k', 'int32')
    body = t.For(k, 0, rounds, t.ForKind.SERIAL, t.SeqStmt([
        t.IfThenElse(k % 2 == 0, mma(), mma()), wait(0)]))
    scope = t.AttrStmt(tvm.runtime.convert([128]), 'kWarpSpecializationScope', 0, body)
    result = analyze_dependencies(bind(wrap(scope)))
    p = next(iter(result.dependency_plan.preparations.values()))
    assert not p.queue_analysis['requirements'], p.queue_analysis['requirements']
    strand, = p.queue_analysis['strands']
    assert strand['exit_state']['committed_group_count'] == rounds
    assert not strand['exit_state']['pending_groups']
    edges = [e for e in strand['relations'] if e['reason'] == 'async_wait_complete']
    assert sum(e['source_coordinates']['count'] for e in edges) == rounds
    assert all(e['source_coordinates']['first'] == e['target_coordinates']['first'] and
               (e['source_coordinates']['count'] == 1 or
                e['source_coordinates']['step'] == e['target_coordinates']['step']) for e in edges)
    assert len(edges) < 10


@needs_tilelang
@pytest.mark.parametrize('tasks', [2, 3])
@pytest.mark.parametrize('subtasks', [1, 2])
def test_average_task_preserves_total_work_with_variable_inner_count(tasks, subtasks):
    from math import prod
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.assembly.structure import translate
    from tilesight_for_tilelang.frontend.dependency.work import quantities
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    out = t.decl_buffer((256,), 'int32', name='out')
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    def role(name):
        w, k = t.Var(name + '_task', 'int32'), t.Var(name + '_step', 'int32')
        sub = t.Var(name + '_sub', 'int32')
        inner = t.For(k, 0, w + 1, t.ForKind.SERIAL, t.SeqStmt([
                t.BufferStore(out, k, [tx]),
                t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared', 3, 256))]))
        if subtasks > 1:
            inner = t.For(sub, 0, subtasks, t.ForKind.SERIAL, inner)
        return t.For(w, 0, tasks, t.ForKind.SERIAL, inner)
    scope = t.AttrStmt(tvm.runtime.convert([128, 128]), 'kWarpSpecializationScope', 0,
                      t.IfThenElse(tx < 128, role('a'), role('b')))
    source = bind(t.AttrStmt(iv, 'thread_extent', 256, scope), (out,))
    result = analyze_dependencies(source)
    p = next(iter(result.dependency_plan.preparations.values()))
    assert p.task_analysis['averaging']['status'] == 'ready'
    assert not p.projection_analysis['output_requirements'], p.projection_analysis['output_requirements']
    structure = translate(result.dependency_plan.structure, result.dependency_plan.regions)
    total = 0
    for region in result.dependency_plan.regions.values():
        for event in region.events.values():
            axes = structure.enclosing_axes[event.event_id]
            values, issues = quantities(result, event, axes)
            assert not issues, issues
            repeats = prod(int(a['extent'].value) for a in axes)
            total += sum(v * repeats for q, v in values if q['metric'] == 'write_bytes')
    assert total == 256 * 4 * subtasks * tasks * (tasks + 1) / 2
    assert p.task_analysis['averaging']['task_count'] == tasks * subtasks


@needs_tilelang
@pytest.mark.parametrize('rounds', [8, 8192])
def test_slot_selector_loop_remains_one_queue_action_per_round(rounds):
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm, _ = api()
    t, mma, wait, wrap = setup()
    k, slot = t.Var('k', 'int32'), t.Var('slot', 'int32')
    body = t.For(k, 0, rounds, t.ForKind.SERIAL,
        t.For(slot, 0, 3, t.ForKind.SERIAL,
            t.IfThenElse(slot == k % 3, t.SeqStmt([mma(), wait(0)]), None)))
    scope = t.AttrStmt(tvm.runtime.convert([128]), 'kWarpSpecializationScope', 0, body)
    m = analyze_dependencies(bind(wrap(scope)))
    p = next(iter(m.dependency_plan.preparations.values()))
    assert not p.queue_analysis['requirements'], p.queue_analysis['requirements']
    strand, = p.queue_analysis['strands']
    assert strand['exit_state']['committed_group_count'] == rounds
    assert not strand['exit_state']['pending_groups']
    assert len(strand['relations']) < 10


@needs_tilelang
@pytest.mark.parametrize('tasks', [2, 8, 8192])
@pytest.mark.parametrize('mechanism', ['mbarrier', 'named'])
def test_task_average_solves_one_barrier_group_without_task_expansion(tasks, mechanism):
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    bar = t.decl_buffer((1,), 'uint64', name='bar', scope='shared.barrier')
    out = t.decl_buffer((256,), 'int32', name='out')
    def role(name):
        w, k = t.Var(name + '_task', 'int32'), t.Var(name + '_step', 'int32')
        if mechanism == 'named':
            return t.For(w, 0, tasks, t.ForKind.SERIAL,
                t.For(k, 0, 4, t.ForKind.SERIAL, t.SeqStmt([
                    t.BufferStore(out, k, [tx]),
                    t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared', 3, 256))])))
        return t.For(w, 0, tasks, t.ForKind.SERIAL,
            t.For(k, 0, 4, t.ForKind.SERIAL, t.SeqStmt([
                t.Evaluate(intrin(t, 'handle', 'tirx.ptx_arrive_barrier', bar[0])),
                t.Evaluate(intrin(t, 'handle', 'tl.mbarrier_wait_parity', bar[0], (w * 4 + k) % 2))])))
    scope = t.AttrStmt(tvm.runtime.convert([128, 128]), 'kWarpSpecializationScope', 0,
                      t.IfThenElse(tx < 128, role('producer'), role('consumer')))
    m = bind(t.AttrStmt(iv, 'thread_extent', 256, scope), (out,))
    if mechanism == 'mbarrier':
        storage = next(s for s in m.storages.values() if s['name'] == 'bar')
        m.nodes[m.root_ref].attributes['barrier_initialization'] = ((storage['symbol_ref'], (256,)),)
    result = analyze_dependencies(m)
    p = next(iter(result.dependency_plan.preparations.values()))
    analysis = p.protocol_analysis if mechanism == 'mbarrier' else p.named_analysis
    assert not analysis['requirements'], analysis['requirements']
    channel = analysis['channels'][0]
    generations = channel['exit_state']['next_generation'] if mechanism == 'mbarrier' else channel['closed_generation_count']
    assert generations == 4
    assert p.task_analysis['averaging']['task_count'] == tasks
    assert p.task_analysis['averaging']['cap16'] is False
    assert not result.dependency_plan.coverage['requirements'], result.findings
    assert m.operations is result.operations and m.contexts is result.contexts
    assert len(analysis['relations']) <= 32
    assert len(p.events) < 20
    for row in analysis['relations']:
        assert row['source_coordinates']['first'] == row['target_coordinates']['first']
    assert not p.graph_analysis['requirements'], p.graph_analysis['requirements']
    if tasks <= 8:
        from test_frontend_s6_ws_graph import assert_acyclic
        assert_acyclic(p.graph_analysis)


@needs_tilelang
@pytest.mark.parametrize('tasks', [1, 2, 8])
def test_task_inventory_preserves_inner_pipeline_and_source_membership(tasks):
    from test_frontend_s6_completion import setup
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    tvm, _ = api()
    t, mma, wait, wrap = setup()
    w, k = t.Var('w', 'int32'), t.Var('k', 'int32')
    body = t.For(w, 0, tasks, t.ForKind.SERIAL, t.SeqStmt([
        t.For(k, 0, 9, t.ForKind.SERIAL, t.SeqStmt([mma(), t.IfThenElse(k > 0, wait(1), None)])),
        wait(0)]))
    scope = t.AttrStmt(tvm.runtime.convert([128]), 'kWarpSpecializationScope', 0, body)
    source = bind(wrap(scope))
    m = analyze_dependencies(source)
    prepared = next(iter(m.dependency_plan.preparations.values()))
    task, = prepared.task_analysis.get('source_task_inventory', prepared.task_analysis['tasks'])
    assert task['count'] == tasks
    assert len(task['inner_protocol_loop_refs']) == 1
    assert len(prepared.loops) == 2
    assert source.operations is m.operations and source.contexts is m.contexts
    assert prepared.task_analysis['main_loop_expansion'] is False
    if tasks == 1:
        assert prepared.task_analysis['transparent_loop_refs'] == (task['task_loop_ref'],)
        assert not prepared.queue_analysis['requirements']
        strand, = prepared.queue_analysis['strands']
        assert strand['exit_state']['committed_group_count'] == 9
        assert not strand['exit_state']['pending_groups']
        edges = [r for r in strand['relations'] if r['reason'] == 'async_wait_complete' and r['target_loop_ref']]
        assert sum(r['source_coordinates']['count'] for r in edges) == 8
        assert all(r['distance'] == 1 for r in edges)
    else:
        assert prepared.task_analysis['transparent_loop_refs'] == (task['task_loop_ref'],)
        assert prepared.task_analysis['averaging']['task_count'] == tasks
        assert task['classification'] == 'repeated_task_candidate'
        assert not prepared.queue_analysis['requirements']
        strand, = prepared.queue_analysis['strands']
        assert strand['exit_state']['committed_group_count'] == 9
        assert not strand['exit_state']['pending_groups']
        edges = [r for r in strand['relations'] if r['reason'] == 'async_wait_complete']
        observed = set()
        for edge in edges:
            a, b = edge['source_coordinates'], edge['target_coordinates']
            for i in range(a['count']):
                observed.add((a['first'] + a['step'] * i,
                              b['first'] + b['step'] * i if edge['target_loop_ref'] else 'drain'))
        assert observed == {(k, k + 1 if k < 8 else 'drain') for k in range(9)}
        assert len(strand['relations']) < 40


@needs_tilelang
def test_short_task_only_work_is_an_explicit_model_discard_not_source_total_repair(monkeypatch):
    from math import prod
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from test_frontend_call_effects import intrin
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.assembly.structure import translate
    from tilesight_for_tilelang.frontend.dependency.work import quantities
    from tilesight_for_tilelang.frontend.dependency.ws import averaging
    from tilesight_for_tilelang.frontend.query import Query
    project = averaging.project
    checked = []
    def check_projection(facts, prepared):
        projected, result, spec = project(facts, prepared)
        if spec and spec.get('status') == 'ready':
            raw = Query(projected.m)
            for ref in spec['projected_guard_bounds']:
                ctx = projected.m.contexts[projected.m.expression_contexts[ref]]
                value = projected.q.resolve(ref, ctx, 'value_dependency')
                expected = raw.resolve(ref, ctx, 'value_dependency')
                assert value.state == expected.state == 'known'
                assert facts.q.tvm.ir.structural_equal(value.value, expected.value)
                checked.append(ref)
        return projected, result, spec
    monkeypatch.setattr(averaging, 'project', check_projection)
    tvm,t=api();tx=t.Var('tx','int32')
    out=t.decl_buffer((256,),'int32',name='out')
    iv=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    def role(name):
        w,k=t.Var(name+'task','int32'),t.Var(name+'step','int32')
        return t.For(w,0,3,t.ForKind.SERIAL,t.For(k,0,2*w+1,t.ForKind.SERIAL,t.SeqStmt([
            t.BufferStore(out,k,[tx]),
            t.IfThenElse(t.And(k==0,k==2*w),t.BufferStore(out,99,[tx]),None),
            t.Evaluate(intrin(t,'int32','tirx.tvm_storage_sync','shared',3,256))])))
    scope=t.AttrStmt(tvm.runtime.convert([128,128]),'kWarpSpecializationScope',0,
                    t.IfThenElse(tx<128,role('a'),role('b')))
    m=analyze_dependencies(bind(t.AttrStmt(iv,'thread_extent',256,scope),(out,)))
    p=next(iter(m.dependency_plan.preparations.values()))
    assert not p.projection_analysis['output_requirements'],p.projection_analysis['output_requirements']
    ledger=m.dependency_plan.model.source_differences
    assert ledger and all(r['disposition']=='averaged_activation_discarded' for r in ledger)
    discarded_stores=[r for r in ledger if m.operations[r['operation_ref']].semantics['opcode']=='buffer_store']
    assert len(discarded_stores)==2
    assert not any(r.origin=='averaged_finite_task_work' for r in m.dependency_plan.regions.values())
    source_total=sum(float(p['total'].value) for p in m.work_profiles.values()
                     if p['quantity']['metric']=='write_bytes')
    assert source_total==256*4*(1+3+5+1)
    structure=translate(m.dependency_plan.structure,m.dependency_plan.regions)
    total=0
    for region in m.dependency_plan.regions.values():
        for e in region.events.values():
            axes=structure.enclosing_axes[e.event_id]
            record=m.dependency_plan.model.event_facts[e.event_id]
            values,issues=record.quantities,record.issues
            assert not issues,issues
            total+=sum(v for q,v in values if q['metric']=='write_bytes')*prod(int(a['extent'].value) for a in axes)
    assert total==256*4*(1+3+5)
    assert checked
