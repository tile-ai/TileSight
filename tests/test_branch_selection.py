"""Selected scenarios share identities, not unresolved original joins."""
import json
from dataclasses import replace
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import QueryScenario, SourceRef, SelectedStructureResult


def test_scenario_domains_never_borrow_a_sibling_choice():
    source = SourceRef(('branch',))
    view = QueryScenario((('root', None), ('left', 'root'), ('right', 'root')),
                         (((0,), 'left'), ((1,), 'right'), ((), 'root')),
                         ((source, 'left', 'then'),))
    assert view.choice(source, (0,)) == 'then'
    assert view.choice(source, (1,)) is None
    assert view.choice(source, ()) is None
    parent = replace(view, choices=((source, 'root', 'else'),))
    assert parent.choice(source, (0,)) == parent.choice(source, (1,)) == 'else'
    both = replace(view, choices=(*view.choices, (source, 'right', 'else')))
    assert both.choice(source, (0,)) == 'then' and both.choice(source, (1,)) == 'else'


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    return tvm.tirx, analyze_structure, select_branches


@needs_tilelang
def test_selected_assignments_feed_later_choice_and_loop_without_mutating_original():
    from tilesight_for_tilelang.semantics.structure_pass import structure_report, walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    t, analyze, select = native()
    flag = t.Var('flag', 'bool')
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    context = ExpressionContext({})
    context.input_symbols.add(flag)
    k = t.Var('k', 'int32')
    s = t.decl_buffer((1,), 'int32', name='count', scope='local.var')
    raw = analyze(t.SeqStmt([
        t.IfThenElse(flag, t.BufferStore(s, 3, [0]), t.BufferStore(s, 9, [0])),
        t.IfThenElse(t.BufferLoad(s, [0]) == 3,
            t.For(k, 0, t.BufferLoad(s, [0]), t.ForKind.SERIAL, t.Evaluate(k)), t.Evaluate(99))]), context)
    before = json.dumps(structure_report(raw), sort_keys=True)
    chosen = select(raw)
    assert isinstance(chosen, SelectedStructureResult)
    assert [s.basis for s in chosen.selections] == ['assumed_first', 'resolved']
    loops = [n for n in walk_structure(chosen.normalized_root) if n.loop]
    assert len(loops) == 1 and loops[0].loop.numeric_extent == 3
    assert not any(n.kind == 'branch' for n in walk_structure(chosen.normalized_root))
    assert json.dumps(structure_report(raw), sort_keys=True) == before
    report = branch_selection_report(chosen)
    assert report['summary']['ordinary_branches_remaining'] == 0
    assert report['summary']['choices']['assumed_first'] == 1


@needs_tilelang
def test_repeated_selection_keeps_traversal_owned_workload_lineage():
    from tilesight_for_tilelang.semantics.value_binding import operation_identity
    t, analyze, select = native()
    bx = t.Var('bx', 'int32')
    axis = t.IterVar(None, bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    out = t.decl_buffer((8,), 'int32')
    first = select(analyze(t.AttrStmt(axis, 'thread_extent', 8,
        t.IfThenElse(bx >= 2, t.BufferStore(out, bx + 1, [bx]), None))))
    coordinate = next(c for c in first.queries.index.coordinates if c.kind == 'cta')
    second = select(first, coordinate_bindings=((coordinate.symbol_id, 2),))
    third = select(second, coordinate_bindings=((coordinate.symbol_id, 2),))
    first_ids = {operation_identity(site) for site in first.operation_sites}
    assert second.operation_projections and third.operation_projections
    assert all(p.workload_ref in first_ids for p in second.operation_projections)
    assert all(p.workload_ref in first_ids for p in third.operation_projections)
    assert all(not p.diagnostics for p in (*second.operation_projections,
                                           *third.operation_projections))
    assert any(p.current_operation_id != p.workload_ref for p in second.operation_projections)
    assert all(len(p.lineage) == 3 for p in third.operation_projections)


@needs_tilelang
def test_repeated_selection_uses_the_parent_partition_containing_the_cta():
    from tilesight_for_tilelang.semantics.value_binding import operation_identity
    t, analyze, select = native()
    bx = t.Var('bx', 'int32')
    axis = t.IterVar(None, bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    out = t.decl_buffer((8,), 'int32')
    first = select(analyze(t.AttrStmt(axis, 'thread_extent', 8,
        t.IfThenElse(bx != 4, t.BufferStore(out, bx + 1, [bx]), None))))
    coordinate = next(c for c in first.queries.index.coordinates if c.kind == 'cta')
    first_sites = {operation_identity(site): site for site in first.operation_sites}
    transitions = {(transition.source, transition.current_occurrence): transition
                   for transition in first.placement_transitions}
    expected = {identity for identity, site in first_sites.items() if site.kind == 'store'
                and any(symbol == coordinate.symbol_id and minimum <= 5 < minimum + extent
                        for symbol, minimum, extent in
                        transitions[(site.source, site.occurrence)].domain_box)}
    assert len(expected) == 1
    second = select(first, coordinate_bindings=((coordinate.symbol_id, 5),))
    second_sites = {operation_identity(site): site for site in second.operation_sites}
    actual = {projection.workload_ref for projection in second.operation_projections
              if second_sites[projection.current_operation_id].kind == 'store'}
    assert actual == expected
    assert all(not projection.diagnostics for projection in second.operation_projections)


@needs_tilelang
def test_loop_choice_uses_first_iteration_only_for_predicate():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, analyze, select = native()
    k = t.Var('k', 'int32')
    chosen = select(analyze(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(k < 2, t.Evaluate(k + 1), t.Evaluate(k + 9)))))
    assert chosen.selections[0].basis == 'resolved'
    assert chosen.selections[0].representative_bindings[0][2] == 0
    leaves = [n for n in walk_structure(chosen.normalized_root) if n.kind == 'evaluate']
    assert len([n for n in leaves if str(n.syntax.attribute('value')) == 'k + 1']) == 1
    assert not any(str(n.syntax.attribute('value')) == 'k + 9' for n in leaves)
    assert all(n.context.axes[0].numeric_extent == 8 for n in leaves)
    assert len(chosen.issuers.scopes) == 1


@needs_tilelang
@pytest.mark.parametrize('flag,expected', [(0, 5), (1, 7)])
def test_empty_else_retains_incoming_definition(flag, expected):
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, analyze, select = native()
    s = t.decl_buffer((1,), 'int32', name='s', scope='local.var')
    k = t.Var('k', 'int32')
    chosen = select(analyze(t.SeqStmt([t.BufferStore(s, 5, [0]),
        t.IfThenElse(t.IntImm('bool', flag), t.BufferStore(s, 7, [0]), None),
        t.For(k, 0, t.BufferLoad(s, [0]), t.ForKind.SERIAL, t.Evaluate(k))])))
    assert next(n for n in walk_structure(chosen.normalized_root) if n.loop).loop.numeric_extent == expected


@needs_tilelang
def test_thread_roles_and_unresolved_thread_alias_are_not_selected_away():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    t, analyze, select = native()
    tx = t.Var('tx', 'int32')
    axis = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    alias = t.Var('alias', 'int32')
    body = t.SeqStmt([t.Bind(alias, t.call_extern('int32', 'opaque', tx)),
        t.IfThenElse(alias < 16, t.Evaluate(10), t.Evaluate(20))])
    chosen = select(analyze(t.AttrStmt(axis, 'thread_extent', 32, body)))
    assert chosen.selections[0].arm == 'preserve_domain'
    groups = [n for n in walk_structure(chosen.normalized_root) if n.kind == 'domain_group']
    assert len(groups) == 1 and len(groups[0].children) == 2
    assert len(chosen.issuers.scopes) >= 3
    assert groups[0].branch is None and groups[0].participation is not None
    assert groups[0].participation.diagnostics
    assert all(n.branch is None for n in walk_structure(chosen.normalized_root))
    report = branch_selection_report(chosen)
    assert report['summary']['control_selection_status'] == 'complete'
    assert report['summary']['participation_status'] == 'limited'
    assert report['summary']['coverage_status'] == 'limited'
    assert report['participation_issues']
    assert not any(i['reason'] == 'branch_participation_unresolved' for i in report['summary']['issues'])
    from tilesight_for_tilelang.report import render_selection_markdown
    rendered = render_selection_markdown({'selection': report})
    assert 'Thread participation findings' in rendered and 'participation=' in rendered


@needs_tilelang
def test_unresolved_thread_extent_keeps_both_roles():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, analyze, select = native()
    tx, n = t.Var('tx', 'int32'), t.Var('threads', 'int32')
    axis = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    chosen = select(analyze(t.AttrStmt(axis, 'thread_extent', n,
        t.IfThenElse(tx < 16, t.Evaluate(10), t.Evaluate(20)))))
    assert chosen.selections[0].arm == 'preserve_domain'
    group = next(n for n in walk_structure(chosen.normalized_root) if n.kind == 'domain_group')
    assert len(group.children) == 2 and chosen.coverage_status == 'limited'
    assert group.branch is None and group.participation.classification == 'unresolved'


@needs_tilelang
@pytest.mark.parametrize('mixed', [False, True])
def test_known_thread_axis_does_not_certify_another_unknown_axis(mixed):
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    t, analyze, select = native()
    tx, ty, n = t.Var('tx', 'int32'), t.Var('ty', 'int32'), t.Var('threads', 'int32')
    x = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    y = t.IterVar(None, ty, t.IterVar.ThreadIndex, 'threadIdx.y')
    condition = t.And(tx < 16, ty == 0) if mixed else tx < 16
    chosen = select(analyze(t.AttrStmt(y, 'thread_extent', 2, t.AttrStmt(x, 'thread_extent', n,
        t.IfThenElse(condition, t.Evaluate(10), t.Evaluate(20))))))
    group = next(n for n in walk_structure(chosen.normalized_root) if n.participation is not None)
    assert len(group.children) == 2 and group.participation.classification == 'unresolved'
    report = branch_selection_report(chosen)
    assert report['summary']['control_selection_status'] == 'complete'
    assert report['summary']['participation_status'] == 'limited'


@needs_tilelang
def test_thread_filter_is_local_to_its_operations_and_not_a_choice():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    t, analyze, select = native()
    tx = t.Var('tx', 'int32')
    axis = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    chosen = select(analyze(t.AttrStmt(axis, 'thread_extent', 256, t.SeqStmt([
        t.IfThenElse(tx < 128, t.Evaluate(10), None), t.Evaluate(20)]))))
    leaves = {int(n.syntax.attribute('value')): n for n in walk_structure(chosen.normalized_root)
              if n.kind == 'evaluate' and isinstance(n.syntax.attribute('value'), t.IntImm)}
    assert leaves[10].context.predicates
    assert not leaves[20].context.predicates
    bindings = {b.occurrence: b for b in chosen.issuers.bindings}
    assert bindings[leaves[10].occurrence].issuer_ref != bindings[leaves[20].occurrence].issuer_ref
    assert bindings[leaves[20].occurrence].issuer_ref == 'issuer:cta'
    report = branch_selection_report(chosen)
    assert report['summary']['control_choice_count'] == 0
    assert report['summary']['participant_group_count'] == 1
    assert report['summary']['participation_status'] == 'complete'


@needs_tilelang
def test_unresolved_loop_bound_is_context_not_control_selection_failure():
    from tilesight_for_tilelang.semantics.branch_selection import branch_selection_report
    t, analyze, select = native()
    k = t.Var('k', 'int32')
    extent = t.call_extern('int32', 'unknown_count')
    chosen = select(analyze(t.For(k, 0, extent, t.ForKind.SERIAL, t.Evaluate(k))))
    report = branch_selection_report(chosen)
    assert report['summary']['coverage_status'] == 'limited'
    assert report['summary']['control_selection_status'] == 'complete'
    assert report['summary']['context_status'] == 'limited'
    assert report['summary']['participation_status'] == 'complete'
    assert report['context_issues'] and not report['participation_issues']


@needs_tilelang
def test_non_ws_thread_domains_keep_interim_conflicts_unordered():
    from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies, dependency_report
    t, analyze, select = native()
    tx = t.Var('tx', 'int32')
    axis = t.IterVar(None, tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    s = t.decl_buffer((1,), 'float32', scope='shared')
    left = t.SeqStmt([t.BufferStore(s, t.FloatImm('float32', 1), [0]),
                     t.BufferStore(s, t.FloatImm('float32', 2), [0])])
    original = analyze(t.AttrStmt(axis, 'thread_extent', 32,
        t.IfThenElse(tx < 16, left, t.Evaluate(s[0]))))
    report = dependency_report(analyze_dependencies(select(original)))
    conflicts = [c for c in report['ordinary']['candidates'] if c['selection'] == 'unordered_concurrent']
    assert len([c for c in conflicts if c['kind'] == 'RAW']) == 2
    assert all(c['ordering'] is None for c in conflicts)
    assert report['ordinary']['routing']['status'] == 'ordinary'


@needs_tilelang
def test_selected_missing_inventory_is_not_globally_disabled():
    from tilesight_for_tilelang.semantics.structure_pass import assemble_structure
    t, analyze, select = native()
    original = analyze(t.SeqStmt([t.Evaluate(1), t.Evaluate(2)]))
    chosen = select(original)
    truncated = replace(chosen.normalized_root, children=chosen.normalized_root.children[:1])
    broken = assemble_structure(chosen.raw_root, truncated, chosen.queries,
                                excluded_sources=(s for s, _, _ in chosen.exclusions))
    assert broken.missing_sources


@needs_tilelang
def test_condition_effect_and_original_reference_ids_survive_selection():
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    t, analyze, select = native()
    s = t.decl_buffer((1,), 'int32', name='s', scope='local.var')
    k = t.Var('k', 'int32')
    call = t.call_extern('bool', 'mutate', t.call_intrin('handle', 'tirx.address_of', t.BufferLoad(s, [0])))
    original = analyze(t.SeqStmt([t.BufferStore(s, 3, [0]),
        t.IfThenElse(call, t.Evaluate(1), None),
        t.For(k, 0, t.BufferLoad(s, [0]), t.ForKind.SERIAL, t.Evaluate(k))]))
    chosen = select(original)
    assert next(n for n in walk_structure(chosen.normalized_root) if n.loop).loop.numeric_extent is None
    assert any(s.name == 'tirx.call_extern' for s in chosen.operation_sites)
    original_refs = {r.reference_id for u in original.queries.index.uses for r in u.references}
    assert original_refs == {r.reference_id for u in chosen.queries.index.uses for r in u.references}


@needs_tilelang
def test_numeric_select_is_not_structural_selection():
    t, analyze, select = native()
    flag = t.Var('flag', 'bool')
    chosen = select(analyze(t.Evaluate(t.if_then_else(flag, t.IntImm('int32', 1), t.IntImm('int32', 2)))))
    assert not chosen.selections
    assert any(s.name == 'tirx.if_then_else' for s in chosen.operation_sites)


@needs_tilelang
@pytest.mark.parametrize('stage', ['selection', 'workload', 'dependency'])
def test_entry_sends_the_selected_artifact_to_consumers(monkeypatch, tmp_path, stage):
    from tilesight_for_tilelang import api
    from tilesight_for_tilelang.capture import Capture, DeviceFacts
    from tilesight_for_tilelang.report import write_bundle
    from tilesight_for_tilelang.semantics import workload, dependency_pass, branch_selection
    t, _, _ = native()
    prim = t.PrimFunc([], t.IfThenElse(t.IntImm('bool', 0), t.Evaluate(1), t.Evaluate(2)))
    monkeypatch.setattr(api, 'capture', lambda *a, **k: Capture(prim,
        DeviceFacts('test', (1,1,1), (32,1,1), 0, ()), 'sm_90a', (), ()))
    selected, consumed = [], []
    original = branch_selection.select_branches
    def select(value):
        result = original(value)
        selected.append(result)
        return result
    monkeypatch.setattr(branch_selection, 'select_branches', select)
    module, name = (workload, 'extract_operation_work') if stage == 'workload' else (dependency_pass, 'analyze_dependencies')
    original_consumer = getattr(module, name)
    def consume(value):
        consumed.append(value)
        return original_consumer(value)
    monkeypatch.setattr(module, name, consume)
    profile = api.profile_primfunc(prim, stop_after=stage)
    assert profile.status == 'complete', profile.payload()
    assert len(selected) == 1 and (not consumed if stage == 'selection' else consumed[0] is selected[0])
    payload = profile.payload()
    assert payload['selection']['selections'][0]['arm'] == 'else'
    assert payload['passes']['analysis']['execution_status'] == 'not_run'
    write_bundle(profile, tmp_path)
    assert (tmp_path / 'report.md').exists() and (tmp_path / 'report.html').exists()


@needs_tilelang
@pytest.mark.parametrize('name', ['gemm', 'gqa', 'gelu', 'sum'])
def test_four_examples_publish_three_consistent_stage_reports(name, tmp_path):
    from conftest import example_request
    from tilesight_for_tilelang import api
    from tilesight_for_tilelang.report import write_bundle
    selections = []
    for stage in ('selection', 'workload', 'dependency'):
        profile = api.profile_request(example_request(name), stop_after=stage)
        payload = profile.payload()
        assert profile.status == 'complete', payload.get('refusal')
        selected = payload['selection']
        assert not selected['summary']['missing_sources']
        assert not any(i['reason'] == 'selected_occurrence_missing' for i in selected['summary']['issues'])
        assert selected['summary']['ordinary_branches_remaining'] == 0
        assert selected['summary']['control_selection_status'] == 'complete'
        selections.append(selected['selections'])
        if stage != 'selection':
            assert payload[stage]['inherited_context']['selections'] == selected['selections']
        if name in ('gemm', 'gqa'):
            assert selected['summary']['preserved_ws_scope_count'] == 1
            assert len(selected['ws_scopes'][0]['roles']) == (2 if name == 'gemm' else 3)
            if stage == 'dependency':
                assert payload['dependency']['summary']['ordinary_routing']['status'] == 'skipped_ws'
        if name == 'gemm':
            def walk(node):
                yield node
                for child in node['children']:
                    yield from walk(child['node'])
            slots = [n['execution_condition'] for n in walk(selected['normalized_tree'])
                     if n['execution_condition'] and n['execution_condition']['coordinate_ids']]
            assert len(slots) == 9
        write_bundle(profile, tmp_path / stage)
    assert selections[0] == selections[1] == selections[2]


def test_selection_scan_summary_counts_stage_and_report_failures():
    from tools.tileops_cases.run import coverage_summary
    rows = [dict(status='complete', passes={'selection': {'execution_status': 'completed'}},
                 selection={'coverage_status': 'complete', 'choices': {'assumed_first': 2}}, report_status='completed'),
            dict(status='failed', passes={'selection': {'execution_status': 'failed'}}),
            dict(status='failed', passes={'capture': {'execution_status': 'failed'}})]
    summary = coverage_summary(rows, 'selection')
    assert summary['outcomes'] == dict(selection_complete=1, selection_or_upstream_failed=1, entry_or_capture_failed=1)
    assert summary['choices'] == {'assumed_first': 2}
    assert summary['coverage_dimensions']['control_selection_status'] == {'not_assessed': 1}


def test_selection_summary_keeps_control_and_participation_coverage_separate():
    from tools.tileops_cases.run import coverage_summary
    summary = coverage_summary([dict(status='complete', passes={'selection': {'execution_status': 'completed'}},
        selection=dict(coverage_status='limited', control_selection_status='complete',
                       participation_status='limited', context_status='complete'))], 'selection')
    assert summary['outcomes'] == {'selection_limited': 1}
    assert summary['coverage_dimensions'] == dict(control_selection_status={'complete': 1},
                                                participation_status={'limited': 1}, context_status={'complete': 1},
                                                attribution_status={'not_assessed': 1})


@pytest.mark.parametrize('stage', ['workload', 'dependency'])
def test_scan_inherits_selected_context_not_discarded_original_findings(stage, tmp_path):
    import csv
    from tools.tileops_cases.run import coverage_summary, write_csv, write_workload_ledger
    from tools.tileops_cases.dependency_stage import write_ledger
    row = dict(case_id='sample', op='Sample', kernel='kernel', status='complete',
               structure={'issues': [{'reason': 'original_branch_gap'}]},
               selection={'issues': [{'reason': 'participant_domain_unresolved'}]})
    assert coverage_summary([row], stage)['inherited_context_reasons'] == {'participant_domain_unresolved': 1}
    for issues in ([{'reason': 'participant_domain_unresolved'}], []):
        row['selection']['issues'] = issues
        summary = coverage_summary([row], stage)
        assert 'original_branch_gap' not in summary['inherited_context_reasons']
        render = write_workload_ledger if stage == 'workload' else write_ledger
        render([row], tmp_path/'coverage.md', summary)
        text = (tmp_path/'coverage.md').read_text(encoding='utf-8')
        assert 'original_branch_gap' not in text
        assert ('participant_domain_unresolved' in text) == bool(issues)
        write_csv([row], tmp_path/'coverage.csv')
        with (tmp_path/'coverage.csv').open(encoding='utf-8', newline='') as stream:
            saved = next(csv.DictReader(stream))
        assert json.loads(saved['inherited_context_findings'])['structure_issues'] == issues
