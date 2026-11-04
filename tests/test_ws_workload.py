"""WS ownership/counting uses selected facts, without protocol inference."""
import json
from dataclasses import replace
import pytest
from conftest import needs_tilelang
pytestmark = needs_tilelang


def prepared(*, narrow=False, inactive=False, common=False):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    t = tvm.tirx
    tx, i = t.Var('tx', 'int32'), t.Var('i', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    a = t.decl_buffer((16,), 'float32', name='a', scope='local')
    body = t.BufferStore(a, t.BufferLoad(a, [i]) + 1, [i])
    if narrow:
        body = t.IfThenElse(tx < 32, body, None)
    if inactive:
        body = t.IfThenElse(t.const(False, 'bool'), body, None)
    loop = t.For(i, 0, 16, t.ForKind.PARALLEL, body)
    roles = t.IfThenElse(tx < 128, loop, t.Evaluate(tx + 1))
    if common:
        j = t.Var('j', 'int32')
        roles = t.SeqStmt([t.For(j, 0, 16, t.ForKind.PARALLEL,
            t.BufferStore(a, t.BufferLoad(a, [j]) + 2, [j])), roles])
    source = t.AttrStmt(iv, 'thread_extent', 256,
        t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 1, roles))
    return select_branches(analyze_structure(source))


def workload(selected):
    from tilesight_for_tilelang.semantics.workload import extract_operation_work
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    return bind_source_work(selected, extract_operation_work(selected))


def test_role_logical_work_once_and_physical_scalar_domain():
    from tilesight_for_tilelang.semantics.workload.binding import source_work_report
    from tilesight_for_tilelang.semantics.workload.projection import project_instance_work
    from tilesight_for_tilelang.semantics.scheduling_plan.instance_inputs import InstanceInput
    from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
    result = workload(prepared())
    logical = [o for o in result.operations if o.scalar_domain == 'logical_elements']
    from tilesight_for_tilelang.semantics.workload.projection import evaluate
    assert logical and all(evaluate(o.scalar_count, {}) == 16 and not o.issues for o in logical)
    assert all(o.role_ref and o.logical_participants is not None for o in logical)
    assert any(o.scalar_count == 128 for o in result.operations if o.role_ref and o.scalar_domain == 'physical_threads')
    source = next(o for o in logical if o.fact.name == 'add')
    def project(domain):
        return project_instance_work(result, (InstanceInput('i', source.source_id, (), (1, 1), domain),))[0]
    assert project(source.logical_participants).quantities[0].value == 16
    assert project(replace(source.logical_participants, box=Box(((0, 32),)))).quantities[0].value is None
    assert project(replace(source.logical_participants, reliable=False)).quantities[0].value is None
    assert project(replace(source.logical_participants, box=Box(((0, 256),)), full_cta=True)).quantities[0].value is None
    assert project(replace(source.logical_participants, frame=('other',))).quantities[0].value is None
    assert project(None).quantities[0].value is None
    report = json.loads(json.dumps(source_work_report(result)))
    assert len(report['ws_scopes']) == 1 and report['ws_scopes'][0]['status'] == 'complete'
    assert len(report['operations']) == len({o['source_id'] for o in report['operations']})


def test_narrow_inner_threads_keep_local_gap_without_whole_ws_rejection():
    result = workload(prepared(narrow=True))
    logical = [o for o in result.operations if o.scalar_domain == 'logical_elements']
    assert any('logical_elements_with_partial_participants' in o.issues for o in logical)
    assert result.ws_scopes[0]['workload_issues']
    assert all('ws_conversion_deferred' not in o.issues for o in result.operations)


def test_ws_common_logical_work_does_not_require_a_role_owner():
    from tilesight_for_tilelang.semantics.workload.projection import evaluate
    result = workload(prepared(common=True))
    common = [o for o in result.operations if o.ws_ref and o.role_ref is None
              and o.scalar_domain == 'logical_elements']
    assert common
    assert any(evaluate(o.scalar_count, {}) == 16 and not o.issues for o in common)


def test_inactive_sites_do_not_query_and_cannot_be_revived():
    from unittest.mock import patch
    from tilesight_for_tilelang.semantics.workload import extract_operation_work
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    from tilesight_for_tilelang.semantics.workload.projection import project_instance_work
    from tilesight_for_tilelang.semantics.scheduling_plan.instance_inputs import InstanceInput
    from tilesight_for_tilelang.semantics.structure_pass import walk_structure
    selected = prepared(inactive=True)
    inactive = {n.occurrence for n in walk_structure(selected.normalized_root) if n.context.empty}
    original = ExpressionResolver.resolve
    def checked(self, request, *args, **kw):
        assert request.occurrence not in inactive
        return original(self, request, *args, **kw)
    with patch.object(ExpressionResolver, 'resolve', checked):
        result = bind_source_work(selected, extract_operation_work(selected))
    dead = [o for o in result.operations if o.activation == 'inactive']
    assert dead and all(not o.formulas and not o.issues for o in dead)
    domain = next(n.context.participants for n in walk_structure(selected.normalized_root)
                  if n.context.participants.definite and n.context.participants.full_cta)
    rows = project_instance_work(result, tuple(InstanceInput(str(i), o.source_id, (), (100, 1), domain) for i,o in enumerate(dead)))
    assert all(not row.quantities and dict(row.attributes)['activation'] == 'inactive' for row in rows)


def test_collective_count_is_independent_of_ws_threads_and_loop_counts():
    from tilesight_for_tilelang.semantics.workload.binding import bind_source_work
    from tilesight_for_tilelang.semantics.workload import extract_operation_work
    from tilesight_for_tilelang.semantics.contracts import LocalWorkQuantity
    selected = prepared()
    local = extract_operation_work(selected)
    fact = next(o for o in local.operations if o.name == 'add')
    fact = replace(fact, quantities=(LocalWorkQuantity('read_bytes', 'bytes', 4096, 'exact_numeric', 'collective_invocation'),))
    result = bind_source_work(selected, replace(local, operations=(fact,)))
    assert result.operations[0].formulas == (4096,)


def test_unknown_role_execution_keeps_specific_counting_diagnostic():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    iv = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    flags = t.decl_buffer((1,), 'int32', name='flags')
    source = t.AttrStmt(iv, 'thread_extent', 256, t.AttrStmt(tx, WS_SCOPE_ATTRIBUTE, 1,
        t.IfThenElse(tx < 128, t.IfThenElse(t.BufferLoad(flags, [0]) > 0,
            t.Evaluate(tx + 5), None), t.Evaluate(tx + 1))))
    result = workload(select_branches(analyze_structure(source)))
    assert any('physical_participant_count_unresolved' in o.issues for o in result.operations)
    assert result.ws_scopes[0]['status'] == 'completed_with_diagnostics'
