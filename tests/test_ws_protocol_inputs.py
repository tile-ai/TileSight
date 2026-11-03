"""Native P1 protocol binding: lexical identity, query paths and coordinates."""
import json
from unittest.mock import patch
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def source(*, declared=True, conditional_phase=False, fence=False):
    from tilelang import tvm
    from test_ws_structure import fixture
    t = tvm.tirx
    stmt = fixture()
    barriers = []
    t.stmt_functor.post_order_visit(stmt, lambda e: barriers.append(e.buffer)
                                 if isinstance(e, t.BufferLoad) else None)
    buffer = barriers[0]
    phase = t.Var('phase', 'int32')
    def rewrite(e):
        if isinstance(e, t.Evaluate) and isinstance(e.value, t.Call) and str(e.value.op.name) == 'tl.mbarrier_wait_parity':
            call = e.value
            if conditional_phase:
                cell = t.decl_buffer((1,), 'int32', scope='local.var')
                condition = call.args[1] == 0
                return t.SeqStmt([t.IfThenElse(condition, t.BufferStore(cell, 0, [0]),
                                              t.BufferStore(cell, 1, [0])),
                    t.IfThenElse(condition, t.Evaluate(t.call_intrin('handle', call.op, call.args[0], cell[0])), None)])
            return t.SeqStmt([t.Bind(phase, call.args[1]), t.Evaluate(t.call_intrin('handle', call.op, call.args[0], phase))])
        return e
    stmt = t.stmt_functor.ir_transform(stmt, None, rewrite, ['tirx.Evaluate'])
    if fence:
        acc = t.decl_buffer((8,), 'float32', scope='local')
        extra = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.warpgroup_fence_operand'),
                                        'float32', acc.data, 0, 8))
        stmt = t.AttrStmt(stmt.node, stmt.attr_key, stmt.value, t.SeqStmt([stmt.body, extra]))
    if declared:
        block = t.SBlock([], [], [], 'root', stmt, alloc_buffers=[buffer],
                        annotations={'barrier_init': {buffer.data: [128, 128]}})
        stmt = t.SBlockRealize([], True, block)
    return stmt


def test_protocol_queries_indices_and_aliases_without_reading_barrier_values():
    from tilelang import tvm
    from test_execution_structure import run
    from tilesight_for_tilelang.semantics.scheduling_plan.ws import protocol_inputs
    original = protocol_inputs.ExpressionResolver.resolve
    queried = []
    def resolve(self, request, *args, **kwargs):
        if request.stage == 'ws-protocol':
            queried.append(request.child_path)
        return original(self, request, *args, **kwargs)
    with patch.object(protocol_inputs.ExpressionResolver, 'resolve', resolve):
        result, report = run(source())
    scope, = result.ws_scopes
    assert len(scope.barrier_declarations) == 1
    assert [int(x) for x in scope.barrier_declarations[0].thresholds] == [128,128]
    assert queried and ('arg:0',) not in queried
    assert any(path[-1] == 'index:0' for path in queried)
    waits = [p for p in scope.protocol_inputs if p.call_name == 'tl.mbarrier_wait_parity']
    assert waits and not any(p.issues for p in scope.protocol_inputs)
    phases = [s for p in waits for s in p.scalars if s.path == ('arg:1',)]
    assert phases and all(s.value is not None and 'phase' not in str(s.value) for s in phases)
    assert all(a.storage_ref == scope.barrier_declarations[0].storage_ref
               for p in scope.protocol_inputs for _, a in p.addresses)
    assert any(isinstance(s.value, tvm.tirx.PrimExpr) and 'j' in str(s.value) for s in phases)
    json.dumps(report)


def test_missing_declaration_is_protocol_finding_not_global_ws_refusal():
    from test_execution_structure import run
    result, report = run(source(declared=False))
    scope, = result.ws_scopes
    assert not scope.diagnostics
    assert not scope.barrier_declarations
    assert any(i[0] == 'barrier_declaration_unavailable'
               for p in scope.protocol_inputs for i in p.issues)
    json.dumps(report)


def test_protocol_query_uses_current_path_for_conditional_definition():
    from test_execution_structure import run
    result, _ = run(source(conditional_phase=True))
    scope, = result.ws_scopes
    phases = [s for p in scope.protocol_inputs if p.call_name == 'tl.mbarrier_wait_parity'
              for s in p.scalars if s.path == ('arg:1',) and s.status != 'inactive']
    assert phases and all(s.value is not None and int(s.value) == 0 for s in phases)


def test_same_printed_name_does_not_match_a_different_storage_declaration():
    from tilelang import tvm
    from test_execution_structure import run
    t = tvm.tirx
    other = t.decl_buffer((2,), 'uint64', name='bar', scope='shared')
    stmt = t.SBlockRealize([], True, t.SBlock([], [], [], 'outer', source(declared=False),
        alloc_buffers=[other], annotations={'barrier_init': {other.data: [128, 128]}}))
    result, _ = run(stmt)
    scope, = result.ws_scopes
    assert len(scope.barrier_declarations) == 1
    assert all(a.storage_ref != scope.barrier_declarations[0].storage_ref
               for p in scope.protocol_inputs for _,a in p.addresses)
    assert any(i[0] == 'barrier_declaration_unavailable'
               for p in scope.protocol_inputs for i in p.issues)


def test_fence_keeps_resource_identity_without_reading_accumulator():
    from test_execution_structure import run
    result, _ = run(source(fence=True))
    scope, = result.ws_scopes
    fences = [p for p in scope.protocol_inputs if p.call_name == 'tl.warpgroup_fence_operand']
    assert fences and all(not p.issues and len(p.resources) == 1 for p in fences)
    assert all(s.path != ('arg:1',) for p in fences for s in p.scalars)


def test_incoming_prime_is_an_external_reference_and_prior_loop_not_flattened():
    from tilelang import tvm
    from test_ws_structure import fixture
    from test_execution_structure import run
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    body = fixture()
    prime = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.named_barrier_arrive'), 7, 256))
    k = t.Var('prior', 'int32')
    loop = t.For(k, 0, 2, t.ForKind.SERIAL, prime)
    marked = t.AttrStmt(body.node.var, WS_SCOPE_ATTRIBUTE, 1, body.body)
    stmt = t.AttrStmt(body.node, body.attr_key, body.value, t.SeqStmt([prime, loop, marked]))
    result, report = run(stmt)
    scope, = result.ws_scopes
    assert len(scope.incoming_operations) == 1
    external, = scope.incoming_operations
    assert external.instance_id not in {o.instance_id for o in scope.operations}
    original = next(i for i in result.instances if i.instance_id == external.instance_id)
    assert original.owner == external.owner and original.cost_weight == external.cost_weight
    assert len(scope.incoming_boundaries) == 1
    assert scope.incoming_structure[0].operations == (external.instance_id,)
    assert scope.incoming_structure[1].node_id == scope.incoming_boundaries[0]
    assert scope.incoming_structure[1].state_status == 'external_state_pending'
    assert scope.incoming_protocol_inputs[0].call_name == 'tl.named_barrier_arrive'
    json.dumps(report)


def test_incoming_nonprotocol_loop_is_not_a_protocol_boundary():
    from tilelang import tvm
    from test_ws_structure import fixture
    from test_execution_structure import run
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    body = fixture()
    k = t.Var('prior', 'int32')
    ordinary = t.For(k, 0, 2, t.ForKind.SERIAL, t.Evaluate(k + 1))
    marked = t.AttrStmt(body.node.var, WS_SCOPE_ATTRIBUTE, 1, body.body)
    stmt = t.AttrStmt(body.node, body.attr_key, body.value,
                      t.SeqStmt([ordinary, marked]))
    result, report = run(stmt)
    scope, = result.ws_scopes
    assert not scope.incoming_boundaries
    boundary, = scope.incoming_structure
    assert boundary.kind == 'serial_loop'
    assert boundary.state_status == 'no_protocol_effect'
    json.dumps(report)


def test_self_closed_named_sync_before_ws_stays_in_surrounding_sequence():
    from tilelang import tvm
    from test_ws_structure import fixture
    from test_execution_structure import run
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    body = fixture()
    sync = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tirx.tvm_storage_sync'),
                                    'shared', 3, 128))
    marked = t.AttrStmt(body.node.var, WS_SCOPE_ATTRIBUTE, 1, body.body)
    stmt = t.AttrStmt(body.node, body.attr_key, body.value, t.SeqStmt([sync, marked]))
    result, report = run(stmt)
    scope, = result.ws_scopes
    assert not scope.incoming_operations
    assert not scope.incoming_protocol_inputs
    prefix, = scope.incoming_structure
    assert prefix.operations == () and prefix.state_status == 'candidate'
    assert any(i.source_operation_id == next(
        o.operation_id for o in result.operations if o.site.name == 'tirx.tvm_storage_sync')
        for i in result.instances)
    json.dumps(report)


def test_incoming_tma_attachment_preserves_external_completion_owner():
    from tilelang import tvm
    from test_operation_work import region
    from test_ws_structure import fixture
    from test_execution_structure import run
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    t = tvm.tirx
    body = fixture()
    handles = []
    t.stmt_functor.post_order_visit(body, lambda e: handles.append(e.buffer)
                                 if isinstance(e, t.BufferLoad) else None)
    bar = handles[0]
    src = t.decl_buffer((16,), 'float32')
    dst = t.decl_buffer((16,), 'float32', scope='shared')
    copy = t.Evaluate(t.Call('handle', tvm.ir.Op.get('tl.tileop.tma_copy'),
                             [region(src), region(dst)], annotations={'barrier': bar[0]}))
    marked = t.AttrStmt(body.node.var, WS_SCOPE_ATTRIBUTE, 1, body.body)
    stmt = t.AttrStmt(body.node, body.attr_key, body.value, t.SeqStmt([copy, marked]))
    result, _ = run(stmt)
    scope, = result.ws_scopes
    external, = scope.incoming_operations
    protocol, = scope.incoming_protocol_inputs
    assert external.site.name == 'tl.tileop.tma_copy'
    assert protocol.operation_ref == external.instance_id
    assert len(protocol.addresses) == 1
    assert protocol.addresses[0][1].storage_ref in {
        a.storage_ref for p in scope.protocol_inputs for _,a in p.addresses}
    assert external.instance_id in {i.instance_id for i in result.instances}
    assert external.instance_id not in {o.instance_id for o in scope.operations}


def test_inactive_unavailable_protocol_address_is_not_a_gap():
    from dataclasses import replace
    from tilelang import tvm
    from test_execution_structure import run
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.protocol_inputs import prepare_protocol_inputs
    t = tvm.tirx
    result, _ = run(source())
    scope, = result.ws_scopes
    op = next(o for o in scope.operations if o.site.name == 'tl.mbarrier_wait_parity')
    call = t.Call('handle', op.site.expression.op, [t.IntImm('uint64', 0), 0])
    op = replace(op, activation='inactive', site=replace(op.site, expression=call))
    _, protocols = prepare_protocol_inputs(replace(scope, operations=(op,)))
    assert protocols[0].activation == 'inactive' and not protocols[0].issues


def test_protocol_summary_includes_external_operand_findings():
    from dataclasses import replace
    from test_execution_structure import run
    from tilesight_for_tilelang.semantics.scheduling_plan.ws.reporting import ws_prepared_report
    result, _ = run(source())
    scope, = result.ws_scopes
    pending = replace(scope.protocol_inputs[0], operation_ref='external-prime',
                      issues=(('protocol_operand_unresolved', ('arg:1',), ()),))
    report = ws_prepared_report(replace(scope, incoming_protocol_inputs=(pending,)))
    assert report['protocol_input_status'] == 'completed_with_diagnostics'
