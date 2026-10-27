"""P1 -> native access queries -> same-round event/state results."""
import json
import pytest

from conftest import needs_tilelang
from test_operation_work import native, region, assert_detached
from test_pipeline_analysis import pipeline
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches
from tilesight_for_tilelang.semantics.scheduling_plan import (
    normalize_execution_structure, analyze_pipeline_scopes, pipeline_analysis_report)

pytestmark = needs_tilelang


def test_retained_vector_domain_covers_expanded_serial_reads():
    _, t = native(); a = t.decl_buffer((8,), 'float32', scope='local')
    j, r = t.Var('j', 'int32'), t.Var('r', 'int32')
    body = t.SeqStmt([t.For(j, 0, 8, t.ForKind.VECTORIZED, t.BufferStore(a, t.FloatImm('float32', 0), [j])),
                      t.For(r, 0, 8, t.ForKind.SERIAL, t.Evaluate(a[r]))])
    _, result, _ = run(body)
    writer = ids(result, 'store')[0]
    assert pairs(result, 'RAW') == {(writer, reader) for reader in ids(result, 'load')}
    assert not result.frontier.incoming_reads


def test_full_shared_tile_covers_thread_indexed_reads():
    tvm, t = native(); a = t.decl_buffer((1024,), 'float32', scope='shared'); tx = t.Var('tx', 'int32')
    thread = t.IterVar(tvm.ir.Range(0, 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    fill = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(a), 0))
    p2, result, _ = run(t.SeqStmt([fill, t.Evaluate(a[tx * 8 + 7])]), thread=thread)
    assert not result.frontier.incoming_reads
    assert not result.frontier.findings
    assert not p2.plans[0].cross_round.memory.findings


def run(body, *, mode='cap16', thread=None):
    _, t = native(); k = t.Var('k', 'int32')
    stmt = pipeline(t, k, body(k) if callable(body) else body)
    if thread is not None:
        stmt = t.AttrStmt(thread, 'thread_extent', thread.dom.extent, stmt)
    p1 = normalize_execution_structure(select_branches(analyze_structure(stmt)), inner_loop_mode=mode)
    p2 = analyze_pipeline_scopes(p1)
    assert len(p2.plans) == 1
    result = p2.plans[0].same_round
    report = pipeline_analysis_report(p2)
    assert_detached(report)
    assert report['summary']['relation_analysis'] == 'partial'
    assert report['summary']['boundary_analysis'] == 'not_applicable'
    assert report['scopes'][0]['same_round']['cross_round'] == 'reported_separately'
    json.dumps(report)
    return p2, result, report


def pairs(result, kind):
    return {(edge.source, edge.target) for edge in result.relations if any(r[0] == kind for r in edge.reasons)}


def ids(result, name):
    return [op.endpoint.endpoint_id for op in result.projection.operations
            if op.endpoint.operation.site.name == name]


def test_value_mask_is_p1_fact_not_a_new_issuer():
    _, t = native()
    a, b, c = [t.decl_buffer((8,), 'float32', name=n) for n in ('A', 'B', 'C')]
    p2, result, report = run(lambda k: t.BufferStore(b, t.if_then_else(k < 2, a[k], c[k]), [k]))
    facts = p2.execution.conditional_values
    assert sum(bool(f.assumptions) for f in facts) == 2
    assert all(f.active and f.modeled_occurrence and not f.source_definite for f in facts)
    assert {op.reads[0].region.storage for op in result.projection.operations if op.reads}
    assert all(op.active and op.definite for op in result.projection.operations)
    assert not any('guard_unresolved' in str(d) for d in result.diagnostics)
    assert not any('participant_depends' in str(d) for d in p2.plans[0].cross_round.diagnostics)
    assert report['summary']['condition_assumption_count'] == 2
    assert len([op for op in result.projection.operations if op.writes]) == 1
    assert all(u.definite for op in result.projection.operations for u in op.writes)


def test_boolean_bitwise_constant_selects_only_active_value():
    tvm, t = native()
    a, b = [t.decl_buffer((4,), 'float32', name=n) for n in ('A', 'B')]
    yes = t.call_intrin('bool', tvm.ir.Op.get('tirx.bitwise_and'), t.IntImm('bool', 1), t.IntImm('bool', 1))
    p2, result, _ = run(t.Evaluate(t.if_then_else(yes, a[0], b[0])))
    assert {d.status for f in p2.execution.conditional_values for d in f.decisions} == {'active', 'inactive'}
    assert len([op for op in result.projection.operations if op.active and op.reads]) == 1
    assert not any(f.assumptions for f in p2.execution.conditional_values)


def test_nested_value_alternatives_preserve_condition_reads_and_no_sibling_order():
    _, t = native()
    flags = t.decl_buffer((1,), 'int32', name='flags')
    a = t.decl_buffer((3,), 'float32', name='A')
    p2, result, _ = run(lambda k: t.Evaluate(t.if_then_else(flags[0] > 0,
        t.if_then_else(k < 2, a[0], a[1]), a[2])))
    loads = [op for op in result.projection.operations if op.endpoint.operation.site.name == 'load']
    assert len(loads) == 4 and all(op.active for op in loads)
    identities = {op.endpoint.endpoint_id for op in loads}
    assert not any(e.source in identities and e.target in identities for e in result.relations)
    assert any(not f.source_definite and f.modeled_occurrence for f in p2.execution.conditional_values)


def test_conditional_side_effect_is_not_promoted_to_unconditional_barrier():
    _, t = native()
    flags = t.decl_buffer((1,), 'int32', name='flags')
    call = t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared')
    p2, result, _ = run(t.Evaluate(t.if_then_else(flags[0] > 0, call, 0)))
    fact = next(f for f in p2.execution.conditional_values if not f.value_only)
    assert fact.active and not fact.modeled_occurrence
    assert any(d.status == 'unresolved_effect' for d in fact.decisions)
    assert all(s['status'] == 'pending' for s in result.synchronizations)


@pytest.mark.parametrize('dtype,shift', [('int8', 7), ('int32', 31), ('int32x4', 2)])
def test_right_shift_normalization_preserves_unsafe_dtype_boundaries(dtype, shift):
    from tilesight_for_tilelang.semantics.scheduling_plan.conditions.simplify import simplify
    tvm, t = native()
    value = t.Var('x', dtype)
    expr = t.call_intrin(dtype, 'tirx.shift_right', value, shift)
    result = simplify(expr, tvm.arith.Analyzer())
    assert str(result.dtype) == dtype
    nodes = []; t.stmt_functor.post_order_visit(result, nodes.append)
    assert not any(type(n).__name__ == 'FloorDiv' for n in nodes)


def test_mask_assumptions_reach_expression_and_cyclic_issue_edges():
    _, t = native()
    a = t.decl_buffer((1,), 'float32', name='A')
    p2, same, _ = run(lambda k: t.BufferStore(a, t.if_then_else(k < 2,
        a[0] + 1, a[0] - 1), [0]))
    assumed = {f.instance_id for f in p2.execution.conditional_values if f.assumptions}
    assert assumed
    for edge in same.relations:
        if edge.source in assumed:
            assert all(r[1] == 'conservative' for r in edge.reasons if r[0] == 'expression_value')
    cyclic = p2.plans[0].cross_round.issue.relations
    assert cyclic and all(r[1] == 'conservative' for e in cyclic for r in e.reasons)


def test_native_adopted_predicated_store_updates_state_and_retains_assumption():
    _, t = native()
    a, flag = t.decl_buffer((2,), 'float32'), t.decl_buffer((1,), 'int32')
    p2, same, _ = run(t.SeqStmt([
        t.BufferStore(a, t.FloatImm('float32', 0), [0]),
        t.BufferStore(a, t.FloatImm('float32', 1), [0], predicate=flag[0] > 0),
        t.Evaluate(a[0])]))
    initial, update = ids(same, 'store')
    read = ids(same, 'load')[-1]
    assert (update, read) in pairs(same, 'RAW') and (initial, read) not in pairs(same, 'RAW')
    adopted = next(f for f in p2.execution.conditional_values if f.instance_id == update)
    assert adopted.modeled_occurrence and not adopted.source_definite
    assert any(d.status == 'conservative_write' for d in adopted.decisions)
    assert all(r[1] == 'conservative' for e in same.relations if (e.source, e.target) == (update, read) for r in e.reasons)


def test_operand_siblings_are_not_serialized_but_feed_their_consumer():
    _, t = native(); a = t.decl_buffer((2,), 'float32')
    _, result, _ = run(t.BufferStore(a, a[0] + a[1], [0]))
    loads, add, store = ids(result, 'load'), ids(result, 'Add')[0], ids(result, 'store')[0]
    assert pairs(result, 'expression_value') == {(loads[0], add), (loads[1], add), (add, store)}
    assert not pairs(result, 'issue_order')
    assert not any((edge.source, edge.target) in ((loads[0], loads[1]), (loads[1], loads[0])) for edge in result.relations)


def test_partial_tile_overwrite_retains_both_sources():
    tvm, t = native(); a = t.decl_buffer((8,), 'float32', scope='shared')
    def fill(size):
        return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'), region(a, [size]), 0))
    _, result, _ = run(t.SeqStmt([fill(8), fill(4), t.Evaluate(a[6]), t.Evaluate(a[2])]))
    writers, reads = ids(result, 'tl.tileop.fill'), ids(result, 'load')
    assert pairs(result, 'RAW') == {(writers[0], reads[0]), (writers[1], reads[1])}


def test_data_readiness_and_issue_order_keep_different_predecessors():
    tvm, t = native(); a = t.decl_buffer((1,), 'float32'); s = t.decl_buffer((1,), 'float32', scope='shared')
    other = t.decl_buffer((1,), 'float32', scope='local')
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.async_copy'), region(a), region(s)))
    _, result, _ = run(t.SeqStmt([copy, t.BufferStore(other, t.FloatImm('float32', 0), [0]), t.Evaluate(s[0])]))
    source, middle, target = ids(result, 'tl.tileop.async_copy')[0], ids(result, 'store')[0], ids(result, 'load')[0]
    assert (source, target) in pairs(result, 'RAW')
    assert (middle, target) in pairs(result, 'issue_order')


@pytest.mark.parametrize('mode,expected', [('full', 20), ('cap16', 16)])
def test_exact_binding_and_compressed_addresses_are_distinguished(mode, expected):
    _, t = native(); a = t.decl_buffer((32,), 'float32', scope='shared'); j = t.Var('j', 'int32')
    _, result, _ = run(t.For(j, 0, 20, t.ForKind.SERIAL,
        t.BufferStore(a, t.FloatImm('float32', 0), [j])), mode=mode)
    ops = [op for op in result.projection.operations if op.writes]
    assert len(ops) == expected
    if mode == 'full':
        assert [op.writes[0].region.dimensions[0].start.constant for op in ops] == list(range(20))
        assert not pairs(result, 'WAW')
    else:
        assert all('compressed_instance_address_not_concrete' in op.findings for op in ops)
        assert all(op.endpoint.instance.bindings[0].actual_value is None for op in ops)


def test_pipeline_axis_remains_symbolic_in_projected_accesses():
    _, t = native(); a = t.decl_buffer((8,), 'float32', scope='shared')
    _, result, _ = run(lambda k: t.BufferStore(a, t.FloatImm('float32', 1), [k]))
    write = result.projection.operations[0].writes[0]
    assert write.region.dimensions[0].start.terms
    assert write.region.dimensions[0].start.terms[0][0] in result.projection.equal_symbols


@pytest.mark.parametrize('clear,reads_destination', [(True, False), (False, True)])
def test_clear_selectors_change_reads_without_changing_write_geometry(clear, reads_destination):
    from test_dependency_effects import operation
    op, c = operation('tl.tileop.reduce', clear)
    _, result, _ = run(op)
    reduction = next(op for op in result.projection.operations if op.endpoint.operation.site.name == 'tl.tileop.reduce')
    assert len(reduction.writes) == 1
    assert len(reduction.reads) == 1 + int(reads_destination)


def test_local_array_is_separated_by_physical_thread_owner():
    tvm, t = native(); tx = t.Var('tx', 'int32'); a = t.decl_buffer((1,), 'float32', scope='local')
    thread = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.IfThenElse(tx < 32, t.BufferStore(a, t.FloatImm('float32', 1), [0]), t.Evaluate(a[0]))
    _, result, _ = run(body, thread=thread)
    assert not pairs(result, 'RAW')
    memory = [op for op in result.projection.operations if op.reads or op.writes]
    assert len(memory) == 2
    owners = [((op.writes or op.reads)[0].region.dimensions[0].start.constant,
               (op.writes or op.reads)[0].region.dimensions[0].extent) for op in memory]
    assert sorted(owners) == [(0, 32), (32, 32)]


def test_cta_barrier_completes_sync_memory_but_not_async_copy():
    tvm, t = native(); tx = t.Var('tx', 'int32')
    thread = t.IterVar(tvm.ir.Range(0, 64), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    a = t.decl_buffer((1,), 'float32'); s = t.decl_buffer((1,), 'float32', scope='shared')
    copy = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.async_copy'), region(a), region(s)))
    sync = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    _, result, _ = run(t.SeqStmt([copy, t.BufferStore(s, t.FloatImm('float32', 1), [0]), sync, t.Evaluate(s[0])]), thread=thread)
    copy_id, writer, barrier, reader = (ids(result, name)[0] for name in
        ('tl.tileop.async_copy', 'store', 'tirx.tvm_storage_sync', 'load'))
    assert (writer, barrier) in pairs(result, 'synchronization')
    assert (copy_id, barrier) not in pairs(result, 'synchronization')
    assert (barrier, reader) in pairs(result, 'synchronization')
    assert result.synchronizations[0]['status'] == 'interpreted'


def test_scalar_binding_and_alias_use_indexed_definition_identity():
    _, t = native(); a = t.decl_buffer((1,), 'float32'); v, alias = t.Var('v', 'float32'), t.Var('v', 'float32')
    body = t.SeqStmt([t.Bind(v, a[0]), t.Bind(alias, v), t.BufferStore(a, alias + 1, [0])])
    _, result, _ = run(body)
    assert (ids(result, 'load')[0], ids(result, 'Add')[0]) in pairs(result, 'scalar_value')


def test_side_effect_siblings_do_not_get_data_order_from_inventory():
    tvm, t = native(); a = t.decl_buffer((1,), 'float32')
    def atomic(value):
        return t.call_intrin('float32', tvm.ir.Op.get('tl.atomic_add_ret_elem_op'), a[0], value)
    _, result, _ = run(t.Evaluate(atomic(1) + atomic(2)))
    first, second = ids(result, 'tl.atomic_add_ret_elem_op')
    assert not any((e.source, e.target) in ((first, second), (second, first)) for e in result.relations)
    assert any(reason == 'unordered_operand_side_effects' for _, reason in result.diagnostics)


def test_unmatched_async_wait_remains_local_while_data_relations_are_kept():
    _, t = native(); a = t.decl_buffer((1,), 'float32', scope='shared')
    body = t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [0]),
        t.Evaluate(t.call_intrin('handle', 'tirx.ptx_wait_group', 0)), t.Evaluate(a[0])])
    _, result, _ = run(body)
    assert pairs(result, 'RAW')
    wait, = ids(result, 'tirx.ptx_wait_group')
    assert (wait, 'async_external_entry_required') in result.protocols.diagnostics
    assert result.protocols.entry_requirements[0]['initial_queue'] == 'unspecified'
    assert not pairs(result.protocols, 'async_completion')
    assert result.frontier.cross_round_status == 'not_run'


def test_different_depth_side_effect_subtrees_do_not_gain_false_order():
    tvm, t = native(); a = t.decl_buffer((1,), 'float32')
    def atomic(value):
        return t.call_intrin('float32', tvm.ir.Op.get('tl.atomic_add_ret_elem_op'), a[0], value)
    _, result, _ = run(t.Evaluate(atomic(1) + atomic(a[0] + 1)))
    first, second = ids(result, 'tl.atomic_add_ret_elem_op')
    assert not any((e.source, e.target) in ((first, second), (second, first)) for e in result.relations)


def test_float_literal_binding_is_not_an_external_pipeline_input():
    _, t = native(); v = t.Var('value', 'float32'); a = t.decl_buffer((1,), 'float32')
    _, result, _ = run(t.SeqStmt([t.Bind(v, t.FloatImm('float32', 1.5)), t.BufferStore(a, v, [0])]))
    assert not result.scalar_inputs


def test_direct_scalar_rhs_requires_value_completion_not_only_issue_order():
    _, t = native(); v = t.Var('value', 'float32')
    a, b = t.decl_buffer((1,), 'float32', name='A'), t.decl_buffer((1,), 'float32', name='B')
    _, result, _ = run(t.SeqStmt([t.Bind(v, a[0]), t.BufferStore(b, v, [0])]))
    source, target = ids(result, 'load')[0], ids(result, 'store')[0]
    assert (source, target) in pairs(result, 'scalar_value')
    assert (source, target) in pairs(result, 'issue_order')
    assert {e.source_event for e in result.relations if e.source == source and e.target == target} == {'start', 'done'}


def test_deferred_subtree_limits_its_scope_without_erasing_analyzed_siblings():
    _, t = native(); a = t.decl_buffer((1,), 'float32'); j = t.Var('j', 'int32')
    write = t.BufferStore(a, t.FloatImm('float32', 1), [0])
    _, result, report = run(t.SeqStmt([write, pipeline(t, j, write)]))
    assert len(result.projection.operations) == 1
    assert report['scopes'][0]['same_round']['coverage_status'] == 'limited'
    assert report['scopes'][0]['deferred_instances']
