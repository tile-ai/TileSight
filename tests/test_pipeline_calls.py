"""P2 call facts preserve collective scope and sibling memory effects."""
import pytest

from conftest import needs_tilelang
from test_pipeline_analysis import native, pipeline
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches
from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure, analyze_pipeline_scopes
from tilesight_for_tilelang.semantics.scheduling_plan.access_regions.projection import project_pipeline_accesses
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_relations import expression_tree
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_calls import describe_collective, operand_conflicts

pytestmark = needs_tilelang


def prepare(body, buffers=(), threads=32, *, extent=5):
    tvm, t = native(); k, tx = t.Var('k', 'int32'), t.Var('tx', 'int32')
    statement = body(k, tx) if callable(body) else body
    statement = pipeline(t, k, statement, extent=extent)
    thread = t.IterVar(tvm.ir.Range(0, threads), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    statement = t.AttrStmt(thread, 'thread_extent', threads, statement)
    if buffers:
        statement = t.SeqStmt([*(t.AllocBuffer(b) for b in buffers), statement])
    p1 = normalize_execution_structure(select_branches(analyze_structure(statement)))
    plan, = analyze_pipeline_scopes(p1, infer=False).plans
    projected = project_pipeline_accesses(p1, plan)
    return p1, projected.operations


def collective(name='tl.shfl_xor_sync', *, mask=0xffffffff, width=32, threads=32, selector=None, value=None):
    tvm, t = native(); a = t.decl_buffer((1,), 'float32', scope='local')
    def body(k, tx):
        select = selector(k) if callable(selector) else selector if selector is not None else t.shift_left(1, k)
        args = [t.IntImm('uint32', mask), a[0] if value is None else value, select, width]
        if name.startswith('tirx.tvm_warp_shuffle'):
            args.append(32)
        return t.BufferStore(a, t.call_intrin('float32', tvm.ir.Op.get(name), *args), [0])
    p1, items = prepare(body, (a,), threads)
    call = next(op for op in items if op.endpoint.operation.site.name == name)
    operations = {op.endpoint.endpoint_id: op for op in items}
    children, _ = expression_tree(items)
    return describe_collective(p1, call, operations, children), items


@pytest.mark.parametrize('name', ['tl.shfl_xor_sync', 'tl.shfl_up_sync', 'tirx.tvm_warp_shuffle_up'])
def test_collective_symbolic_selector_preserves_lanes_and_value_identity(name):
    record, items = collective(name)
    assert record['status'] == 'interpreted', record
    assert record['mask'] == 0xffffffff and record['width'] == 32
    assert record['selector_bounds'] == (1, 16)
    assert record['warp_masks'] == ((0, 0xffffffff),)
    assert record['input_endpoints']
    assert record['input_position'][1][-1] == 'arg:1'
    assert 'no CTA barrier' in record['completion_scope']
    assert all(items)


def test_collective_covers_each_warp_not_just_first_lane():
    record, _ = collective(threads=128)
    assert record['status'] == 'interpreted'
    assert len(record['warp_masks']) == 4


def test_collective_decreasing_symbolic_selector():
    _, t = native()
    record, _ = collective(selector=lambda k: t.shift_right(16, k))
    assert record['status'] == 'interpreted', record
    assert record['selector_bounds'] == (1, 16)


@pytest.mark.parametrize('inner_count,expected_instances', [(2, 2), (64, 16)])
def test_collective_input_producers_stay_in_current_expanded_instance(inner_count, expected_instances):
    tvm, t = native()
    a = t.decl_buffer((1,), 'float32', scope='local'); j = t.Var('j', 'int32')
    def body(k, tx):
        call = t.call_intrin('float32', tvm.ir.Op.get('tl.shfl_xor_sync'),
            t.IntImm('uint32', 0xffffffff), a[0], 1, 32)
        return t.For(j, 0, inner_count, t.ForKind.SERIAL, t.BufferStore(a, call, [0]))
    p1, _ = prepare(body, (a,))
    analyzed = analyze_pipeline_scopes(p1).plans[0]
    same = analyzed.same_round
    operations = {op.endpoint.endpoint_id: op for op in same.projection.operations}
    assert len(same.collectives) == expected_instances
    for record in same.collectives:
        assert record['status'] == 'interpreted', record
        assert len(record['input_endpoints']) == 1
        target = operations[record['endpoint']].endpoint.instance
        source = operations[record['input_endpoints'][0]].endpoint.instance
        def binding_key(instance):
            return tuple((b.source_loop, b.occurrence, b.actual_value, b.representative_index)
                for b in instance.bindings)
        assert binding_key(source) == binding_key(target)
        consumer, = [op.endpoint.endpoint_id for op in operations.values()
            if op.endpoint.operation.site.kind == 'store' and
            binding_key(op.endpoint.instance) == binding_key(target)]
        def has_edge(source_id, target_id, kind):
            return any(edge.source == source_id and edge.target == target_id and
                edge.source_event == 'done' and any(reason[0] == kind for reason in edge.reasons)
                for edge in same.relations)
        assert has_edge(record['input_endpoints'][0], record['endpoint'], 'expression_value')
        assert has_edge(record['endpoint'], consumer, 'expression_value')
        assert has_edge(record['input_endpoints'][0], consumer, 'WAR')
    all_relations = (*same.relations, *analyzed.cross_round.relations)
    assert all(any(any(reason[0] == kind for reason in edge.reasons) for edge in all_relations)
        for kind in ('RAW', 'WAR', 'WAW'))


def test_collective_rejects_missing_named_lanes():
    record, _ = collective(threads=16)
    assert record['status'] == 'pending'
    assert record['reason'] == 'collective_participant_lanes_unresolved'


def test_collective_partial_mask_with_valid_width():
    record, _ = collective(mask=0xffff, width=16, threads=16, selector=1)
    assert record['status'] == 'interpreted'


def test_collective_does_not_invent_input_producer_for_external_scalar():
    _, t = native(); value = t.Var('runtime_scalar', 'float32')
    record, _ = collective(value=value)
    assert record['reason'] == 'collective_input_source_unresolved'


def test_collective_retains_existing_scalar_value_edges_when_input_binding_is_pending():
    tvm, t = native(); a = t.decl_buffer((1,), 'float32', scope='local')
    value = t.Var('bound_value', 'float32')
    call = t.call_intrin('float32', tvm.ir.Op.get('tl.shfl_xor_sync'),
        t.IntImm('uint32', 0xffffffff), value, 1, 32)
    p1, _ = prepare(t.SeqStmt([t.Bind(value, a[0]), t.BufferStore(a, call, [0])]), (a,))
    same = analyze_pipeline_scopes(p1).plans[0].same_round
    record, = same.collectives
    assert record['reason'] == 'collective_input_source_unresolved'
    assert any(edge.target == record['endpoint'] and edge.source_event == 'done' and
        any(reason[0] == 'scalar_value' for reason in edge.reasons) for edge in same.relations)


@pytest.mark.parametrize('width,selector,reason', [(3, 1, 'collective_mask_or_width_unresolved'),
    (32, 33, 'collective_selector_range_unresolved')])
def test_collective_unsupported_control_remains_local(width, selector, reason):
    record, _ = collective(width=width, selector=selector)
    assert record['reason'] == reason and record['status'] == 'pending'


def atomic(tvm, t, target):
    pointer = t.call_intrin('handle', tvm.ir.Op.get('tl.access_ptr'), target, 1, 3)
    return t.call_intrin('int32', tvm.ir.Op.get('tl.atomic_add_ret_elem_op'), pointer, 1)


def conflicts(kind):
    tvm, t = native()
    a = t.decl_buffer((2,), 'int32', scope='shared')
    b = t.decl_buffer((1,), 'int32', scope='local')
    out = t.decl_buffer((1,), 'int32', scope='local')
    if kind == 'same':
        rhs = a[1]
    elif kind == 'alias':
        alias = t.decl_buffer((2,), 'int32', data=a.data, scope='shared')
        rhs = alias[1]
    elif kind == 'external':
        rhs = t.call_extern('int32', 'opaque_value')
    else:
        rhs = b[0]
    value = atomic(tvm, t, a[0]) + rhs
    if kind == 'nested':
        value = (value * 2) + b[0]
    allocated = () if kind == 'unknown_allocation' else (a, b, out)
    p1, items = prepare(t.BufferStore(out, value, [0]), allocated)
    operations = {op.endpoint.endpoint_id: op for op in items}
    children, parents = expression_tree(items)
    roots = tuple(identity for identity in operations if identity not in parents)
    return operand_conflicts(p1, operations, children, roots), items


@pytest.mark.parametrize('kind', ['different', 'nested'])
def test_distinct_allocations_admit_sibling_atomic_without_dropping_write(kind):
    findings, items = conflicts(kind)
    assert not findings
    op = next(op for op in items if op.endpoint.operation.site.name == 'tl.atomic_add_ret_elem_op')
    assert op.reads and op.writes


@pytest.mark.parametrize('kind', ['same', 'alias', 'unknown_allocation', 'external'])
def test_unestablished_sibling_independence_retains_writer_diagnostic(kind):
    findings, _ = conflicts(kind)
    assert len(findings) == 1 and findings[0][1] == 'unordered_operand_side_effects'


def test_parent_store_after_value_is_not_a_sibling_conflict():
    _, t = native(); a = t.decl_buffer((1,), 'int32', scope='local')
    p1, items = prepare(t.BufferStore(a, a[0] + 1, [0]), (a,))
    ops = {op.endpoint.endpoint_id: op for op in items}; children, parents = expression_tree(items)
    assert not operand_conflicts(p1, ops, children, tuple(i for i in ops if i not in parents))
