"""S5 work -> S7 primitives: units, precision, memory and endpoint preservation."""
from copy import deepcopy
from dataclasses import replace
import pytest
from conftest import needs_tilelang, needs_tilesight

pytestmark = needs_tilelang


def bind_source(module, op, share=(1, 1), suffix=''):
    from tilesight_for_tilelang.frontend.assembly.operations import bind
    from tilesight_for_tilelang.frontend.dependency.contracts import Event
    event = Event('event' + suffix, op.instance_id, op.source_id, op.execution_context_ref,
                  op.participants, (), {}, tuple(op.work['profile_refs']),
                  work_allocation=dict(aggregate_share=share))
    before = deepcopy(op.work)
    from test_frontend_s7_operation_mapping import sealed
    row, pending = bind(sealed(module, event), event, ())
    assert not pending
    assert op.work == before
    return row


@pytest.mark.parametrize('size,groups,repeats,count', [(1, 1, 1, 0), (16, 2, 3, 6), (128, 1, 1, 5), (128, 2, 3, 30)])
def test_collective_cost_uses_frozen_counts_and_explicit_shared_traffic(size, groups, repeats, count):
    from test_frontend_collective_work import allreduce
    from test_frontend_s7_operation_mapping import close
    m, op = allreduce(size, groups=groups, repeats=repeats)
    row = bind_source(m, op)
    assert row.family == 'collective_work'
    result = close(row)
    specs = [r.primitive for r in result.table.operations]
    computes = [s for s in specs if s.kind == 'scalar']
    assert sum(s.count for s in computes) == count
    assert all(s.op_class == 'warp_reduce_sum' and s.compute_dtype == 'float32' for s in computes)
    transfers = [s for s in specs if s.kind == 'transfer']
    if size == 128:
        assert sorted((s.src_storage, s.dst_storage, s.bytes) for s in transfers) == [
            ('register', 'smem', 20 * groups * repeats), ('smem', 'register', 528 * groups * repeats)]
    else:
        assert not transfers
    # Register result delivery is explicitly consumed without another cost.
    audit = [dict(a) for a in dict(row.attributes)['work_component_consumption']]
    assert any(a['disposition'] == 'logical_register_access_no_separate_cost' for a in audit)
    assert len(audit) == len(op.work['profile_refs'])
    assert result.table.operations[-1].instance_id == row.instance_id


def test_multiple_reducer_components_and_actor_shares_are_not_collapsed_or_recounted():
    from test_frontend_collective_work import allreduce
    from test_frontend_s7_operation_mapping import close
    m, op = allreduce(128, components=2)
    rows = [bind_source(m, op, (1, 2), suffix=str(i)) for i in range(2)]
    for row in rows:
        specs = [r.primitive for r in close(row).table.operations]
        assert [(s.op_class, s.count) for s in specs if s.kind == 'scalar'] == [
            ('warp_reduce_sum', 2.5), ('warp_reduce_max', 2.5)]
        assert sum(s.bytes for s in specs if s.kind == 'transfer') == 548


@pytest.mark.parametrize('precision,expected', [
    (('fp16', 'fp16', 'fp32'), ('float16', 'float32')),
    (('int8', 'int8', 'int32'), ('int8', 'int32')),
    (('tf32', 'tf32', 'fp32'), ('tf32', 'float32')),
])
def test_warp_mma_uses_instruction_precision_not_packed_pointer_or_call_dtype(precision, expected):
    from test_frontend_matrix_work import matrix
    from test_frontend_s7_operation_mapping import close
    m, op = matrix(precisions=precision, threads=256, repeats=2)
    row = bind_source(m, op)
    spec, = [r.primitive for r in close(row).table.operations]
    assert spec.kind == 'gemm' and spec.engine == 'tensor'
    assert spec.assigned_flops == 4096 * 8 * 2
    assert (spec.compute_dtype, spec.accumulation_dtype) == expected
    assert spec.a_dtype == expected[0]
    assert all(dict(a)['disposition'] in ('tensor_compute', 'logical_register_access_no_separate_cost')
               for a in dict(row.attributes)['work_component_consumption'])


def test_collective_decomposition_keeps_external_event_kinds_and_distances():
    from test_frontend_collective_work import allreduce
    from tilesight_for_tilelang.semantics.model_facts import Operation, Dependency
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.decomposition import decompose_operations
    m, op = allreduce(128)
    row = bind_source(m, op)
    before = Operation('before', 'before', 'actor', 'control', 'noop', 'int32')
    after = replace(before, instance_id='after', source_id='after')
    edges = (Dependency('before', 'done', 'event', 'start', 0),
             Dependency('event', 'done', 'after', 'start', 1),
             Dependency('event', 'start', 'before', 'start', 2))
    rows, projected, _ = decompose_operations((before, row, after), edges)
    first = next(r.instance_id for r in rows if r.source_id == row.source_id)
    assert projected[:3] == (replace(edges[0], target=first), edges[1], replace(edges[2], source=first))
    assert len({r.instance_id for r in rows}) == len(rows)


def test_unmapped_special_quantity_does_not_fall_back_to_generic_scalar():
    from test_frontend_collective_work import allreduce
    from tilesight_for_tilelang.frontend.assembly.operations import bind
    from tilesight_for_tilelang.frontend.dependency.contracts import Event
    m, op = allreduce(128)
    m.work_profiles[op.work['profile_refs'][0]]['quantity']['metric'] = 'unmodeled_collective_work'
    e = Event('event', op.instance_id, op.source_id, op.execution_context_ref, op.participants, (), {}, tuple(op.work['profile_refs']))
    from test_frontend_s7_operation_mapping import sealed
    row, pending = bind(sealed(m, e), e, ())
    assert row.family == 'collective_work' and pending
    assert 'special_work_quantity_unmapped' in pending[0][1]


@needs_tilesight
@pytest.mark.parametrize('kind', ['allreduce', 'fp16', 'int8', 'tf32'])
def test_special_costs_reach_public_program_analyze(kind):
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    from test_frontend_s7_operation_mapping import close
    if kind == 'allreduce':
        from test_frontend_collective_work import allreduce
        m, op = allreduce(128)
    else:
        from test_frontend_matrix_work import matrix
        m, op = matrix(precisions=(kind, kind, 'int32' if kind == 'int8' else 'fp32'))
    table = close(bind_source(m, op)).table
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Region
    table = replace(table, root=Region('loop', 'loop', (table.root,), trip_count=2))
    ts = backend.load()
    if kind == 'tf32':
        # The pinned H200 profile has no TF32 tensor capacity. Preserve the
        # instruction precision and expose that backend gap, never substitute
        # scalar FP32 or packed UINT32 to obtain an apparently valid latency.
        from tilesight.modeling.program.analysis import UnsupportedError
        with pytest.raises(UnsupportedError, match='missing tf32_tensor_flops'):
            analyze_table(table, ts, backend.arch(ts))
        return
    result = analyze_table(table, ts, backend.arch(ts))
    assert not result.requirements
    assert result.result is not None
