"""Thread participants, outer repetition and zero-cost official Timing."""

import math
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.model.backends.tilesight import operation_costs as costs


def _dag(lanes=256, groups=1, rows=1, kind="sum", derived=False, active=True):
    pytest.importorskip("tilelang")
    import tilelang.language as T

    from tilesight_for_tilelang.model.analysis import build_source_dag

    combine = {
        "sum": lambda a, b: a + b,
        "max": lambda a, b: T.max(a, b),
        "min": lambda a, b: T.min(a, b),
        "unknown": lambda a, b: a - b,
    }[kind]

    @T.prim_func
    def kernel(X: T.Tensor((groups, rows, lanes), "float32"),
               Y: T.Tensor((groups, rows), "float32")):
        with T.Kernel(1, threads=(lanes, groups)):
            participant = T.get_thread_binding(0)
            independent = T.get_thread_binding(1)
            local_result = T.alloc_local((1,), "float32")
            for output_row in T.serial(rows):
                with T.attr(T.comm_reducer(combine, [T.float32(0)]),
                            "reduce_scope", T.reinterpret(T.uint64(0), dtype="handle")):
                    if derived:
                        T.evaluate(T.tvm_thread_allreduce(
                            T.uint32(1), X[independent, output_row, participant], active,
                            local_result[0], participant % 2, dtype="handle"))
                    else:
                        renamed_participant = participant
                        T.evaluate(T.tvm_thread_allreduce(
                            T.uint32(1), X[independent, output_row, participant], active,
                            local_result[0], renamed_participant, dtype="handle"))
                if participant == 0:
                    Y[independent, output_row] = local_result[0]

    return build_source_dag(kernel, kernel_id="collective_contract")


@pytest.mark.parametrize("lanes,groups,rows", [(1, 1, 1), (1, 2, 3), (32, 1, 1), (256, 1, 1), (32, 2, 3)])
@pytest.mark.parametrize("kind", ["sum", "max", "min"])
def test_collective_domain_is_not_the_enclosing_loop(lanes, groups, rows, kind):
    dag = _dag(lanes, groups, rows, kind)
    from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
        project_source_work,
    )

    work = project_source_work(dag, lift_periodic_axes=False)
    reductions = [op for op in work.interpreted_operations if op.work and op.work.kind == "reduction"]
    assert len(reductions) == 1
    op = reductions[0]
    attrs = dict(op.work.attrs)
    assert attrs["tl.work.domain_shape"] == (lanes,)
    assert attrs["tl.work.reduction_kind"] == kind
    assert attrs["tl.work.combine_count"] == (lanes - 1) * groups * rows
    assert op.work.flops == (lanes - 1) * groups * rows
    assert attrs.get("tl.work.official_repetitions", 1) == groups * rows
    assert len(attrs.get("tl.work.intrinsic_execution_axis_ids", ())) == (lanes != 1)
    operation = next(o for o in dag.bundle.semantic.operations if o.id == op.operation_id)
    reducer = next(a for a in operation.primitive_payload.arguments if a.name == "reducer")
    assert reducer.semantic_fact_ids


@pytest.mark.parametrize("kwargs", [{"derived": True}, {"active": False}, {"kind": "unknown"}])
def test_unproved_collective_does_not_guess_participants_or_sum(kwargs):
    dag = _dag(**kwargs)
    work = costs.project_source_work(dag)
    ids = {o.id for o in dag.bundle.semantic.operations if o.primitive_identity == "tirx.tvm_thread_allreduce"}
    reduced = [op for op in work.interpreted_operations if op.operation_id in ids]
    assert reduced
    assert all(op.compute.status != "complete" for op in reduced)


def _fake_binding(monkeypatch, service, status="complete"):
    binding = NS(engine="cuda", per_sm_service_s=service, fallback="none", provenance=())
    evidence = NS(status=status, bindings=(binding,), dtype_normalizations=())
    monkeypatch.setattr(costs, "_bind_operation", lambda *args: (evidence, None))
    class Timing:
        def __init__(self, latency, resources):
            self.latency, self.resources = latency, resources
    loaded = NS(modules={"tilesight.tilesight_new_api.ir": NS(Timing=Timing)})
    phase = NS(phase_id="phase:zero", operation_ids=("op",), operations=(object(),))
    return phase, loaded


def test_complete_zero_is_explicit_timing(monkeypatch):
    phase, loaded = _fake_binding(monkeypatch, 0.0)
    evidence, timing = costs._phase_timing(phase, loaded, None)
    assert evidence.status == "complete"
    assert evidence.latency_s == timing.latency == 0.0
    assert evidence.resources == timing.resources == ()


@pytest.mark.parametrize("service", [-1.0, math.nan, math.inf])
def test_invalid_service_is_not_silently_zero(monkeypatch, service):
    phase, loaded = _fake_binding(monkeypatch, service)
    with pytest.raises(ValueError, match="finite nonnegative"):
        costs._phase_timing(phase, loaded, None)


def test_unsupported_is_not_zero(monkeypatch):
    phase, loaded = _fake_binding(monkeypatch, 0, "unsupported")
    evidence, timing = costs._phase_timing(phase, loaded, None)
    assert evidence.status == "unsupported"
    assert timing is None


def test_multi_result_contract_is_rejected_before_reading_arg4_as_axis():
    from tilesight_for_tilelang.model.lowering.thread_collective import (
        thread_reduction_axes,
    )

    # Valid two-value argument positions: n, v0, v1, predicate, r0, r1, axis.
    arguments = tuple(NS(name=f"arg{i}", literal=2 if i == 0 else None,
                         value_expr_ids=()) for i in range(7))
    op = NS(primitive_payload=NS(arguments=arguments))
    with pytest.raises(ValueError, match="single-result"):
        thread_reduction_axes(op, NS())


def test_missing_axis_identity_is_not_resolved_by_display_name():
    from tilesight_for_tilelang.model.lowering.thread_collective import (
        thread_reduction_axes,
    )

    arguments = tuple(NS(name=f"arg{i}", literal=1 if i in (0, 2) else None,
                         value_expr_ids=("var",) if i == 4 else ()) for i in range(5))
    op = NS(primitive_payload=NS(arguments=arguments), region_id="r")
    expression = NS(definition_id=None, opcode="var:tx", source=NS(details={}))
    facts = NS(value_index=NS(expressions={"var": expression}),
               semantic=NS(regions=(NS(id="r", parent_id=None, loop_axis_id="axis"),)),
               axes={"axis": NS(name="tx", binding_tag="threadIdx.x")})
    with pytest.raises(ValueError, match="identity"):
        thread_reduction_axes(op, facts)


def test_zero_compute_retains_official_memory_service():
    import os

    from tilesight_for_tilelang.model.backends.tilesight.periodic import (
        _combine_phase_timing,
    )

    root = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned official TileSight required")
    loaded = costs.load_official_tilesight(root)
    ir = loaded.modules["tilesight.tilesight_new_api.ir"]
    compute = ir.Timing(latency=0.0, resources=())
    memory = ir.Timing(latency=3e-7, resources=(ir.ResourceTiming("ddr", 3e-7),))
    def projection(timing):
        return NS(phases=(NS(phase_id="p", status="complete"),), timing_for=lambda _: timing)
    evidence, result = _combine_phase_timing("p", projection(compute), projection(memory), loaded)
    assert evidence.status == "complete"
    assert result.latency == pytest.approx(3e-7)
    assert [(r.resource, r.service_time) for r in result.resources] == [("ddr", 3e-7)]


def test_default_and_folded_outer_loop_count_agree_with_execution_owner():
    dag = _dag(lanes=32, groups=2, rows=3)
    folded = costs.project_source_work(dag, lift_periodic_axes=False)
    lifted = costs.project_source_work(dag)
    f = next(op.work for op in folded.interpreted_operations if op.work and op.work.kind == "reduction")
    l = next(op.work for op in lifted.interpreted_operations if op.work and op.work.kind == "reduction")
    # The finite row loop may be owned by Work or by the execution region; the
    # independent y groups must remain counted in Work in either representation.
    assert f.flops == 3 * 2 * 31
    outer_ids = {a.id for a in dag.bundle.semantic.axes if a.binding_tag is None and a.extent == 3}
    backend_multiplier = math.prod(e.extent for e in lifted.multiplicity.entries
                                   if e.axis_fact_id in outer_ids and
                                   e.applied_multiplier_owner in {"finite_region", "periodic_iteration"})
    assert l.flops * backend_multiplier == f.flops
    assert dict(l.attrs)["tl.work.domain_shape"] == (32,)


@pytest.mark.parametrize("lanes,kind", [(1, "sum"), (32, "sum"), (32, "max"), (32, "min")])
def test_real_collective_work_reaches_official_binding(lanes, kind):
    import os

    root = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned official TileSight required")
    dag = _dag(lanes=lanes, groups=2, rows=3, kind=kind)
    work = costs.project_source_work(dag, lift_periodic_axes=False)
    op = next(o for o in work.interpreted_operations if o.work and o.work.kind == "reduction")
    loaded = costs.load_official_tilesight(root)
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    evidence, _ = costs._bind_operation(op, loaded, arch)
    assert evidence.status == "complete"
    assert sum(b.count for b in evidence.bindings) == (lanes - 1) * 2 * 3
    # Official max/min Work counts comparisons, not floating-point arithmetic.
    assert sum(b.semantic_flops for b in evidence.bindings) == (
        (lanes - 1) * 2 * 3 if kind == "sum" else 0
    )
    phase = next(p for p in work.phases if op.operation_id in p.operation_ids)
    timing_evidence, timing = costs._phase_timing(phase, loaded, arch)
    assert timing_evidence.status == "complete"
    assert timing.latency == timing_evidence.latency_s
    if lanes == 1:
        assert timing.latency == 0
    else:
        assert timing.latency > 0
