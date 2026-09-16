"""Shuffle source facts, group dependence, execution counts and generic cost."""

import os
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.model.semantics.catalog.shuffle_calls import (
    SHUFFLE_CALL_RULES,
    shuffle_opcode_rule,
)
from tilesight_for_tilelang.model.semantics.catalog.surfaces import (
    resolve_call_surface,
    resolve_tir_call_surface,
)


@pytest.mark.parametrize("rule", SHUFFLE_CALL_RULES, ids=lambda r: r.mode)
def test_single_signature_table(rule):
    assert resolve_call_surface(rule.operator) == rule.surface()
    assert shuffle_opcode_rule(rule.opcode) is rule
    for dtype in ("float32", "int32", "uint32"):
        for width in (1, 2, 4, 8, 16, 32):
            assert (
                resolve_call_surface(
                    rule.operator,
                    result_dtype=dtype,
                    argument_dtypes=("uint32", dtype, "int32", "int32"),
                    argument_literals=(0xFFFFFFFF, None, None, width),
                )
                == rule.surface()
            )
    assert rule.accepts(
        "float32", ("uint32", "float32", "int32", "int32"), (0xFFFFFFFF, None, 1, 2)
    )
    for dtype, args, literals in (
        ("float64", ("uint32", "float64", "int32", "int32"), (0xFFFFFFFF, None, 1, 2)),
        ("float32", ("uint32", "int32", "int32", "int32"), (0xFFFFFFFF, None, 1, 2)),
        ("float32", ("int32", "float32", "int32", "int32"), (0xFFFFFFFF, None, 1, 2)),
        (
            "float32",
            ("uint32", "float32", "float32", "int32"),
            (0xFFFFFFFF, None, 1, 2),
        ),
        ("float32", ("uint32", "float32", "int32", "int32"), (3, None, 1, 2)),
        ("float32", ("uint32", "float32", "int32", "int32"), (None, None, 1, 2)),
        (
            "float32",
            ("uint32", "float32", "int32", "int32"),
            (0xFFFFFFFF, None, 1, None),
        ),
        ("float32", ("uint32", "float32", "int32", "int32"), (0xFFFFFFFF, None, 1, 3)),
        ("float32", ("float32", "int32", "int32", "uint32"), (None, 1, 2, 0xFFFFFFFF)),
        ("float32", ("uint32", "float32", "int32"), (0xFFFFFFFF, None, 1)),
    ):
        assert (
            resolve_call_surface(
                rule.operator,
                result_dtype=dtype,
                argument_dtypes=args,
                argument_literals=literals,
            )
            is None
        )


def test_tir_resolver_retains_literal_positions_and_xor_identity():
    class IntImm:
        def __init__(self, dtype, value):
            self.dtype, self.value = dtype, value

    call = NS(
        op=NS(name="tl.shfl_xor_sync"),
        dtype="float32",
        args=(
            IntImm("uint32", 0xFFFFFFFF),
            NS(dtype="float32"),
            NS(dtype="int32"),
            IntImm("int32", 2),
        ),
    )
    assert resolve_tir_call_surface(call).semantic_opcode == "cuda.shuffle.xor"
    assert resolve_tir_call_surface(call).surface_id == "TL.CALL.SHFL_XOR_SYNC.V1"
    call.args = (*call.args[:3], NS(dtype="int32"))
    assert resolve_tir_call_surface(call) is None


@pytest.mark.parametrize("loop_count", [1, 5])
def test_constant_shuffle_member_counts_scalar_state_threads_and_loop_once(loop_count):
    from tilesight_for_tilelang.contracts.work import (
        AccessProjectionSet,
        InterpretedWork,
        LogicalWorkSpec,
        WorkDomainOwnership,
        WorkEvidence,
        WorkFacet,
    )
    from tilesight_for_tilelang.model.lowering.work import TileLangSemanticInterpreter

    member = SHUFFLE_CALL_RULES[1].member(
        "call", "shuffle", ("m", "v", "s", "w"), 0xFFFFFFFF, 2, ("tx",)
    )
    ev = (
        WorkEvidence("ev", ("op",), ("op",), "one exchange plus add", "ops", "exact"),
    )
    base = InterpretedWork(
        "op",
        WorkFacet(
            "compute",
            "complete",
            LogicalWorkSpec(
                "tl.work/v1",
                "pointwise",
                2,
                0,
                {
                    "tl.work.logical_elements": 1,
                    "tl.work.operation_histogram": (("arithmetic", 2),),
                    "tl.work.warp_shuffle_members": (member,),
                },
                ("op",),
            ),
            ev,
        ),
        WorkFacet(
            "access",
            "complete",
            AccessProjectionSet(
                ("scalar_state",),
                4,
                0,
                (("read", "scalar_state", "float32", 4),),
            ),
            ev,
        ),
    )
    axes = {
        "tx": NS(id="tx", binding_tag="threadIdx.x", kind="thread_binding", extent=32),
        "i": NS(id="i", binding_tag=None, kind="serial", extent=loop_count),
    }
    regions = (
        NS(id="rx", parent_id=None, loop_axis_id="tx"),
        NS(id="ri", parent_id="rx", loop_axis_id="i"),
    )
    facts = NS(
        semantic=NS(regions=regions),
        axes=axes,
        domains={},
        accesses={"a": NS(buffer_id="b")},
        buffers={"b": NS(scope="scalar_state")},
    )
    op = NS(id="op", region_id="ri", domain_id=None, access_ids=("a",))
    result = TileLangSemanticInterpreter()._with_execution_count(
        base,
        op,
        facts,
        WorkDomainOwnership(()),
        {},
    )
    assert result.work.flops == 64 * loop_count
    assert dict(result.work.attrs)["tl.work.logical_elements"] == 32 * loop_count
    assert result.access.value.read_bytes == 128 * loop_count
    assert len(dict(result.work.attrs)["tl.work.execution_factors"]) == 2


@pytest.mark.parametrize("difference", [None, "source", "width", "value"])
def test_shuffle_reuse_preserves_all_parameters_and_members(difference):
    from tests.test_semantic_values import sample
    from tilesight_for_tilelang.model.lowering.work import _expression_histogram
    from tilesight_for_tilelang.vnext_schema import PrimitiveCallOccurrence

    semantic = sample()
    var, one, template = semantic.expressions[:3]
    rule = SHUFFLE_CALL_RULES[1]
    literals = tuple(
        replace(one, id=name, stable_id=name, literal=value, dtype=dtype)
        for name, value, dtype in (
            ("mask", 0xFFFFFFFF, "uint32"),
            ("width", 2, "int32"),
            ("four", 4, "int32"),
        )
    )
    operands = ("mask", var.id, one.id, "width")
    other = list(operands)
    if difference:
        other[{"source": 2, "width": 3, "value": 1}[difference]] = "four"
    nodes, calls = [], []
    for index, args in enumerate((operands, tuple(other))):
        eid, cid = f"shuffle{index}", f"call{index}"
        member = rule.member(
            cid,
            eid,
            args,
            0xFFFFFFFF,
            4 if difference == "width" and index else 2,
            ("tx",),
        )
        nodes.append(
            replace(
                template,
                id=eid,
                stable_id=eid,
                opcode=rule.opcode,
                operand_ids=args,
                source=replace(template.source, details={"warp_shuffle": member}),
            )
        )
        calls.append(
            PrimitiveCallOccurrence(
                cid,
                cid,
                template.source,
                template.occurrence_ids,
                rule.surface_id,
                rule.operator,
                rule.operator,
                result_expr_ids=(eid,),
                effect_set=("pure_arithmetic",),
                resolution="exact",
            )
        )
    root = replace(
        template,
        id="root",
        stable_id="root",
        opcode="add",
        operand_ids=tuple(n.id for n in nodes),
    )
    op = replace(semantic.operations[1], value_root_ids=(root.id,))
    # Shared source identity makes exactly identical calls reusable.
    var = replace(var, source=replace(var.source, details={"bound_axis_fact_id": "tx"}))
    semantic = replace(
        semantic,
        expressions=(var, one, *literals, *nodes, root),
        operations=(op,),
        calls=tuple(calls),
        variable_definitions=(),
    )
    evidence = {}
    histogram = _expression_histogram(
        op,
        NS(
            semantic=semantic,
            expressions={e.id: e for e in semantic.expressions},
            accesses={},
        ),
        reuse_evidence=evidence,
    )
    assert next(entry[3] for entry in histogram if entry[1] == rule.opcode) == (
        1 if difference is None else 2
    )
    assert len(evidence["tl.work.warp_shuffle_members"]) == 2


def test_atomic_argument_preserves_shuffle_members_and_assumptions(monkeypatch):
    from tests.test_semantic_values import sample
    from tilesight_for_tilelang.model.lowering import work as lowering

    semantic = sample()
    value, one, template = semantic.expressions[:3]
    rule = SHUFFLE_CALL_RULES[1]
    mask = replace(one, id="mask", stable_id="mask", dtype="uint32", literal=0xFFFFFFFF)
    operands = (mask.id, value.id, one.id, one.id)
    member = rule.member("call:shuffle", "shuffle", operands, 0xFFFFFFFF, 1, ("tx",))
    shuffle = replace(
        template,
        id="shuffle",
        stable_id="shuffle",
        opcode=rule.opcode,
        operand_ids=operands,
        source=replace(template.source, details={"warp_shuffle": member}),
    )
    atomic = replace(
        template,
        id="atomic",
        stable_id="atomic",
        opcode="atomic",
        operand_ids=(shuffle.id,),
    )
    op = replace(
        semantic.operations[1],
        kind="atomic",
        side_effect_status="read_write",
        value_root_ids=(atomic.id,),
    )
    semantic = replace(
        semantic,
        expressions=(value, one, mask, shuffle, atomic),
        operations=(op,),
        variable_definitions=(),
    )
    facts = NS(
        semantic=semantic,
        expressions={e.id: e for e in semantic.expressions},
        accesses={},
    )
    # Keep real ownership and histogram projection; only unrelated domain/access
    # construction is stubbed so this source contract runs without TileLang.
    monkeypatch.setattr(lowering, "_operation_domain", lambda *args: ((), (1,)))
    monkeypatch.setattr(lowering, "_primary_dtype", lambda *args: "int32")
    interpreter = lowering.TileLangSemanticInterpreter()
    monkeypatch.setattr(interpreter, "_access_facet", lambda *args, **kwargs: None)
    monkeypatch.setattr(interpreter, "_complete", lambda *args, **kwargs: kwargs)
    projected = interpreter._atomic(op, facts, {}, frozenset())
    attrs = projected["attrs"]
    assert projected["flops"] == 2
    assert attrs["tl.work.warp_shuffle_members"][0]["operand_expr_ids"] == operands
    assert attrs["tl.work.warp_shuffle_members"][0]["call_id"] == "call:shuffle"
    assert (
        dict(attrs["tl.work.shuffle_call_assumptions"])[rule.opcode]
        == rule.cost_assumptions()
    )


def shuffle_dag(
    mode="down",
    rows=1,
    mask=0xFFFFFFFF,
    dtype="float32",
    evaluate=False,
    dynamic_source=False,
    mixed_mask=False,
):
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tvm.ir import Op

    from tilesight_for_tilelang.model.analysis import build_source_dag

    rule = next(rule for rule in SHUFFLE_CALL_RULES if rule.mode == mode)

    def exchange(value, source):
        return T.call_intrin(
            dtype, Op.get(rule.operator), T.uint32(mask), value, source, 2
        )

    @T.prim_func
    def kernel(X: T.Tensor((32,), dtype), Y: T.Tensor((32,), dtype)):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding(0)
            state = T.alloc_var(dtype, init=T.cast(0, dtype))
            for row in T.serial(rows):
                if mode == "index":
                    if tx % 2 == 0:
                        state = X[tx]
                else:
                    state = X[tx]
                if evaluate:
                    T.evaluate(exchange(state, 1))
                elif dynamic_source:
                    state = exchange(state, T.cast(X[tx], "int32"))
                elif mode == "index":
                    state = exchange(state, tx // 2 * 2)
                elif mixed_mask:
                    state = exchange(state, 1) + T.call_intrin(
                        dtype, Op.get(rule.operator), T.uint32(3), state, 1, 2
                    )
                else:
                    # No thread variable occurs in the shuffle expression.
                    reduced = state + exchange(state, 1)
                    state = reduced
                Y[tx] = state

    return build_source_dag(kernel, kernel_id="source.shuffle.contract")


@pytest.mark.parametrize(
    "mode,rows", [("index", 1), ("down", 1), ("xor", 1), ("down", 5), ("up", 1), ("up", 5)]
)
def test_real_tir_members_roundtrip_count_and_producer_path(mode, rows):
    from tilesight_for_tilelang.model.backends.tilesight import operation_costs as costs
    from tilesight_for_tilelang.vnext_codec import (
        decode_analysis_plan_bundle,
        encode_analysis_plan_bundle,
    )

    dag = shuffle_dag(mode, rows)
    semantic = dag.bundle.semantic
    assert (
        decode_analysis_plan_bundle(encode_analysis_plan_bundle(dag.bundle)).semantic
        == semantic
    )
    rule = next(r for r in SHUFFLE_CALL_RULES if r.mode == mode)
    calls = [c for c in semantic.calls if c.operator_identity == rule.operator]
    assert len(calls) == 1 and calls[0].resolution == "exact"
    expression = next(
        e for e in semantic.expressions if e.id in calls[0].result_expr_ids
    )
    member = dict(expression.source.details["warp_shuffle"])
    assert tuple(member["operand_expr_ids"]) == expression.operand_ids
    assert len(expression.operand_ids) == 4
    assert member["call_id"] == calls[0].id
    assert (
        member["thread_axis_ids"]
        and member["mask"] == 0xFFFFFFFF
        and member["width"] == 2
    )
    projection = costs.project_source_work(dag, lift_periodic_axes=False)
    owning = [
        o
        for o in projection.interpreted_operations
        if o.work and dict(o.work.attrs).get("tl.work.warp_shuffle_members")
    ]
    assert len(owning) == 1  # A definition reference does not execute it again.
    work = owning[0]
    attrs = dict(work.work.attrs)
    entry = next(
        e for e in attrs["tl.work.expression_signature"] if e[1] == rule.opcode
    )
    assert entry[3] * attrs["tl.work.logical_elements"] == 32 * rows
    assert (
        dict(attrs["tl.work.shuffle_call_assumptions"])[rule.opcode]
        == rule.cost_assumptions()
    )
    # Find actual source writer and consumption phases through operation IDs.
    operation_phase = {
        oid: p.phase_id for p in projection.phases for oid in p.operation_ids
    }
    shuffle_phase = operation_phase[work.operation_id]
    producers = [
        o
        for o in semantic.operations
        if any(
            a.id in o.access_ids
            and a.access_kind == "read"
            and next(b for b in semantic.buffers if b.id == a.buffer_id).name == "X"
            for a in semantic.accesses
        )
    ]
    assert producers
    graph = dag.bundle.resolved_schedule

    def reaches(start, target):
        pending, seen = [start], set()
        while pending:
            node = pending.pop()
            if node == target:
                return True
            if node not in seen:
                seen.add(node)
                pending.extend(
                    d.target_phase_id
                    for d in graph.dependencies
                    if d.source_phase_id == node
                )
        return False

    assert any(reaches(operation_phase[o.id], shuffle_phase) for o in producers)
    consumers = [
        o
        for o in semantic.operations
        if any(
            a.id in o.access_ids
            and a.access_kind == "write"
            and next(b for b in semantic.buffers if b.id == a.buffer_id).name == "Y"
            for a in semantic.accesses
        )
    ]
    assert all(reaches(shuffle_phase, operation_phase[o.id]) for o in consumers)


def test_real_evaluate_counts_call_and_invalid_expression_is_opaque():
    from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
        project_source_work,
    )

    dag = shuffle_dag(evaluate=True)
    work = project_source_work(dag)
    assert any(
        o.work
        and dict(o.work.attrs).get("tl.work.warp_shuffle_members")
        and dict(o.work.attrs)["tl.work.logical_elements"] == 32
        for o in work.interpreted_operations
    )
    invalid = shuffle_dag(mask=3)
    call = next(
        c
        for c in invalid.bundle.semantic.calls
        if c.operator_identity == "tl.shfl_down_sync"
    )
    assert call.resolution == "opaque"
    expr = next(
        e for e in invalid.bundle.semantic.expressions if e.id in call.result_expr_ids
    )
    assert (
        expr.expression_class == "unknown" and "warp_shuffle" not in expr.source.details
    )


def test_real_dynamic_source_keeps_value_relation_without_tensor_binding():
    from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
        project_source_work,
    )

    dag = shuffle_dag(mode="index", dynamic_source=True)
    projection = project_source_work(dag)
    owning = [
        o
        for o in projection.interpreted_operations
        if o.work and dict(o.work.attrs).get("tl.work.warp_shuffle_members")
    ]
    assert len(owning) == 1 and owning[0].compute.status == "complete"
    member = dict(dict(owning[0].work.attrs)["tl.work.warp_shuffle_members"][0])
    assert member["source_expr_id"]
    assert dict(owning[0].work.attrs)["tl.work.logical_elements"] == 32


def test_real_different_mask_stays_opaque_alongside_supported_call():
    from tilesight_for_tilelang.model.backends.tilesight.operation_costs import (
        project_source_work,
    )

    dag = shuffle_dag(mixed_mask=True)
    semantic = dag.bundle.semantic
    calls = [c for c in semantic.calls if c.operator_identity == "tl.shfl_down_sync"]
    assert sorted(c.resolution for c in calls) == ["exact", "opaque"]
    expressions = {e.id: e for e in semantic.expressions}
    invalid = next(
        expressions[c.result_expr_ids[0]] for c in calls if c.resolution == "opaque"
    )
    assert invalid.expression_class == "unknown"
    assert "warp_shuffle" not in invalid.source.details
    # The extractor gives the opaque call its own operation. A known outer sum
    # may count its owned terms, but cannot absorb or complete that opaque owner.
    owner = next(
        o
        for o in semantic.operations
        if o.kind == "opaque" and invalid.id in o.value_root_ids
    )
    assert owner.side_effect_status == "unknown"
    assert dag.assessment.status != "complete"
    with pytest.raises(ValueError, match="source Work requires a complete SourceDAG"):
        project_source_work(dag)


@pytest.mark.parametrize(
    "mode,dtype", [("down", "float32"), ("index", "int32"), ("xor", "uint32"), ("up", "float32")]
)
def test_real_official_generic_throughput_binding(mode, dtype):
    root = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned official TileSight required for binding")
    from tilesight_for_tilelang.model.backends.tilesight import operation_costs as costs

    dag = shuffle_dag(mode, dtype=dtype)
    work = next(
        o
        for o in costs.project_source_work(dag).interpreted_operations
        if o.work and dict(o.work.attrs).get("tl.work.warp_shuffle_members")
    )
    loaded = costs.load_official_tilesight(root)
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    evidence, _ = costs._bind_operation(work, loaded, arch)
    assert evidence.status == "complete"
    binding = next(b for b in evidence.bindings if b.op_class == "cuda.shuffle." + mode)
    assert binding.engine == "cuda" and binding.count == 32
    assert binding.whole_device_service_s == 32 / binding.capacity_per_s
    assert dict(binding.provenance)["dedicated_operation_calibration"] is False
    assert (
        dict(binding.provenance)["service_semantics"]
        == "issue_equivalent_throughput_not_communication_latency"
    )
