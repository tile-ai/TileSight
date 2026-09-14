"""Exact math call signatures through semantic Work and official capacities."""

import os

import pytest

from tilesight_for_tilelang.model.semantics.catalog.math_calls import (
    MATH_CALL_RULES,
    math_opcode_rule,
)
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface


@pytest.mark.parametrize("rule", MATH_CALL_RULES, ids=lambda r: r.opcode)
def test_single_rule_owns_signature_and_work_category(rule):
    assert resolve_call_surface(rule.operator, rule.callee) == rule.surface()
    for dtype in rule.dtypes:
        assert resolve_call_surface(rule.operator, rule.callee, result_dtype=dtype,
                                    argument_dtypes=(dtype,) * rule.arity)
    for dtype, args in (("int32", ("int32",) * rule.arity),
                        ("float64", ("float64",) * rule.arity),
                        ("float32", ("float32",) * (rule.arity + 1)),
                        ("float32", ("float16",) * rule.arity)):
        assert resolve_call_surface(rule.operator, rule.callee,
                                    result_dtype=dtype, argument_dtypes=args) is None
    assert math_opcode_rule(rule.opcode) is rule


def test_no_name_aliases_or_new_extern_fallback():
    assert resolve_call_surface("tirx.call_extern", "my___fdividef") is None
    assert resolve_call_surface("tirx.call_extern", "__log") is None
    assert math_opcode_rule("math.copysign").category == "arithmetic"
    assert math_opcode_rule("math.log1p").opcode != math_opcode_rule("math.log.fast").opcode
    assert math_opcode_rule("math.max.nan").opcode != "max"


def dag_for(rule, dtype="float32", bad_callee=False):
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tvm.ir import Op

    from tilesight_for_tilelang.model.analysis import build_source_dag

    def call(x, y):
        args = (x, y) if rule.arity == 2 else (x,)
        if rule.callee is not None:
            return T.call_extern(dtype, "not_fdividef" if bad_callee else rule.callee, *args)
        return T.call_intrin(dtype, Op.get(rule.operator), *args)

    @T.prim_func
    def kernel(A: T.Tensor((32,), dtype), B: T.Tensor((32,), dtype),
               Y: T.Tensor((32,), dtype)):
        with T.Kernel(1, threads=32):
            a = T.alloc_fragment((32,), dtype)
            b = T.alloc_fragment((32,), dtype)
            y = T.alloc_fragment((32,), dtype)
            T.copy(A, a)
            T.copy(B, b)
            for i in T.Parallel(32):
                y[i] = call(a[i], b[i])
            T.copy(y, Y)

    return build_source_dag(kernel, kernel_id="math.signature")


@pytest.mark.parametrize("rule", MATH_CALL_RULES, ids=lambda r: r.opcode)
def test_real_tir_work_roundtrip_and_official_binding(rule):
    from tilesight_for_tilelang.model.backends.tilesight import operation_costs as costs
    from tilesight_for_tilelang.vnext_codec import (
        decode_analysis_plan_bundle,
        encode_analysis_plan_bundle,
    )

    dag = dag_for(rule)
    semantic = dag.bundle.semantic
    matching = [c for c in semantic.calls if c.call_surface_id == rule.surface_id]
    assert len(matching) == 1
    assert matching[0].resolution == "exact"
    expressions = {e.id: e for e in semantic.expressions}
    assert expressions[matching[0].result_expr_ids[0]].opcode == rule.opcode
    restored = decode_analysis_plan_bundle(encode_analysis_plan_bundle(dag.bundle))
    assert restored.semantic == semantic
    work = costs.project_source_work(dag)
    op = next(o for o in work.interpreted_operations if o.work and any(
        entry[1] == rule.opcode for entry in dict(o.work.attrs).get("tl.work.expression_signature", ())
    ))
    attrs = dict(op.work.attrs)
    assert attrs["tl.work.logical_elements"] == 32
    entries = [e for e in attrs["tl.work.expression_signature"] if e[1] == rule.opcode]
    assert entries == [(rule.category, rule.opcode, "float32", 1)]
    assert dict(attrs["tl.work.math_call_assumptions"])[rule.opcode] == rule.cost_assumptions()
    root = os.environ.get("TILESIGHT_SOURCE_ROOT")
    if not root:
        pytest.skip("pinned official TileSight required for binding")
    loaded = costs.load_official_tilesight(root)
    arch = loaded.modules["tilesight.arch.h200_sxm"].H200_SXM().set_to_microbench()
    evidence, _ = costs._bind_operation(op, loaded, arch)
    assert evidence.status == "complete"
    binding = next(b for b in evidence.bindings if b.op_class == rule.opcode)
    assert binding.count == 32
    assert binding.engine == ("sfu" if rule.category == "sfu" else "cuda")
    assert binding.capacity_source == ("arch.sfu_flops" if rule.category == "sfu" else "arch.fp32_cuda_core_flops")
    assert dict(binding.provenance)["dedicated_operation_calibration"] is False
    assert binding.whole_device_service_s == 32 / binding.capacity_per_s


@pytest.mark.parametrize("dtype,bad_callee", [("float64", False), ("float32", True)])
def test_wrong_math_signature_stays_opaque_in_expression_and_call(dtype, bad_callee):
    dag = dag_for(MATH_CALL_RULES[0], dtype=dtype, bad_callee=bad_callee)
    semantic = dag.bundle.semantic
    call = next(c for c in semantic.calls if c.operator_identity == "tirx.call_extern")
    assert call.resolution == "opaque"
    expr = next(e for e in semantic.expressions if e.id in call.result_expr_ids)
    assert expr.expression_class == "unknown"
