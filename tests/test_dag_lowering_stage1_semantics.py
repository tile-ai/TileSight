from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

try:
    import tilelang  # noqa: F401
    import tvm  # noqa: F401
    from tvm import ir, tirx

    HAVE_TVM = True
except ImportError:
    HAVE_TVM = False


@unittest.skipUnless(HAVE_TVM, "TileLang TVM is not importable")
class DagLoweringStage1SemanticTest(unittest.TestCase):
    @staticmethod
    def _single_store_primfunc():
        pointer_type = ir.PointerType(ir.PrimType("float32"), "global")
        data = tirx.Var("data", pointer_type)
        buffer = tirx.decl_buffer(
            (1,), "float32", name="data_buffer", data=data, scope="global"
        )
        return tirx.PrimFunc(
            (data,),
            tirx.BufferStore(
                buffer,
                tirx.FloatImm("float32", 1),
                (tirx.IntImm("int32", 0),),
            ),
            buffer_map={data: buffer},
        )

    def test_unregistered_statement_extern_is_conserved_in_audit_and_strict(self):
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        pointer_type = ir.PointerType(ir.PrimType("float32"), "global")
        data = tirx.Var("data", pointer_type)
        buffer = tirx.decl_buffer(
            (16,), "float32", name="data_buffer", data=data, scope="global"
        )
        external = tirx.Evaluate(
            tirx.call_extern(
                "int32",
                "stage1_unknown_extern",
                data,
                tirx.IntImm("int64", 7),
                tirx.FloatImm("float32", 1.25),
            )
        )
        following = tirx.BufferStore(
            buffer,
            tirx.FloatImm("float32", 1),
            (tirx.IntImm("int32", 0),),
        )
        prim_func = tirx.PrimFunc(
            (data,),
            tirx.SeqStmt((external, following)),
            buffer_map={data: buffer},
        )

        bundles = []
        for mode in ("audit", "strict"):
            _snapshot, census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=f"stage1-extern-{mode}",
                target_arch="sm_90a",
                extern_mode=mode,
            )
            bundles.append(bundle)
            semantic = bundle.semantic
            self.assertEqual(len(semantic.dispositions), len(census.occurrences))
            self.assertEqual(
                {item.occurrence_id for item in semantic.dispositions},
                set(semantic.census_occurrence_ids),
            )
            opaque = next(
                item
                for item in semantic.operations
                if item.kind == "opaque" and "call_extern" in (item.call_identity or "")
            )
            self.assertEqual(opaque.side_effect_status, "unknown")
            self.assertIsNotNone(opaque.primitive_payload)
            callee = opaque.primitive_payload.arguments[0]
            self.assertEqual(callee.name, "callee_symbol")
            self.assertEqual(callee.role, "callee_symbol")
            self.assertEqual(callee.literal, "stage1_unknown_extern")
            expressions = {item.id: item for item in semantic.expressions}
            typed_literals = opaque.primitive_payload.arguments[2:]
            from tilesight_for_tilelang.semantic_literals import literal_runtime_value

            self.assertEqual(
                [literal_runtime_value(item.literal) for item in typed_literals],
                [7, 1.25],
            )
            self.assertEqual(
                [expressions[item.value_expr_ids[0]].dtype for item in typed_literals],
                ["int64", "float32"],
            )
            opaque_region = next(
                item for item in semantic.regions if item.operation_id == opaque.id
            )
            self.assertEqual(opaque_region.kind, "unknown")
            self.assertTrue(
                any(
                    item.kind == "elementwise" and item.side_effect_status == "write"
                    for item in semantic.operations
                ),
                "the statement following an opaque extern must not be dropped",
            )
            self.assertIn(
                "VNEXT_EXTERNAL_CALL_UNREGISTERED",
                {item.code for item in semantic.diagnostics},
            )
            self.assertIsNone(bundle.physical_overlay)
            self.assertIsNone(bundle.resolved_schedule)

        # Mode affects wrapper policy, not the conserved semantic facts. Kernel
        # identity is intentionally different, so compare the semantic payload.
        self.assertEqual(
            bundles[0].semantic.operations,
            bundles[1].semantic.operations,
        )
        self.assertEqual(bundles[0].semantic.controls, bundles[1].semantic.controls)

    def test_expression_external_calls_preserve_typed_literals_and_stay_opaque(self):
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        pointer_type = ir.PointerType(ir.PrimType("float32"), "global")
        data = tirx.Var("data", pointer_type)
        buffer = tirx.decl_buffer(
            (2,), "float32", name="data_buffer", data=data, scope="global"
        )
        stores = []
        for index, constructor in enumerate((tirx.call_extern, tirx.call_pure_extern)):
            stores.append(
                tirx.BufferStore(
                    buffer,
                    constructor(
                        "float32",
                        f"stage1_expression_extern_{index}",
                        tirx.IntImm("int64", 7),
                        tirx.FloatImm("float32", 1.25),
                    ),
                    (tirx.IntImm("int32", index),),
                )
            )
        prim_func = tirx.PrimFunc(
            (data,),
            tirx.SeqStmt(tuple(stores)),
            buffer_map={data: buffer},
        )
        _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
            prim_func,
            kernel_id="stage1-expression-extern",
            target_arch="sm_90a",
        )
        semantic = bundle.semantic
        expressions = {item.id: item for item in semantic.expressions}
        from tilesight_for_tilelang.semantic_literals import literal_runtime_value

        opaque = tuple(
            item
            for item in semantic.operations
            if item.kind == "opaque" and "extern" in (item.call_identity or "")
        )
        self.assertEqual(len(opaque), 2)
        for operation in opaque:
            self.assertEqual(operation.side_effect_status, "unknown")
            typed_literals = operation.primitive_payload.arguments[1:]
            self.assertEqual(
                [literal_runtime_value(item.literal) for item in typed_literals],
                [7, 1.25],
            )
            self.assertEqual(
                [expressions[item.value_expr_ids[0]].dtype for item in typed_literals],
                ["int64", "float32"],
            )
        external_diagnostics = tuple(
            item
            for item in semantic.diagnostics
            if item.code == "VNEXT_EXTERNAL_CALL_UNREGISTERED"
        )
        self.assertEqual(len(external_diagnostics), 2)
        self.assertEqual(
            {item.boundary for item in external_diagnostics},
            {"adapter.semantic.external_call"},
        )

    def test_registered_pure_external_expression_is_typed_compute(self):
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        pointer_type = ir.PointerType(ir.PrimType("float32"), "global")
        data = tirx.Var("data", pointer_type)
        buffer = tirx.decl_buffer(
            (1,), "float32", name="data_buffer", data=data, scope="global"
        )
        prim_func = tirx.PrimFunc(
            (data,),
            tirx.BufferStore(
                buffer,
                tirx.call_extern(
                    "float32",
                    "tl::tileops_tanh_approx_f32",
                    tirx.FloatImm("float32", 0.5),
                ),
                (tirx.IntImm("int32", 0),),
            ),
            buffer_map={data: buffer},
        )
        _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
            prim_func,
            kernel_id="stage1-registered-pure-expression",
            target_arch="sm_90a",
        )
        semantic = bundle.semantic
        expressions = tuple(
            item
            for item in semantic.expressions
            if item.opcode == "sfu.tanh.approx.f32"
        )
        self.assertEqual(len(expressions), 1)
        self.assertEqual(expressions[0].expression_class, "compute")
        self.assertFalse(any(item.kind == "opaque" for item in semantic.operations))
        self.assertNotIn(
            "VNEXT_EXTERNAL_CALL_UNREGISTERED",
            {item.code for item in semantic.diagnostics},
        )
        call = next(
            item
            for item in semantic.calls
            if item.callee_identity == "tl::tileops_tanh_approx_f32"
        )
        self.assertEqual(call.operator_identity, "tirx.call_extern")

    def test_primitive_operation_and_call_payload_are_conserved(self):
        from tests.test_gemm_vertical import build_kernel
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.vnext_schema import validate_kernel_plan_purity

        specialization = {
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "num_stages": 3,
            "thread_num": 128,
        }
        _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
            build_kernel().get_tir(**specialization),
            kernel_id="stage1-call-payload-conservation",
            target_arch="sm_90a",
            specialization=specialization,
        )
        semantic = bundle.semantic
        operation = next(
            item
            for item in semantic.operations
            if item.call_identity == "tl.tileop.gemm"
        )
        call = next(
            item for item in semantic.calls if item.id == operation.call_occurrence_id
        )
        self.assertEqual(operation.primitive_payload.call_identity, call.operator_identity)
        self.assertEqual(
            operation.primitive_payload.result_expr_ids, call.result_expr_ids
        )

        mutated = replace(
            semantic,
            calls=tuple(
                replace(
                    item, result_expr_ids=(semantic.expressions[0].id,)
                )
                if item.id == call.id
                else item
                for item in semantic.calls
            ),
        )
        report = validate_kernel_plan_purity(mutated)
        self.assertIn(
            "VNEXT_CALL_PAYLOAD_CONSERVATION_MISMATCH",
            {item.code for item in report.diagnostics},
        )

    def test_shared_call_node_preserves_two_lexical_occurrences(self):
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        pointer_type = ir.PointerType(ir.PrimType("float32"), "global")
        data = tirx.Var("data", pointer_type)
        buffer = tirx.decl_buffer(
            (2,), "float32", name="data_buffer", data=data, scope="global"
        )
        shared_call = tirx.exp2(tirx.FloatImm("float32", 1.0))
        prim_func = tirx.PrimFunc(
            (data,),
            tirx.SeqStmt(
                (
                    tirx.BufferStore(
                        buffer, shared_call, (tirx.IntImm("int32", 0),)
                    ),
                    tirx.BufferStore(
                        buffer, shared_call, (tirx.IntImm("int32", 1),)
                    ),
                )
            ),
            buffer_map={data: buffer},
        )
        _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
            prim_func,
            kernel_id="stage1-shared-call-occurrences",
            target_arch="sm_90a",
        )
        calls = tuple(
            item
            for item in bundle.semantic.calls
            if item.operator_identity == "tirx.exp2"
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(len({item.occurrence_ids for item in calls}), 2)
        self.assertEqual(len({item.source.source_ref for item in calls}), 2)
        self.assertEqual(len({item.result_expr_ids for item in calls}), 2)

    def test_unregistered_tileop_preserves_buffer_region_arguments(self):
        from tests.test_gemm_vertical import build_kernel
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        # Complete lazy builtin registration before taking the registry snapshot.
        from tilesight_for_tilelang.model.semantics import extract as _builtin_handlers  # noqa: F401
        from tilesight_for_tilelang.semantic_handler_registry import _HANDLERS
        from tilesight_for_tilelang.model.semantics.catalog import surfaces

        specialization = {
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "num_stages": 3,
            "thread_num": 128,
        }
        without_gemm = {
            key: value for key, value in surfaces._BY_KEY.items()
            if key[0] != "tl.tileop.gemm"
        }
        with (
            patch.dict(_HANDLERS, {"tl.tileop.gemm": None}),
            patch.dict(surfaces._BY_KEY, without_gemm, clear=True),
        ):
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                build_kernel().get_tir(**specialization),
                kernel_id="stage1-buffer-region-extern",
                target_arch="sm_90a",
                specialization=specialization,
            )
        opaque = next(
            item
            for item in bundle.semantic.operations
            if item.kind == "opaque" and item.call_identity == "tl.tileop.gemm"
        )
        self.assertEqual(bundle.semantic.coverage_state, "partial")
        self.assertIn(
            "VNEXT_TILEOP_SEMANTIC_HANDLER_MISSING",
            {item.code for item in bundle.semantic.diagnostics},
        )
        arguments = opaque.primitive_payload.arguments
        referenced = tuple(
            item for item in arguments if item.role in {"buffer", "buffer_region"}
        )
        self.assertTrue(referenced)
        self.assertTrue(all(item.semantic_fact_ids for item in referenced))
        facts = {item.id for item in bundle.semantic.all_facts()}
        self.assertTrue(
            all(
                fact_id in facts
                for item in referenced
                for fact_id in item.semantic_fact_ids
            )
        )

    def test_conv_and_gemm_preserve_scheduler_annotations(self):
        import json
        from pathlib import Path

        from experiments.reproducers.check_dag_plan_anchor_manifest import (
            _primfuncs,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        root = Path(__file__).resolve().parents[1]
        manifest = json.loads(
            (root / "tests/fixtures/historical-baselines/dag-lowering-anchor-manifest-v1.json").read_text(
                encoding="utf-8"
            )
        )
        by_id = {item["case_id"]: item for item in manifest["cases"]}
        for case_id in (
            "gemm_1024_fp16",
            "conv2d_1x1_n1_c128_h64_w64_o256_fp16",
        ):
            case = by_id[case_id]
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfuncs(builder.get_tir(**case["get_tir_kwargs"]))[0]
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case_id,
                target_arch="sm_90a",
                specialization=case["get_tir_kwargs"],
            )
            swizzles = tuple(
                item
                for item in bundle.semantic.annotations
                if item.key == "threadblock_swizzle_pattern"
            )
            self.assertTrue(swizzles)
            expressions = {item.id: item for item in bundle.semantic.expressions}
            for swizzle in swizzles:
                self.assertIsNone(swizzle.literal)
                self.assertEqual(len(swizzle.value_expr_ids), 1)
                root_expression = expressions[swizzle.value_expr_ids[0]]
                self.assertEqual(root_expression.opcode, "tirx.tvm_tuple")
                literals = {
                    expressions[item].literal for item in root_expression.operand_ids
                }
                self.assertEqual(literals, {"rasterization2DRow", 10})

    def test_semantic_entry_does_not_invoke_legacy_graph_or_physical_extractors(self):
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        import sys
        from unittest.mock import patch

        forbidden_modules = {
            "tilesight_for_tilelang." + name: None
            for name in ("physical_extractor", "primitive_graph", "legacy_projector")
        }
        with patch.dict(sys.modules, forbidden_modules):
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                self._single_store_primfunc(),
                kernel_id="stage1-semantic-boundary",
                target_arch="sm_90a",
            )
        self.assertIsNone(bundle.physical_overlay)
        self.assertIsNone(bundle.resolved_schedule)

    def test_extern_mode_rejects_unknown_policy(self):
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        with self.assertRaisesRegex(ValueError, "extern_mode"):
            analyze_semantic_primfunc_vnext(
                self._single_store_primfunc(),
                kernel_id="stage1-invalid-extern-mode",
                target_arch="sm_90a",
                extern_mode="permissive",  # type: ignore[arg-type]
            )


if __name__ == "__main__":
    unittest.main()
