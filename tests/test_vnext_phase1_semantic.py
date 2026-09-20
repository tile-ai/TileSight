from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

try:
    import tilelang  # noqa: F401

    HAVE_TILELANG = True
except ImportError:
    HAVE_TILELANG = False


class StateCarryInferenceContractTest(unittest.TestCase):
    def test_outside_init_sibling_loops_and_buffer_identity(self):
        from tilesight_for_tilelang.semantic_extractor import (
            _select_state_carry_endpoints,
        )

        endpoints = _select_state_carry_endpoints(
            state_buffer_ids=("buffer:state-a", "buffer:state-b"),
            loops=(("loop:a", "region:loop-a"), ("loop:b", "region:loop-b")),
            accesses=(
                # Initialization is outside both loops and is not a carry endpoint.
                ("access:init", "buffer:state-a", "write", "region:init"),
                ("access:a-read", "buffer:state-a", "read", "region:a-body"),
                ("access:a-write", "buffer:state-a", "write", "region:a-body"),
                ("access:b-read", "buffer:state-a", "read", "region:b-body"),
                ("access:b-write", "buffer:state-a", "write", "region:b-body"),
                # A distinct buffer identity remains a distinct carry even if a
                # caller gives both buffers the same display name.
                ("access:c-read", "buffer:state-b", "read", "region:a-body"),
                ("access:c-write", "buffer:state-b", "write", "region:a-body"),
            ),
            region_parents={
                "region:root": None,
                "region:init": "region:root",
                "region:loop-a": "region:root",
                "region:loop-b": "region:root",
                "region:a-body": "region:loop-a",
                "region:b-body": "region:loop-b",
            },
        )
        self.assertEqual(
            endpoints,
            (
                (
                    "loop:a",
                    "buffer:state-a",
                    ("access:a-write",),
                    ("access:a-read",),
                ),
                (
                    "loop:b",
                    "buffer:state-a",
                    ("access:b-write",),
                    ("access:b-read",),
                ),
                (
                    "loop:a",
                    "buffer:state-b",
                    ("access:c-write",),
                    ("access:c-read",),
                ),
            ),
        )

    def test_cross_buffer_read_and_write_do_not_form_a_carry(self):
        from tilesight_for_tilelang.semantic_extractor import (
            _select_state_carry_endpoints,
        )

        self.assertEqual(
            _select_state_carry_endpoints(
                state_buffer_ids=("buffer:same-name-0", "buffer:same-name-1"),
                loops=(("loop:body", "region:loop"),),
                accesses=(
                    ("access:write", "buffer:same-name-0", "write", "region:body"),
                    ("access:read", "buffer:same-name-1", "read", "region:body"),
                ),
                region_parents={
                    "region:root": None,
                    "region:loop": "region:root",
                    "region:body": "region:loop",
                },
            ),
            (),
        )

    def test_same_iteration_initialization_is_not_a_carry(self):
        from tilesight_for_tilelang.semantic_extractor import (
            _select_state_carry_endpoints,
        )

        self.assertEqual(
            _select_state_carry_endpoints(
                state_buffer_ids=("buffer:temporary",),
                loops=(("loop:body", "region:loop"),),
                accesses=(
                    ("access:init", "buffer:temporary", "write", "region:body"),
                    ("access:read", "buffer:temporary", "read", "region:body"),
                ),
                region_parents={
                    "region:root": None,
                    "region:loop": "region:root",
                    "region:body": "region:loop",
                },
            ),
            (),
        )


@unittest.skipUnless(HAVE_TILELANG, "TileLang is not importable")
class VNextPhase1SemanticTest(unittest.TestCase):
    @staticmethod
    def _prepend_to_first_sequence(prim_func, statement):
        from tvm import tirx

        replaced = False

        def postorder(node):
            nonlocal replaced
            if not replaced and isinstance(node, tirx.SeqStmt):
                replaced = True
                return tirx.SeqStmt([statement, *node.seq])
            return node

        body = tirx.stmt_functor.ir_transform(
            prim_func.body,
            None,
            postorder,
            ["tirx.SeqStmt"],
        )
        if not replaced:
            raise AssertionError("GEMM fixture has no SeqStmt")
        return prim_func.with_body(body)

    def test_real_gemm_fact_ir_round_trip_and_conservation(self):
        from tests.test_gemm_vertical import build_kernel
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.vnext_codec import (
            decode_analysis_plan_bundle,
            encode_analysis_plan_bundle,
        )
        from tilesight_for_tilelang.vnext_schema import require_valid_vnext_bundle

        specialization = {
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "num_stages": 3,
            "thread_num": 128,
        }
        _snapshot, census, bundle = analyze_semantic_primfunc_vnext(
            build_kernel().get_tir(**specialization),
            kernel_id="phase1-real-gemm",
            target_arch="sm_90a",
            specialization=specialization,
        )
        require_valid_vnext_bundle(bundle)
        clone = decode_analysis_plan_bundle(encode_analysis_plan_bundle(bundle))
        self.assertEqual(clone.facts_digest, bundle.facts_digest)
        self.assertEqual(bundle.semantic.coverage_state, "complete")
        self.assertIsNone(bundle.physical_overlay)
        self.assertIsNone(bundle.resolved_schedule)
        self.assertEqual(
            len(bundle.semantic.census_occurrence_ids), len(census.occurrences)
        )
        self.assertEqual(
            {item.occurrence_id for item in bundle.semantic.dispositions},
            set(bundle.semantic.census_occurrence_ids),
        )

        contraction = next(
            item for item in bundle.semantic.operations if item.kind == "contraction"
        )
        accesses = {
            item.id: item
            for item in bundle.semantic.accesses
            if item.id in contraction.access_ids
        }
        self.assertEqual(
            sorted(item.access_kind for item in accesses.values()),
            ["read", "read", "read_write"],
        )
        self.assertTrue(
            any(item.kind == "contraction_domain" for item in bundle.derived_evidence)
        )
        mma_policy = tuple(
            item.payload
            for item in bundle.derived_evidence
            if item.kind == "mma_lowering_policy"
        )
        self.assertEqual(len(mma_policy), 1)
        self.assertEqual(mma_policy[0].operation_id, contraction.id)
        self.assertEqual(mma_policy[0].target_arch, "sm_90")
        self.assertEqual(mma_policy[0].thread_count, 128)
        self.assertEqual(mma_policy[0].status, "exact")


    def test_same_display_buffer_objects_remain_distinct_facts(self):
        from tvm import ir, tirx

        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        pointer_type = ir.PointerType(ir.PrimType("float32"), "global")
        data_a = tirx.Var("storage", pointer_type)
        data_b = tirx.Var("storage", pointer_type)
        buffer_a = tirx.decl_buffer(
            (1,), "float32", name="same", data=data_a, scope="global"
        )
        buffer_b = tirx.decl_buffer(
            (1,), "float32", name="same", data=data_b, scope="global"
        )
        prim_func = tirx.PrimFunc(
            (data_a, data_b),
            tirx.SeqStmt(
                (
                    tirx.BufferStore(buffer_a, tirx.FloatImm("float32", 1), [0]),
                    tirx.BufferStore(buffer_b, tirx.FloatImm("float32", 2), [0]),
                )
            ),
            buffer_map={data_a: buffer_a, data_b: buffer_b},
        )
        _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
            prim_func,
            kernel_id="phase1-same-display-buffers",
            target_arch="sm_90a",
        )
        same = tuple(item for item in bundle.semantic.buffers if item.name == "same")
        self.assertEqual(len(same), 2)
        self.assertEqual(len({item.id for item in same}), 2)
        self.assertEqual(len({item.stable_id for item in same}), 2)
        stores = tuple(
            item for item in bundle.semantic.accesses if item.access_kind == "write"
        )
        self.assertEqual(
            {item.buffer_id for item in stores}, {item.id for item in same}
        )


    def test_semantic_handler_custom_missing_and_exception_paths(self):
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
        prim_func = build_kernel().get_tir(**specialization)
        original = _HANDLERS["tl.tileop.gemm"]
        calls: list[str] = []

        def custom(extractor, built, occurrence_id, call_identity):
            calls.append(call_identity)
            return original(extractor, built, occurrence_id, call_identity)

        with patch.dict(_HANDLERS, {"tl.tileop.gemm": custom}):
            _snapshot, _census, custom_bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id="phase1-custom-handler",
                target_arch="sm_90a",
                specialization=specialization,
            )
        self.assertEqual(calls, ["tl.tileop.gemm"])
        self.assertEqual(custom_bundle.semantic.coverage_state, "complete")

        with patch.dict(_HANDLERS, {"tl.tileop.gemm": None}):
            _snapshot, _census, generic_bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id="phase1-generic-surface",
                target_arch="sm_90a",
                specialization=specialization,
            )
        self.assertEqual(generic_bundle.semantic.coverage_state, "complete")
        generic = next(
            item for item in generic_bundle.semantic.operations
            if item.call_identity == "tl.tileop.gemm"
        )
        self.assertNotEqual(generic.kind, "opaque")
        self.assertNotIn(
            "VNEXT_TILEOP_SEMANTIC_HANDLER_MISSING",
            {item.code for item in generic_bundle.semantic.diagnostics},
        )

        without_gemm = {
            key: value for key, value in surfaces._BY_KEY.items()
            if key[0] != "tl.tileop.gemm"
        }
        with (
            patch.dict(_HANDLERS, {"tl.tileop.gemm": None}),
            patch.dict(surfaces._BY_KEY, without_gemm, clear=True),
        ):
            _snapshot, _census, missing_bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id="phase1-missing-handler",
                target_arch="sm_90a",
                specialization=specialization,
            )
        self.assertEqual(missing_bundle.semantic.coverage_state, "partial")
        self.assertTrue(
            any(item.kind == "opaque" for item in missing_bundle.semantic.operations)
        )
        self.assertIn(
            "VNEXT_TILEOP_SEMANTIC_HANDLER_MISSING",
            {item.code for item in missing_bundle.semantic.diagnostics},
        )

        def broken(*_args):
            raise RuntimeError("expected semantic extension failure")

        with patch.dict(_HANDLERS, {"tl.tileop.gemm": broken}):
            _snapshot, _census, failed_bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id="phase1-broken-handler",
                target_arch="sm_90a",
                specialization=specialization,
            )
        self.assertEqual(failed_bundle.semantic.coverage_state, "partial")
        self.assertIn(
            "VNEXT_TILEOP_SEMANTIC_HANDLER_FAILED",
            {item.code for item in failed_bundle.semantic.diagnostics},
        )

    def test_unknown_statement_fails_closed(self):
        from tvm import tirx

        from tests.test_gemm_vertical import build_kernel
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        specialization = {
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "num_stages": 3,
            "thread_num": 128,
        }
        prim_func = build_kernel().get_tir(**specialization)
        assertion = tirx.AssertStmt(
            tirx.IntImm("bool", 1),
            tirx.StringImm("phase1-unknown-statement"),
            [],
        )
        mutated = self._prepend_to_first_sequence(prim_func, assertion)
        _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
            mutated,
            kernel_id="phase1-unknown-statement",
            target_arch="sm_90a",
            specialization=specialization,
        )
        self.assertEqual(bundle.semantic.coverage_state, "partial")
        opaque = tuple(
            item for item in bundle.semantic.operations if item.kind == "opaque"
        )
        self.assertTrue(
            any(item.call_identity == "tirx.statement.AssertStmt" for item in opaque)
        )
        self.assertIn(
            "VNEXT_UNKNOWN_EXECUTABLE_STATEMENT",
            {item.code for item in bundle.semantic.diagnostics},
        )

    def test_stable_ids_ignore_unrelated_preceding_sibling(self):
        from tvm import tirx

        from tests.test_gemm_vertical import build_kernel
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext

        specialization = {
            "block_M": 128,
            "block_N": 128,
            "block_K": 32,
            "num_stages": 3,
            "thread_num": 128,
        }
        prim_func = build_kernel().get_tir(**specialization)
        _snapshot, _census, original = analyze_semantic_primfunc_vnext(
            prim_func,
            kernel_id="phase1-stable-sibling",
            target_arch="sm_90a",
            specialization=specialization,
        )
        mutated_prim_func = self._prepend_to_first_sequence(
            prim_func,
            tirx.Evaluate(tirx.IntImm("int32", 0)),
        )
        _snapshot, _census, mutated = analyze_semantic_primfunc_vnext(
            mutated_prim_func,
            kernel_id="phase1-stable-sibling",
            target_arch="sm_90a",
            specialization=specialization,
        )
        original_ids = {
            item.stable_id
            for item in original.semantic.operations
            if item.kind in {"fill", "copy", "contraction"}
        }
        mutated_ids = {
            item.stable_id
            for item in mutated.semantic.operations
            if item.kind in {"fill", "copy", "contraction"}
        }
        self.assertEqual(mutated_ids, original_ids)

        fill_statement = None

        def capture_fill(node):
            nonlocal fill_statement
            if (
                fill_statement is None
                and isinstance(node, tirx.Evaluate)
                and isinstance(node.value, tirx.Call)
                and str(getattr(node.value.op, "name", "")) == "tl.tileop.fill"
            ):
                fill_statement = node
            return True

        tirx.stmt_functor.pre_order_visit(prim_func.body, capture_fill)
        self.assertIsNotNone(fill_statement)
        fact_sibling = self._prepend_to_first_sequence(
            prim_func, tirx.Evaluate(fill_statement.value)
        )
        _snapshot, _census, with_fact_sibling = analyze_semantic_primfunc_vnext(
            fact_sibling,
            kernel_id="phase1-stable-sibling",
            target_arch="sm_90a",
            specialization=specialization,
        )
        original_nonfill_ids = {
            item.stable_id
            for item in original.semantic.operations
            if item.kind in {"copy", "contraction"}
        }
        sibling_nonfill_ids = {
            item.stable_id
            for item in with_fact_sibling.semantic.operations
            if item.kind in {"copy", "contraction"}
        }
        self.assertEqual(sibling_nonfill_ids, original_nonfill_ids)

    def test_unproven_nested_rng_call_fails_closed(self):
        import tilelang.language as T
        from tvm import tirx
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        # Registration during patch.dict would otherwise disappear on restoration.
        from tilesight_for_tilelang.model.semantics import extract as _builtin_handlers  # noqa: F401
        from tilesight_for_tilelang.model.semantics.catalog import surfaces
        from tilesight_for_tilelang.semantic_handler_registry import _HANDLERS

        output = tirx.decl_buffer((1,), "float32", name="rng_output")
        prim_func = tirx.PrimFunc(
            (output.data,),
            tirx.SeqStmt((
                tirx.Evaluate(T.rng_init(123, seq=0)),
                tirx.BufferStore(
                    output, T.rng_rand_float() + tirx.FloatImm("float32", 1.0),
                    (tirx.IntImm("int32", 0),),
                ),
            )),
            buffer_map={output.data: output},
        )
        rng_operators = {"tl.rng_init", "tl.rng_rand_float"}
        self.assertTrue(rng_operators <= {key[0] for key in surfaces._BY_KEY})
        without_rng_proof = {
            key: value for key, value in surfaces._BY_KEY.items()
            if key[0] not in rng_operators
        }
        with (
            patch.dict(surfaces._BY_KEY, without_rng_proof, clear=True),
            patch.dict(_HANDLERS, {operator: None for operator in rng_operators}),
        ):
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id="phase1-unproven-nested-rng",
                target_arch="sm_90a",
            )
        self.assertEqual(bundle.semantic.coverage_state, "partial")
        opaque_calls = {
            item.call_identity
            for item in bundle.semantic.operations
            if item.kind == "opaque"
        }
        self.assertTrue(
            {"tl.rng_init", "tl.rng_rand_float"} & opaque_calls,
            opaque_calls,
        )
        self.assertIn("tl.rng_rand_float", opaque_calls)
        self.assertIn(
            "VNEXT_UNKNOWN_EXPRESSION_CALL_EFFECT",
            {item.code for item in bundle.semantic.diagnostics},
        )


if __name__ == "__main__":
    unittest.main()
