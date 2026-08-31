from __future__ import annotations

import json
import unittest
from math import prod
from pathlib import Path

try:
    import tilelang  # noqa: F401
    import tvm  # noqa: F401

    HAVE_TVM = True
except ImportError:
    HAVE_TVM = False


REPO_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAVE_TVM, "TileLang TVM is not importable")
class DagLoweringStage4WorkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.lowering.topology import (
            SemanticStructuralDeriver,
            _Facts,
        )
        from tilesight_for_tilelang.lowering.work import (
            TileLangSemanticInterpreter,
            build_work_domain_ownership,
            build_work_multiplicity,
            project_phase_work,
            validate_work_multiplicity,
        )

        manifest = json.loads(
            (
                REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v1.json"
            ).read_text(encoding="utf-8")
        )
        cls.manifest = manifest
        cls.bundles = {}
        cls.topologies = {}
        cls.interpreted = {}
        cls.phase_work = {}
        cls.ledgers = {}
        interpreter = TileLangSemanticInterpreter()
        for case in manifest["cases"]:
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case["case_id"],
                target_arch=manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            facts = _Facts(bundle.semantic)
            topology = SemanticStructuralDeriver().derive(semantic=bundle.semantic)
            interpreted = interpreter.interpret_all(
                facts=facts,
                domain_ownership=build_work_domain_ownership(
                    semantic=bundle.semantic, topology=topology
                ),
            )
            phase_work, diagnostics = project_phase_work(
                topology=topology, interpreted=interpreted
            )
            cls.bundles[case["case_id"]] = bundle
            cls.topologies[case["case_id"]] = topology
            cls.interpreted[case["case_id"]] = interpreted
            cls.phase_work[case["case_id"]] = (phase_work, diagnostics)
            cls.ledgers[case["case_id"]] = build_work_multiplicity(
                semantic=bundle.semantic,
                topology=topology,
                interpreted=interpreted,
                base=topology.multiplicity,
            )
            cls.multiplicity_errors = getattr(cls, "multiplicity_errors", {})
            cls.multiplicity_errors[case["case_id"]] = validate_work_multiplicity(
                semantic=bundle.semantic,
                topology=topology,
                interpreted=interpreted,
                ledger=cls.ledgers[case["case_id"]],
            )

    def _operation_work(self, case_id):
        return {item.operation_id: item.work for item in self.interpreted[case_id]}

    def test_four_supported_anchors_have_exact_operation_and_phase_work(self):
        for case_id in (
            "gemm_1024_fp16",
            "attention_persistent_b1_h32_s2048_d128_fp16",
            "reduce_sum_4096x1024_fp16",
            "conv2d_1x1_n1_c128_h64_w64_o256_fp16",
        ):
            with self.subTest(case_id=case_id):
                self.assertTrue(
                    all(item.status == "complete" for item in self.interpreted[case_id])
                )
                phase_work, diagnostics = self.phase_work[case_id]
                self.assertFalse(diagnostics)
                self.assertEqual(
                    set(phase_work), set(self.topologies[case_id].phase_ids)
                )

    def test_gemm_and_conv_contraction_flops_match_manual_formula(self):
        for case_id, expected in (
            ("gemm_1024_fp16", 2 * 128 * 128 * 32),
            ("conv2d_1x1_n1_c128_h64_w64_o256_fp16", 2 * 64 * 128 * 128),
        ):
            works = self._operation_work(case_id)
            contractions = [
                item for item in works.values() if item.kind == "contraction"
            ]
            self.assertEqual(len(contractions), 1)
            self.assertEqual(contractions[0].flops, expected)
            self.assertEqual(contractions[0].bytes, 0)

    def test_attention_tma_gemm_and_reduction_work_match_manual_formula(self):
        works = tuple(
            item.work
            for item in self.interpreted["attention_persistent_b1_h32_s2048_d128_fp16"]
            if item.work is not None
        )
        tma = [
            item for item in works if dict(item.attrs).get("tl.work.engine") == "tma"
        ]
        contractions = [item for item in works if item.kind == "contraction"]
        reductions = [item for item in works if item.kind == "reduction"]
        self.assertTrue(tma)
        self.assertEqual({item.bytes for item in tma}, {64 * 128 * 2, 128 * 128 * 2})
        self.assertEqual({item.flops for item in contractions}, {2 * 64 * 128 * 128})
        self.assertEqual({item.flops for item in reductions}, {64 * 127})

    def test_reduce_combine_count_is_not_full_domain_size(self):
        works = self._operation_work("reduce_sum_4096x1024_fp16")
        reduction = next(item for item in works.values() if item.kind == "reduction")
        self.assertEqual(reduction.flops, 8 * (1024 - 1))
        attrs = dict(reduction.attrs)
        self.assertEqual(attrs["tl.work.reduced_elements"], 8 * 1024)
        self.assertEqual(attrs["tl.work.output_elements"], 8)

    def test_reduce_pointwise_casts_include_finite_loop_work_and_bytes(self):
        works = tuple(
            item.work
            for item in self.interpreted["reduce_sum_4096x1024_fp16"]
            if item.work is not None and item.work.kind == "pointwise"
        )
        by_elements = {dict(item.attrs)["tl.work.logical_elements"]: item for item in works}
        self.assertEqual(set(by_elements), {8, 8 * 1024})
        self.assertEqual(by_elements[8 * 1024].flops, 8 * 1024)
        self.assertEqual(by_elements[8 * 1024].bytes, 8 * 1024 * (2 + 4))
        self.assertEqual(by_elements[8].flops, 8)
        self.assertEqual(by_elements[8].bytes, 8 * (4 + 2))

    def test_pointwise_histogram_is_typed_and_domain_scaled(self):
        works = tuple(
            item.work
            for item in self.interpreted["attention_persistent_b1_h32_s2048_d128_fp16"]
            if item.work is not None and item.work.kind == "pointwise"
        )
        self.assertTrue(any(dict(item.attrs)["tl.work.has_sfu"] for item in works))
        for work in works:
            attrs = dict(work.attrs)
            histogram = dict(attrs["tl.work.operation_histogram"])
            self.assertEqual(
                work.flops, sum(histogram.values()) - histogram.get("assignment", 0)
            )
            self.assertTrue(
                all(len(item) == 4 for item in attrs["tl.work.expression_signature"])
            )

    def test_attention_pointwise_bytes_use_unique_address_projection(self):
        dtype_bytes = {
            "bool": 1,
            "float16": 2,
            "bfloat16": 2,
            "float32": 4,
            "int32": 4,
        }
        proved_broadcast = False
        for item in self.interpreted[
            "attention_persistent_b1_h32_s2048_d128_fp16"
        ]:
            work = item.work
            if work is None or work.kind != "pointwise":
                continue
            attrs = dict(work.attrs)
            footprints = attrs["tl.work.access_footprints"]
            reads = sum(
                record[3]
                for record in footprints
                if record[0] in {"read", "read_write", "atomic"}
            )
            writes = sum(
                record[3]
                for record in footprints
                if record[0] in {"write", "read_write", "atomic"}
            )
            self.assertEqual(attrs["tl.work.read_bytes"], reads)
            self.assertEqual(attrs["tl.work.write_bytes"], writes)
            self.assertEqual(work.bytes, reads + writes)
            elements = attrs["tl.work.logical_elements"]
            proved_broadcast |= any(
                dtype in dtype_bytes and footprint < elements * dtype_bytes[dtype]
                for _kind, _scope, dtype, footprint in footprints
            )
        self.assertTrue(proved_broadcast)

    def test_multiplicity_has_one_owner_per_operation_domain_factor(self):
        for case_id, bundle in self.bundles.items():
            with self.subTest(case_id=case_id):
                entries = self.ledgers[case_id].entries
                owned = {
                    dict(item.slice_spec).get("operation_id")
                    for item in entries
                    if item.applied_multiplier_owner == "work"
                }
                expected = {
                    item.operation_id
                    for item in self.interpreted[case_id]
                    if item.work is not None
                    and item.work.flops + item.work.bytes > 0
                    and next(
                        operation
                        for operation in bundle.semantic.operations
                        if operation.id == item.operation_id
                    ).domain_id
                    is not None
                }
                self.assertEqual(owned, expected)

    def test_multiplicity_closes_periodic_and_persistent_boundaries(self):
        supported = {
            key: value
            for key, value in self.multiplicity_errors.items()
            if key != "fft_c2c_batch1024_n1024_complex64"
        }
        self.assertFalse(any(supported.values()), supported)
        gemm = self.ledgers["gemm_1024_fp16"].entries
        periodic = tuple(
            item for item in gemm if item.applied_multiplier_owner == "periodic_iteration"
        )
        self.assertTrue(any(item.extent == 32 for item in periodic))
        self.assertFalse(
            any(item.applied_multiplier_owner == "actor_instances" for item in gemm)
        )
        contraction = next(
            item
            for item in self.interpreted["gemm_1024_fp16"]
            if item.work is not None and item.work.kind == "contraction"
        )
        factors = tuple(
            item.extent
            for item in gemm
            if dict(item.slice_spec).get("operation_id")
            == contraction.operation_id
            and not dict(item.slice_spec).get("identity")
        )
        self.assertEqual(contraction.work.flops, 2 * prod(factors))

        attention = self.ledgers[
            "attention_persistent_b1_h32_s2048_d128_fp16"
        ].entries
        class_grid = tuple(
            item
            for item in attention
            if dict(item.slice_spec).get("factor") == "outer_assignment"
        )
        finalize = tuple(
            item
            for item in attention
            if dict(item.slice_spec).get("segment") == "finalize"
        )
        middle = tuple(
            item
            for item in attention
            if dict(item.slice_spec).get("segment") == "middle"
        )
        self.assertEqual(len(class_grid), 16)
        self.assertEqual({item.extent for item in class_grid}, {32})
        self.assertEqual(len(finalize), 16)
        self.assertEqual({item.extent for item in finalize}, {1})
        self.assertEqual(len(middle), 14)
        self.assertEqual(
            sorted(item.extent for item in middle), list(range(1, 15))
        )


if __name__ == "__main__":
    unittest.main()
