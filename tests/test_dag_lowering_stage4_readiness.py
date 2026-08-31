from __future__ import annotations

import json
import unittest
from pathlib import Path

try:
    import tilelang  # noqa: F401
    import tilesight  # noqa: F401
    import tvm  # noqa: F401

    HAVE_STACK = True
except ImportError:
    HAVE_STACK = False


REPO_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAVE_STACK, "TileLang and TileSight are importable")
class DagLoweringStage4ReadinessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tilesight.arch import H200_SXM

        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.lowering import build_stage4_reports

        cls.manifest = json.loads(
            (
                REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v1.json"
            ).read_text(encoding="utf-8")
        )
        arch = H200_SXM().set_to_microbench()
        cls.arch = arch
        cls.results = {}
        cls.semantic = {}
        for case in cls.manifest["cases"]:
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case["case_id"],
                target_arch=cls.manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            cls.results[case["case_id"]] = build_stage4_reports(
                bundle.semantic,
                case_id=case["case_id"],
                arch=arch,
                tilesight_revision=cls.manifest["environment"]["tilesight_revision"],
            )
            cls.semantic[case["case_id"]] = bundle.semantic

    def test_analysis_matches_all_manifest_expectations(self):
        for case in self.manifest["cases"]:
            with self.subTest(case_id=case["case_id"]):
                analysis, _suite = self.results[case["case_id"]]
                expected = case["analysis_expected"]
                self.assertEqual(analysis.semantic_status, expected["semantic"])
                self.assertEqual(analysis.work_status, expected["work"])
                self.assertEqual(analysis.topology_status, expected["topology"])
                self.assertTrue(analysis.topology_summary.phase_ids)
                self.assertTrue(analysis.interpreted_work)

    def test_five_ready_requests_match_manifest_and_have_static_closure(self):
        ready_count = 0
        for case in self.manifest["cases"][:-1]:
            _analysis, suite = self.results[case["case_id"]]
            expected = {
                item["request_id"]: item
                for item in case["tilesight_readiness_expected"]["requests"]
            }
            self.assertEqual(set(suite.reports), set(expected))
            for request_id, report in suite.reports.items():
                with self.subTest(case_id=case["case_id"], request_id=request_id):
                    item = expected[request_id]
                    self.assertEqual(report.readiness, "complete_except_cost")
                    self.assertEqual(report.requested_scope, item["scope"])
                    self.assertEqual(report.static_assembly_status, "passed")
                    self.assertEqual(
                        report.official_probe_status, item["official_probe"]
                    )
                    self.assertIsNotNone(report.static_closure_receipt)
                    self.assertIsNotNone(report.non_executable_summary)
                    self.assertIsNotNone(report.probe_receipt)
                    self.assertFalse(report.blockers)
                    self.assertEqual(
                        len(report.calibration_requirements),
                        report.non_executable_summary.phase_count,
                    )
                    ready_count += 1
        self.assertEqual(ready_count, 5)

    def test_attention_uses_three_explicit_modeling_actors(self):
        _analysis, suite = self.results["attention_persistent_b1_h32_s2048_d128_fp16"]
        report = suite.report("attention.steady_middle.periodic")
        closure = report.static_closure_receipt
        self.assertIsNotNone(closure)
        actors = {item[0]: item for item in closure.actor_coverage}
        self.assertEqual(
            set(actors),
            {"actor.producer", "actor.consumer_0", "actor.consumer_1"},
        )
        self.assertEqual({item[4] for item in actors.values()}, {"warpgroup"})
        self.assertEqual(sum(len(item[2]) for item in actors.values()), 34)

    def test_attention_all_fourteen_regions_are_probed_as_one_request(self):
        _analysis, suite = self.results["attention_persistent_b1_h32_s2048_d128_fp16"]
        report = suite.report("attention.steady_middle.periodic")
        self.assertEqual(len(report.selected_region_ids), 14)
        self.assertEqual(report.non_executable_summary.phase_count, 34)
        self.assertEqual(report.non_executable_summary.pipeline_buffer_count, 2)
        self.assertGreater(report.non_executable_summary.carry_count, 0)

    def test_periodic_assembly_uses_one_writer_ssa_buffers(self):
        from tilesight_for_tilelang.lowering.assembler import (
            _assemble_periodic,
            _prepare,
            _request_templates,
        )
        from tilesight_for_tilelang.lowering.components import (
            builtin_work_component_registry,
        )

        for case_id in (
            "gemm_1024_fp16",
            "attention_persistent_b1_h32_s2048_d128_fp16",
        ):
            with self.subTest(case_id=case_id):
                prepared = _prepare(
                    self.semantic[case_id],
                    parameter_bindings=(),
                    registry=builtin_work_component_registry(),
                )
                request = next(
                    item
                    for item in _request_templates(prepared)
                    if item.scope == "periodic_dag"
                )
                assembled = _assemble_periodic(prepared, request)
                projections = {item.phase_id: item for item in prepared.topology.phases}
                for _region_id, item in assembled:
                    loop = item.kernel_ir.launches[0].periodic_loops[0]
                    raw_dependency_ids = {
                        dependency.dependency_id
                        for dependency in prepared.topology.dependencies
                        if dependency.kind == "raw"
                    }
                    self.assertFalse(
                        raw_dependency_ids.intersection(
                            dependency.name for dependency in loop.dependencies
                        )
                    )
                    writers = {}
                    for phase in loop.phases:
                        if projections[phase.name].read_access_ids:
                            self.assertTrue(phase.reads)
                        if projections[phase.name].write_access_ids:
                            self.assertTrue(phase.writes)
                        for buffer in phase.writes:
                            writers.setdefault(buffer.qualified_name, []).append(
                                phase.name
                            )
                    self.assertTrue(loop.buffers)
                    self.assertTrue(all(buffer.alias_group for buffer in loop.buffers))
                    self.assertTrue(all(len(items) == 1 for items in writers.values()))
                    for pipeline in loop.pipeline_buffers:
                        self.assertEqual(pipeline.buffer.slots, pipeline.capacity)

    def test_softcap_mutation_preserves_non_pointwise_work(self):
        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
        )
        from tileops.kernels.attention.gqa_fwd_ws import (
            _gqa_fwd_ws_persistent_causal_kernel,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.lowering import build_stage4_reports

        builder = _gqa_fwd_ws_persistent_causal_kernel(
            1, 32, 32, 2048, 128, None, 50.0, "float16"
        )
        prim_func = _primfunc(builder.get_tir(block_m=128, block_n=128))
        _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
            prim_func,
            kernel_id="attention-persistent-softcap-50",
            target_arch=self.manifest["environment"]["target_arch"],
            specialization={"block_m": 128, "block_n": 128},
        )
        analysis, suite = build_stage4_reports(
            bundle.semantic,
            case_id="attention-persistent-softcap-50",
            arch=self.arch,
            tilesight_revision=self.manifest["environment"]["tilesight_revision"],
        )
        self.assertEqual(
            (analysis.semantic_status, analysis.work_status, analysis.topology_status),
            ("complete", "complete", "complete"),
        )
        report = suite.report("attention.steady_middle.periodic")
        self.assertEqual(report.readiness, "complete_except_cost")
        self.assertEqual(len(report.selected_region_ids), 14)

        def non_pointwise(report):
            return sorted(
                (
                    item.work.kind,
                    item.work.flops,
                    item.work.bytes,
                    tuple(
                        value
                        for value in item.work.attrs
                        if value[0] != "tl.work.source_operation_ids"
                    ),
                )
                for item in report.interpreted_work
                if item.work is not None and item.work.kind != "pointwise"
            )

        baseline = self.results["attention_persistent_b1_h32_s2048_d128_fp16"][0]
        self.assertEqual(non_pointwise(analysis), non_pointwise(baseline))
        softcap_pointwise = tuple(
            item.work
            for item in analysis.interpreted_work
            if item.work is not None
            and item.work.kind == "pointwise"
            and "sfu.tanh.approx.f32" in str(item.work.attrs)
        )
        self.assertTrue(softcap_pointwise)

    def test_full_native_launch_policy_is_explicit_and_kernel_only(self):
        for case_id, request_id in (
            ("gemm_1024_fp16", "gemm.full_native"),
            ("reduce_sum_4096x1024_fp16", "reduce.full_native"),
            (
                "conv2d_1x1_n1_c128_h64_w64_o256_fp16",
                "conv1x1.full_native",
            ),
        ):
            with self.subTest(case_id=case_id):
                report = self.results[case_id][1].report(request_id)
                request = report.request_template
                self.assertIsNotNone(request)
                self.assertIsNotNone(request.launch_binding)
                self.assertIsNotNone(request.native_execution)
                self.assertEqual(request.native_execution.kernel_launch_s, 0.0)
                self.assertEqual(request.native_execution.host_dispatch_s, 0.0)
                self.assertEqual(
                    request.native_execution.launch_topology.kind, "single"
                )
                self.assertFalse(request.native_execution.missing_required_fields())
                self.assertFalse(request.launch_binding.missing_required_fields())

    def test_explicit_parameter_bindings_reach_every_request_template(self):
        from tilesight_for_tilelang.lowering import build_stage4_reports

        bindings = (("audit_symbol", 7),)
        _analysis, suite = build_stage4_reports(
            self.semantic["gemm_1024_fp16"],
            case_id="gemm-bindings-audit",
            arch=self.arch,
            parameter_bindings=bindings,
            tilesight_revision=self.manifest["environment"]["tilesight_revision"],
        )
        self.assertTrue(suite.reports)
        self.assertTrue(
            all(
                item.request_template.parameter_bindings == bindings
                for item in suite.reports.values()
                if item.request_template is not None
            )
        )

    def test_fft_stops_before_assembly_probe_and_cost(self):
        analysis, suite = self.results["fft_c2c_batch1024_n1024_complex64"]
        report = suite.report("fft.unresolved")
        self.assertEqual(
            (analysis.work_status, analysis.topology_status), ("opaque", "partial")
        )
        self.assertEqual(report.readiness, "not_ready")
        self.assertEqual(report.static_assembly_status, "not_run")
        self.assertEqual(report.official_probe_status, "not_run")
        self.assertIsNone(report.request_template)
        self.assertFalse(report.calibration_requirements)
        self.assertTrue(
            any(item.code.startswith("DAG_FFT_") for item in report.blockers)
        )

    def test_reports_round_trip_without_official_objects_or_probe_timings(self):
        from tilesight_for_tilelang.lowering import (
            decode_lowering_contract,
            encode_lowering_contract,
        )

        for case_id, (_analysis, suite) in self.results.items():
            with self.subTest(case_id=case_id):
                encoded = encode_lowering_contract(suite)
                self.assertNotIn("sentinel", encoded)
                self.assertNotIn("KernelIR", encoded)
                self.assertNotIn("RegionIR", encoded)
                self.assertEqual(decode_lowering_contract(encoded), suite)


if __name__ == "__main__":
    unittest.main()
