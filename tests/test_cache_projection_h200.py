from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    import tilelang  # noqa: F401
    import tilesight  # noqa: F401
    import tvm  # noqa: F401

    HAVE_STACK = True
except (ImportError, OSError):
    HAVE_STACK = False


REPO_ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAVE_STACK, "TileLang and TileSight are importable")
class CacheProjectionH200Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
            _primfunc,
            _resolve_symbol,
        )
        from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
        from tilesight_for_tilelang.schedule_resolver import resolve_schedule

        manifest = json.loads(
            (
                REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v1.json"
            ).read_text(encoding="utf-8")
        )
        wanted = {
            "gemm_1024_fp16",
            "reduce_sum_4096x1024_fp16",
            "attention_persistent_b1_h32_s2048_d128_fp16",
        }
        cls.bundles = {}
        cls.primfuncs = {}
        cls.cases = {}
        for case in manifest["cases"]:
            if case["case_id"] not in wanted:
                continue
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            cls.primfuncs[case["case_id"]] = prim_func
            cls.cases[case["case_id"]] = case
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case["case_id"],
                target_arch=manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            cls.bundles[case["case_id"]] = resolve_schedule(bundle)

    def test_formal_profile_entry_runs_real_gemm_tilesight_path_with_cache_cost(self):
        from tilesight_for_tilelang import profile_primfunc

        case_id = "gemm_1024_fp16"
        case = self.cases[case_id]
        report = profile_primfunc(
            self.primfuncs[case_id],
            gpu="h200",
            kernel_id=case_id,
            device=0,
            calibration="auto",
            specialization=case["get_tir_kwargs"],
            cache_dir=None,
        )
        model = next(item for item in report.stages if item.stage == "model")
        self.assertEqual(model.status, "complete", model.diagnostics)
        self.assertGreater(model.coverage["memory_cost_phases"], 0)
        self.assertGreater(model.coverage["memory_hierarchy_evidence_records"], 0)
        self.assertGreater(model.coverage["shared_memory_evidence_records"], 0)
        by_request = {item.request_id: item for item in report.numeric_results}
        self.assertEqual(set(by_request), {"native.full_kernel", "periodic.primary"})
        self.assertTrue(
            all(item.overall_status == "complete" for item in by_request.values())
        )
        self.assertTrue(
            all(
                item.memory_analysis is not None
                and item.memory_analysis.status
                in {"cache_complete", "cache_approximate"}
                and item.memory_analysis.used_for_latency
                and item.memory_analysis.hierarchy
                for item in by_request.values()
            )
        )
        self.assertTrue(
            any(
                item.memory_analysis.shared_memory_phases
                for item in by_request.values()
                if item.memory_analysis is not None
            )
        )
        self.assertIsNotNone(by_request["native.full_kernel"].native)
        self.assertTrue(by_request["periodic.primary"].periodic)
        report_stage = next(
            item for item in report.stages if item.stage == "model_report"
        )
        self.assertIsNotNone(
            report.model_performance,
            tuple(dict(item.details) for item in report_stage.diagnostics),
        )
        diagnosis_ids = {
            item.diagnosis_id for item in report.model_performance.diagnoses
        }
        self.assertIn("diagnosis:native.full_kernel:load_balance_sm", diagnosis_ids)
        self.assertNotIn(
            "diagnosis:periodic.primary:load_balance_sm", diagnosis_ids
        )
        self.assertIn("diagnosis:periodic.primary:pipeline", diagnosis_ids)
        self.assertNotIn("diagnosis:native.full_kernel:pipeline", diagnosis_ids)
        detailed = {
            item.request_id: item
            for item in report.model_performance.request_reports
        }
        self.assertEqual(set(detailed), set(by_request))
        self.assertIsNotNone(detailed["native.full_kernel"].whole_kernel)
        self.assertTrue(detailed["periodic.primary"].periodic_regions)
        for request in detailed.values():
            self.assertIsNotNone(request.official_graph)
            self.assertTrue(request.tile_operations)
            self.assertEqual(
                {item.phase_id for item in request.phases},
                set(request.official_graph.selected_phase_ids),
            )
            self.assertEqual(
                {item.operation_id for item in request.tile_operations},
                {
                    operation_id
                    for _phase_id, operation_ids in request.official_graph.phase_operation_bindings
                    for operation_id in operation_ids
                },
            )
            self.assertTrue(all(item.timings for item in request.phases))
        self.assertEqual(
            report.model_performance.semantic_facts_digest,
            report.semantic_plan["facts_digest"],
        )
        from tilesight_for_tilelang.report_validation import require_valid_report

        payload = require_valid_report(report)
        self.assertEqual(
            payload["model_performance"]["report_digest"],
            report.model_performance.report_digest,
        )
        from tilesight_for_tilelang import render_report_html, render_report_tables

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            render_report_tables(report, root / "tables")
            render_report_html(report, root / "report.html")
            self.assertTrue((root / "tables" / "phases.csv").is_file())
            self.assertTrue((root / "tables" / "overview.csv").is_file())
            self.assertTrue((root / "tables" / "table_catalog.csv").is_file())
            self.assertTrue((root / "tables" / "tile_operations.csv").is_file())
            self.assertTrue((root / "tables" / "hotspots.csv").is_file())
            self.assertTrue((root / "tables" / "hardware_hierarchy.csv").is_file())
            self.assertTrue((root / "tables" / "diagnosis_metrics.csv").is_file())
            self.assertTrue((root / "tables" / "evidence.csv").is_file())
            html = (root / "report.html").read_text(encoding="utf-8")
            self.assertIn("报告概览", html)
            self.assertIn("发现的性能问题", html)
            self.assertIn("审计附录", html)

    def test_formal_profile_entry_preserves_real_attention_periodic_route(self):
        from tilesight_for_tilelang import profile_primfunc

        case_id = "attention_persistent_b1_h32_s2048_d128_fp16"
        case = self.cases[case_id]
        report = profile_primfunc(
            self.primfuncs[case_id],
            gpu="h200",
            kernel_id=case_id,
            device=0,
            calibration="auto",
            specialization=case["get_tir_kwargs"],
            cache_dir=None,
        )
        model = next(item for item in report.stages if item.stage == "model")
        self.assertEqual(model.status, "complete", model.diagnostics)
        by_request = {item.request_id: item for item in report.numeric_results}
        self.assertIn("periodic.primary", by_request)
        periodic = by_request["periodic.primary"]
        self.assertEqual(periodic.overall_status, "complete")
        self.assertEqual(periodic.executable_scope, "periodic")
        self.assertEqual(len(periodic.periodic), 14)
        self.assertIsNotNone(periodic.memory_analysis)
        self.assertEqual(periodic.memory_analysis.status, "cache_fallback")
        self.assertFalse(periodic.memory_analysis.used_for_latency)
        self.assertTrue(periodic.memory_analysis.reason_code)
        self.assertIsNotNone(report.model_performance)
        detailed = {
            item.request_id: item
            for item in report.model_performance.request_reports
        }["periodic.primary"]
        self.assertIsNotNone(detailed.official_graph)
        self.assertTrue(detailed.tile_operations)
        self.assertEqual(
            {item.operation_id for item in detailed.tile_operations},
            {
                operation_id
                for _phase_id, operation_ids in detailed.official_graph.phase_operation_bindings
                for operation_id in operation_ids
            },
        )
        self.assertEqual(len(detailed.periodic_regions), 14)
        self.assertTrue(
            all(item.orderings_explored is not None for item in detailed.periodic_regions)
        )
        self.assertTrue(all(item.timings for item in detailed.phases))
        from tilesight_for_tilelang import render_report_html

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "attention-report.html"
            render_report_html(report, target)
            html = target.read_text(encoding="utf-8")
            self.assertIn("报告概览", html)
            self.assertIn("稳态流水限制", html)
            self.assertIn("审计附录", html)

    @staticmethod
    def _project(bundle, region_id):
        from tests.test_cache_projection_contracts import (
            _architecture,
            _model_config,
        )
        from tilesight_for_tilelang.lowering.cache import (
            CacheProjectionPolicy,
            CacheProjectionRequest,
        )
        from tilesight_for_tilelang.lowering.cache_projection import (
            project_cache_problem,
        )

        return project_cache_problem(
            CacheProjectionRequest(
                "cache-projection-request/v1",
                bundle,
                region_id,
                _architecture(),
                _model_config(),
                CacheProjectionPolicy(
                    sample_budget=None,
                    transaction_policy="payload_only",
                ),
            )
        )

    def test_uniform_reduction_projects_without_a_kernel_family_rule(self):
        from tilesight_for_tilelang.lowering.cache_projection import (
            evaluate_cache_projection,
        )

        bundle = self.bundles["reduce_sum_4096x1024_fp16"]
        projected = self._project(
            bundle, bundle.resolved_schedule.root_execution_region_id
        )
        self.assertEqual(projected.report.status, "approximate")
        self.assertTrue(projected.bindings)
        evidence = evaluate_cache_projection(
            projected,
            tilesight_revision="c8be8db3e0230cb739effeae01fc65a5fd981561",
        )
        self.assertGreater(evidence.total_traffic.l2_request_bytes, 0.0)

    def test_full_bundle_gemm_cost_path_consumes_cache_services(self):
        from tilesight.arch import H200_SXM

        from tilesight_for_tilelang.lowering import (
            WorkCostEnvironment,
            build_stage6_lowering_results,
            default_work_cost_profile_path,
            load_work_cost_profile,
        )

        bundle = self.bundles.get("gemm_1024_fp16")
        if bundle is None:
            from experiments.reproducers.gate_dag_lowering_stage1_semantics import (
                _primfunc,
                _resolve_symbol,
            )
            from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
            from tilesight_for_tilelang.schedule_resolver import resolve_schedule

            manifest = json.loads(
                (
                    REPO_ROOT / "docs/manifests/dag-lowering-anchor-manifest-v1.json"
                ).read_text(encoding="utf-8")
            )
            case = next(
                item
                for item in manifest["cases"]
                if item["case_id"] == "gemm_1024_fp16"
            )
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, raw = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case["case_id"],
                target_arch="sm_90a",
                specialization=case["get_tir_kwargs"],
            )
            bundle = resolve_schedule(raw)
        profile = load_work_cost_profile(default_work_cost_profile_path())
        environment = WorkCostEnvironment(
            target_arch="sm_90a",
            gpu_name="NVIDIA H200",
            sm_clock_mhz=1500,
            clock_lock_state="locked",
            physical_sm_count=132,
            tilelang_version="0.1.12",
        )
        from tilesight_for_tilelang.lowering import build_cache_phase_cost_provider

        arch = H200_SXM().set_to_microbench()
        provider = build_cache_phase_cost_provider(
            bundle,
            modeling_region_ids=(bundle.resolved_schedule.root_execution_region_id,),
            arch=arch,
            tilesight_revision="c8be8db3e0230cb739effeae01fc65a5fd981561",
        )
        self.assertIsNotNone(provider)
        self.assertTrue(provider.demands)
        _analysis, _readiness, suite = build_stage6_lowering_results(
            bundle,
            case_id="gemm_1024_fp16",
            profile=profile,
            environment=environment,
            arch=arch,
            tilesight_revision="c8be8db3e0230cb739effeae01fc65a5fd981561",
        )
        self.assertTrue(suite.results)
        for result in suite.results.values():
            self.assertEqual(result.overall_status, "complete", result.diagnostics)
        memory_evidence = tuple(
            resolution.evidence
            for result in suite.results.values()
            for resolution in result.cost_resolutions
            if resolution.evidence is not None
            and resolution.evidence.memory_hierarchy_evidence_digests
        )
        self.assertTrue(
            memory_evidence,
            (
                tuple(item.phase_id for item in provider.demands),
                tuple(
                    resolution.phase_id
                    for result in suite.results.values()
                    for resolution in result.cost_resolutions
                ),
            ),
        )
        self.assertTrue(
            any(
                resource.resource.startswith("memory.")
                for evidence in memory_evidence
                for resource in evidence.resources
            )
        )
        self.assertTrue(
            any(
                evidence.shared_memory_evidence_digests
                and any(
                    resource.resource == "memory.smem"
                    for resource in evidence.resources
                )
                for evidence in memory_evidence
            )
        )

    def test_attention_has_a_fact_selected_uniform_inner_subregion(self):
        bundle = self.bundles["attention_persistent_b1_h32_s2048_d128_fp16"]
        graph = bundle.resolved_schedule
        periodic_ids = {item.resolved_region_id for item in graph.periodic_annotations}
        regions = {item.id: item for item in graph.execution_regions}

        def inside_periodic(region):
            current = region
            while current is not None:
                if current.id in periodic_ids:
                    return True
                current = regions.get(current.parent_id)
            return False

        buffers = {item.id: item for item in bundle.semantic.buffers}
        accesses = {item.id: item for item in bundle.semantic.accesses}
        actions = {item.id: item for item in bundle.candidate_actions}
        operations = {item.id: item for item in bundle.semantic.operations}
        candidates = []
        for phase in graph.phases:
            owners = tuple(
                region
                for region in graph.execution_regions
                if phase.id in region.phase_ids
            )
            if len(owners) != 1 or not inside_periodic(owners[0]):
                continue
            access_ids = {
                access_id
                for action_id in phase.candidate_action_ids
                for access_id in actions[action_id].access_ids
            }
            operation_ids = {
                operation_id
                for action_id in phase.candidate_action_ids
                for operation_id in actions[action_id].operation_ids
            }
            if (
                any(
                    access_id in accesses
                    and buffers[accesses[access_id].buffer_id].scope == "global"
                    for access_id in access_ids
                )
                and operation_ids
                and all(
                    operations[operation_id].kind == "copy"
                    for operation_id in operation_ids
                )
            ):
                candidates.append(owners[0])
        successful = []
        failures = []
        for region in candidates[:6]:
            projected = self._project(bundle, region.id)
            if projected.report.status != "insufficient_evidence":
                successful.append(projected)
                break
            failures.extend(item.message for item in projected.report.diagnostics)
        self.assertTrue(successful, failures[:10])
        self.assertTrue(all(item.report.status == "approximate" for item in successful))

    def test_attention_formal_request_preserves_old_structure_when_cache_declines(self):
        from tilesight.arch import H200_SXM

        from tilesight_for_tilelang.lowering import builtin_work_component_registry
        from tilesight_for_tilelang.lowering.assembler import (
            _assemble,
            _cache_augmented_prepared,
            _prepare,
            _request_templates,
        )

        bundle = self.bundles["attention_persistent_b1_h32_s2048_d128_fp16"]
        prepared = _prepare(
            bundle,
            parameter_bindings=(),
            registry=builtin_work_component_registry(),
        )
        request = next(
            item
            for item in _request_templates(prepared)
            if item.request_id == "periodic.primary"
        )
        augmented, provider = _cache_augmented_prepared(
            prepared,
            request,
            arch=H200_SXM().set_to_microbench(),
            tilesight_revision="c8be8db3e0230cb739effeae01fc65a5fd981561",
        )
        self.assertIsNone(provider)
        self.assertEqual(augmented.cost_bindings, prepared.cost_bindings)
        assembled = _assemble(augmented, request)
        self.assertTrue(assembled.phases)


if __name__ == "__main__":
    unittest.main()
