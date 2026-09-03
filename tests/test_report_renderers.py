from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tests.test_model_performance_report_contracts import _report
from tilesight_for_tilelang.public_contracts import (
    ModelPerformanceReport,
    PerformanceDiagnosis,
)
from tilesight_for_tilelang.report_html import _diagnoses, _timeline_detail
from tilesight_for_tilelang.report_renderers import (
    ReportRenderError,
    _safe_csv_cell,
    render_report_html,
    render_report_tables,
)
from tilesight_for_tilelang.report_view import (
    ReportTable,
    ReportViewModel,
    TimelineEntry,
    TimelineResourceLane,
    build_report_view_model,
)
from tools import tileops_scan_pytest_plugin


def _malicious_report():
    report = _report()
    model = report.model_performance
    assert model is not None
    request = model.request_reports[0]
    diagnosis = PerformanceDiagnosis(
        "diagnosis:malicious",
        request.request_id,
        "model_deviation",
        "not_evaluated",
        "info",
        "kernel",
        request.request_id,
        '=+@-\t\r<script>alert("x")</script>\u2028\u2029',
        limitations=("runtime observation is not available in model mode",),
    )
    request = replace(request, diagnosis_ids=(diagnosis.diagnosis_id,))
    model = ModelPerformanceReport.create(
        schema_version=model.schema_version,
        status=model.status,
        request_reports=(request,),
        diagnoses=(diagnosis,),
        diagnosis_policy=model.diagnosis_policy,
        evidence_inventory=model.evidence_inventory,
        semantic_facts_digest=model.semantic_facts_digest,
    )
    return replace(report, model_performance=model)


class ReportRendererTest(unittest.TestCase):
    def test_formula_protection_does_not_turn_negative_numbers_into_text(self):
        self.assertEqual(_safe_csv_cell("=SUM(A1:A2)"), "'=SUM(A1:A2)")
        self.assertEqual(_safe_csv_cell(-3.5), "-3.5")

    def test_tileops_probe_exercises_both_product_renderers(self):
        result = tileops_scan_pytest_plugin._renderer_probe(_report())
        self.assertEqual(result["status"], "complete")
        self.assertGreater(result["table_file_count"], 2)
        self.assertGreater(result["html_bytes"], 0)

    def test_view_model_is_shared_and_deterministic(self):
        left = build_report_view_model(_report())
        right = build_report_view_model(_report())
        self.assertEqual(left, right)
        self.assertEqual(left.tables[0].name, "summary")
        self.assertEqual(left.tables[1].name, "overview")
        self.assertIn("phases", {item.name for item in left.tables})
        self.assertIn("tile_operations", {item.name for item in left.tables})
        self.assertIn("tile_operation_phase_bindings", {item.name for item in left.tables})
        self.assertIn("hotspots", {item.name for item in left.tables})
        self.assertIn("hardware_hierarchy", {item.name for item in left.tables})
        self.assertIn("scale_unit_timings", {item.name for item in left.tables})
        self.assertIn("diagnosis_metrics", {item.name for item in left.tables})
        self.assertIn("evidence", {item.name for item in left.tables})
        self.assertIn("table_catalog", {item.name for item in left.tables})
        summary = dict(left.tables[0].rows)
        self.assertEqual(
            summary["model_evidence_digest"],
            _report().model_performance.model_evidence_digest,
        )
        self.assertEqual(
            summary["semantic_facts_digest"],
            _report().model_performance.semantic_facts_digest,
        )

    def test_overview_is_a_mechanical_projection_of_result_tables(self):
        view = build_report_view_model(_report())
        by_name = {table.name: table for table in view.tables}
        overview = [
            row
            for row in by_name['overview'].rows
            if row[0] == 'request.native'
        ]
        overview_by_metric = {row[1]: row for row in overview}
        native_total = by_name['native_grid'].rows[0][
            by_name['native_grid'].columns.index('total_s')
        ]
        native_tail = by_name['native_grid'].rows[0][
            by_name['native_grid'].columns.index('tail_factor')
        ]
        self.assertEqual(overview_by_metric['kernel_total'][2], native_total)
        self.assertEqual(overview_by_metric['tail_factor'][2], native_tail)
        self.assertEqual(overview_by_metric['kernel_total'][5], 'whole kernel model')

    def test_table_catalog_covers_every_emitted_table_once(self):
        view = build_report_view_model(_report())
        catalog = next(table for table in view.tables if table.name == 'table_catalog')
        names = [row[0] for row in catalog.rows]
        self.assertEqual(names, [table.name for table in view.tables])
        self.assertEqual(len(names), len(set(names)))
        self.assertIn(('overview', 'overview', 'primary', 6), catalog.rows)
        self.assertIn(('native_grid', 'results', 'primary', 1), catalog.rows)
        self.assertIn(('summary', 'audit', 'collapsed', 7), catalog.rows)

    def test_operation_phase_table_does_not_invent_composite_cost(self):
        report = _report()
        model = report.model_performance
        assert model is not None
        request = model.request_reports[0]
        operation = replace(
            request.tile_operations[0],
            phase_relation="composite_phase",
            cost_attribution="composite_phase_only",
        )
        graph = request.official_graph
        assert graph is not None
        graph = replace(
            graph,
            phase_operation_bindings=(("phase.compute", ("operation.compute", "operation.other")),),
            operation_kind_bindings=(("operation.compute", "evaluate"), ("operation.other", "evaluate")),
        )
        other = replace(
            operation,
            operation_id="operation.other",
            stable_id="operation.other.stable",
        )
        workload = dict(graph.phase_work_bindings[0].workload)
        workload["source_operation_ids"] = ("operation.compute", "operation.other")
        # Use the canonical digest helper through the original contract module.
        from tilesight_for_tilelang.contracts import content_digest

        graph = replace(
            graph,
            phase_work_bindings=(
                replace(
                    graph.phase_work_bindings[0],
                    workload=workload,
                    work_digest=content_digest(workload),
                ),
            ),
        )
        phase = replace(
            request.phases[0],
            semantic_operation_ids=("operation.compute", "operation.other"),
        )
        request = replace(
            request,
            official_graph=graph,
            tile_operations=(operation, other),
            phases=(phase,),
        )
        model = ModelPerformanceReport.create(
            schema_version=model.schema_version,
            status=model.status,
            request_reports=(request,),
            diagnoses=(),
            diagnosis_policy=model.diagnosis_policy,
            evidence_inventory=model.evidence_inventory,
            semantic_facts_digest=model.semantic_facts_digest,
        )
        view = build_report_view_model(replace(report, model_performance=model))
        table = next(item for item in view.tables if item.name == "tile_operation_phase_bindings")
        attributed = table.columns.index("attributed_operation_latency_s")
        bound = table.columns.index("bound_phase_latency_s")
        self.assertTrue(all(row[bound] == 2.0e-6 for row in table.rows))
        self.assertTrue(all(row[attributed] is None for row in table.rows))

    def test_table_directory_has_bom_index_and_valid_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "tables"
            render_report_tables(_malicious_report(), target)
            self.assertTrue((target / "report.json").is_file())
            self.assertTrue((target / "overview.csv").is_file())
            self.assertTrue((target / "table_catalog.csv").is_file())
            diagnoses = (target / "diagnoses.csv").read_bytes()
            self.assertTrue(diagnoses.startswith(b"\xef\xbb\xbf"))
            self.assertIn(b"'=+@-", diagnoses)
            index = json.loads((target / "index.json").read_text(encoding="utf-8"))
            for item in index["files"]:
                payload = (target / item["name"]).read_bytes()
                self.assertEqual(item["sha256"], hashlib.sha256(payload).hexdigest())
                if item["name"].endswith(".csv"):
                    self.assertTrue(item["columns"])
                else:
                    self.assertIsNone(item["columns"])

    def test_existing_table_target_requires_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "tables"
            render_report_tables(_report(), target)
            with self.assertRaises(ReportRenderError):
                render_report_tables(_report(), target)
            render_report_tables(_report(), target, overwrite=True)

    def test_standalone_html_escapes_text_and_forbids_network(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.html"
            render_report_html(_malicious_report(), target)
            text = target.read_text(encoding="utf-8")
            self.assertIn("Content-Security-Policy", text)
            self.assertIn('default-src &#39;none&#39;', text)
            self.assertIn("class='diagnosis-scope'", text)
            self.assertIn('request.native · kernel', text)
            self.assertIn("class='diagnosis-group insufficient'", text)
            for name in (
                "tile_operation_accesses",
                "tile_operation_buffers",
                "tile_operation_phase_bindings",
                "diagnosis_metrics",
                "evidence",
                "assumptions",
            ):
                self.assertIn(f'raw-table {name}', text)
            self.assertIn('Tile 操作', text)
            self.assertIn("硬件资源汇总", text)
            self.assertIn('TileSight for TileLang 性能分析报告', text)
            self.assertIn('发现的性能问题', text)
            self.assertIn('性能分析结果', text)
            self.assertIn('程序结构', text)
            self.assertIn('审计附录', text)
            self.assertIn('模型估计，不是运行时实测', text)
            self.assertIn('3.000 μs', text)
            self.assertIn('2.000 μs', text)
            self.assertIn('无尾波', text)
            self.assertNotIn('尾波占比</span><strong>0.0%', text)
            self.assertIn('无数据', text)
            self.assertNotIn('<script>alert("x")</script>', text)
            self.assertIn("&lt;script&gt;", text)
            self.assertNotIn("https://", text)
            self.assertNotIn("http://", text)
            with self.assertRaises(ReportRenderError):
                render_report_html(_report(), target)

    def test_diagnoses_are_grouped_by_outcome(self):
        columns = (
            "diagnosis_id",
            "request_id",
            "kind",
            "status",
            "severity",
            "scope_kind",
            "scope_id",
            "summary",
        )
        rows = (
            ("d.none", "request.native", "cache", "not_detected", "info", "kernel", "root", "none"),
            ("d.unknown", "request.native", "load", "inconclusive", "info", "cta", "root", "unknown"),
            ("d.problem", "request.native", "tail", "detected", "warning", "sm_wave", "root", "problem"),
        )
        view = ReportViewModel(
            "test/v1",
            "complete",
            None,
            (ReportTable("diagnoses", columns, rows),),
            (),
        )
        html = _diagnoses(view)
        self.assertLess(html.index("确凿问题"), html.index("证据不足"))
        self.assertLess(html.index("证据不足"), html.index("未发现问题"))
        self.assertIn("class='diagnosis-card detected'", html)
        self.assertIn("class='diagnosis-card insufficient'", html)
        self.assertIn("class='diagnosis-card not_detected'", html)
        self.assertNotIn("<details class='diagnosis-group detected'", html)

    def test_product_html_merges_same_problem_across_scopes(self):
        columns = (
            'diagnosis_id',
            'request_id',
            'kind',
            'status',
            'severity',
            'scope_kind',
            'scope_id',
            'summary',
        )
        rows = (
            (
                'd.native',
                'native.full_kernel',
                'cache_utilization',
                'detected',
                'warning',
                'kernel',
                'native.full_kernel',
                'cache issue',
            ),
            (
                'd.periodic',
                'periodic.primary',
                'cache_utilization',
                'detected',
                'warning',
                'kernel',
                'periodic.primary',
                'cache issue',
            ),
        )
        view = ReportViewModel(
            'test/v1',
            'complete',
            None,
            (ReportTable('diagnoses', columns, rows),),
            (),
        )
        html = _diagnoses(view)
        self.assertEqual(html.count('<h3>缓存利用率</h3>'), 1)
        self.assertIn('完整 kernel', html)
        self.assertIn('稳态循环', html)

    def test_lock_rejects_a_second_table_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "tables"
            lock = target.with_name(".tables.lock")
            lock.write_text("owned", encoding="utf-8")
            with self.assertRaisesRegex(ReportRenderError, "another writer"):
                render_report_tables(_report(), target)

    def test_lock_rejects_a_second_html_writer(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "report.html"
            lock = target.with_name(".report.html.lock")
            lock.write_text("owned", encoding="utf-8")
            with self.assertRaisesRegex(ReportRenderError, "another writer"):
                render_report_html(_report(), target)

    def test_timeline_contains_resource_offset_and_service_lanes(self):
        view = ReportViewModel(
            "report/1",
            "complete",
            None,
            (),
            (
                TimelineEntry(
                    "request",
                    "region",
                    "phase",
                    2.0,
                    4.0,
                    10.0,
                    (TimelineResourceLane("tensor", 1.0, 2.0),),
                ),
            ),
        )
        html = _timeline_detail(view)
        self.assertIn('timeline-bar', html)
        self.assertIn('left:20.000%', html)
        self.assertIn('width:40.000%', html)


if __name__ == "__main__":
    unittest.main()
