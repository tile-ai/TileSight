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
from tilesight_for_tilelang.report_renderers import (
    ReportRenderError,
    _safe_csv_cell,
    _timeline,
    render_report_html,
    render_report_tables,
)
from tilesight_for_tilelang.report_view import (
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
        self.assertIn("phases", {item.name for item in left.tables})
        self.assertIn("diagnosis_metrics", {item.name for item in left.tables})
        self.assertIn("evidence", {item.name for item in left.tables})
        summary = dict(left.tables[0].rows)
        self.assertEqual(
            summary["model_evidence_digest"],
            _report().model_performance.model_evidence_digest,
        )

    def test_table_directory_has_bom_index_and_valid_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "tables"
            render_report_tables(_malicious_report(), target)
            self.assertTrue((target / "report.json").is_file())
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
            self.assertIn("default-src 'none'", text)
            self.assertIn("TileSight for TileLang 性能报告", text)
            self.assertIn("性能问题", text)
            self.assertIn("无数据</td>", text)
            self.assertNotIn('<script>alert("x")</script>', text)
            self.assertIn("&lt;script&gt;", text)
            self.assertNotIn("https://", text)
            self.assertNotIn("http://", text)
            with self.assertRaises(ReportRenderError):
                render_report_html(_report(), target)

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
        html = _timeline(view)
        self.assertIn("timeline-resource-bar", html)
        self.assertIn("left:30.000000%", html)
        self.assertIn("width:20.000000%", html)


if __name__ == "__main__":
    unittest.main()
