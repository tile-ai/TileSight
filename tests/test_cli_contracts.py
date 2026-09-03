from __future__ import annotations

import ast
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tilesight_for_tilelang.cli import (
    _LOG_TAIL_LIMIT,
    _BoundedByteTail,
    _entry_reference,
    _json_object,
    _parser,
    _persist_worker_log,
    _profile_request,
    _validate_report_targets,
    main,
)
from tilesight_for_tilelang.cli_contracts import (
    WORKER_PROTOCOL_VERSION,
    CliProfileRequest,
    atomic_write_json,
    load_json_object,
    require_valid_worker_failure,
    worker_failure_payload,
)
from tilesight_for_tilelang.cli_render import render_human
from tilesight_for_tilelang.cli_worker import run as run_worker
from tilesight_for_tilelang.errors import INTERNAL_INVARIANT_VIOLATION
from tilesight_for_tilelang.models import StageResult
from tilesight_for_tilelang.public_contracts import AdapterProfileReport
from tilesight_for_tilelang.report_validation import require_valid_report


class CliContractTest(unittest.TestCase):
    def test_cli_controller_has_no_analysis_layer_imports(self):
        source = (
            Path(__file__).resolve().parents[1] / "src/tilesight_for_tilelang/cli.py"
        )
        tree = ast.parse(source.read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        forbidden = (
            "tilelang",
            "tilesight",
            "api",
            "compiler",
            "primitive_graph",
            "calibration_registry",
            "workload_models",
            "model_backends",
        )
        self.assertFalse(
            [name for name in imported if name.startswith(forbidden)],
            imported,
        )

    def test_entry_reference_uses_last_colon(self):
        self.assertEqual(
            _entry_reference(r"C:\kernels\gemm.py:Factory.build"),
            (r"C:\kernels\gemm.py", "Factory.build"),
        )
        with self.assertRaisesRegex(ValueError, "FILE:FUNCTION"):
            _entry_reference("gemm.py")

    def test_json_object_inline_and_file_reject_noncanonical_values(self):
        self.assertEqual(
            _json_object('{"b":2,"a":1}', option="--factory-args"), {"a": 1, "b": 2}
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "args.json"
            path.write_text('{"m":128}', encoding="utf-8")
            self.assertEqual(
                _json_object(f"@{path}", option="--factory-args"), {"m": 128}
            )
        for value in ("[]", "null", '{"x":NaN}'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _json_object(value, option="--factory-args")

    def test_worker_request_is_versioned_and_rejects_arbitrary_fields(self):
        request = CliProfileRequest(
            {"file": "kernel.py", "function": "build", "gpu": "h200"}
        )
        self.assertEqual(request.protocol_version, WORKER_PROTOCOL_VERSION)
        self.assertEqual(CliProfileRequest.from_payload(request.to_payload()), request)
        with self.assertRaisesRegex(ValueError, "unsupported worker profile"):
            CliProfileRequest(
                {
                    "file": "kernel.py",
                    "function": "build",
                    "gpu": "h200",
                    "runtime_object": "forbidden",
                }
            )

    def test_cli_forwards_cache_issue_threshold_to_python_api(self):
        arguments = _parser().parse_args(
            [
                "profile",
                "kernel.py:build",
                "--gpu",
                "h200",
                "--cache-l2-hit-rate-threshold",
                "0.75",
            ]
        )
        request = _profile_request(arguments)
        self.assertEqual(request.profile_kwargs["cache_l2_hit_rate_threshold"], 0.75)
        with self.assertRaisesRegex(ValueError, "must lie in"):
            CliProfileRequest(
                {
                    "file": "kernel.py",
                    "function": "build",
                    "gpu": "h200",
                    "cache_l2_hit_rate_threshold": 2.0,
                }
            )

    def test_report_outputs_remain_controller_options(self):
        with tempfile.TemporaryDirectory() as directory:
            arguments = _parser().parse_args(
                [
                    "profile",
                    "kernel.py:build",
                    "--gpu",
                    "h200",
                    "--report-tables",
                    str(Path(directory) / "tables"),
                    "--report-html",
                    str(Path(directory) / "report.html"),
                ]
            )
            _validate_report_targets(arguments)
            request = _profile_request(arguments)
            self.assertNotIn("report_tables", request.profile_kwargs)
            self.assertNotIn("report_html", request.profile_kwargs)

    def test_cli_renders_tables_and_html_from_worker_report(self):
        payload = require_valid_report(
            AdapterProfileReport(
                None,
                None,
                None,
                None,
                stages=(StageResult("entry", "complete"),),
            )
        )

        def fake_worker(_request, report, _failure):
            atomic_write_json(report, payload)
            return 0, b"", False

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("tilesight_for_tilelang.cli._run_worker", side_effect=fake_worker),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            root = Path(directory)
            code = main(
                [
                    "profile",
                    f"{root / 'kernel.py'}:build",
                    "--gpu",
                    "h200",
                    "--format",
                    "json",
                    "--report-tables",
                    str(root / "tables"),
                    "--report-html",
                    str(root / "report.html"),
                ]
            )
            self.assertTrue((root / "tables" / "report.json").is_file())
            self.assertTrue((root / "report.html").is_file())
        self.assertEqual(code, 0)
        self.assertEqual(stderr.getvalue(), "")

    def test_cli_rejects_overlapping_report_paths_before_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = _parser().parse_args(
                [
                    "profile",
                    "kernel.py:build",
                    "--gpu",
                    "h200",
                    "--report-tables",
                    str(root / "report"),
                    "--report-html",
                    str(root / "report" / "index.html"),
                ]
            )
            with self.assertRaisesRegex(ValueError, "overlap"):
                _validate_report_targets(arguments)

    def test_cli_rejects_all_output_ancestor_conflicts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = (
                (
                    "--output-file",
                    str(root / "result"),
                    "--report-html",
                    str(root / "result" / "report.html"),
                ),
                (
                    "--artifact-dir",
                    str(root / "artifacts"),
                    "--report-tables",
                    str(root / "artifacts"),
                ),
                (
                    "--artifact-dir",
                    str(root / "artifacts"),
                    "--report-html",
                    str(root / "artifacts" / "report.html"),
                ),
            )
            for options in cases:
                with self.subTest(options=options):
                    arguments = _parser().parse_args(
                        ["profile", "kernel.py:build", "--gpu", "h200", *options]
                    )
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        _validate_report_targets(arguments)

    def test_atomic_protocol_files_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "failure.json"
            payload = worker_failure_payload(
                code=INTERNAL_INVARIANT_VIOLATION,
                boundary="adapter.worker",
                exception_type="RuntimeError",
                exception_message="failed",
            )
            atomic_write_json(path, payload)
            self.assertEqual(
                require_valid_worker_failure(load_json_object(path)), payload
            )

    def test_invalid_worker_request_uses_private_failure_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            request = root / "request.json"
            report = root / "report.json"
            failure = root / "failure.json"
            atomic_write_json(
                request, {"protocol_version": "999", "profile_kwargs": {}}
            )
            code = run_worker(request, report, failure)
            self.assertNotEqual(code, 0)
            self.assertFalse(report.exists())
            payload = require_valid_worker_failure(load_json_object(failure))
            self.assertEqual(payload["boundary"], "adapter.worker")

    def test_bounded_tail_keeps_only_last_bytes(self):
        tail = _BoundedByteTail(8)
        tail.append(b"12345")
        tail.append(b"67890")
        self.assertEqual(tail.value(), b"34567890")
        self.assertTrue(tail.truncated)

    def test_explicit_artifact_directory_persists_only_bounded_worker_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            _persist_worker_log(
                directory,
                b"discarded" + b"x" * (_LOG_TAIL_LIMIT + 32) + b"tail\xff",
                truncated=True,
            )
            log = Path(directory) / "cli-worker.log"
            payload = log.read_bytes()
            size = log.stat().st_size
        self.assertLessEqual(size, _LOG_TAIL_LIMIT)
        self.assertTrue(payload.startswith(b"[worker log truncated"))
        self.assertTrue(payload.endswith(b"tail\xff"))

    def test_human_renderer_exposes_completeness_and_fidelity(self):
        report = require_valid_report(
            AdapterProfileReport(
                None,
                None,
                None,
                None,
                stages=(StageResult("entry", "complete"),),
            )
        )
        rendered = render_human(report)
        self.assertIn("status: complete", rendered)
        self.assertIn("cost:   not resolved", rendered)

    def test_human_renderer_summarizes_v03_numeric_results(self):
        report = {
            "overall_status": "complete",
            "numeric_results": [
                {"phase_cost_count": 9, "context_count": 2, "periodic": []}
            ],
            "stages": [],
        }
        rendered = render_human(report)
        self.assertIn("cost:   resolved phases=9 contexts=2", rendered)

    def test_human_renderer_exposes_request_cache_status(self):
        report = {
            "overall_status": "complete",
            "numeric_results": [
                {
                    "request_id": "periodic.primary",
                    "phase_cost_count": 9,
                    "context_count": 2,
                    "periodic": [],
                    "memory_analysis": {
                        "status": "cache_fallback",
                        "used_for_latency": False,
                        "hierarchy": [],
                        "reason_code": "CACHE_PHASE_FREQUENCY_UNRESOLVED",
                    },
                }
            ],
            "stages": [],
        }
        rendered = render_human(report)
        self.assertIn(
            "memory periodic.primary: cache_fallback, hierarchy records=0, "
            "CACHE_PHASE_FREQUENCY_UNRESOLVED",
            rendered,
        )

    def test_human_renderer_deduplicates_shared_stage_and_outcome_diagnostic(self):
        diagnostic = {
            "code": "MODELING_INCOMPLETE",
            "severity": "warning",
            "message": "model incomplete",
            "boundary": "tilesight.schedule",
        }
        report = {
            "overall_status": "partial",
            "numeric_results": [{"diagnostics": [diagnostic]}],
            "stages": [
                {
                    "stage": "model",
                    "status": "partial",
                    "diagnostics": [diagnostic],
                }
            ],
        }
        rendered = render_human(report)
        self.assertEqual(rendered.count("MODELING_INCOMPLETE"), 1)

    def test_human_renderer_shows_short_and_verbose_fact_provenance(self):
        digest = "1234567890abcdef"
        report = {
            "overall_status": "complete",
            "semantic_plan": {"facts_digest": digest},
            "calibration": {"profile_id": "pack-v1"},
            "stages": [],
        }
        self.assertIn(
            "facts:  1234567890ab... | calibration pack-v1", render_human(report)
        )
        self.assertIn(
            f"facts:  {digest} | calibration pack-v1",
            render_human(report, verbose=True),
        )

    def test_real_worker_entry_failure_produces_clean_json(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = main(
                [
                    "profile",
                    f"{Path(directory) / 'missing.py'}:build",
                    "--gpu",
                    "h200",
                    "--format",
                    "json",
                ]
            )
        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 3)
        self.assertEqual(payload["overall_status"], "failed")
        self.assertEqual(
            payload["stages"][0]["diagnostics"][0]["code"], "ENTRY_FILE_NOT_FOUND"
        )
        self.assertEqual(stderr.getvalue(), "")

    def test_worker_output_cannot_pollute_cli_json(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            kernel = Path(directory) / "noisy.py"
            kernel.write_text(
                "import sys\n"
                "sys.stdout.buffer.write(b'NOISE\\xff\\xfe')\n"
                "sys.stdout.flush()\n"
                "def build():\n"
                "    print('factory noise')\n"
                "    raise RuntimeError('expected entry failure')\n",
                encoding="utf-8",
            )
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "profile",
                        f"{kernel}:build",
                        "--gpu",
                        "h200",
                        "--format",
                        "json",
                    ]
                )
        payload = json.loads(stdout.getvalue())
        self.assertEqual(code, 3)
        self.assertEqual(payload["overall_status"], "failed")
        self.assertNotIn("NOISE", stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")

    def test_valid_report_survives_nonzero_worker_exit_but_exit_is_not_hidden(self):
        payload = require_valid_report(
            AdapterProfileReport(
                None,
                None,
                None,
                None,
                stages=(StageResult("entry", "complete"),),
            )
        )

        def fake_worker(_request, report, _failure):
            atomic_write_json(report, payload)
            return 7, b"teardown failed", False

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("tilesight_for_tilelang.cli._run_worker", side_effect=fake_worker),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = main(
                [
                    "profile",
                    f"{Path(directory) / 'kernel.py'}:build",
                    "--gpu",
                    "h200",
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(code, 4)
        self.assertEqual(json.loads(stdout.getvalue())["overall_status"], "complete")
        self.assertIn("after producing a valid report", stderr.getvalue())
        self.assertIn("teardown failed", stderr.getvalue())

    def test_corrupt_report_is_protocol_failure_not_partial_report(self):
        def fake_worker(_request, report, _failure):
            report.write_text('{"schema_version": "0.3"', encoding="utf-8")
            return 0, b"", False

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("tilesight_for_tilelang.cli._run_worker", side_effect=fake_worker),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = main(
                [
                    "profile",
                    f"{Path(directory) / 'kernel.py'}:build",
                    "--gpu",
                    "h200",
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(code, 4)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("invalid report", stderr.getvalue())

    def test_report_and_failure_files_are_mutually_exclusive(self):
        payload = require_valid_report(
            AdapterProfileReport(
                None,
                None,
                None,
                None,
                stages=(StageResult("entry", "complete"),),
            )
        )

        def fake_worker(_request, report, failure):
            atomic_write_json(report, payload)
            atomic_write_json(
                failure,
                worker_failure_payload(
                    code=INTERNAL_INVARIANT_VIOLATION,
                    boundary="adapter.worker",
                    exception_type="RuntimeError",
                    exception_message="contradictory terminal state",
                ),
            )
            return 1, b"", False

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("tilesight_for_tilelang.cli._run_worker", side_effect=fake_worker),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = main(
                [
                    "profile",
                    f"{Path(directory) / 'kernel.py'}:build",
                    "--gpu",
                    "h200",
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(code, 4)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn("mutually exclusive", stderr.getvalue())

    def test_artifact_log_failure_keeps_report_but_returns_protocol_error(self):
        payload = require_valid_report(
            AdapterProfileReport(
                None,
                None,
                None,
                None,
                stages=(StageResult("entry", "complete"),),
            )
        )

        def fake_worker(_request, report, _failure):
            atomic_write_json(report, payload)
            return 0, b"worker output", False

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("tilesight_for_tilelang.cli._run_worker", side_effect=fake_worker),
            patch(
                "tilesight_for_tilelang.cli._persist_worker_log",
                side_effect=PermissionError("read-only artifact directory"),
            ),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            code = main(
                [
                    "profile",
                    f"{Path(directory) / 'kernel.py'}:build",
                    "--gpu",
                    "h200",
                    "--artifact-dir",
                    str(Path(directory) / "artifacts"),
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(code, 4)
        self.assertEqual(json.loads(stdout.getvalue())["overall_status"], "complete")
        self.assertIn("persist bounded worker log", stderr.getvalue())

    def test_output_file_is_json_independent_of_human_stdout(self):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = main(
                    [
                        "profile",
                        f"{Path(directory) / 'missing.py'}:build",
                        "--gpu",
                        "h200",
                        "--format",
                        "human",
                        "--output-file",
                        str(output),
                    ]
                )
            payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(code, 3)
        self.assertTrue(stdout.getvalue().startswith("status: failed\n"))
        self.assertEqual(payload["overall_status"], "failed")
        self.assertEqual(stderr.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
