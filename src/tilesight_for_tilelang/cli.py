"""Public console controller; analysis remains in the Python API."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

from .cli_contracts import (
    CliProfileRequest,
    atomic_write_bytes,
    atomic_write_json,
    load_json_object,
    require_valid_worker_failure,
)
from .cli_render import render_human, render_json
from .report_renderers import (
    ReportRenderError,
    render_report_html,
    render_report_tables,
)
from .report_validation import require_valid_report_payload

_LOG_TAIL_LIMIT = 1024 * 1024
_LOG_DISPLAY_LIMIT = 16 * 1024


class _BoundedByteTail:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._chunks: deque[bytes] = deque()
        self._size = 0
        self.truncated = False

    def append(self, value: bytes) -> None:
        if not value:
            return
        if len(value) >= self.limit:
            self._chunks.clear()
            self._chunks.append(value[-self.limit :])
            self._size = self.limit
            self.truncated = True
            return
        self._chunks.append(value)
        self._size += len(value)
        while self._size > self.limit and self._chunks:
            first = self._chunks.popleft()
            overflow = self._size - self.limit
            if len(first) > overflow:
                self._chunks.appendleft(first[overflow:])
                self._size -= overflow
            else:
                self._size -= len(first)
            self.truncated = True

    def value(self) -> bytes:
        return b"".join(self._chunks)


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r} is not allowed")


def _json_object(value: str, *, option: str) -> dict[str, Any]:
    text = value
    if value.startswith("@"):
        path = Path(value[1:]).expanduser()
        if not path.is_file():
            raise ValueError(f"{option}: JSON file does not exist: {path}")
        text = path.read_text(encoding="utf-8")
    try:
        payload = json.loads(text, parse_constant=_reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{option}: invalid JSON object: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{option}: top-level JSON value must be an object")
    try:
        json.dumps(payload, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{option}: value is not canonical JSON: {error}") from error
    return payload


def _entry_reference(value: str) -> tuple[str, str]:
    if ":" not in value:
        raise ValueError("entry must use FILE:FUNCTION syntax")
    file, function = value.rsplit(":", 1)
    if not file or not function:
        raise ValueError("entry must contain both FILE and FUNCTION")
    return file, function


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tilesight-tilelang")
    subparsers = parser.add_subparsers(dest="command", required=True)
    profile_parser = subparsers.add_parser(
        "profile", help="profile one TileLang FILE:FUNCTION"
    )
    profile_parser.add_argument("entry", metavar="FILE:FUNCTION")
    profile_parser.add_argument("--factory-args", default="{}", metavar="JSON|@FILE")
    profile_parser.add_argument("--specialization", default="{}", metavar="JSON|@FILE")
    profile_parser.add_argument("--prim-func")
    profile_parser.add_argument("--source-root")
    profile_parser.add_argument("--gpu", required=True)
    profile_parser.add_argument("--target")
    profile_parser.add_argument("--ir-only", action="store_true")
    profile_parser.add_argument("--device", type=int)
    profile_parser.add_argument(
        "--calibration", default="auto", metavar="auto|none|PACK_ID"
    )
    profile_parser.add_argument("--compile-options", default="{}", metavar="JSON|@FILE")
    profile_parser.add_argument("--cache-dir")
    profile_parser.add_argument("--artifact-dir")
    profile_parser.add_argument(
        "--cache-l2-hit-rate-threshold",
        type=float,
        default=0.5,
        metavar="RATE",
        help="report predicted L2 utilization issues below RATE (default: 0.5)",
    )
    profile_parser.add_argument("--format", choices=("human", "json"), default="human")
    profile_parser.add_argument("--output-file")
    profile_parser.add_argument(
        "--report-tables", metavar="DIR", help="write CSV report tables to DIR"
    )
    profile_parser.add_argument(
        "--report-html", metavar="FILE", help="write a standalone HTML report"
    )
    profile_parser.add_argument(
        "--overwrite-report",
        action="store_true",
        help="replace existing table/HTML report targets",
    )
    profile_parser.add_argument("--verbose", action="store_true")
    return parser


def _profile_request(arguments: argparse.Namespace) -> CliProfileRequest:
    file, function = _entry_reference(arguments.entry)
    if arguments.ir_only and arguments.device is not None:
        raise ValueError("--ir-only and --device are mutually exclusive")
    if arguments.device is not None and arguments.device < 0:
        raise ValueError("--device must be non-negative")
    output_file = (
        None
        if arguments.output_file is None
        else Path(arguments.output_file).expanduser()
    )
    if output_file is not None and output_file.exists() and output_file.is_dir():
        raise ValueError("--output-file must name a file, not a directory")
    kwargs: dict[str, Any] = {
        "file": str(Path(file).expanduser().resolve()),
        "function": function,
        "factory_args": _json_object(arguments.factory_args, option="--factory-args"),
        "specialization": _json_object(
            arguments.specialization, option="--specialization"
        ),
        "prim_func": arguments.prim_func,
        "gpu": arguments.gpu,
        "target": arguments.target,
        "ir_only": bool(arguments.ir_only),
        "device": arguments.device,
        "calibration": None
        if arguments.calibration == "none"
        else arguments.calibration,
        "source_root": (
            None
            if arguments.source_root is None
            else str(Path(arguments.source_root).expanduser().resolve())
        ),
        "cache_dir": (
            None
            if arguments.cache_dir is None
            else str(Path(arguments.cache_dir).expanduser().resolve())
        ),
        "artifact_dir": (
            None
            if arguments.artifact_dir is None
            else str(Path(arguments.artifact_dir).expanduser().resolve())
        ),
        "compile_options": _json_object(
            arguments.compile_options, option="--compile-options"
        ),
        "cache_l2_hit_rate_threshold": arguments.cache_l2_hit_rate_threshold,
    }
    return CliProfileRequest(kwargs)


def _validate_report_targets(arguments: argparse.Namespace) -> None:
    tables = (
        None
        if arguments.report_tables is None
        else Path(arguments.report_tables).expanduser().resolve()
    )
    html = (
        None
        if arguments.report_html is None
        else Path(arguments.report_html).expanduser().resolve()
    )
    output = (
        None
        if arguments.output_file is None
        else Path(arguments.output_file).expanduser().resolve()
    )
    artifact = (
        None
        if getattr(arguments, "artifact_dir", None) is None
        else Path(arguments.artifact_dir).expanduser().resolve()
    )
    targets = tuple(
        (name, item)
        for name, item in (
            ("--report-tables", tables),
            ("--report-html", html),
            ("--output-file", output),
            ("--artifact-dir", artifact),
        )
        if item is not None
    )
    for index, (left_name, left) in enumerate(targets):
        for right_name, right in targets[index + 1 :]:
            if (
                left == right
                or left.is_relative_to(right)
                or right.is_relative_to(left)
            ):
                raise ValueError(
                    f"report output paths overlap: {left_name} and {right_name}"
                )
    if not arguments.overwrite_report:
        if tables is not None and tables.exists():
            raise ValueError(f"--report-tables target already exists: {tables}")
        if html is not None and html.exists():
            raise ValueError(f"--report-html target already exists: {html}")


def _run_worker(
    request_path: Path, report_path: Path, failure_path: Path
) -> tuple[int, bytes, bool]:
    command = [
        sys.executable,
        "-m",
        "tilesight_for_tilelang.cli_worker",
        str(request_path),
        str(report_path),
        str(failure_path),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        shell=False,
    )
    tail = _BoundedByteTail(_LOG_TAIL_LIMIT)
    try:
        assert process.stdout is not None
        with process.stdout:
            while True:
                chunk = process.stdout.read(64 * 1024)
                if not chunk:
                    break
                tail.append(chunk)
        return_code = process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        raise
    return return_code, tail.value(), tail.truncated


def _safe_log_text(value: bytes, *, truncated: bool) -> str:
    value = value[-_LOG_DISPLAY_LIMIT:]
    text = value.decode("utf-8", errors="replace")
    safe = "".join(
        character
        if character in "\n\t" or ord(character) >= 32 and ord(character) != 127
        else f"\\x{ord(character):02x}"
        for character in text
    )
    prefix = "[worker log truncated; showing tail]\n" if truncated else ""
    return prefix + safe


def _render_worker_log(value: bytes, *, truncated: bool) -> None:
    if not value:
        return
    text = _safe_log_text(value, truncated=truncated)
    sys.stderr.write("worker log:\n" + text)
    if text and not text.endswith("\n"):
        sys.stderr.write("\n")


def _persist_worker_log(directory: str, value: bytes, *, truncated: bool) -> None:
    header = b"[worker log truncated; bounded tail follows]\n" if truncated else b""
    payload_limit = max(0, _LOG_TAIL_LIMIT - len(header))
    payload = header + (value[-payload_limit:] if payload_limit else b"")
    atomic_write_bytes(
        Path(directory).expanduser().resolve() / "cli-worker.log",
        payload,
    )


def _exit_for_report(report: dict[str, Any]) -> int:
    return {"complete": 0, "partial": 1, "failed": 3}[report["overall_status"]]


def _emit_report(
    report: dict[str, Any],
    *,
    output_format: str,
    output_file: str | None,
    verbose: bool,
) -> BaseException | None:
    output_error = None
    if output_file is not None:
        try:
            atomic_write_json(Path(output_file).expanduser(), report)
        except (OSError, UnicodeError, ValueError) as error:
            output_error = error
    sys.stdout.write(
        render_json(report)
        if output_format == "json"
        else render_human(report, verbose=verbose)
    )
    sys.stdout.flush()
    return output_error


def _run_profile(arguments: argparse.Namespace) -> int:
    try:
        request = _profile_request(arguments)
        _validate_report_targets(arguments)
    except (OSError, UnicodeError, ValueError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2
    with tempfile.TemporaryDirectory(prefix="tilesight-tilelang-") as directory:
        root = Path(directory)
        request_path = root / "request.json"
        report_path = root / "report.json"
        failure_path = root / "failure.json"
        atomic_write_json(request_path, request.to_payload())
        try:
            return_code, log_tail, log_truncated = _run_worker(
                request_path,
                report_path,
                failure_path,
            )
        except KeyboardInterrupt:
            sys.stderr.write("interrupted\n")
            return 130

        artifact_log_error = None
        if arguments.artifact_dir is not None:
            try:
                _persist_worker_log(
                    arguments.artifact_dir,
                    log_tail,
                    truncated=log_truncated,
                )
            except (OSError, UnicodeError, ValueError) as error:
                artifact_log_error = error

        report = None
        report_error = None
        if report_path.exists():
            try:
                report = require_valid_report_payload(load_json_object(report_path))
            except (OSError, UnicodeError, ValueError) as error:
                report_error = error
        failure = None
        if failure_path.exists():
            try:
                failure = require_valid_worker_failure(load_json_object(failure_path))
            except (OSError, UnicodeError, ValueError):
                failure = None

        if report_path.exists() and failure_path.exists():
            sys.stderr.write(
                "worker protocol error: report.json and failure.json are mutually exclusive\n"
            )
            _render_worker_log(log_tail, truncated=log_truncated)
            return 4

        if report is not None:
            try:
                output_error = _emit_report(
                    report,
                    output_format=arguments.format,
                    output_file=arguments.output_file,
                    verbose=arguments.verbose,
                )
            except (OSError, UnicodeError, ValueError) as error:
                output_error = error
            if output_error is not None:
                sys.stderr.write(f"error: could not write CLI output: {output_error}\n")
            report_render_error = None
            try:
                if arguments.report_tables is not None:
                    render_report_tables(
                        report,
                        arguments.report_tables,
                        overwrite=arguments.overwrite_report,
                    )
                if arguments.report_html is not None:
                    render_report_html(
                        report,
                        arguments.report_html,
                        overwrite=arguments.overwrite_report,
                    )
            except (OSError, UnicodeError, ValueError, ReportRenderError) as error:
                report_render_error = error
            if report_render_error is not None:
                boundary = getattr(report_render_error, "boundary", "report.render")
                sys.stderr.write(
                    f"error: could not render report @{boundary}: "
                    f"{report_render_error}\n"
                )
            if artifact_log_error is not None:
                sys.stderr.write(
                    f"error: could not persist bounded worker log: {artifact_log_error}\n"
                )
            if arguments.verbose:
                _render_worker_log(log_tail, truncated=log_truncated)
            if return_code == 130:
                sys.stderr.write("worker was interrupted after producing a report\n")
                return 130
            if return_code != 0:
                sys.stderr.write(
                    f"worker exited with code {return_code} after producing a valid report\n"
                )
                _render_worker_log(log_tail, truncated=log_truncated)
                return 4
            if (
                output_error is not None
                or artifact_log_error is not None
                or report_render_error is not None
            ):
                return 4
            return _exit_for_report(report)

        if report_error is not None:
            sys.stderr.write(f"worker protocol error: invalid report: {report_error}\n")
        elif failure is not None:
            sys.stderr.write(
                f"worker failure: {failure['code']} @{failure['boundary']}: "
                f"{failure['exception_type']}: {failure['exception_message']}\n"
            )
        else:
            sys.stderr.write(
                f"worker terminated without a valid report (exit {return_code})\n"
            )
        if artifact_log_error is not None:
            sys.stderr.write(
                f"error: could not persist bounded worker log: {artifact_log_error}\n"
            )
        _render_worker_log(log_tail, truncated=log_truncated)
        return 130 if return_code == 130 else 4


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    arguments = parser.parse_args(argv)
    if arguments.command == "profile":
        return _run_profile(arguments)
    parser.error(f"unsupported command {arguments.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
