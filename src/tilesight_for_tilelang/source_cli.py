"""Installed CLI for the Python/TIR-only official TileSight H200 path."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .report.io import atomic_write_json
from .source_profile import SOURCE_PROFILE_SCHEMA_VERSION, profile_source_file
from .workload_values import SourceValueError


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
        result = json.loads(text, parse_constant=_reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{option}: invalid JSON object: {error}") from error
    if type(result) is not dict:
        raise ValueError(f"{option}: top-level JSON value must be an object")
    return result


def _entry(value: str) -> tuple[str, str]:
    if ":" not in value:
        raise ValueError("entry must use FILE:FUNCTION syntax")
    file, function = value.rsplit(":", 1)
    if not file or not function:
        raise ValueError("entry must contain both FILE and FUNCTION")
    return file, function


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tilesight-tilelang-source")
    parser.add_argument("entry", metavar="FILE:FUNCTION")
    parser.add_argument("--factory-args", default="{}", metavar="JSON|@FILE")
    parser.add_argument("--specialization", default="{}", metavar="JSON|@FILE")
    parser.add_argument("--input-values", default="{}", metavar="JSON|@FILE")
    parser.add_argument("--prim-func")
    parser.add_argument("--target", required=True, help="Explicit CUDA architecture, e.g. sm_90a")
    parser.add_argument("--target-host")
    parser.add_argument("--pass-configs", default="{}", metavar="JSON|@FILE")
    parser.add_argument("--compile-flag", action="append", default=None)
    parser.add_argument("--kernel-id")
    parser.add_argument("--tilesight-source-root")
    parser.add_argument("--analysis-path", choices=("middle-ir", "high-ir", "auto"),
                        help="Select the IR analysis path; omission preserves the default middle-IR path")
    parser.add_argument("--output", required=True, metavar="REPORT.json")
    parser.add_argument("--report-html", metavar="REPORT.html")
    parser.add_argument("--report-tables", metavar="DIRECTORY")
    parser.add_argument("--report-dir", metavar="DIRECTORY", help="HTML diagnosis overview, Perfetto execution views, JSON and CSV")
    parser.add_argument("--diagnostic-thresholds", default="{}", metavar="JSON|@FILE")
    parser.add_argument("--overwrite-report", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one source-only request; the report file is the only data channel."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    output = Path(arguments.output).expanduser().resolve()
    # Reject overlapping output targets before either analysis or publication.
    targets = [output] + [Path(p).expanduser().resolve() for p in
        (arguments.report_html, arguments.report_tables, arguments.report_dir) if p]
    if len(set(targets)) != len(targets) or any(
        a in b.parents or b in a.parents
        for i, a in enumerate(targets) for b in targets[i + 1:]
    ):
        parser.error('JSON, HTML and table outputs must be separate, non-nested paths')
    try:
        from .report.analysis import policy
        thresholds = _json_object(arguments.diagnostic_thresholds, option='--diagnostic-thresholds')
        policy(thresholds)
        file, function = _entry(arguments.entry)
        factory_args = _json_object(arguments.factory_args, option="--factory-args")
        specialization = _json_object(
            arguments.specialization,
            option="--specialization",
        )
        try:
            input_values = _json_object(arguments.input_values, option='--input-values')
        except (OSError, UnicodeError, ValueError) as error:
            raise SourceValueError('SOURCE_INPUT_INVALID', str(error), option='--input-values') from error
        profile = profile_source_file(
            file,
            function=function,
            factory_args=factory_args,
            specialization=specialization,
            prim_func_name=arguments.prim_func,
            kernel_id=arguments.kernel_id,
            tilesight_source_root=arguments.tilesight_source_root,
            input_values=input_values,
            target={"kind": "cuda", "arch": arguments.target},
            target_host=arguments.target_host,
            pass_configs=_json_object(arguments.pass_configs, option="--pass-configs"),
            compile_flags=arguments.compile_flag,
            **({"analysis_path": arguments.analysis_path} if arguments.analysis_path is not None else {}),
        )
        payload = profile.payload()
        payload["digest"] = profile.digest()
        atomic_write_json(output, payload)
    except Exception as error:  # public boundary for third-party exceptions
        atomic_write_json(
            output,
            {
                "schema_version": SOURCE_PROFILE_SCHEMA_VERSION,
                "status": "failed",
                "error": error.payload() if isinstance(error, SourceValueError) else {
                    "code": "SOURCE_PROFILE_FAILED",
                    "boundary": "source_profile",
                    "exception_type": type(error).__name__,
                    "message": str(error),
                },
            },
        )
        return 2
    # Rendering failure must never overwrite a successful analysis with a
    # SOURCE_PROFILE_FAILED envelope. Preserve the JSON and report the boundary.
    try:
        from .report import render_report_html, render_report_tables, render_report_bundle

        if arguments.report_html:
            render_report_html(payload, arguments.report_html, overwrite=arguments.overwrite_report, thresholds=thresholds)
        if arguments.report_tables:
            render_report_tables(payload, arguments.report_tables, overwrite=arguments.overwrite_report, thresholds=thresholds)
        if arguments.report_dir:
            render_report_bundle(payload, arguments.report_dir, overwrite=arguments.overwrite_report, thresholds=thresholds)
    except Exception as error:
        import sys

        print(f'SOURCE_REPORT_RENDER_FAILED [report.render]: {type(error).__name__}: {error}', file=sys.stderr)
        return 2
    return 0 if profile.status == "complete" else 3


if __name__ == "__main__":
    raise SystemExit(main())
