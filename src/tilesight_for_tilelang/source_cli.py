"""Installed CLI for the Python/TIR-only official TileSight H200 path."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .cli_contracts import atomic_write_json
from .source_profile import SOURCE_PROFILE_SCHEMA_VERSION, profile_source_file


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
    parser.add_argument("--prim-func")
    parser.add_argument("--kernel-id")
    parser.add_argument("--tilesight-source-root")
    parser.add_argument("--output", required=True, metavar="REPORT.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one source-only request; the report file is the only data channel."""

    parser = _parser()
    arguments = parser.parse_args(argv)
    output = Path(arguments.output).expanduser().resolve()
    try:
        file, function = _entry(arguments.entry)
        factory_args = _json_object(arguments.factory_args, option="--factory-args")
        specialization = _json_object(
            arguments.specialization,
            option="--specialization",
        )
        profile = profile_source_file(
            file,
            function=function,
            factory_args=factory_args,
            specialization=specialization,
            prim_func_name=arguments.prim_func,
            kernel_id=arguments.kernel_id,
            tilesight_source_root=arguments.tilesight_source_root,
        )
        payload = profile.payload()
        payload["digest"] = profile.digest()
        atomic_write_json(output, payload)
        return 0 if profile.status == "complete" else 3
    except Exception as error:  # public boundary for third-party exceptions
        atomic_write_json(
            output,
            {
                "schema_version": SOURCE_PROFILE_SCHEMA_VERSION,
                "status": "failed",
                "error": {
                    "code": "SOURCE_PROFILE_FAILED",
                    "boundary": "source_profile",
                    "exception_type": type(error).__name__,
                    "message": str(error),
                },
            },
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
