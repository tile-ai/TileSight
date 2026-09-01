"""Build, validate, and compare immutable Stage-R0 scan baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tileops_scan_r0 import (
    BaselineContractError,
    build_baseline,
    compare_baselines,
    load_json,
    publish_immutable,
    validate_baseline,
)


def _print(value: object) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def main() -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture = subparsers.add_parser("capture")
    capture.add_argument("--manifest-dir", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--baseline", type=Path, required=True)
    validate.add_argument("--manifest-dir", type=Path)

    compare = subparsers.add_parser("compare")
    compare.add_argument("--before", type=Path, required=True)
    compare.add_argument("--after", type=Path, required=True)

    arguments = parser.parse_args()
    try:
        if arguments.command == "capture":
            envelope = build_baseline(arguments.manifest_dir)
            disposition = publish_immutable(arguments.output, envelope)
            _print(
                {
                    "status": disposition,
                    "path": str(arguments.output),
                    "payload_sha256": envelope["integrity"]["payload_sha256"],
                    "row_count": envelope["payload"]["row_count"],
                }
            )
            return 0
        if arguments.command == "validate":
            envelope = load_json(arguments.baseline)
            errors = validate_baseline(
                envelope,
                manifest_dir=arguments.manifest_dir,
            )
            _print(
                {
                    "status": "failed" if errors else "complete",
                    "errors": errors,
                    "path": str(arguments.baseline),
                }
            )
            return 1 if errors else 0
        if arguments.command == "compare":
            _print(compare_baselines(load_json(arguments.before), load_json(arguments.after)))
            return 0
    except (BaselineContractError, KeyError, TypeError, ValueError) as error:
        _print(
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "message": str(error),
            }
        )
        return 1
    raise AssertionError("unreachable")


if __name__ == "__main__":
    sys.exit(main())
