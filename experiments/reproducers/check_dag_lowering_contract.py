"""Fail-closed Stage-0 check for adapter and pinned TileSight contracts."""

# These audit boundaries intentionally convert any dependency/import/reflection
# failure into report data instead of leaking an unstable third-party exception.
# ruff: noqa: BLE001

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import json
import subprocess
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSIONS = {
    "dag-lowering-contract/v1",
    "dag-lowering-contract/v2",
}


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--adapter-root", type=Path, required=True)
    parser.add_argument("--tilesight-root", type=Path, required=True)
    return parser.parse_args()


def _git_revision(root: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _resolve_symbol(name: str) -> Any:
    module_name, symbol_name = name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def main() -> int:
    args = _arguments()
    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    errors: list[str] = []
    observations: dict[str, Any] = {
        "functions": {},
        "methods": {},
        "dataclasses": {},
    }
    if contract.get("schema_version") not in SCHEMA_VERSIONS:
        errors.append(
            f"schema_version: expected one of {sorted(SCHEMA_VERSIONS)}, "
            f"observed {contract.get('schema_version')!r}"
        )

    sys.path[:0] = [str(args.adapter_root / "src"), str(args.tilesight_root)]
    official = contract["official_tilesight_contract"]
    try:
        revision = _git_revision(args.tilesight_root)
        if revision != official["revision"]:
            errors.append(
                f"TileSight revision: expected {official['revision']}, observed {revision}"
            )
    except Exception as exc:
        errors.append(f"TileSight revision: {type(exc).__name__}: {exc}")

    with contextlib.redirect_stdout(sys.stderr):
        for qualified_name, expected_parameters in official["functions"].items():
            try:
                function = _resolve_symbol(qualified_name)
                observed = list(inspect.signature(function).parameters)
                observations["functions"][qualified_name] = observed
                if observed != expected_parameters:
                    errors.append(
                        f"{qualified_name} parameters: expected {expected_parameters}, "
                        f"observed {observed}"
                    )
            except Exception as exc:
                errors.append(f"{qualified_name}: {type(exc).__name__}: {exc}")

        for qualified_class, methods in official["methods"].items():
            try:
                data_type = _resolve_symbol(qualified_class)
                for method_name, expected_parameters in methods.items():
                    method = getattr(data_type, method_name)
                    observed = list(inspect.signature(method).parameters)
                    key = f"{qualified_class}.{method_name}"
                    observations["methods"][key] = observed
                    if observed != expected_parameters:
                        errors.append(
                            f"{key} parameters: expected {expected_parameters}, "
                            f"observed {observed}"
                        )
            except Exception as exc:
                errors.append(f"{qualified_class}: {type(exc).__name__}: {exc}")

        for qualified_name, expected_fields in official["dataclasses"].items():
            try:
                data_type = _resolve_symbol(qualified_name)
                if not is_dataclass(data_type):
                    errors.append(f"{qualified_name} is no longer a dataclass")
                    continue
                observed = [item.name for item in fields(data_type)]
                observations["dataclasses"][qualified_name] = observed
                if observed != expected_fields:
                    errors.append(
                        f"{qualified_name} fields: expected {expected_fields}, "
                        f"observed {observed}"
                    )
            except Exception as exc:
                errors.append(f"{qualified_name}: {type(exc).__name__}: {exc}")

        for qualified_name in official["exceptions"]:
            try:
                exception_type = _resolve_symbol(qualified_name)
                if not isinstance(exception_type, type) or not issubclass(
                    exception_type, Exception
                ):
                    errors.append(f"{qualified_name} is not an Exception type")
            except Exception as exc:
                errors.append(f"{qualified_name}: {type(exc).__name__}: {exc}")

        try:
            from tilesight_for_tilelang.dag_lowering_contract import (
                canonical_adapter_contract,
                validate_adapter_contract_payload,
            )

            observations["adapter_contract"] = canonical_adapter_contract()
            errors.extend(
                validate_adapter_contract_payload(contract["adapter_contract"])
            )
        except Exception as exc:
            errors.append(f"adapter contract: {type(exc).__name__}: {exc}")

        default_groups = (
            ("function_defaults", None),
            ("method_defaults", "method"),
        )
        for group_name, _kind in default_groups:
            for qualified_name, expected_defaults in official[group_name].items():
                try:
                    if group_name == "method_defaults":
                        class_name, method_name = qualified_name.rsplit(".", 1)
                        target = getattr(_resolve_symbol(class_name), method_name)
                    else:
                        target = _resolve_symbol(qualified_name)
                    signature = inspect.signature(target)
                    for parameter_name, expected_default in expected_defaults.items():
                        observed_default = signature.parameters[parameter_name].default
                        if observed_default != expected_default:
                            errors.append(
                                f"{qualified_name}.{parameter_name} default: expected "
                                f"{expected_default!r}, observed {observed_default!r}"
                            )
                except Exception as exc:
                    errors.append(f"{qualified_name}: {type(exc).__name__}: {exc}")

        for qualified_name, expected_defaults in official[
            "dataclass_defaults"
        ].items():
            try:
                by_name = {
                    item.name: item for item in fields(_resolve_symbol(qualified_name))
                }
                for field_name, expected_default in expected_defaults.items():
                    observed_default = by_name[field_name].default
                    if observed_default != expected_default:
                        errors.append(
                            f"{qualified_name}.{field_name} default: expected "
                            f"{expected_default!r}, observed {observed_default!r}"
                        )
            except Exception as exc:
                errors.append(f"{qualified_name}: {type(exc).__name__}: {exc}")

    print(
        json.dumps(
            {
                "schema_version": "dag-lowering-contract-check/v1",
                "status": "pass" if not errors else "fail",
                "observations": observations,
                "errors": errors,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
