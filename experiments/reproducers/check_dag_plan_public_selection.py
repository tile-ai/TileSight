"""Fail-closed H200 check for public TileOps Op-to-Kernel routing anchors.

The checker calls each public Op with manifest-owned CUDA tensors. It stubs
only ``Kernel.__call__`` after routing, so public shape/dtype/device validation,
target resolution, and selector argument derivation all run unchanged. This is
separate from the direct-factory PrimFunc identity checker, and neither checker
rewrites the reviewed manifest.
"""

# This executable audit boundary reports dependency/routing failures without
# depending on third-party exception classes.
# ruff: noqa: BLE001

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

SCHEMA_VERSION = "dag-lowering-anchor-manifest/v1"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tileops-root", type=Path, required=True)
    parser.add_argument("--cuda-device", type=int, default=0)
    return parser.parse_args()


def _git_revision(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _resolve_symbol(name: str) -> Any:
    module_name, attribute = name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), attribute)


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _case_ids(manifest: dict[str, Any]) -> tuple[list[str], list[str]]:
    actual = [case["case_id"] for case in manifest["cases"]]
    expected = list(manifest["capture"]["expected_case_ids"])
    return actual, expected


def main() -> int:
    args = _arguments()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    errors: list[str] = []
    observations: list[dict[str, Any]] = []

    if manifest.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version: expected {SCHEMA_VERSION}, observed "
            f"{manifest.get('schema_version')!r}"
        )
    actual_ids, expected_ids = _case_ids(manifest)
    if len(actual_ids) != len(set(actual_ids)):
        errors.append("manifest contains duplicate case_id values")
    if actual_ids != expected_ids:
        errors.append(f"case IDs/order: expected {expected_ids}, observed {actual_ids}")

    try:
        actual_revision = _git_revision(args.tileops_root)
        expected_revision = manifest["environment"]["tileops_revision"]
        if actual_revision != expected_revision:
            errors.append(
                f"tileops_revision: expected {expected_revision}, observed {actual_revision}"
            )
    except Exception as exc:
        errors.append(f"tileops_revision: {type(exc).__name__}: {exc}")

    sys.path.insert(0, str(args.tileops_root / "src"))
    try:
        with contextlib.redirect_stdout(sys.stderr):
            import tileops
            import torch
            from tileops.kernels.kernel_base import Kernel
        tileops_file = Path(tileops.__file__)
        if not _is_within(tileops_file, args.tileops_root):
            errors.append(
                f"tileops import escaped pinned root: {tileops_file} not under "
                f"{args.tileops_root}"
            )
        if not torch.cuda.is_available():
            errors.append("CUDA is unavailable; public routing is an H200-only gate")
        else:
            capability = torch.cuda.get_device_capability(args.cuda_device)
            device_name = torch.cuda.get_device_name(args.cuda_device)
            if capability != (9, 0) or "H200" not in device_name:
                errors.append(
                    "public routing requires H200 sm_90a; "
                    f"observed {device_name!r} capability={capability}"
                )
    except Exception as exc:
        errors.append(f"routing environment: {type(exc).__name__}: {exc}")
        torch = None  # type: ignore[assignment]
        Kernel = None  # type: ignore[assignment,misc]

    for case in manifest["cases"]:
        relation = case.get("public_selection_relation")
        if relation is None:
            observations.append(
                {"case_id": case["case_id"], "status": "not_applicable_direct_factory_anchor"}
            )
            continue
        if torch is None or Kernel is None:
            observations.append({"case_id": case["case_id"], "status": "not_run"})
            continue
        try:
            device = torch.device(f"cuda:{args.cuda_device}")
            constructor = relation.get("op_constructor", {})
            decoded_constructor = {
                key: getattr(torch, value.removeprefix("torch."))
                if isinstance(value, str) and value.startswith("torch.")
                else value
                for key, value in constructor.items()
            }
            inputs = [
                torch.empty(
                    tuple(spec["shape"]),
                    dtype=getattr(torch, spec["dtype"].removeprefix("torch.")),
                    device=device,
                )
                for spec in relation["runtime_inputs"]
            ]
            stub_spec = relation["kernel_stub_result"]
            public_spec = relation["public_output"]
            selected: list[str] = []

            def _stub_kernel_call(
                kernel: Any,
                *_args: Any,
                _selected: list[str] = selected,
                _stub_spec: dict[str, Any] = stub_spec,
                _device: Any = device,
                **_kwargs: Any,
            ) -> Any:
                _selected.append(
                    f"{type(kernel).__module__}.{type(kernel).__qualname__}"
                )
                return torch.empty(
                    tuple(_stub_spec["shape"]),
                    dtype=getattr(
                        torch, _stub_spec["dtype"].removeprefix("torch.")
                    ),
                    device=_device,
                )

            # Constructors and public calls may print config diagnostics. Keep
            # stdout a single JSON document without inspecting library logs.
            with contextlib.redirect_stdout(sys.stderr):
                op_class = _resolve_symbol(relation["op_class"])
                op = op_class(**decoded_constructor)
                with patch.object(Kernel, "__call__", new=_stub_kernel_call):
                    output = op(*inputs)

            expected_class = relation["kernel_class"]
            expected_shape = tuple(public_spec["shape"])
            expected_dtype = getattr(torch, public_spec["dtype"].removeprefix("torch."))
            passed = (
                selected == [expected_class]
                and tuple(output.shape) == expected_shape
                and output.dtype == expected_dtype
            )
            observations.append(
                {
                    "case_id": case["case_id"],
                    "status": "pass" if passed else "fail",
                    "selected_kernel_classes": selected,
                    "output_shape": list(output.shape),
                    "output_dtype": str(output.dtype),
                }
            )
            if selected != [expected_class]:
                errors.append(
                    f"{case['case_id']}: expected one public call to {expected_class}, "
                    f"observed {selected}"
                )
            if tuple(output.shape) != expected_shape or output.dtype != expected_dtype:
                errors.append(
                    f"{case['case_id']}: public output contract drifted; expected "
                    f"shape={expected_shape}, dtype={expected_dtype}, observed "
                    f"shape={tuple(output.shape)}, dtype={output.dtype}"
                )
        except Exception as exc:
            errors.append(f"{case['case_id']}: {type(exc).__name__}: {exc}")
            observations.append({"case_id": case["case_id"], "status": "fail"})

    result = {
        "schema_version": "dag-lowering-public-routing-check/v1",
        "status": "pass" if not errors else "fail",
        "observations": observations,
        "errors": errors,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
