"""Pytest observation plugin for TileOps kernel dispatch discovery.

The plugin stops a test at the first real ``Kernel.__call__`` boundary.  It is
therefore useful only for discovering single-kernel invocations.  It never
claims that an Op is single-kernel: every record is explicitly marked
``first_kernel_boundary`` and must be reconciled with static control-flow facts
before becoming a profiling fixture.

Set ``TILESIGHT_TILEOPS_CAPTURE`` to the output JSON path and load the plugin
with ``pytest -p tileops_scan_pytest_plugin``.
"""

from __future__ import annotations

import dataclasses
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest


_RECORDS: list[dict[str, Any]] = []
_CURRENT_TEST: str | None = None
_CURRENT_BUILDS: list[dict[str, Any]] = []
_ORIGINAL_KERNEL_CALL = None
_ORIGINAL_GET_OR_BUILD = None
_PROFILED_CLASSES: set[str] = set()
_PROFILE_RECORDS: list[dict[str, Any]] = []


class _KernelBoundaryCaptured(Exception):
    pass


def _type_id(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    shape = getattr(value, "shape", None)
    dtype = getattr(value, "dtype", None)
    device = getattr(value, "device", None)
    if shape is not None and dtype is not None:
        return {
            "kind": "tensor",
            "shape": [int(item) for item in shape],
            "dtype": str(dtype),
            "device": str(device),
        }
    return {"kind": "opaque", "type": _type_id(value), "repr": repr(value)[:240]}


def _entry_kernels(value: Any) -> list[Any]:
    from tileops.kernels.kernel_base import Kernel

    if isinstance(value, Kernel):
        return [value]
    if isinstance(value, (tuple, list)):
        return [kernel for item in value for kernel in _entry_kernels(item)]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return [
            kernel
            for field in dataclasses.fields(value)
            for kernel in _entry_kernels(getattr(value, field.name))
        ]
    return []


def _kernel_record(kernel: Any) -> dict[str, Any]:
    return {
        "kernel_class": _type_id(kernel),
        "kernel_config": _json_value(dict(getattr(kernel, "config", {}) or {})),
        "kernel_attributes": {
            name: _json_value(getattr(kernel, name))
            for name in (
                "dtype",
                "M",
                "N",
                "K",
                "batch",
                "batch_size",
                "heads",
                "heads_kv",
                "seq_len",
                "dim",
            )
            if hasattr(kernel, name)
        },
        "has_get_tir": callable(
            getattr(getattr(kernel, "kernel", None), "get_tir", None)
        ),
    }


def _extern_evidence(value: Any, path: str = "report.semantic_plan") -> list[dict[str, str]]:
    evidence: list[dict[str, str]] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            evidence.extend(_extern_evidence(item, f"{path}.{key}"))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            evidence.extend(_extern_evidence(item, f"{path}[{index}]"))
    elif isinstance(value, str) and "call_extern" in value:
        evidence.append({"path": path, "value": value})
    return evidence


def _profile_ir_only(kernel: Any) -> dict[str, Any]:
    kernel_class = _type_id(kernel)
    base = {
        "test_id": _CURRENT_TEST,
        "kernel_class": kernel_class,
        "kernel_config": _json_value(dict(getattr(kernel, "config", {}) or {})),
    }
    entry_surface = "kernel"
    builder = getattr(kernel, "kernel", None)
    specialization = dict(getattr(kernel, "config", {}) or {})
    compiled = getattr(kernel, "_compiled_fn", None)
    if (
        callable(getattr(compiled, "get_tir", None))
        or getattr(compiled, "prim_func", None) is not None
    ):
        entry_surface = "_compiled_fn"
        builder = compiled
        specialization = {}
    if not (
        callable(getattr(builder, "get_tir", None))
        or getattr(builder, "prim_func", None) is not None
    ):
        return {
            **base,
            "disposition": "builder_unavailable",
            "entry_surface": None,
        }
    try:
        from tilesight_for_tilelang import profile_tilelang_kernel
        from tilesight_for_tilelang.report_validation import require_valid_report

        report = profile_tilelang_kernel(
            builder,
            gpu="h200",
            ir_only=True,
            specialization=specialization,
            kernel_id=kernel_class,
        )
        require_valid_report(report)
        extern = _extern_evidence(report.semantic_plan)
        return {
            **base,
            "disposition": "excluded_call_extern" if extern else "profiled",
            "entry_surface": entry_surface,
            "entry_specialization": _json_value(specialization),
            "overall_status": report.overall_status,
            "tir_structural_hash": (
                None
                if report.analysis_provenance is None
                else report.analysis_provenance.entry_hash
            ),
            "concrete_extern_evidence": extern,
            "readiness": _json_value(report.readiness),
            "stages": [
                {
                    "stage": stage.stage,
                    "status": stage.status,
                    "diagnostics": [
                        {
                            "code": diagnostic.code,
                            "boundary": diagnostic.boundary,
                            "message": diagnostic.message,
                            "details": _json_value(diagnostic.details),
                        }
                        for diagnostic in stage.diagnostics
                    ],
                }
                for stage in report.stages
            ],
        }
    except Exception as error:
        return {
            **base,
            "disposition": "profile_exception",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        }


def pytest_configure(config: pytest.Config) -> None:
    global _ORIGINAL_KERNEL_CALL, _ORIGINAL_GET_OR_BUILD

    from tileops.kernels.kernel_base import Kernel
    from tileops.ops.op_base import Op

    _ORIGINAL_KERNEL_CALL = Kernel.__call__
    _ORIGINAL_GET_OR_BUILD = Op.get_or_build_kernel

    def observed_get_or_build(self, name, inputs=(), *, key=None, build=None):
        entry = _ORIGINAL_GET_OR_BUILD(
            self, name, inputs, key=key, build=build
        )
        for kernel in _entry_kernels(entry):
            _CURRENT_BUILDS.append(
                {
                    "op_class": _type_id(self),
                    "role": name,
                    "dispatch_key": _json_value(key),
                    **_kernel_record(kernel),
                }
            )
        return entry

    def capture_kernel_call(self, *args, **kwargs):
        kernel_class = _type_id(self)
        _RECORDS.append(
            {
                "test_id": _CURRENT_TEST,
                "capture_scope": "first_kernel_boundary",
                "selected_kernel": _kernel_record(self),
                "kernel_call_arguments": {
                    "positional": _json_value(args),
                    "keyword": _json_value(kwargs),
                },
                "build_observations": list(_CURRENT_BUILDS),
            }
        )
        if (
            os.environ.get("TILESIGHT_TILEOPS_PROFILE_IR_ONLY") == "1"
            and kernel_class.startswith("tileops.kernels.")
            and kernel_class not in _PROFILED_CLASSES
        ):
            _PROFILED_CLASSES.add(kernel_class)
            _PROFILE_RECORDS.append(_profile_ir_only(self))
        raise _KernelBoundaryCaptured()

    Op.get_or_build_kernel = observed_get_or_build
    Kernel.__call__ = capture_kernel_call


def pytest_unconfigure(config: pytest.Config) -> None:
    from tileops.kernels.kernel_base import Kernel
    from tileops.ops.op_base import Op

    if _ORIGINAL_KERNEL_CALL is not None:
        Kernel.__call__ = _ORIGINAL_KERNEL_CALL
    if _ORIGINAL_GET_OR_BUILD is not None:
        Op.get_or_build_kernel = _ORIGINAL_GET_OR_BUILD


def pytest_runtest_setup(item: pytest.Item) -> None:
    global _CURRENT_TEST, _CURRENT_BUILDS
    _CURRENT_TEST = item.nodeid
    _CURRENT_BUILDS = []


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_call(item: pytest.Item):
    outcome = yield
    excinfo = outcome.excinfo
    error = None if excinfo is None else (
        excinfo.value if hasattr(excinfo, "value") else excinfo[1]
    )
    if isinstance(error, _KernelBoundaryCaptured):
        outcome.force_result(None)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    output = os.environ.get("TILESIGHT_TILEOPS_CAPTURE")
    if not output:
        return
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "tileops-pytest-kernel-dispatch-observation/v1",
        "observation_policy": "stop_at_first_kernel_call_no_kernel_execution",
        "pytest_exitstatus": int(exitstatus),
        "record_count": len(_RECORDS),
        "records": _RECORDS,
        "profile_observation_count": len(_PROFILE_RECORDS),
        "profile_observations": _PROFILE_RECORDS,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
