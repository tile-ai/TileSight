"""Pytest observation plugin for TileOps kernel dispatch discovery.

The plugin stops a test at the first real ``Kernel.__call__`` boundary.  It is
therefore useful only for discovering single-kernel invocations.  It never
claims that an Op is single-kernel: every record is explicitly marked
``first_kernel_boundary`` and must be reconciled with static control-flow facts
before becoming a profiling fixture.

Set ``TILESIGHT_TILEOPS_CAPTURE`` to the output JSON path, select ``ir-only`` or
``numeric`` through ``TILESIGHT_TILEOPS_PROFILE_MODE``, and load the plugin with
``pytest -p tileops_scan_pytest_plugin``.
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


def _extern_evidence(
    value: Any, path: str = "report.semantic_plan"
) -> list[dict[str, str]]:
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


def _numeric_summary(report: Any) -> list[dict[str, Any]]:
    return [
        {
            "request_id": item.request_id,
            "request_scope": item.request_scope,
            "numeric_scope": item.numeric_scope,
            "overall_status": item.overall_status,
            "executable_scope": item.executable_scope,
            "error_code": item.error_code,
            "phase_cost_count": item.phase_cost_count,
            "context_count": item.context_count,
            "profile_ids": list(item.profile_ids),
            "periodic": [
                {
                    "region_id": estimate.region_id,
                    "selected_ii_s": estimate.selected_ii_s,
                    "best_ii_s": estimate.best_ii_s,
                    "worst_ii_s": estimate.worst_ii_s,
                    "resource_ii_s": estimate.resource_ii_s,
                    "recurrence_ii_s": estimate.recurrence_ii_s,
                    "credit_ii_s": estimate.credit_ii_s,
                    "search_complete": estimate.search_complete,
                    "endpoint_scope": estimate.endpoint_scope,
                }
                for estimate in item.periodic
            ],
            "native": (
                None
                if item.native is None
                else {
                    "kernel_body_s": item.native.kernel_body_s,
                    "total_s": item.native.total_s,
                    "per_work_unit_s": item.native.per_work_unit_s,
                    "resident_ctas_per_sm": item.native.resident_ctas_per_sm,
                    "effective_resident_ctas_per_sm": (
                        item.native.effective_resident_ctas_per_sm
                    ),
                    "waves": item.native.waves,
                }
            ),
        }
        for item in report.numeric_results
    ]


def _semantic_access_audit(plan: Any) -> dict[str, Any]:
    if not isinstance(plan, Mapping) or not isinstance(plan.get("semantic"), Mapping):
        return {"status": "unavailable"}
    semantic = plan["semantic"]
    buffers = {
        item["id"]: item
        for item in semantic.get("buffers", ())
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    }
    accesses = {
        item["id"]: item
        for item in semantic.get("accesses", ())
        if isinstance(item, Mapping) and isinstance(item.get("id"), str)
    }
    operations = []
    direct_global = []
    explicit_transfer = []
    for operation in semantic.get("operations", ()):
        if not isinstance(operation, Mapping):
            continue
        records = []
        for access_id in operation.get("access_ids", ()):
            access = accesses.get(access_id)
            if access is None:
                continue
            buffer = buffers.get(access.get("buffer_id"), {})
            records.append(
                {
                    "access_id": access_id,
                    "access_kind": access.get("access_kind"),
                    "buffer_id": access.get("buffer_id"),
                    "buffer_scope": buffer.get("scope"),
                    "buffer_dtype": buffer.get("dtype"),
                    "region_shape": access.get("region_shape"),
                    "requested_transport": access.get("requested_transport"),
                }
            )
        kind = operation.get("kind")
        call_identity = operation.get("call_identity")
        is_transfer = kind in {"copy", "memory"} or call_identity in {
            "tl.tileop.copy",
            "tl.tileop.tma_copy",
        }
        item = {
            "operation_id": operation.get("id"),
            "kind": kind,
            "call_identity": call_identity,
            "accesses": records,
            "is_explicit_transfer": is_transfer,
        }
        operations.append(item)
        if is_transfer:
            explicit_transfer.append(item["operation_id"])
        elif any(record["buffer_scope"] == "global" for record in records):
            direct_global.append(item["operation_id"])
    return {
        "status": "complete",
        "operation_count": len(operations),
        "explicit_transfer_operation_ids": explicit_transfer,
        "direct_global_nontransfer_operation_ids": direct_global,
        "operations": operations,
    }


def _work_facet_audit(payload: Any) -> dict[str, Any]:
    """Persist compact facet evidence instead of inferring it from diagnostics."""

    if not isinstance(payload, Mapping):
        return {"status": "unavailable"}
    try:
        from tilesight_for_tilelang.lowering import (
            AccessProjectionSet,
            LogicalWorkSpec,
            SynchronizationWork,
            decode_lowering_contract,
        )

        analysis = decode_lowering_contract(dict(payload))
    except (TypeError, ValueError) as error:
        return {
            "status": "invalid",
            "error_type": type(error).__name__,
            "error_message": str(error),
        }

    def facet_record(facet: Any) -> dict[str, Any] | None:
        if facet is None:
            return None
        value = facet.value
        value_record: dict[str, Any] | None = None
        if isinstance(value, LogicalWorkSpec):
            value_record = {
                "kind": value.kind,
                "flops": value.flops,
                "bytes": value.bytes,
            }
        elif isinstance(value, AccessProjectionSet):
            value_record = {
                "access_scopes": list(value.access_scopes),
                "has_global_access": value.has_global_access,
                "read_bytes": value.read_bytes,
                "write_bytes": value.write_bytes,
                "access_footprints": _json_value(value.access_footprints),
                "unproved_access_ids": list(value.unproved_access_ids),
            }
        elif isinstance(value, SynchronizationWork):
            value_record = {
                "kind": value.kind,
                "operation_count": value.operation_count,
            }
        return {
            "status": facet.status,
            "value": value_record,
            "evidence_ids": [item.evidence_id for item in facet.evidence],
            "proof_kinds": [item.proof_kind for item in facet.evidence],
            "diagnostic_codes": [item.code for item in facet.diagnostics],
        }

    interpreted = getattr(analysis, "interpreted_work", None)
    if type(interpreted) is not tuple:
        return {"status": "unavailable"}
    return {
        "status": "complete",
        "operations": [
            {
                "operation_id": item.operation_id,
                "compute": facet_record(item.compute),
                "access": facet_record(item.access),
                "synchronization": facet_record(item.synchronization),
            }
            for item in interpreted
        ],
    }


def _profile_kernel(kernel: Any, *, numeric: bool) -> dict[str, Any]:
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

        structural_report = profile_tilelang_kernel(
            builder,
            gpu="h200",
            ir_only=True,
            specialization=specialization,
            kernel_id=kernel_class,
        )
        require_valid_report(structural_report)
        extern = _extern_evidence(structural_report.semantic_plan)
        report = structural_report
        if numeric and not extern:
            report = profile_tilelang_kernel(
                builder,
                gpu="h200",
                device=int(os.environ.get("TILESIGHT_TILEOPS_DEVICE", "0")),
                ir_only=False,
                specialization=specialization,
                kernel_id=kernel_class,
            )
        require_valid_report(report)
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
            "profile_mode": "numeric" if numeric else "ir-only",
            "readiness": _json_value(report.readiness),
            "numeric_requests": _numeric_summary(report),
            **(
                {
                    "semantic_access_audit": _semantic_access_audit(
                        structural_report.semantic_plan
                    ),
                    "work_facet_audit": _work_facet_audit(
                        _json_value(structural_report.semantic_analysis)
                    ),
                }
                if os.environ.get("TILESIGHT_TILEOPS_INCLUDE_ACCESS_AUDIT") == "1"
                else {}
            ),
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
    # One unsupported kernel must remain an observation, not abort the census.
    except Exception as error:  # noqa: BLE001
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
        entry = _ORIGINAL_GET_OR_BUILD(self, name, inputs, key=key, build=build)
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
        profile_mode = os.environ.get("TILESIGHT_TILEOPS_PROFILE_MODE")
        if (
            profile_mode is None
            and os.environ.get("TILESIGHT_TILEOPS_PROFILE_IR_ONLY") == "1"
        ):
            profile_mode = "ir-only"
        if (
            profile_mode in {"ir-only", "numeric"}
            and kernel_class.startswith("tileops.kernels.")
            and kernel_class not in _PROFILED_CLASSES
        ):
            _PROFILED_CLASSES.add(kernel_class)
            _PROFILE_RECORDS.append(
                _profile_kernel(self, numeric=profile_mode == "numeric")
            )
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
    error = (
        None
        if excinfo is None
        else (excinfo.value if hasattr(excinfo, "value") else excinfo[1])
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
