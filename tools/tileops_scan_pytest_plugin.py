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
import hashlib
import json
import os
import signal
import tempfile
import time
from collections.abc import Mapping
from math import isfinite, isnan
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


class _ProfileTimeout(TimeoutError):
    def __init__(self, seconds: float) -> None:
        self.seconds = float(seconds)
        super().__init__(f"profile deadline exceeded ({self.seconds:g}s)")


def _run_with_profile_deadline(callback):
    # The formal Stage-5 shard runner gives each kernel its own process and
    # enforces a hard deadline from the parent.  A second SIGALRM deadline in
    # that child has a delivery race at the callback/finally boundary and can
    # turn a completed observation into pytest exit 3.  Keep the soft timer
    # for legacy direct runs; isolated workers have one timeout authority.
    if os.environ.get("TILESIGHT_TILEOPS_ISOLATED_WORKER") == "1":
        return callback()
    value = os.environ.get("TILESIGHT_TILEOPS_PROFILE_TIMEOUT_SECONDS")
    if value is None:
        return callback()
    seconds = float(value)
    if seconds <= 0:
        raise ValueError("profile timeout must be positive")
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        raise RuntimeError("typed profile deadlines require POSIX signal timers")
    previous = signal.getsignal(signal.SIGALRM)

    def expired(_signum, _frame):
        raise _ProfileTimeout(seconds)

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        return callback()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


def _type_id(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if isfinite(value):
            return value
        return {
            "kind": "nonfinite_float",
            "value": "nan" if isnan(value) else "inf" if value > 0 else "-inf",
        }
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


def _specialization_evidence(
    entry_resolution: Any,
    *,
    observed_kernel_config: Mapping[str, Any],
) -> dict[str, Any]:
    candidates = []
    if entry_resolution is not None:
        for candidate in entry_resolution.candidates:
            candidates.append(
                {
                    "entry_id": candidate.entry_id,
                    "concrete_specialization_id": (
                        candidate.concrete_specialization_id
                    ),
                    "builder_kwargs": _json_value(candidate.builder_kwargs),
                    "identity_specialization_kwargs": _json_value(
                        candidate.identity_payload.get("specialization_kwargs")
                    ),
                }
            )
    return {
        "provider_status": (
            "not_resolved" if entry_resolution is None else entry_resolution.status
        ),
        "observed_kernel_config": _json_value(observed_kernel_config),
        "candidates": candidates,
        "concrete_specialization_status": (
            "complete"
            if len(candidates) == 1
            else "multiple"
            if len(candidates) > 1
            else "unavailable"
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
    from tilesight_for_tilelang.report_validation import (
        require_valid_numeric_request_result,
    )

    return [require_valid_numeric_request_result(item) for item in report.numeric_results]


def _renderer_probe(report: Any) -> dict[str, Any]:
    """Exercise both product renderers without changing profile disposition."""

    if report.model_performance is None:
        return {
            "status": "not_available",
            "table_file_count": 0,
            "html_bytes": 0,
        }
    try:
        from tilesight_for_tilelang import render_report_html, render_report_tables

        with tempfile.TemporaryDirectory(prefix="tilesight-report-probe-") as root:
            root_path = Path(root)
            table_path = render_report_tables(report, root_path / "tables")
            html_path = render_report_html(report, root_path / "report.html")
            table_files = tuple(
                path for path in table_path.iterdir() if path.is_file()
            )
            return {
                "status": "complete",
                "table_file_count": len(table_files),
                "table_bytes": sum(path.stat().st_size for path in table_files),
                "html_bytes": html_path.stat().st_size,
            }
    except Exception as error:  # noqa: BLE001 - failure remains scan evidence
        return {
            "status": "failed",
            "error_type": type(error).__name__,
            "error_code": getattr(error, "code", None),
            "error_boundary": getattr(error, "boundary", None),
            "error_message": str(error),
        }


def _content_digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    if os.name == "posix":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)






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












def _profile_kernel(kernel: Any, *, numeric: bool, call_args=(), call_kwargs=None):
    """Dispatch hook; tools.scan.worker installs the current source callback."""
    raise RuntimeError(
        "The compiled-profile scan path has been removed; "
        "run tools.scan.worker with its source-model callback."
    )


def _profile_kernel_with_deadline(
    kernel: Any,
    *,
    numeric: bool,
    call_args: tuple[Any, ...],
    call_kwargs: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply the typed deadline to the complete profile boundary.

    ``_profile_kernel`` catches deadlines after entry resolution so it can
    retain the resolved candidate.  This outer boundary covers the earlier
    entry-provider path and still preserves the concrete call/config facts.
    """

    try:
        return _run_with_profile_deadline(
            lambda: _profile_kernel(
                kernel,
                numeric=numeric,
                call_args=call_args,
                call_kwargs=call_kwargs,
            )
        )
    except _ProfileTimeout as error:
        observed_kernel_config = dict(getattr(kernel, "config", {}) or {})
        return {
            "test_id": _CURRENT_TEST,
            "kernel_class": _type_id(kernel),
            "kernel_config": _json_value(observed_kernel_config),
            "kernel_call_arguments": {
                "positional": _json_value(call_args),
                "keyword": _json_value(dict(call_kwargs)),
            },
            "scan_timings_s": {},
            "entry_surface": None,
            "entry_provider_status": None,
            "specialization_evidence": {
                "provider_status": "deadline_before_resolution",
                "observed_kernel_config": _json_value(observed_kernel_config),
                "candidates": [],
                "concrete_specialization_status": "observed_call_facts_only",
            },
            "disposition": "profile_timeout",
            "timeout_boundary": "entry_resolution_or_profile_setup",
            "timeout_seconds": error.seconds,
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        }
def _append_stage5_checkpoint(record: Mapping[str, Any]) -> None:
    if os.environ.get("TILESIGHT_TILEOPS_STAGE5") != "1":
        return
    output = os.environ.get("TILESIGHT_TILEOPS_CAPTURE")
    if not output:
        raise RuntimeError("Stage-5 checkpoint has no output path")
    path = Path(f"{output}.checkpoint.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def pytest_configure(config: pytest.Config) -> None:
    global _ORIGINAL_KERNEL_CALL, _ORIGINAL_GET_OR_BUILD

    from tileops.kernels.kernel_base import Kernel
    from tileops.ops.op_base import Op

    expected_source = os.environ.get("TILESIGHT_TILEOPS_SOURCE_ROOT")
    if expected_source is not None:
        import inspect

        actual_source = Path(inspect.getsourcefile(Op) or "").resolve()
        expected_root = Path(expected_source).resolve()
        if expected_root not in actual_source.parents:
            raise RuntimeError(
                "TileOps import escaped the explicitly selected source root: "
                f"{actual_source}"
            )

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
            profile_started = time.perf_counter()
            record = _profile_kernel_with_deadline(
                self,
                numeric=profile_mode == "numeric",
                call_args=args,
                call_kwargs=kwargs,
            )
            record["scan_elapsed_s"] = time.perf_counter() - profile_started
            _PROFILE_RECORDS.append(record)
            _append_stage5_checkpoint(record)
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
    source_identity_raw = os.environ.get("TILESIGHT_SOURCE_SCAN_IDENTITY_JSON")
    if source_identity_raw:
        payload["source_identity"] = json.loads(source_identity_raw)
    if os.environ.get("TILESIGHT_TILEOPS_STAGE0") == "1":
        environment_digest = os.environ.get(
            "TILESIGHT_TILEOPS_STAGE0_ENVIRONMENT_DIGEST"
        )
        if not environment_digest:
            raise RuntimeError("Stage-0 capture has no environment identity")
        payload["stage0_environment_identity_digest"] = environment_digest
    if os.environ.get("TILESIGHT_TILEOPS_STAGE5") == "1":
        environment_digest = os.environ.get(
            "TILESIGHT_TILEOPS_STAGE5_ENVIRONMENT_DIGEST"
        )
        expected_count = os.environ.get("TILESIGHT_TILEOPS_STAGE5_EXPECTED_COUNT")
        reconciliation_count = os.environ.get(
            "TILESIGHT_TILEOPS_STAGE5_RECONCILIATION_COUNT"
        )
        expected_tests_raw = os.environ.get(
            "TILESIGHT_TILEOPS_STAGE5_EXPECTED_TESTS"
        )
        if (
            not environment_digest
            or expected_count is None
            or reconciliation_count is None
            or not expected_tests_raw
        ):
            raise RuntimeError("Stage-5 capture has no frozen environment identity")
        expected_tests = json.loads(expected_tests_raw)
        legal_dispositions = {
            "builder_unavailable",
            "excluded_call_extern",
            "profile_exception",
            "profile_pytest_failure",
            "profile_timeout",
            "profiled",
        }
        observed_classes = [item.get("kernel_class") for item in _PROFILE_RECORDS]
        observed_tests = [item.get("test_id") for item in _PROFILE_RECORDS]
        contract_errors: list[str] = []
        if len(_PROFILE_RECORDS) != int(expected_count):
            contract_errors.append("profile_record_count_mismatch")
        if len(set(observed_classes)) != len(observed_classes):
            contract_errors.append("duplicate_kernel_class")
        if len(set(observed_tests)) != len(observed_tests):
            contract_errors.append("duplicate_representative_test")
        if set(observed_classes) != set(expected_tests):
            contract_errors.append("kernel_class_inventory_mismatch")
        for item in _PROFILE_RECORDS:
            kernel_class = item.get("kernel_class")
            if expected_tests.get(kernel_class) != item.get("test_id"):
                contract_errors.append("kernel_test_mapping_mismatch")
            if item.get("disposition") not in legal_dispositions:
                contract_errors.append("illegal_disposition")
            evidence = item.get("specialization_evidence")
            if not isinstance(evidence, dict) or not isinstance(
                evidence.get("observed_kernel_config"), dict
            ):
                contract_errors.append("specialization_evidence_missing")
            if not isinstance(item.get("kernel_call_arguments"), dict):
                contract_errors.append("specialization_call_facts_missing")
        checkpoint = Path(f"{path}.checkpoint.jsonl")
        if not checkpoint.is_file():
            checkpoint_lines: list[str] = []
            contract_errors.append("checkpoint_missing")
        else:
            checkpoint_lines = checkpoint.read_text(encoding="utf-8").splitlines()
            if len(checkpoint_lines) != len(_PROFILE_RECORDS):
                contract_errors.append("checkpoint_record_count_mismatch")
            else:
                checkpoint_records = [json.loads(line) for line in checkpoint_lines]
                # The in-memory report may retain tuples from frozen public
                # dataclasses while both persisted forms encode them as JSON
                # arrays.  Compare the canonical wire representation, not
                # Python container identity.
                if json.dumps(
                    checkpoint_records,
                    sort_keys=True,
                    separators=(",", ":"),
                ) != json.dumps(
                    _PROFILE_RECORDS,
                    sort_keys=True,
                    separators=(",", ":"),
                ):
                    contract_errors.append("checkpoint_payload_mismatch")
        contract_errors = sorted(set(contract_errors))
        if contract_errors:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED
        payload["stage5_environment_identity_digest"] = environment_digest
        payload["stage5_expected_profile_count"] = int(expected_count)
        payload["stage5_selection_kernel_classes"] = sorted(expected_tests)
        payload["stage5_selection_scope"] = (
            "full_repository"
            if int(expected_count) == int(reconciliation_count)
            else "explicit_replay_subset"
        )
        payload["stage5_capture_complete"] = not contract_errors
        payload["stage5_contract_errors"] = contract_errors
        payload["stage5_checkpoint"] = {
            "file": checkpoint.name,
            "record_count": len(_PROFILE_RECORDS),
            "sha256": (
                hashlib.sha256(checkpoint.read_bytes()).hexdigest()
                if checkpoint.is_file()
                else None
            ),
        }
        payload["pytest_exitstatus"] = int(session.exitstatus)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)
