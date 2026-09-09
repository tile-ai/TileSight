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


class _Stage5NumericProgressObserver:
    """Persist only independently validated, complete numeric requests."""

    def __init__(self, kernel_class: str) -> None:
        output = os.environ.get("TILESIGHT_TILEOPS_CAPTURE")
        environment_digest = os.environ.get(
            "TILESIGHT_TILEOPS_STAGE5_ENVIRONMENT_DIGEST"
        )
        if not output or not environment_digest:
            raise RuntimeError("Stage-5 numeric progress lacks output identity")
        self.kernel_class = kernel_class
        self.environment_digest = environment_digest
        token = hashlib.sha256(kernel_class.encode("utf-8")).hexdigest()
        self.root = Path(f"{output}.requests") / token
        self._plans: dict[str, dict[str, Any]] = {}
        self._completed: dict[str, dict[str, Any]] = {}
        self._plan_digest: str | None = None

    def begin(self, requests: tuple[Any, ...]) -> None:
        if self._plan_digest is not None or self.root.exists():
            raise RuntimeError("Stage-5 numeric request plan is not fresh")
        rows = [dataclasses.asdict(item) for item in requests]
        if not rows or len({item["request_id"] for item in rows}) != len(rows):
            raise ValueError("Stage-5 numeric request plan is empty or duplicated")
        plan_body = {
            "kernel_class": self.kernel_class,
            "requests": rows,
        }
        self._plan_digest = _content_digest(plan_body)
        self._plans = {item["request_id"]: item for item in rows}
        _atomic_json(
            self.root / "plan.json",
            {
                "schema_version": "tileops-stage5-numeric-plan/v1",
                "environment_identity_digest": self.environment_digest,
                "plan_digest": self._plan_digest,
                **plan_body,
            },
        )

    def complete(self, request: Any, result: Any) -> None:
        from tilesight_for_tilelang.report_validation import (
            require_valid_numeric_request_result,
        )

        plan = dataclasses.asdict(request)
        if self._plans.get(request.request_id) != plan or self._plan_digest is None:
            raise ValueError("numeric result differs from its durable request plan")
        payload = require_valid_numeric_request_result(result)
        if (
            result.overall_status != "complete"
            or result.executable_scope == "none"
            or result.numeric_scope is None
        ):
            return
        body = {
            "environment_identity_digest": self.environment_digest,
            "kernel_class": self.kernel_class,
            "plan_digest": self._plan_digest,
            "request_digest": request.request_digest,
            "request_id": request.request_id,
            "result": payload,
            "result_digest": _content_digest(payload),
        }
        envelope = {
            "schema_version": "tileops-stage5-numeric-result/v1",
            **body,
            "checkpoint_digest": _content_digest(body),
        }
        destination = self.root / (
            hashlib.sha256(request.request_id.encode("utf-8")).hexdigest() + ".json"
        )
        if destination.exists():
            if json.loads(destination.read_text(encoding="utf-8")) != envelope:
                raise ValueError("durable numeric request checkpoint changed")
            return
        _atomic_json(destination, envelope)
        self._completed[request.request_id] = payload

    def summary(self) -> dict[str, Any]:
        requested = sorted(self._plans)
        completed = sorted(self._completed)
        return {
            "schema_version": "tileops-stage5-numeric-progress/v1",
            "plan_digest": self._plan_digest,
            "requested_request_ids": requested,
            "completed_request_ids": completed,
            "incomplete_request_ids": sorted(set(requested) - set(completed)),
            "status": (
                "not_started"
                if self._plan_digest is None
                else "complete"
                if requested == completed
                else "partial"
            ),
        }


class _Stage5ProfileProgressObserver:
    """Persist public adapter-stage boundaries across a killed worker."""

    def __init__(self, kernel_class: str, invocation: str) -> None:
        output = os.environ.get("TILESIGHT_TILEOPS_CAPTURE")
        environment_digest = os.environ.get(
            "TILESIGHT_TILEOPS_STAGE5_ENVIRONMENT_DIGEST"
        )
        if not output or not environment_digest:
            raise RuntimeError("Stage-5 profile progress lacks output identity")
        if invocation not in {"structural", "numeric"}:
            raise ValueError("Stage-5 profile invocation is not recognized")
        self.kernel_class = kernel_class
        self.invocation = invocation
        self.environment_digest = environment_digest
        token = hashlib.sha256(kernel_class.encode("utf-8")).hexdigest()
        self.path = Path(f"{output}.profile-stages") / token / f"{invocation}.json"
        if self.path.exists():
            raise RuntimeError("Stage-5 profile progress path is not fresh")
        self._started = time.perf_counter()
        self._active_stage: str | None = None
        self._events: list[dict[str, Any]] = []
        self._persist()

    def _persist(self) -> None:
        body = {
            "environment_identity_digest": self.environment_digest,
            "kernel_class": self.kernel_class,
            "invocation": self.invocation,
            "events": self._events,
        }
        _atomic_json(
            self.path,
            {
                "schema_version": "tileops-stage5-profile-progress/v1",
                **body,
                "progress_digest": _content_digest(body),
            },
        )

    def begin(self, stage: str) -> None:
        if self._active_stage is not None:
            raise RuntimeError(
                f"profile stage {self._active_stage!r} has not completed"
            )
        self._active_stage = stage
        self._events.append(
            {
                "sequence": len(self._events),
                "stage": stage,
                "state": "started",
                "elapsed_s": time.perf_counter() - self._started,
            }
        )
        self._persist()

    def complete(self, result: Any) -> None:
        if self._active_stage != result.stage:
            raise RuntimeError("profile stage completion does not match its start")
        self._events.append(
            {
                "sequence": len(self._events),
                "stage": result.stage,
                "state": "completed",
                "elapsed_s": time.perf_counter() - self._started,
                "result": {
                    "status": result.status,
                    "requested": result.requested,
                    "duration_s": result.duration_s,
                    "diagnostic_codes": [
                        item.code for item in result.diagnostics
                    ],
                },
            }
        )
        self._active_stage = None
        self._persist()

    def summary(self) -> dict[str, Any]:
        status = (
            "initialized"
            if not self._events
            else "active"
            if self._active_stage is not None
            else "complete"
        )
        return {
            "schema_version": "tileops-stage5-profile-progress/v1",
            "invocation": self.invocation,
            "status": status,
            "active_stage": self._active_stage,
            "events": list(self._events),
        }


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


def _periodic_descriptors(readiness_payload: Any) -> list[dict[str, Any]]:
    if not isinstance(readiness_payload, Mapping):
        return []
    reports = readiness_payload.get("reports")
    if not isinstance(reports, Mapping):
        return []
    entries = reports.get("$map")
    if not isinstance(entries, list):
        return []
    result = []
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 2:
            continue
        request_id, report = entry
        if (
            not isinstance(report, Mapping)
            or report.get("requested_scope") != "periodic_dag"
        ):
            continue
        for region_id in report.get("selected_region_ids", ()):
            if type(request_id) is str and type(region_id) is str:
                result.append(
                    {
                        "descriptor_id": f"{request_id}:{region_id}",
                        "region_id": region_id,
                        "readiness_request_id": request_id,
                    }
                )
    return result


def _native_root_regions(readiness_payload: Any) -> list[str]:
    if not isinstance(readiness_payload, Mapping):
        return []
    reports = readiness_payload.get("reports")
    entries = reports.get("$map") if isinstance(reports, Mapping) else None
    if not isinstance(entries, list):
        return []
    result = []
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 2:
            continue
        report = entry[1]
        if (
            not isinstance(report, Mapping)
            or report.get("requested_scope") != "full_native"
        ):
            continue
        result.extend(
            item for item in report.get("selected_region_ids", ()) if type(item) is str
        )
    return list(dict.fromkeys(result))


def _stage0_semantic_universe(plan: Any, readiness_payload: Any) -> dict[str, Any]:
    """Capture complete identity inputs; make no support or cost decision."""

    if not isinstance(plan, Mapping) or not isinstance(plan.get("semantic"), Mapping):
        return {"status": "unavailable"}
    semantic = plan["semantic"]

    def records(name: str, fields: tuple[str, ...]) -> list[dict[str, Any]]:
        result = []
        for item in semantic.get(name, ()):
            if not isinstance(item, Mapping) or not isinstance(item.get("id"), str):
                continue
            result.append({key: _json_value(item.get(key)) for key in fields})
        return result

    calls = records(
        "calls",
        (
            "id",
            "stable_id",
            "occurrence_ids",
            "call_surface_id",
            "operator_identity",
            "callee_identity",
            "effect_set",
            "resolution",
        ),
    )
    accesses = records(
        "accesses",
        (
            "id",
            "stable_id",
            "occurrence_ids",
            "buffer_id",
            "access_kind",
            "index_root_ids",
            "value_root_id",
            "predicate_expr_id",
            "requested_transport",
            "region_shape",
            "enclosing_axis_ids",
        ),
    )
    buffers = records(
        "buffers", ("id", "stable_id", "name", "shape", "dtype", "scope", "role")
    )
    axes = records("axes", ("id", "stable_id", "name", "extent", "kind", "binding_tag"))
    loops = records(
        "loops",
        (
            "id",
            "stable_id",
            "region_id",
            "axis_id",
            "loop_kind",
            "trip_count",
            "trip_count_expr_id",
            "pipeline_stages",
            "persistent",
        ),
    )
    launch = semantic.get("launch")
    block_axes = [
        item
        for item in axes
        if isinstance(item.get("binding_tag"), str)
        and item["binding_tag"].startswith("blockIdx.")
    ]
    launch_rank = len(launch.get("grid", ())) if isinstance(launch, Mapping) else 0
    launch_audit = {
        "launch": _json_value(launch),
        "block_axes": block_axes,
        "topology_kind": (
            "review_candidate_multi"
            if len(block_axes) > launch_rank
            else "single_candidate"
        ),
    }

    periodic = _periodic_descriptors(readiness_payload)
    native_roots = _native_root_regions(readiness_payload)
    return {
        "status": "complete",
        "calls": calls,
        "accesses": accesses,
        "buffers": buffers,
        "axes": axes,
        "loops": loops,
        "launch": launch_audit,
        "structural_status": "request_projection_only",
        "periodic_descriptors": periodic,
        "native_root_region_ids": native_roots,
    }


def _materialize_stage0_entry(
    builder: Any, specialization: Mapping[str, Any]
) -> tuple[Any | None, dict[str, Any]]:
    """Materialize once so entry identity survives later semantic failures."""

    try:
        from tilesight_for_tilelang.entry import select_primfunc

        if callable(getattr(builder, "get_tir", None)):
            materialized = builder.get_tir(**dict(specialization))
        else:
            materialized = getattr(builder, "prim_func", None)
        prim_func, symbol, _selection = select_primfunc(materialized, None)
        script = prim_func.script()
        record = {
            "status": "concrete_primfunc",
            "primfunc_symbol": symbol,
            "primfunc_digest": hashlib.sha256(script.encode("utf-8")).hexdigest(),
        }
        try:
            block_axes = []
            from tvm import tirx

            def visit(node: Any) -> bool:
                if not isinstance(node, tirx.For) or node.thread_binding is None:
                    return True
                tag = str(node.thread_binding.thread_tag)
                if tag.startswith("blockIdx."):
                    block_axes.append(
                        {
                            "ordinal": len(block_axes),
                            "binding_tag": tag,
                            "extent": str(node.extent),
                        }
                    )
                return True

            tirx.stmt_functor.pre_order_visit(prim_func.body, visit)
            from tilesight_for_tilelang.coverage_stage0 import (
                project_repeated_block_binding_domains,
            )

            launch_domains = project_repeated_block_binding_domains(block_axes)
            record["tir_launch_evidence"] = {
                "status": "complete",
                "block_axes": block_axes,
                "launch_domains": launch_domains,
                "canonical_grid_rank": 3,
                "topology_kind": (
                    "review_candidate_multi"
                    if len(launch_domains) > 1
                    else "single_candidate"
                ),
            }
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:  # noqa: BLE001 - separate launch evidence axis
            record["tir_launch_evidence"] = {
                "status": "failed",
                "exception_type": type(error).__name__,
                "exception_message": str(error)[:500],
            }
        return prim_func, record
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:  # noqa: BLE001 - typed scan evidence
        return None, {
            "status": "adapter_entry_failed",
            "diagnostic_code": "ARTIFACT_INVALID",
            "diagnostic_boundary": "adapter.kernel.materialize",
            "exception_type": type(error).__name__,
            "exception_message": str(error)[:500],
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


def _profile_kernel(
    kernel: Any,
    *,
    numeric: bool,
    call_args: tuple[Any, ...] = (),
    call_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    kernel_class = _type_id(kernel)
    observed_kernel_config = dict(getattr(kernel, "config", {}) or {})
    timings: dict[str, float] = {}
    base = {
        "test_id": _CURRENT_TEST,
        "kernel_class": kernel_class,
        "kernel_config": _json_value(observed_kernel_config),
        "kernel_call_arguments": {
            "positional": _json_value(call_args),
            "keyword": _json_value(dict(call_kwargs or {})),
        },
        "scan_timings_s": timings,
    }
    entry_surface = "kernel"
    builder = getattr(kernel, "kernel", None)
    specialization = dict(observed_kernel_config)
    compiled = getattr(kernel, "_compiled_fn", None)
    if (
        callable(getattr(compiled, "get_tir", None))
        or getattr(compiled, "prim_func", None) is not None
    ):
        entry_surface = "_compiled_fn"
        builder = compiled
        specialization = {}
    entry_resolution = None
    active_boundary = "entry_resolution"
    numeric_progress: _Stage5NumericProgressObserver | None = None
    profile_progress: list[_Stage5ProfileProgressObserver] = []
    boundary_started = time.perf_counter()
    try:
        from tilesight_for_tilelang._tileops.entry_provider import (
            SUPPORTED_TILEOPS_REVISION,
            TileOpsEntryProviderV1,
        )

        entry_resolution = TileOpsEntryProviderV1(
            tileops_revision=SUPPORTED_TILEOPS_REVISION
        ).resolve(
            kernel,
            call_args=call_args,
            call_kwargs=call_kwargs,
        )
        if entry_resolution.status == "single":
            candidate = entry_resolution.candidates[0]
            entry_surface = "tileops_entry_provider_v1"
            builder = candidate.prim_func
            specialization = {}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:  # noqa: BLE001 - scan fallback remains observable below
        entry_resolution = None
    timings["entry_resolution"] = time.perf_counter() - boundary_started
    base.update(
        {
            "entry_surface": entry_surface,
            "entry_provider_status": (
                None if entry_resolution is None else entry_resolution.status
            ),
            "specialization_evidence": _specialization_evidence(
                entry_resolution,
                observed_kernel_config=observed_kernel_config,
            ),
        }
    )
    if not (
        entry_resolution is not None and entry_resolution.status == "single"
    ) and not (
        callable(getattr(builder, "get_tir", None))
        or getattr(builder, "prim_func", None) is not None
    ):
        return {
            **base,
            "disposition": "builder_unavailable",
            "entry_surface": None,
            "entry_materialization": {
                "status": "entry_provider_unavailable",
                "diagnostic_code": "TILEOPS_ENTRY_PROVIDER_UNAVAILABLE",
                "diagnostic_boundary": "tileops.entry_provider",
            },
        }
    try:
        from tilesight_for_tilelang import profile_tilelang_kernel
        from tilesight_for_tilelang.report_validation import require_valid_report

        stage0 = os.environ.get("TILESIGHT_TILEOPS_STAGE0") == "1"
        prim_func = None
        entry_materialization = None
        if stage0:
            active_boundary = "stage0_materialization"
            boundary_started = time.perf_counter()
            prim_func, entry_materialization = _materialize_stage0_entry(
                builder, specialization
            )
            timings[active_boundary] = time.perf_counter() - boundary_started
        active_boundary = "numeric_profile" if numeric else "structural_profile"
        boundary_started = time.perf_counter()
        stage_progress = None
        if os.environ.get("TILESIGHT_TILEOPS_STAGE5") == "1":
            invocation = "numeric" if numeric else "structural"
            stage_progress = _Stage5ProfileProgressObserver(
                kernel_class, invocation
            )
            profile_progress.append(stage_progress)
            if numeric:
                numeric_progress = _Stage5NumericProgressObserver(kernel_class)
        report = profile_tilelang_kernel(
            prim_func if prim_func is not None else builder,
            gpu="h200",
            **(
                {"device": int(os.environ.get("TILESIGHT_TILEOPS_DEVICE", "0"))}
                if numeric
                else {}
            ),
            ir_only=not numeric,
            specialization=specialization,
            kernel_id=kernel_class,
            numeric_progress_observer=numeric_progress,
            stage_progress_observer=stage_progress,
        )
        timings[active_boundary] = time.perf_counter() - boundary_started
        structural_report = report
        extern = _extern_evidence(report.semantic_plan)
        active_boundary = "report_validation"
        boundary_started = time.perf_counter()
        validated_report = require_valid_report(report)
        renderer_probe = _renderer_probe(report)
        timings[active_boundary] = time.perf_counter() - boundary_started
        return {
            **base,
            "disposition": "excluded_call_extern" if extern else "profiled",
            "entry_specialization": _json_value(specialization),
            "overall_status": report.overall_status,
            "tir_structural_hash": (
                None
                if report.analysis_provenance is None
                else report.analysis_provenance.entry_hash
            ),
            "concrete_extern_evidence": extern,
            "profile_mode": "numeric" if numeric else "ir-only",
            **(
                {"entry_materialization": entry_materialization}
                if entry_materialization is not None
                else {}
            ),
            "readiness": _json_value(report.readiness),
            "numeric_requests": _numeric_summary(report),
            "model_performance": validated_report.get("model_performance"),
            "renderer_probe": renderer_probe,
            **(
                {"numeric_request_progress": numeric_progress.summary()}
                if numeric_progress is not None
                else {}
            ),
            **(
                {
                    "profile_stage_progress": [
                        item.summary() for item in profile_progress
                    ]
                }
                if profile_progress
                else {}
            ),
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
                or stage0
                else {}
            ),
            **(
                {
                    "stage0_semantic_universe": _stage0_semantic_universe(
                        structural_report.semantic_plan,
                        structural_report.readiness,
                    )
                }
                if stage0
                and entry_materialization is not None
                and entry_materialization.get("status") == "concrete_primfunc"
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
    except _ProfileTimeout as error:
        timings[f"{active_boundary}_before_timeout"] = (
            time.perf_counter() - boundary_started
        )
        return {
            **base,
            "disposition": "profile_timeout",
            "timeout_boundary": active_boundary,
            "timeout_seconds": error.seconds,
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            **(
                {"numeric_request_progress": numeric_progress.summary()}
                if numeric_progress is not None
                else {}
            ),
            **(
                {
                    "profile_stage_progress": [
                        item.summary() for item in profile_progress
                    ]
                }
                if profile_progress
                else {}
            ),
        }
    except pytest.fail.Exception as error:
        return {
            **base,
            "disposition": "profile_pytest_failure",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            **(
                {"numeric_request_progress": numeric_progress.summary()}
                if numeric_progress is not None
                else {}
            ),
            **(
                {
                    "profile_stage_progress": [
                        item.summary() for item in profile_progress
                    ]
                }
                if profile_progress
                else {}
            ),
        }
    except Exception as error:  # noqa: BLE001
        return {
            **base,
            "disposition": "profile_exception",
            "exception_type": type(error).__name__,
            "exception_message": str(error),
            **(
                {"numeric_request_progress": numeric_progress.summary()}
                if numeric_progress is not None
                else {}
            ),
            **(
                {
                    "profile_stage_progress": [
                        item.summary() for item in profile_progress
                    ]
                }
                if profile_progress
                else {}
            ),
        }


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
