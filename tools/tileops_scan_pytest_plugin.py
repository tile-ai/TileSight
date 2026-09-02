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
    entry_resolution = None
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
    if not (
        entry_resolution is not None
        and entry_resolution.status == "single"
    ) and not (
        callable(getattr(builder, "get_tir", None))
        or getattr(builder, "prim_func", None) is not None
    ):
        return {
            **base,
            "disposition": "builder_unavailable",
            "entry_surface": None,
            "entry_provider_status": (
                None if entry_resolution is None else entry_resolution.status
            ),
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
            prim_func, entry_materialization = _materialize_stage0_entry(
                builder, specialization
            )
        structural_report = profile_tilelang_kernel(
            prim_func if prim_func is not None else builder,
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
                prim_func if prim_func is not None else builder,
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
            "entry_provider_status": (
                None if entry_resolution is None else entry_resolution.status
            ),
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
                _profile_kernel(
                    self,
                    numeric=profile_mode == "numeric",
                    call_args=args,
                    call_kwargs=kwargs,
                )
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
    if os.environ.get("TILESIGHT_TILEOPS_STAGE0") == "1":
        environment_digest = os.environ.get(
            "TILESIGHT_TILEOPS_STAGE0_ENVIRONMENT_DIGEST"
        )
        if not environment_digest:
            raise RuntimeError("Stage-0 capture has no environment identity")
        payload["stage0_environment_identity_digest"] = environment_digest
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
